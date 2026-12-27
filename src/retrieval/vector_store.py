"""Async adapters with mandatory ownership filters and namespace isolation."""

import asyncio
import hashlib
import json
import uuid
from contextlib import asynccontextmanager
from contextvars import ContextVar
from weakref import WeakValueDictionary

from src.ingestion.structured_document import STRUCTURE_METADATA, STRUCTURE_REVISION, validate_structure
from src.ingestion.retrieval_context import CONTEXT_METADATA, CONTEXT_REVISION, retrieval_text, verify_context_sources
from src.ingestion.structured_chunking import CHUNKING_REVISION
from src.retrieval.embeddings import BGE_REVISION, LocalBGEEmbeddings, bge_snapshot
from src.retrieval.source_constraints import (
    SOURCE_FIELDS,
    SourceCatalog,
    intersect_filters,
    normalize_source,
    source_metadata,
)
from src.security.auth import (
    PUBLIC_VISIBILITY_VERSION,
    PUBLICATION_COMMITTED,
    PUBLICATION_DIGEST,
    PUBLICATION_PROTOCOL,
    PUBLICATION_VERSION,
    PUBLICATION_VERSIONS,
    VISIBILITY,
    Principal,
    is_public,
    readable_filter,
    scoped_filter,
    validate_metadata,
)


class DocumentConflict(ValueError):
    """An idempotency key or document identifier refers to different content."""


class VectorStoreManager:
    def __init__(self, settings=None, embeddings=None, client=None):
        if settings is None:
            from config.settings import load_runtime_settings

            settings = load_runtime_settings()
        self.settings = settings
        self._embeddings = embeddings if embeddings is not None else LocalBGEEmbeddings(settings)
        self._client = client
        self._init_lock = asyncio.Lock()
        self._database = None
        self._publication_snapshot = ContextVar("publication_snapshot", default=None)
        self._document_locks = WeakValueDictionary()

    async def _get_client(self):
        async with self._init_lock:
            if self._client is None:
                self._client = await asyncio.to_thread(self._initialize)
        return self._client

    def _initialize(self):
        import chromadb
        from chromadb.config import Settings

        if self.settings.chroma_host:
            client = chromadb.HttpClient(
                host=self.settings.chroma_host, port=self.settings.chroma_port
            )
        else:
            client = chromadb.PersistentClient(
                path=self.settings.chroma_persist_dir, settings=Settings(anonymized_telemetry=False)
            )
        self._database = client
        identifiers = ["local_bge", self.settings.embedding_model, BGE_REVISION, self.settings.embedding_dimensions]
        hnsw = {"space": "cosine", "ef_search": 400, "ef_construction": 200, "max_neighbors": 16}
        if self.settings.ingestion_mode == "structured":
            identifiers.extend([STRUCTURE_REVISION, self.settings.bge_chunk_tokens, self.settings.bge_chunk_overlap,
                                self.settings.structured_pdf_table_format])
            if self.settings.structured_chunk_mode == "layout":
                identifiers.append(CHUNKING_REVISION)
            if self.settings.structured_context_mode != "none":
                identifiers.extend([CONTEXT_REVISION, self.settings.structured_context_mode, self.settings.structured_context_tokens])
        signature = hashlib.sha256(json.dumps(identifiers).encode()).hexdigest()[:16]
        return client.get_or_create_collection(
            name="rag_private_" + signature,
            embedding_function=None,
            configuration={"hnsw": hnsw},
        )

    async def _embed(self, texts):
        return await self._embeddings.aembed_documents(texts)

    async def _publication_ids(self, principal):
        """A single committed first chunk authorizes its entire immutable document.

        The positive allowlist is snapshotted before retrieval. Chunks of a
        newly staged document cannot enter a query that started before commit.
        Legacy chunks (with no protocol marker) retain their prior visibility.
        """
        client = await self._get_client()
        marker = {"$and": [{PUBLICATION_PROTOCOL: {"$in": list(PUBLICATION_VERSIONS)}},
                            {PUBLICATION_COMMITTED: {"$eq": True}}, {"chunk_index": {"$eq": 0}}]}
        published, seen, offset = set(), set(), 0
        while True:
            result = await asyncio.to_thread(client.get, where=readable_filter(principal, marker),
                                             include=["metadatas"], limit=1000, offset=offset)
            ids, metadata = result["ids"], result["metadatas"]
            if len(ids) != len(metadata) or len(ids) != len(set(ids)) or seen.intersection(ids):
                raise RuntimeError("Publication marker pagination is inconsistent")
            seen.update(ids)
            for record in metadata:
                if (not principal.can_read(record or {}) or record.get(PUBLICATION_PROTOCOL) not in PUBLICATION_VERSIONS
                        or record.get(PUBLICATION_COMMITTED) is not True or record.get("chunk_index") != 0):
                    raise PermissionError("Invalid document publication marker")
                document_id = record.get("document_id")
                if not isinstance(document_id, str) or not document_id or document_id in published:
                    raise RuntimeError("Invalid or duplicate committed document identity")
                published.add(document_id)
            if len(ids) < 1000:
                break
            offset += len(ids)
        return published

    @asynccontextmanager
    async def read_snapshot(self, principal):
        previous = self._publication_snapshot.get()
        if previous is not None:
            if previous[0] != principal.scope:
                raise PermissionError("Publication snapshot belongs to another scope")
            yield
            return
        token = self._publication_snapshot.set((principal.scope, frozenset(await self._publication_ids(principal))))
        try:
            yield
        finally:
            self._publication_snapshot.reset(token)

    async def _visible_where(self, principal, filters=None):
        snapshot = self._publication_snapshot.get()
        if snapshot is not None and snapshot[0] != principal.scope:
            raise PermissionError("Publication snapshot belongs to another scope")
        published = snapshot[1] if snapshot is not None else await self._publication_ids(principal)
        legacy = {PUBLICATION_PROTOCOL: {"$nin": list(PUBLICATION_VERSIONS)}}
        publication = {"$or": [legacy, {"document_id": {"$in": sorted(published)}}]} if published else legacy
        return readable_filter(principal, intersect_filters(filters, publication)), published

    @staticmethod
    def _check_publication(metadata, published):
        if (published is not None and metadata.get(PUBLICATION_PROTOCOL) in PUBLICATION_VERSIONS
                and metadata.get("document_id") not in published):
            raise PermissionError("Backend returned an unpublished document")

    async def add_documents(self, chunks, *, principal: Principal, document_id=None, idempotency_key=None,
                            visibility="private"):
        if not chunks:
            raise ValueError("No extractable text; scanned PDFs require OCR before upload")
        if visibility not in {"private", "public"}:
            raise ValueError("Visibility must be private or public")
        explicit_id = document_id is not None
        if idempotency_key is not None:
            if document_id is not None or not isinstance(idempotency_key, str) or not idempotency_key.strip() or len(idempotency_key) > 200:
                raise ValueError("Idempotency-Key requires a nonempty key of at most 200 characters")
            document_id = "idem-" + hashlib.sha256(json.dumps([principal.scope, idempotency_key], ensure_ascii=False).encode()).hexdigest()
        document_id = document_id or str(uuid.uuid4())
        lock = self._document_locks.setdefault((principal.scope, document_id), asyncio.Lock())
        async with lock:
            # Do not race rollback with an in-flight blocking backend add on cancellation.
            task = asyncio.create_task(self._add_documents(chunks, principal, document_id, idempotency_key is not None,
                                                           explicit_id, visibility))
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                await task
                raise

    async def _add_documents(self, chunks, principal, document_id, idempotent, explicit_id, visibility):
        prepared = []
        identity = {}
        for chunk in chunks:
            for field in SOURCE_FIELDS:
                value = (chunk.get("metadata") or {}).get(field)
                if value is None or value == "":
                    continue
                if not isinstance(value, str) or not normalize_source(value):
                    continue
                if field in identity and normalize_source(identity[field]) != normalize_source(value):
                    raise ValueError(f"Conflicting document identity: {field}")
                identity[field] = value
        for index, chunk in enumerate(chunks):
            metadata = dict(validate_metadata(dict(chunk.get("metadata") or {})))
            metadata.update(identity, **source_metadata(identity))
            metadata.update(
                tenant_id=principal.tenant_id, user_id=principal.user_id, document_id=document_id,
                chunk_index=index, total_chunks=len(chunks),
            )
            if "structure" in chunk:
                if self.settings.ingestion_mode != "structured":
                    raise ValueError("Structured chunks require structured ingestion mode")
                validate_structure(chunk["text"], chunk["structure"])
                metadata[STRUCTURE_METADATA] = json.dumps(chunk["structure"], ensure_ascii=False, sort_keys=True,
                                                         separators=(",", ":"), allow_nan=False)
            elif self.settings.ingestion_mode == "structured":
                raise ValueError("Structured ingestion requires source-location metadata on every chunk")
            context = chunk.get("retrieval_context")
            if self.settings.structured_context_mode != "none":
                metadata[CONTEXT_METADATA] = json.dumps(context, ensure_ascii=False, sort_keys=True,
                                                       separators=(",", ":"), allow_nan=False)
            elif context is not None:
                raise ValueError("Retrieval context requires a context-enabled structured collection")
            # Preserve v1 private upload fingerprints for idempotent retries.
            if visibility == "public":
                metadata[VISIBILITY] = visibility
            prepared.append({"id": str(uuid.uuid4()), "text": chunk["text"], "metadata": metadata,
                             "embedding_text": retrieval_text(chunk["text"], context)})
        if self.settings.structured_context_mode != "none":
            # Validate across the entire document, before any backend operation.
            verify_context_sources(chunks, self.settings.structured_context_mode)
        client = await self._get_client()
        protocol = PUBLIC_VISIBILITY_VERSION if visibility == "public" else PUBLICATION_VERSION
        fingerprint = hashlib.sha256(json.dumps(
            [(item["text"], item["metadata"]) for item in prepared], sort_keys=True, ensure_ascii=False,
            separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if idempotent or explicit_id:
            existing = await asyncio.to_thread(client.get, where=scoped_filter(principal, {"document_id": {"$eq": document_id}}),
                                               include=["metadatas"])
            if existing["ids"]:
                pairs = list(zip(existing["ids"], existing["metadatas"], strict=True))
                if any(not principal.owns(meta or {}) or meta.get("document_id") != document_id
                       for _, meta in pairs):
                    raise PermissionError("Idempotency lookup returned out-of-scope records")
                if explicit_id and not idempotent:
                    raise DocumentConflict("Document identifier already exists")
                if any(meta.get(PUBLICATION_DIGEST) != fingerprint or meta.get(PUBLICATION_PROTOCOL) != protocol
                       for _, meta in pairs):
                    raise DocumentConflict("Idempotency-Key is already associated with different document content")
                committed = [meta for _, meta in pairs if meta.get("chunk_index") == 0 and meta.get(PUBLICATION_COMMITTED) is True]
                if committed:
                    if len(committed) != 1 or len(pairs) != len(prepared) or {m.get("chunk_index") for _, m in pairs} != set(range(len(prepared))):
                        raise RuntimeError("A committed document has inconsistent chunks")
                    return {"document_id": document_id, "chunk_ids": [cid for cid, _ in sorted(pairs, key=lambda x: x[1]["chunk_index"])],
                            "replayed": True}
                # The API's exclusive scope mutation ensures an earlier
                # incomplete job cannot still be writing when retried.
                await asyncio.to_thread(client.delete, ids=existing["ids"])
        for item in prepared:
            item["metadata"].update({PUBLICATION_PROTOCOL: protocol, PUBLICATION_COMMITTED: False,
                                     PUBLICATION_DIGEST: fingerprint, VISIBILITY: visibility})
        written = []
        committing = False
        try:
            for offset in range(0, len(prepared), self.settings.ingest_batch_size):
                batch = prepared[offset : offset + self.settings.ingest_batch_size]
                vectors = await self._embed([item["embedding_text"] for item in batch])
                if len(vectors) != len(batch):
                    raise ValueError("Embedding service returned an incomplete batch")
                written.extend(item["id"] for item in batch)
                await asyncio.to_thread(
                    client.add,
                    ids=[item["id"] for item in batch],
                    embeddings=vectors,
                    documents=[item["text"] for item in batch],
                    metadatas=[item["metadata"] for item in batch],
                )
            # Publish the entire document in one metadata update, even
            # if its chunks exceeded the backend's maximum write batch.
            committing = True
            await asyncio.to_thread(client.update, ids=[written[0]], metadatas=[{PUBLICATION_COMMITTED: True}])
            marker = await asyncio.to_thread(client.get, ids=[written[0]],
                                             where=scoped_filter(principal, {"document_id": {"$eq": document_id}}),
                                             include=["metadatas"])
            if (marker["ids"] != [written[0]] or not principal.owns(marker["metadatas"][0] or {})
                    or marker["metadatas"][0].get(PUBLICATION_COMMITTED) is not True):
                raise RuntimeError("Document publication could not be verified")
        except BaseException:
            # A timed-out commit may have succeeded. Never delete a document
            # whose publication status is uncertain; an idempotent retry
            # checks the durable marker before deciding how to proceed.
            if written and not committing:
                await asyncio.to_thread(client.delete, ids=written)
            raise
        result = {"document_id": document_id, "chunk_ids": written}
        if idempotent:
            result["replayed"] = False
        return result

    async def add_document(self, text, metadata=None, *, principal, visibility="private"):
        result = await self.add_documents(
            [{"text": text, "metadata": metadata or {}}], principal=principal, visibility=visibility
        )
        return result["document_id"]

    async def embed_query(self, query):
        query_embed = getattr(self._embeddings, "aembed_query", None)
        return await query_embed(query) if query_embed else (await self._embed([query]))[0]

    async def embed_queries(self, queries):
        batch_embed = getattr(self._embeddings, "aembed_queries", None)
        if batch_embed:
            return await batch_embed(queries)
        return [await self.embed_query(query) for query in queries]

    async def search(self, query, top_k=5, filters=None, *, principal: Principal, query_vector=None):
        if not 1 <= top_k <= 1000:
            raise ValueError("Invalid top_k")
        client = await self._get_client()
        vector = await self.embed_query(query) if query_vector is None else query_vector
        where, published = await self._visible_where(principal, filters)
        result = await asyncio.to_thread(
            client.query,
            query_embeddings=[vector],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        docs = [
            {
                "id": doc_id,
                "text": result["documents"][0][i] or "",
                "score": 1.0 - result["distances"][0][i],
                "metadata": result["metadatas"][0][i] or {},
            }
            for i, doc_id in enumerate((result.get("ids") or [[]])[0])
        ]
        # Defense in depth: a backend/filter bug cannot emit another user's documents.
        if any(not principal.can_read(doc["metadata"]) for doc in docs):
            raise PermissionError("Vector backend returned a document outside the authorized scope")
        for doc in docs:
            self._check_publication(doc["metadata"], published)
        return docs

    async def get_documents(self, *, principal, filters=None, ids=None, limit=None, offset=None):
        """Scoped exact lookup for sparse retrieval and neighboring chunk access."""
        if ids == []:
            return []
        client = await self._get_client()
        where, published = await self._visible_where(principal, filters)
        options = {"where": where, "include": ["documents", "metadatas"]}
        if ids is not None:
            options["ids"] = ids
        if limit is not None:
            options.update(limit=limit, offset=offset or 0)
        result = await asyncio.to_thread(client.get, **options)
        docs = [
            {"id": doc_id, "text": result["documents"][i] or "", "score": 0.0,
             "metadata": result["metadatas"][i] or {}}
            for i, doc_id in enumerate(result["ids"])
        ]
        if any(not principal.can_read(doc["metadata"]) for doc in docs):
            raise PermissionError("Exact lookup returned a document outside the authorized scope")
        for doc in docs:
            self._check_publication(doc["metadata"], published)
        if ids is not None and not {doc["id"] for doc in docs} <= set(ids):
            raise ValueError("Exact lookup returned an unrequested document")
        return docs

    async def neighbor(self, anchor, direction, *, principal, filters=None):
        metadata = anchor.get("metadata", {})
        if not principal.can_read(metadata):
            raise PermissionError("Out-of-scope neighbor anchor")
        index, document_id = metadata.get("chunk_index"), metadata.get("document_id")
        if type(index) is not int or not document_id or direction not in (-1, 1):
            return None
        target = index + direction
        total = metadata.get("total_chunks")
        if target < 0 or (type(total) is int and target >= total):
            return None
        conditions = [{"document_id": {"$eq": document_id}}, {"chunk_index": {"$eq": target}}]
        if filters:
            conditions.append(filters)
        docs = await self.get_documents(principal=principal, filters={"$and": conditions})
        # Older or ambiguous chunk metadata is not a safe navigation target.
        if len(docs) == 1 and docs[0]["metadata"].get("document_id") == document_id and docs[0]["metadata"].get("chunk_index") == target:
            return docs[0]
        return None

    async def find_source_documents(self, reference, *, principal, filters=None):
        """Metadata-only lookup; at most two identities are needed to detect ambiguity."""
        client = await self._get_client()
        where, published = await self._visible_where(principal, intersect_filters(filters, reference.where()))
        identifiers, seen, offset = set(), set(), 0
        while True:
            result = await asyncio.to_thread(client.get, where=where, include=["metadatas"], limit=1000, offset=offset)
            ids = result["ids"]
            if ids and set(ids) <= seen:
                raise RuntimeError("Document identity pagination did not advance")
            seen.update(ids)
            for metadata in result["metadatas"]:
                if not principal.can_read(metadata or {}):
                    raise PermissionError("Source lookup returned an out-of-scope document")
                self._check_publication(metadata, published)
                if not reference.matches(metadata):
                    # A stale derived alias or broad legacy query must never authorize a source.
                    continue
                document_id = metadata.get("document_id")
                if not isinstance(document_id, str) or not document_id:
                    continue
                identifiers.add(document_id)
                if len(identifiers) > 1:
                    return sorted(identifiers)
            if len(ids) < 1000:
                return sorted(identifiers)
            offset += len(ids)

    async def build_source_catalog(self, *, principal):
        """Read an authorized metadata snapshot once, without documents or embeddings."""
        client = await self._get_client()
        catalog, seen, offset = SourceCatalog(), set(), 0
        where, published = await self._visible_where(principal)
        while True:
            result = await asyncio.to_thread(client.get, where=where, include=["metadatas"],
                                             limit=8192, offset=offset)
            ids, metadatas = result["ids"], result["metadatas"]
            if len(ids) != len(metadatas) or len(set(ids)) != len(ids) or set(ids) & seen:
                raise RuntimeError("Document catalog pagination is inconsistent")
            seen.update(ids)
            for metadata in metadatas:
                if not principal.can_read(metadata or {}):
                    raise PermissionError("Document catalog returned an out-of-scope record")
                self._check_publication(metadata, published)
                catalog.add(metadata)
            if len(ids) < 8192:
                return catalog
            offset += len(ids)

    async def update_document_identity(self, document_id, identity, *, principal):
        """Register labels for an existing file without changing its embeddings or text."""
        if not identity or set(identity) - {"document_title", "document_number", "document_version"}:
            raise ValueError("Unsupported document identity update")
        if any(not isinstance(value, str) or not value.strip() for value in identity.values()):
            raise ValueError("Document identity values must be nonempty strings")
        client = await self._get_client()
        where, published = await self._visible_where(principal, {"document_id": document_id})
        where = intersect_filters(where, scoped_filter(principal))
        result = await asyncio.to_thread(client.get, where=where, include=["metadatas"])
        if not result["ids"]:
            return 0
        for metadata in result["metadatas"]:
            if not principal.owns(metadata or {}) or metadata.get("document_id") != document_id:
                raise PermissionError("Document identity registration returned an out-of-scope chunk")
            self._check_publication(metadata, published)
        # Chroma merges the supplied metadata keys. Disjoint registration
        # changes can therefore coexist without rewriting unrelated metadata.
        update = {**identity, **source_metadata(identity)}
        updates = [update for _ in result["ids"]]
        # One Chroma update request preserves document-level identity consistency.
        # The backend's batch-size constraint applies before mutation; no staged
        # partial metadata updates are made when the document is too large.
        await asyncio.to_thread(client.update, ids=result["ids"], metadatas=updates)
        return len(updates)

    async def owned_document_visibility(self, document_id, *, principal):
        """Inspect an owned document, including a partially published upload."""
        client = await self._get_client()
        result = await asyncio.to_thread(client.get, where=scoped_filter(principal, {"document_id": document_id}),
                                         include=["metadatas"], limit=1)
        if not result["ids"]:
            return None
        metadata = result["metadatas"][0] or {}
        if not principal.owns(metadata) or metadata.get("document_id") != document_id:
            raise PermissionError("Document ownership lookup returned out-of-scope data")
        return "public" if is_public(metadata) else "private"

    async def can_read_public_document(self, document_id, *, principal):
        client = await self._get_client()
        filters = {"$and": [{"document_id": {"$eq": document_id}},
                            {PUBLICATION_PROTOCOL: {"$eq": PUBLIC_VISIBILITY_VERSION}},
                            {VISIBILITY: {"$eq": "public"}},
                            {PUBLICATION_COMMITTED: {"$eq": True}}, {"chunk_index": {"$eq": 0}}]}
        result = await asyncio.to_thread(client.get, where=readable_filter(principal, filters),
                                         include=["metadatas"], limit=1)
        if not result["ids"]:
            return False
        metadata = result["metadatas"][0] or {}
        if not principal.can_read(metadata) or not is_public(metadata) or metadata.get("document_id") != document_id:
            raise PermissionError("Public document lookup returned out-of-scope data")
        return True

    async def delete_document(self, document_id, *, principal):
        client = await self._get_client()
        where = scoped_filter(principal, {"document_id": {"$eq": document_id}})
        marker = await asyncio.to_thread(client.get, where=intersect_filters(where,
            {"$and": [{PUBLICATION_PROTOCOL: {"$in": list(PUBLICATION_VERSIONS)}},
                      {PUBLICATION_COMMITTED: {"$eq": True}}, {"chunk_index": {"$eq": 0}}]}), include=["metadatas"])
        if any(not principal.owns(meta or {}) or meta.get("document_id") != document_id
               for meta in marker["metadatas"]):
            raise PermissionError("Deletion marker lookup returned out-of-scope data")
        if marker["ids"]:
            # Hide the whole document before deleting its chunks.
            await asyncio.to_thread(client.update, ids=marker["ids"], metadatas=[{PUBLICATION_COMMITTED: False} for _ in marker["ids"]])
        await asyncio.to_thread(client.delete, where=where)

    async def pending_documents(self, *, principal):
        """Metadata-only inspection of unpublished documents in this scope."""
        client = await self._get_client()
        published = await self._publication_ids(principal)
        where = scoped_filter(principal, {PUBLICATION_PROTOCOL: {"$in": list(PUBLICATION_VERSIONS)}})
        pending, seen, offset = {}, set(), 0
        while True:
            result = await asyncio.to_thread(client.get, where=where, include=["metadatas"], limit=1000, offset=offset)
            ids, metadata = result["ids"], result["metadatas"]
            if len(ids) != len(metadata) or len(set(ids)) != len(ids) or seen.intersection(ids):
                raise RuntimeError("Pending-document pagination is inconsistent")
            seen.update(ids)
            for item in metadata:
                if not principal.owns(item or {}):
                    raise PermissionError("Pending-document inspection returned an out-of-scope record")
                document_id = item["document_id"]
                if document_id in published:
                    continue
                summary = pending.setdefault(document_id, {"document_id": document_id, "staged_chunks": 0,
                                                             "total_chunks": item.get("total_chunks")})
                summary["staged_chunks"] += 1
            if len(ids) < 1000:
                return sorted(pending.values(), key=lambda item: item["document_id"])
            offset += len(ids)

    async def ready(self):
        client = await self._get_client()
        await asyncio.to_thread(client.count)
        if isinstance(self._embeddings, LocalBGEEmbeddings):
            await asyncio.to_thread(bge_snapshot)
        return True

    async def close(self):
        if self._database is not None and hasattr(self._database, "close"):
            await asyncio.to_thread(self._database.close)
