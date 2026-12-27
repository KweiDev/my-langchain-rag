"""Authenticated RAG API. Every document operation requires a trusted principal."""

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field, field_validator

from config.settings import Settings, load_runtime_settings
from src.agents.orchestrator import RAGOrchestrator
from src.cache.redis_cache import CacheUnavailable, CorpusChanged, RedisCache
from src.evaluation.metrics import EvaluationMetrics
from src.generation.generator import GroundedGenerator
from src.ingestion.document_processor import processor_for_settings
from src.retrieval.embeddings import EmbeddingInputTooLong
from src.retrieval.vector_store import DocumentConflict, VectorStoreManager
from src.security.auth import ApiKeyRegistry, Principal, validate_filters, validate_metadata

logger = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10000)
    top_k: int = Field(5, ge=1, le=50)
    use_cache: bool = True
    filters: dict | None = None

    @field_validator("query")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("Query must not be blank")
        return value

    @field_validator("filters")
    @classmethod
    def valid_filters(cls, value):
        return validate_filters(value) if value else None


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    claims: list[dict] = Field(default_factory=list)
    retrieved_ids: list[str] = Field(default_factory=list)
    candidate_ids: list[str] = Field(default_factory=list)
    cached: bool
    coalesced: bool = False
    abstained: bool
    evaluation_score: float | None = None
    latency_ms: float
    stage_latency_ms: dict = Field(default_factory=dict)
    correction_trace: dict | None = None


class IngestRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200000)
    metadata: dict = Field(default_factory=dict)
    visibility: Literal["private", "public"] = "private"

    @field_validator("metadata")
    @classmethod
    def valid_metadata(cls, value):
        return validate_metadata(value)


class DocumentIdentityRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_number: str | None = Field(None, min_length=1, max_length=240)
    document_title: str | None = Field(None, min_length=1, max_length=240)
    document_version: str | None = Field(None, min_length=1, max_length=80)

    @field_validator("document_number", "document_title", "document_version")
    @classmethod
    def nonempty_identity(cls, value):
        if value is not None and not value.strip():
            raise ValueError("Document identity values must be nonblank")
        return value.strip() if value is not None else None


def create_app(settings: Settings = None, *, vector_store=None, cache=None, generator=None):
    @asynccontextmanager
    async def lifespan(app):
        nonlocal settings
        settings = settings if settings is not None else load_runtime_settings()
        registry = ApiKeyRegistry(settings.auth_api_keys)
        if generator is None and not settings.generation_api_key:
            raise RuntimeError(f"{settings.generation_api_key_name} is required for generation")
        app.state.registry = registry
        app.state.vector_store = vector_store or VectorStoreManager(settings)
        app.state.cache = cache or RedisCache(
            settings.redis_url,
            settings.redis_cache_ttl,
            settings.cache_enabled,
            settings.redis_max_connections,
            settings.redis_timeout_seconds,
        )
        app.state.generator = generator or GroundedGenerator.from_settings(settings)
        app.state.processor = processor_for_settings(settings)
        app.state.evaluator = EvaluationMetrics()
        app.state.orchestrator = RAGOrchestrator(
            app.state.vector_store,
            app.state.cache,
            app.state.evaluator,
            app.state.generator,
            settings,
        )
        try:
            yield
        finally:
            await app.state.orchestrator.close()
            await app.state.generator.close()
            await app.state.vector_store.close()
            await app.state.cache.close()

    app = FastAPI(title="Private RAG Pipeline", version="0.2.0", lifespan=lifespan)

    async def authenticate(x_api_key: Annotated[str | None, Header()] = None):
        if not x_api_key:
            raise HTTPException(401, "X-API-Key is required") from None
        try:
            return app.state.registry.authenticate(x_api_key)
        except PermissionError:
            raise HTTPException(401, "Invalid API key") from None

    async def administrator(principal: Principal = Depends(authenticate)):
        if principal.role != "admin":
            raise HTTPException(403, "Administrator permission required") from None
        return principal

    async def mutate(principal, operation, *, visibility="private", document_id=None, reject_public_reader=False):
        async def run():
            # Avoid changing caches for a missing or foreign document. Recheck
            # visibility inside the owner lock to serialize delete and upload.
            if document_id is not None and await app.state.vector_store.owned_document_visibility(
                document_id, principal=principal
            ) is None:
                if reject_public_reader and await app.state.vector_store.can_read_public_document(document_id, principal=principal):
                    raise HTTPException(403, "Only the uploader may delete a public document")
                return None
            async with app.state.cache.mutation(principal.scope, exclusive=True):
                effective = visibility
                if document_id is not None:
                    effective = await app.state.vector_store.owned_document_visibility(document_id, principal=principal)
                    if effective is None:
                        return None
                if effective == "public":
                    async with app.state.cache.mutation(principal.public_scope, exclusive=True):
                        return await operation()
                return await operation()

        # Complete a started write/invalidation even if a client disconnects.
        task = asyncio.create_task(run())
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise

    @app.exception_handler(CacheUnavailable)
    async def cache_error(request, exc):
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=409 if isinstance(exc, CorpusChanged) else 503, content={"detail": str(exc)})

    @app.exception_handler(DocumentConflict)
    async def document_conflict(request, exc):
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.get("/health")
    async def health():
        return {"status": "alive", "version": "0.2.0"}

    @app.get("/ready")
    async def ready():
        try:
            await app.state.vector_store.ready()
        except Exception:
            raise HTTPException(503, "Vector backend is unavailable") from None
        try:
            cache_ready = await app.state.cache.ready()
        except Exception:
            cache_ready = False
        if not cache_ready:
            raise HTTPException(503, "Redis document-version service is unavailable")
        return {"status": "ready", "cache_ready": cache_ready}

    @app.post("/query", response_model=QueryResponse)
    async def query(request: QueryRequest, principal: Principal = Depends(authenticate)):
        try:
            return await app.state.orchestrator.process_query(
                **request.model_dump(), principal=principal
            )
        except CacheUnavailable:
            raise
        except PermissionError:
            logger.error("Rejected out-of-scope backend result")
            raise HTTPException(503, "Data scope verification failed") from None
        except EmbeddingInputTooLong as exc:
            raise HTTPException(422, str(exc)) from None
        except Exception:
            logger.exception("Query pipeline failed")
            raise HTTPException(503, "Retrieval or generation service is unavailable") from None

    @app.post("/ingest")
    async def ingest(request: IngestRequest, principal: Principal = Depends(authenticate),
                     idempotency_key: Annotated[str | None, Header(max_length=200)] = None):
        if idempotency_key is not None and not idempotency_key.strip():
            raise HTTPException(422, "Idempotency-Key must not be blank")
        chunks = await asyncio.to_thread(
            app.state.processor.process_text, request.text, request.metadata
        )
        if not chunks:
            raise HTTPException(422, "No extractable text") from None
        try:
            result = await mutate(
                principal, lambda: app.state.vector_store.add_documents(chunks, principal=principal,
                                                                        idempotency_key=idempotency_key,
                                                                        visibility=request.visibility),
                visibility=request.visibility,
            )
            return {"status": "success", "chunks_processed": len(result["chunk_ids"]), "visibility": request.visibility, **result}
        except (CacheUnavailable, DocumentConflict):
            raise
        except Exception:
            logger.exception("Document ingestion failed")
            raise HTTPException(503, "Document storage is unavailable") from None

    @app.post("/ingest/file")
    async def ingest_file(
        file: UploadFile = File(...), principal: Principal = Depends(authenticate),
        document_number: Annotated[str | None, Form(max_length=240)] = None,
        document_title: Annotated[str | None, Form(max_length=240)] = None,
        document_version: Annotated[str | None, Form(max_length=80)] = None,
        visibility: Annotated[Literal["private", "public"], Form()] = "private",
        idempotency_key: Annotated[str | None, Header(max_length=200)] = None,
    ):
        try:
            if idempotency_key is not None and not idempotency_key.strip():
                raise HTTPException(422, "Idempotency-Key must not be blank")
            content = await file.read(settings.max_upload_bytes + 1)
            if len(content) > settings.max_upload_bytes:
                raise HTTPException(413, "File exceeds MAX_UPLOAD_BYTES") from None
            filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
            try:
                chunks = await app.state.processor.process_file(content, filename)
            except (ValueError, UnicodeError):
                raise HTTPException(422, "Unsupported, malformed or non-UTF-8 document") from None
            except Exception:
                logger.exception("Document parsing failed")
                raise HTTPException(422, "Document cannot be parsed") from None
            if not chunks:
                raise HTTPException(422, "No extractable text; scanned PDFs require OCR") from None
            identity = {key: value.strip() for key, value in {
                "document_number": document_number, "document_title": document_title,
                "document_version": document_version}.items() if value and value.strip()}
            for chunk in chunks:
                chunk["metadata"].update(identity)
            result = await mutate(
                principal, lambda: app.state.vector_store.add_documents(chunks, principal=principal,
                                                                        idempotency_key=idempotency_key,
                                                                        visibility=visibility),
                visibility=visibility,
            )
            return {
                "status": "success",
                "filename": filename,
                "chunks_processed": len(result["chunk_ids"]),
                "visibility": visibility,
                **({"ingestion_warnings": chunks[0]["structure"].get("document_warnings", [])}
                   if "structure" in chunks[0] else {}),
                **result,
            }
        except (HTTPException, CacheUnavailable, DocumentConflict):
            raise
        except Exception:
            logger.exception("File ingestion failed")
            raise HTTPException(503, "Document storage is unavailable") from None
        finally:
            await file.close()

    @app.patch("/documents/{document_id}/identity")
    async def register_document_identity(document_id: str, request: DocumentIdentityRequest,
                                         principal: Principal = Depends(authenticate)):
        identity = request.model_dump(exclude_none=True)
        if not identity:
            raise HTTPException(422, "At least one document identity field is required")
        try:
            count = await mutate(principal, lambda: app.state.vector_store.update_document_identity(
                document_id, identity, principal=principal), document_id=document_id)
            if not count:
                raise HTTPException(404, "Document not found")
            return {"document_id": document_id, "chunks_updated": count}
        except (HTTPException, CacheUnavailable):
            raise
        except Exception:
            logger.exception("Document identity registration failed")
            raise HTTPException(503, "Document identity could not be updated") from None

    @app.delete("/documents/{document_id}")
    async def delete(document_id: str, principal: Principal = Depends(authenticate)):
        try:
            await mutate(
                principal,
                lambda: app.state.vector_store.delete_document(document_id, principal=principal),
                document_id=document_id,
                reject_public_reader=True,
            )
        except (CacheUnavailable, HTTPException):
            raise
        except Exception:
            logger.exception("Document deletion failed")
            raise HTTPException(503, "Document storage is unavailable") from None
        # Idempotent; never reveal whether an ID exists in another scope.
        return {"status": "success"}

    @app.get("/documents/pending")
    async def pending_documents(principal: Principal = Depends(authenticate)):
        return {"documents": await app.state.vector_store.pending_documents(principal=principal)}

    @app.get("/metrics")
    async def metrics(principal: Principal = Depends(authenticate)):
        return app.state.evaluator.get_summary(scope=principal.scope)

    @app.get("/admin/metrics")
    async def admin_metrics(principal: Principal = Depends(administrator)):
        return {"queries": app.state.evaluator.get_summary(), "cache": app.state.cache.get_stats()}

    @app.delete("/cache")
    async def clear(principal: Principal = Depends(administrator)):
        await app.state.cache.clear(principal.scope)
        return {"status": "success", "scope": "current_user"}

    return app


app = create_app()
