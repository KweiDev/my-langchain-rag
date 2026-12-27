"""Bounded, overlapping, sentence-aware character chunks with source locations."""

import asyncio
import io
import os
import re


class DocumentProcessor:
    def __init__(self, chunk_size=1000, chunk_overlap=200):
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("Require 0 <= chunk_overlap < chunk_size")
        self.chunk_size, self.chunk_overlap = chunk_size, chunk_overlap

    def _chunk_text(self, text):
        return [text[start:end] for start, end in self._chunk_ranges(text)]

    def _chunk_ranges(self, text):
        if not text or not text.strip():
            return []
        chunks, start = [], 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            if end < len(text):
                minimum = start + max(self.chunk_overlap + 1, self.chunk_size // 2)
                boundaries = list(
                    re.finditer(r"[\u3002\uff01\uff1f!?]\s*|\.\s+|\n+", text[minimum:end])
                )
                if boundaries:
                    end = minimum + boundaries[-1].end()
            raw = text[start:end]
            if raw.strip():
                chunks.append((start + len(raw) - len(raw.lstrip()), start + len(raw.rstrip())))
            if end == len(text):
                break
            start = max(start + 1, end - self.chunk_overlap)
        return chunks

    def process_text(self, text, metadata=None):
        chunks = self._chunk_text(text)
        return [
            {
                "text": chunk,
                "metadata": {
                    **(metadata or {}),
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                },
            }
            for i, chunk in enumerate(chunks)
        ]

    async def process_file(self, content, filename):
        ext = os.path.splitext(filename or "")[1].lower()
        if ext == ".pdf":
            records = await asyncio.to_thread(self._pdf_records, content)
        elif ext == ".docx":
            records = [(await asyncio.to_thread(self._docx_text, content), {})]
        elif ext == ".txt":
            records = [(content.decode("utf-8-sig"), {})]
        else:
            raise ValueError(f"Unsupported file type: {ext}; use PDF, DOCX or UTF-8 TXT")
        chunks = []
        for text, location in records:
            chunks.extend(self.process_text(text, {"source": filename, **location}))
        for i, chunk in enumerate(chunks):
            chunk["metadata"].update(chunk_index=i, total_chunks=len(chunks))
        return chunks

    @staticmethod
    def _pdf_records(content):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        return [(page.extract_text() or "", {"page": i + 1}) for i, page in enumerate(reader.pages)]

    @staticmethod
    def _docx_text(content):
        from docx import Document

        doc = Document(io.BytesIO(content))
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        tables = [
            " | ".join(cell.text for cell in row.cells)
            for table in doc.tables
            for row in table.rows
        ]
        return "\n\n".join(paragraphs + tables)

    async def process_medical_record(self, content, filename, patient_id=None):
        chunks = await self.process_file(content, filename)
        for chunk in chunks:
            metadata = chunk["metadata"]
            metadata["document_type"] = "medical_record"
            if patient_id:
                metadata["patient_id"] = patient_id
            text = chunk["text"].lower()
            for name, terms in {
                "diagnosis": ["diagnosis", "dx", "assessment"],
                "medication": ["medication", "prescription", "rx"],
                "lab_results": ["lab", "test", "result"],
            }.items():
                if any(re.search(r"\b" + term + r"\b", text) for term in terms):
                    metadata["contains_" + name] = True
        return chunks


class BGEChunkProcessor(DocumentProcessor):
    """Use original-text offsets instead of splitting token IDs or truncating at 512."""

    def __init__(self, chunk_size=256, chunk_overlap=32, tokenizer=None):
        super().__init__(chunk_size, chunk_overlap)
        self.tokenizer = tokenizer

    def _chunk_ranges(self, text):
        if not text or not text.strip():
            return []
        from src.retrieval.embeddings import bge_tokenizer

        tokenizer = self.tokenizer or bge_tokenizer()
        offsets = [(start, end) for start, end in tokenizer(
            text, add_special_tokens=False, truncation=False, return_offsets_mapping=True, verbose=False
        )["offset_mapping"] if end > start]
        chunks, start = [], 0
        while start < len(offsets):
            end = min(start + self.chunk_size, len(offsets))
            if end < len(offsets):
                minimum = start + max(self.chunk_overlap + 1, self.chunk_size * 5 // 8)
                for index in range(end - 1, minimum - 2, -1):
                    char_end, next_start = offsets[index][1], offsets[index + 1][0]
                    if text[char_end - 1] in "。！？；\n.!?" or "\n" in text[char_end:next_start]:
                        end = index + 1
                        break
            while True:
                chunk = text[offsets[start][0]:offsets[end - 1][1]].strip()
                count = len(tokenizer(chunk, add_special_tokens=True, truncation=False, verbose=False)["input_ids"])
                if count <= 512:
                    break
                if end <= start + 1:
                    raise ValueError("A single BGE token span cannot fit the model input")
                end = start + max(1, (end - start) * 3 // 4)
            if chunk:
                raw_start, raw_end = offsets[start][0], offsets[end - 1][1]
                raw = text[raw_start:raw_end]
                chunks.append((raw_start + len(raw) - len(raw.lstrip()), raw_start + len(raw.rstrip())))
            if end == len(offsets):
                break
            start = max(start + 1, end - self.chunk_overlap)
        return chunks


def processor_for_settings(settings):
    if settings.ingestion_mode == "structured":
        from src.ingestion.structured_document import StructuredBGEChunkProcessor

        return StructuredBGEChunkProcessor(settings.bge_chunk_tokens, settings.bge_chunk_overlap,
                                           pdf_table_format=settings.structured_pdf_table_format,
                                           chunk_mode=settings.structured_chunk_mode, context_mode=settings.structured_context_mode,
                                           context_tokens=settings.structured_context_tokens)
    if settings.embedding_backend == "local_bge":
        return BGEChunkProcessor(settings.bge_chunk_tokens, settings.bge_chunk_overlap)
    return DocumentProcessor(settings.max_chunk_size, settings.chunk_overlap)
