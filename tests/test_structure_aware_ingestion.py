import json
from dataclasses import replace

import pytest

from src.ingestion.retrieval_context import CONTEXT_METADATA, ContextBuilder, context_prefix, retrieval_text, verify_context_sources
from src.ingestion.structured_document import Block, ParsedDocument, StructuredBGEChunkProcessor, parse_pdf, parse_text
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.vector_store import VectorStoreManager
from src.security.auth import validate_metadata
from tests.conftest import HashEmbeddings
from tests.structured_fixtures import location_checks, specification, write_pdf
from tests.test_structured_document import char_tokenizer


def test_layout_chunks_preserve_short_table_rows_and_independent_regions():
    table = parse_text("| Model | Voltage |\n| --- | --- |\n| A01 | 380 V |\n| B02 | 440 V |")
    parsed = ParsedDocument([Block("P" * 54, layout_region=0), *[replace(b, layout_region=0) for b in table.blocks],
                             Block("Other independent panel: AC100V", layout_region=1)], separator="\n")
    processor = StructuredBGEChunkProcessor(64, 8, char_tokenizer, chunk_mode="layout")
    chunks = processor.process_parsed(parsed)
    for row in [b for b in parsed.blocks if b.kind == "table_row"]:
        assert any(any(b["block_id"] == row.block_id and b["block_start"] == 0 and b["block_end"] == len(row.text)
                       for b in chunk["structure"]["blocks"]) for chunk in chunks)
    regions = {b.block_id: b.layout_region for b in parsed.blocks}
    assert all(len({regions[b["block_id"]] for b in chunk["structure"]["blocks"]}) == 1 for chunk in chunks)
    records = [(page, text) for page, text, _ in parsed.records()]
    checked, valid = location_checks(chunks, records, parsed)
    assert checked == valid > 0


def test_oversized_row_keeps_content_and_precise_offsets():
    parsed = parse_text("| Model | Note |\n| --- | --- |\n| A01 | " + "细" * 200 + " |")
    chunks = StructuredBGEChunkProcessor(64, 8, char_tokenizer, chunk_mode="layout").process_parsed(parsed)
    records = [(page, text) for page, text, _ in parsed.records()]
    checked, valid = location_checks(chunks, records, parsed)
    assert checked == valid > 0
    covered = set().union(*(set(range(c["structure"]["record_start"], c["structure"]["record_end"])) for c in chunks))
    assert all(i in covered for i, ch in enumerate(records[0][1]) if not ch.isspace())


def test_verified_fields_use_original_values_and_no_generic_heading():
    parsed = parse_text("# 工作手册\n| 型号 | 额定电流(A) |\n| --- | --- |\n| A01 | 42 |")
    chunks = StructuredBGEChunkProcessor(64, 8, char_tokenizer, chunk_mode="layout",
                                         context_mode="verified", context_tokens=128).process_parsed(parsed)
    row = next(c for c in chunks if "型号：A01" in context_prefix(c["retrieval_context"]))
    assert "额定电流(A)：42" in context_prefix(row["retrieval_context"])
    assert "工作手册" not in context_prefix(row["retrieval_context"])
    assert "型号：A01" not in row["text"]
    assert verify_context_sources(chunks, "verified") > 0
    changed = json.loads(json.dumps(chunks))
    target = next(c for c in changed if any(i["kind"] == "row_fields" for i in c["retrieval_context"]["items"]))
    pair = next(i for i in target["retrieval_context"]["items"] if i["kind"] == "row_fields")
    pair["sources"][1]["quote"] = "ZZZ"
    with pytest.raises(ValueError, match="disagrees"):
        verify_context_sources(changed, "verified")


@pytest.mark.parametrize(("mode", "chunk_mode"), (("continuation", "layout"), ("continuation_only", "fixed")))
def test_continuation_context_requires_explicit_caption_and_full_grid(tmp_path, mode, chunk_mode):
    pytest.importorskip("pdfplumber")
    pytest.importorskip("reportlab")
    spec = specification(1, "test", ".pdf")
    path = tmp_path / spec["filename"]
    write_pdf(path, spec)
    parsed = parse_pdf(path.read_bytes(), table_format="lines")
    row = next(b for b in parsed.blocks if b.page == 2 and b.kind == "table_row")
    assert row.block_id not in ContextBuilder(parsed, "verified", 128, char_tokenizer).headers
    builder = ContextBuilder(parsed, mode, 128, char_tokenizer)
    header, inherited = builder.headers[row.block_id]
    assert inherited and header.page == 1 and header.table_id != row.table_id
    chunks = StructuredBGEChunkProcessor(256, 32, char_tokenizer, pdf_table_format="lines", chunk_mode=chunk_mode,
                                         context_mode=mode, context_tokens=128).process_parsed(parsed)
    assert verify_context_sources(chunks, mode) > 0
    items = [item for chunk in chunks for item in chunk["retrieval_context"]["items"]]
    assert any(item["kind"].startswith("continuation_") for item in items)
    if mode == "continuation_only":
        baseline = StructuredBGEChunkProcessor(256, 32, char_tokenizer, pdf_table_format="lines").process_parsed(parsed)
        assert [{k: v for k, v in chunk.items() if k != "retrieval_context"} for chunk in chunks] == baseline
        assert all(item["kind"].startswith("continuation_") for item in items)
        assert all(not chunk["retrieval_context"]["items"] for chunk in chunks if chunk["metadata"]["page"] == 1)
    for changed in (
        [replace(b, text=b.text.replace("额定工况参数", "其他规格")) if b.page == 2 and b.text.startswith("表 ") else b for b in parsed.blocks],
        [replace(b, cells=(replace(b.cells[0], bbox=(b.cells[0].bbox[0] + 5, *b.cells[0].bbox[1:])), *b.cells[1:]))
         if b.block_id == row.block_id else b for b in parsed.blocks],
    ):
        assert row.block_id not in ContextBuilder(ParsedDocument(changed), mode, 128, char_tokenizer).headers


async def test_context_indexes_source_grounded_text_but_returns_literal_evidence(settings, alice, bob, other_tenant):
    class RecordingEmbeddings(HashEmbeddings):
        def __init__(self):
            super().__init__()
            self.inputs = []

        async def aembed_documents(self, texts):
            self.inputs.extend(texts)
            return await super().aembed_documents(texts)

    embeddings = RecordingEmbeddings()
    settings = settings.model_copy(update={"ingestion_mode": "structured", "structured_chunk_mode": "layout",
                                           "structured_context_mode": "verified", "retrieval_tie_breaker": "stable"})
    chunks = StructuredBGEChunkProcessor(64, 8, char_tokenizer, chunk_mode="layout", context_mode="verified").process_text(
        "| Model | Voltage |\n| --- | --- |\n| A01 | 380 V |", {"document_number": "G2-A"})
    store = VectorStoreManager(settings, embeddings=embeddings)
    try:
        with pytest.raises(ValueError):
            validate_metadata({CONTEXT_METADATA: "forged"})
        result = await store.add_documents(chunks, principal=alice, visibility="public", idempotency_key="g2-test")
        assert embeddings.inputs == [retrieval_text(c["text"], c["retrieval_context"]) for c in chunks]
        assert any("Model：A01" in text for text in embeddings.inputs)
        retrieved = await store.get_documents(principal=bob, ids=result["chunk_ids"])
        assert {doc["text"] for doc in retrieved} == {c["text"] for c in chunks}
        assert not await store.get_documents(principal=other_tenant)
        retriever = HybridRetriever(store, settings)
        index = await retriever._sparse_index(bob, None, "g2")
        assert index.search("Voltage A01", 5)
        await store.delete_document(result["document_id"], principal=alice)
        assert not await store.get_documents(principal=bob)
    finally:
        await store.close()
