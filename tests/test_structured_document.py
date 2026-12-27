import io
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from src.ingestion.document_processor import DocumentProcessor
from src.ingestion.structured_document import (
    STRUCTURE_METADATA,
    StructuredBGEChunkProcessor,
    citation_locations,
    parse_docx,
    parse_pdf,
    parse_text,
    validate_structure,
)
from src.retrieval.vector_store import VectorStoreManager
from src.security.auth import validate_metadata
from tests.conftest import HashEmbeddings
from tests.structured_fixtures import (
    layout_preservation, location_checks, parser_metrics, specification, write_docx, write_pdf, write_text,
)


def char_tokenizer(text, add_special_tokens=False, **kwargs):
    return {"offset_mapping": [(index, index + 1) for index in range(len(text))],
            "input_ids": list(range(len(text) + 2 * add_special_tokens))}


def test_docx_order_and_merged_cells(tmp_path):
    spec = specification(12, "test", ".docx")
    path = tmp_path / spec["filename"]
    write_docx(path, spec)
    parsed = parse_docx(path.read_bytes())
    records = [(page, text) for page, text, _ in parsed.records()]
    result = parser_metrics(spec, records, parsed)
    assert result["critical_recall"] == result["cell_coordinate_accuracy"] == 1
    assert result["reading_order_correct"] == result["merged_header_correct"] == result["heading_detected"] == 1
    legacy = DocumentProcessor._docx_text(path.read_bytes())
    assert parser_metrics(spec, [(None, legacy)], None)["reading_order_correct"] == 0


def test_markdown_rows_and_exact_chunk_provenance(tmp_path):
    spec = specification(19, "test", ".txt")
    path = tmp_path / spec["filename"]
    write_text(path, spec)
    parsed = parse_text(path.read_text(encoding="utf-8"))
    records = [(page, text) for page, text, _ in parsed.records()]
    assert parser_metrics(spec, records, parsed)["cell_coordinate_accuracy"] == 1
    processor = StructuredBGEChunkProcessor(64, 8, tokenizer=char_tokenizer)
    chunks = processor.process_parsed(parsed, {"source": path.name})
    text = records[0][1]
    for chunk in chunks:
        structure = chunk["structure"]
        validate_structure(chunk["text"], structure)
        assert chunk["text"] == text[structure["record_start"]:structure["record_end"]]
    row = next(chunk for chunk in chunks if any(block["cells"] for block in chunk["structure"]["blocks"]))
    block = next(block for block in row["structure"]["blocks"] if block["cells"])
    cell = block["cells"][0]
    start, end = cell["start_char"], cell["end_char"]
    citation = {"quote": row["text"][start:end], "start_char": start, "end_char": end}
    locations = citation_locations(row["text"], {STRUCTURE_METADATA: json.dumps(row["structure"])}, citation)
    assert locations[0]["table_id"] and locations[0]["cells"][0]["column"] == cell["column"]
    assert not citation_locations(row["text"], {STRUCTURE_METADATA: json.dumps(row["structure"])}, {**citation, "quote": "invented"})


def test_empty_cells_preserve_grid_and_partial_cells_keep_exact_evidence_ranges():
    # Real FX3U tables contain empty/merged slots and long cells split by BGE windows.
    parsed = parse_text("| 型号 | 参数 | 备注 |\n| --- | --- | --- |\n"
                        "| A01 |   | " + "长" * 120 + " |")
    processor = StructuredBGEChunkProcessor(64, 8, tokenizer=char_tokenizer)
    chunks = processor.process_parsed(parsed, {"source": "empty-cells.txt"})
    records = [(page, text) for page, text, _ in parsed.records()]
    checked, valid = location_checks(chunks, records, parsed)
    assert checked == valid and checked > 0
    data_row = next(block for block in parsed.blocks if block.kind == "table_row" and block.row == 2)
    assert data_row.cells[1].start == data_row.cells[1].end
    mapped_rows = [block for chunk in chunks for block in chunk["structure"]["blocks"]
                   if block["block_id"] == data_row.block_id]
    assert any(cell["column"] == 2 for block in mapped_rows for cell in block.get("empty_cells", []))
    assert all(cell["column"] != 2 for block in mapped_rows for cell in block["cells"])
    assert any(cell["column"] == 3 and not cell["complete"] for block in mapped_rows for cell in block["cells"])
    for chunk in chunks:
        text = chunk["text"]
        citation = {"quote": text, "start_char": 0, "end_char": len(text)}
        locations = citation_locations(text, {STRUCTURE_METADATA: json.dumps(chunk["structure"])}, citation)
        assert all(cell["column"] != 2 for location in locations if location["block_id"] == data_row.block_id
                   for cell in location["cells"])


def test_pdf_table_fallback_does_not_drop_unmapped_text(monkeypatch):
    words = [{"text": value, "x0": x, "x1": x + 4, "top": y, "bottom": y + 4}
             for value, x, y in (("型号", 10, 10), ("电流", 30, 10), ("A01", 10, 20), ("42A", 30, 20), ("遗漏", 10, 30))]
    table = SimpleNamespace(bbox=(0, 0, 50, 40),
                            rows=[SimpleNamespace(cells=[(0, 0, 20, 15), (20, 0, 50, 15)]),
                                  SimpleNamespace(cells=[(0, 15, 20, 40), (20, 15, 50, 40)])],
                            extract=lambda: [["型号", "电流"], ["A01", "42A"]])
    page = SimpleNamespace(extract_words=lambda **kwargs: words, find_tables=lambda: [table], close=lambda: None)
    monkeypatch.setitem(sys.modules, "pdfplumber", SimpleNamespace(open=lambda _: nullcontext(SimpleNamespace(pages=[page]))))
    parsed = parse_pdf(b"mock")
    assert parsed.warnings[0]["kind"] == "table_text_coverage_uncertain"
    assert "遗漏" in "".join(block.text for block in parsed.blocks)
    assert not any(block.table_id for block in parsed.blocks)


def test_unverified_pdf_table_is_not_split_into_independent_columns(monkeypatch):
    words = [{"text": value, "x0": x, "x1": x + 75, "top": y, "bottom": y + 8}
             for index, y in enumerate((10, 25, 40, 55), 1)
             for value, x in ((f"Model{index}", 10), (f"Voltage{index}", 200))]
    table = SimpleNamespace(bbox=(0, 0, 300, 70),
                            rows=[SimpleNamespace(cells=[(0, 0, 150, 35), (150, 0, 300, 35)]),
                                  SimpleNamespace(cells=[(0, 35, 150, 70), (150, 35, 300, 70)])],
                            extract=lambda: [["Model1", "Voltage1"], ["Model2", "Voltage2"]])
    page = SimpleNamespace(extract_words=lambda **kwargs: words, find_tables=lambda: [table], close=lambda: None)
    monkeypatch.setitem(sys.modules, "pdfplumber", SimpleNamespace(open=lambda _: nullcontext(SimpleNamespace(pages=[page]))))
    parsed = parse_pdf(b"mock")
    assert [block.text for block in parsed.blocks] == [f"Model{i} Voltage{i}" for i in range(1, 5)]
    assert not any(w["kind"] == "pdf_layout_columns" for w in parsed.warnings)


@pytest.mark.parametrize("index", [1, 2])
@pytest.mark.parametrize("table_format", ["pipe", "lines"])
def test_continued_pdf_table_coordinates(tmp_path, index, table_format):
    pytest.importorskip("pdfplumber")
    pytest.importorskip("reportlab")
    spec = specification(index, "test", ".pdf")
    path = tmp_path / spec["filename"]
    write_pdf(path, spec)
    parsed = parse_pdf(path.read_bytes(), table_format=table_format)
    result = parser_metrics(spec, [(page, text) for page, text, _ in parsed.records()], parsed)
    assert result["critical_recall"] == result["cell_coordinate_accuracy"] == 1, (result, parsed.warnings)
    assert result["reading_order_correct"] == result["continuation_correct"] == 1, (result, parsed.warnings)
    records = [(page, text) for page, text, _ in parsed.records()]
    chunks = StructuredBGEChunkProcessor(64, 8, tokenizer=char_tokenizer).process_parsed(parsed)
    checked, valid = location_checks(chunks, records, parsed)
    assert checked == valid and checked > 0
    if table_format == "lines":
        data_row = next(block for block in parsed.blocks if block.kind == "table_row" and block.row == 2)
        assert "|" not in data_row.text and "\n" in data_row.text


@pytest.mark.parametrize("spanning_title", [False, True])
def test_pdf_independent_columns_are_read_top_to_bottom(spanning_title):
    pytest.importorskip("pdfplumber")
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    buffer = io.BytesIO()
    page = canvas.Canvas(buffer, pagesize=(620, 500))
    if spanning_title:
        page.drawString(40, 470, "Installation instructions and electrical operating conditions for both independent panels")
    left = ["Left motor: rated voltage 380 V", "Left motor: use protection device A", "Left motor: check terminal order", "Left motor: maximum current 5 A"]
    right = ["Right pump: rated voltage 220 V", "Right pump: use protection device B", "Right pump: check pressure valve", "Right pump: maximum current 3 A"]
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        page.drawString(40, 410 - 18 * i, a)
        page.drawString(340, 410 - 18 * i, b)
    page.save()
    parsed = parse_pdf(buffer.getvalue())
    lines = [block.text for block in parsed.blocks]
    assert lines[-8:] == left + right
    assert len(lines) == 8 + spanning_title
    assert any(w["kind"] == "pdf_layout_columns" for w in parsed.warnings)
    assert all(b.bbox[2] < 340 for b in parsed.blocks[-8:-4])
    assert all(b.bbox[0] >= 340 for b in parsed.blocks[-4:])


def test_pdf_table_rendering_preserves_cell_text_and_geometry():
    pytest.importorskip("pdfplumber")
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    buffer = io.BytesIO()
    page = canvas.Canvas(buffer, pagesize=(400, 300))
    for x in (30, 150, 270):
        page.line(x, 170, x, 260)
    for y in (170, 200, 230, 260):
        page.line(30, y, 270, y)
    for y, values in ((240, ("Model", "Voltage")), (210, ("A01", "380 V")), (180, ("B02", ""))):
        for x, value in zip((35, 155), values, strict=True):
            page.drawString(x, y, value)
    page.save()
    a, b = (parse_pdf(buffer.getvalue(), table_format=mode) for mode in ("pipe", "lines"))
    for first, second in zip(a.blocks, b.blocks, strict=True):
        assert first.row == second.row and first.bbox == second.bbox
        assert [(cell.column, cell.bbox, first.text[cell.start:cell.end]) for cell in first.cells] == [
            (cell.column, cell.bbox, second.text[cell.start:cell.end]) for cell in second.cells]
    assert b.blocks[1].text == "A01\n380 V"
    assert b.blocks[2].text == a.blocks[2].text  # Preserve the explicit empty slot.
    processor = StructuredBGEChunkProcessor(64, 8, tokenizer=char_tokenizer)
    assert all(not row["missing"] and not row["added"] for row in layout_preservation(
        {"doc": processor.process_parsed(a)}, {"doc": processor.process_parsed(b)}))


async def test_structured_storage_provenance_cannot_be_forged_and_respects_publication(settings, alice, bob, other_tenant):
    settings.ingestion_mode = "structured"
    store = VectorStoreManager(settings, embeddings=HashEmbeddings())
    processor = StructuredBGEChunkProcessor(64, 8, tokenizer=char_tokenizer)
    text = "# 工作条件\n| 型号 | 电流(A) |\n| --- | --- |\n| MGP-A | 42 |"
    chunks = processor.process_text(text, {"document_number": "STRUCTURED-FILE"})
    try:
        with pytest.raises(ValueError):
            validate_metadata({STRUCTURE_METADATA: "forged"})
        result = await store.add_documents(chunks, principal=alice, visibility="public", idempotency_key="structured")
        visible = await store.get_documents(principal=bob)
        assert {doc["id"] for doc in visible} == set(result["chunk_ids"])
        for doc in visible:
            validate_structure(doc["text"], json.loads(doc["metadata"][STRUCTURE_METADATA]))
        assert not await store.get_documents(principal=other_tenant)
        await store.delete_document(result["document_id"], principal=alice)
        assert not await store.get_documents(principal=bob)
    finally:
        await store.close()
