"""Self-contained fixtures and assertions for structured ingestion regressions."""

import collections
import json
import re
import statistics
import unicodedata
from pathlib import Path

from src.ingestion.structured_document import STRUCTURE_METADATA, citation_locations, validate_structure


HEADER = ["型号", "额定电压(V)", "额定电流(A)", "最高环境温度(℃)", "工况"]
FILLER = (
    "安装前应核对端子编号、接线图和设备标识。运行期间，应定期记录控制柜内的温度、供电质量、"
    "端子紧固情况及现场报警记录。调试前完成接地检查。维护时切断相关回路电源，确认无残余电压后再操作。"
    "在检修过程中应依照设备铭牌和现场作业许可证核实使用条件。完成更换后，检查指示灯、联锁回路和保护设置。"
)


def specification(index, split, suffix):
    identifier = f"STRUCT-{index:03d}"
    model = f"MGP-{4100 + index}"
    a, b, c = (model + suffix for suffix in ("-A", "-B", "-C"))
    heading = f"{model} 系列现场调试手册"
    intro = f"{model} 系列的例行维护周期为 {120 + 7 * index} 小时。"
    before = f"本表参数适用于 {model} 系列海拔不超过 {1000 + 25 * index} m 的现场。低温启动限值为 -10 ℃，电压允许偏差 ±5 %。"
    caption = f"表 T{index:03d} 额定工况参数"
    rows = [[a, str(220 + index), f"{2 + index / 10:.1f}", str(35 + index % 9), "连续运行"],
            [b, str(380 + index), f"{5 + index / 10:.1f}", str(42 + index % 7), "间歇运行"],
            [c, str(440 + index), f"{8 + index / 10:.1f}", str(49 + index % 6), "备用工况"]]
    after = f"{model} 的间歇运行必须同时满足单次运行不超过 {10 + index} 分钟。"
    merged = suffix == ".docx" and index % 2 == 0
    repeated = suffix != ".pdf" or index % 2 == 0
    return {"id": identifier, "split": split, "filename": identifier + suffix, "model": model,
            "heading": heading, "intro": intro, "before": before, "caption": caption, "header": HEADER,
            "rows": rows, "after": after, "merged_header": merged, "repeated_header": repeated}


def write_docx(path, spec):
    from docx import Document
    from docx.oxml import OxmlElement

    doc = Document()
    doc.add_heading(spec["heading"], level=1)
    doc.add_paragraph(spec["intro"])
    doc.add_heading("安装和技术条件", level=2)
    for _ in range(3):
        doc.add_paragraph(FILLER)
    doc.add_paragraph(spec["before"])
    doc.add_paragraph(spec["caption"])
    table = doc.add_table(rows=0, cols=len(HEADER))
    table.style = "Table Grid"
    if spec["merged_header"]:
        row = table.add_row()
        row.cells[0].text = "设备标识"
        row.cells[1].merge(row.cells[2]).text = "电气参数"
        row.cells[3].merge(row.cells[4]).text = "使用条件"
        row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    row = table.add_row()
    for cell, value in zip(row.cells, HEADER, strict=True):
        cell.text = value
    row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for values in spec["rows"]:
        row = table.add_row()
        for cell, value in zip(row.cells, values, strict=True):
            cell.text = value
    doc.add_paragraph(spec["after"])
    doc.save(path)


def write_text(path, spec):
    table = ["| " + " | ".join(HEADER) + " |", "| " + " | ".join(["---"] * len(HEADER)) + " |"]
    table.extend("| " + " | ".join(row) + " |" for row in spec["rows"])
    text = "\n\n".join(["# " + spec["heading"], spec["intro"], "## 安装和技术条件", FILLER * 3,
                       spec["before"], spec["caption"], "\n".join(table), spec["after"]])
    path.write_text(text, encoding="utf-8")


def write_pdf(path, spec):
    from reportlab.pdfgen.canvas import Canvas

    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont

    font = "STSong-Light"
    if font not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(UnicodeCIDFont(font))
    canvas = Canvas(str(path), pagesize=(595, 842), invariant=1)

    def line(text, y, size=11):
        canvas.setFont(font, size)
        canvas.drawString(45, y, text)

    def table(values, y):
        widths = (112, 94, 93, 118, 82)
        height = 29
        for row in values:
            x = 45
            for value, width in zip(row, widths, strict=True):
                canvas.rect(x, y - height, width, height, stroke=1, fill=0)
                canvas.setFont(font, 10)
                canvas.drawString(x + 3, y - 19, value)
                x += width
            y -= height

    line("1.0 " + spec["heading"], 790, 15)
    line(spec["intro"], 755)
    line("1.1 安装和技术条件", 728, 13)
    y = 702
    for _ in range(3):
        for start in range(0, len(FILLER), 42):
            line(FILLER[start:start + 42], y)
            y -= 19
    for start in range(0, len(spec["before"]), 42):
        line(spec["before"][start:start + 42], y - 15)
        y -= 19
    line(spec["caption"], 145)
    table([HEADER, spec["rows"][0]], 126)
    canvas.showPage()
    line(spec["caption"] + "（续）", 790)
    table(([HEADER] if spec["repeated_header"] else []) + spec["rows"][1:], 765)
    line(spec["after"], 600)
    canvas.showPage()
    canvas.save()


def compact(text):
    """Ignore only representation whitespace/shedding of table separators, preserving numeric signs and units."""
    return re.sub(r"[\s|]+", "", unicodedata.normalize("NFKC", text))


def match_parts(text, parts):
    return compact("".join(parts)) in compact(text)


def record_match(records, parts, pages=None):
    return any((not pages or page in pages) and match_parts(text, parts) for page, text in records)


def parser_metrics(doc, records, parsed):
    page_one = [1] if doc["filename"].endswith(".pdf") else []
    page_two = [2] if page_one else []
    header_pages = [1, 2] if page_one and doc["repeated_header"] else page_one
    checks = [record_match(records, [doc["heading"]], page_one), record_match(records, [doc["intro"]], page_one),
              record_match(records, [doc["before"]], page_one), record_match(records, [doc["caption"]], page_one),
              record_match(records, doc["header"], header_pages), record_match(records, [doc["after"]], page_two)]
    row_checks = [record_match(records, values, page_one if index == 0 else page_two) for index, values in enumerate(doc["rows"])]
    # Compare a parser-independent sequence of labeled paragraphs and full rows.
    document_text = compact("\n".join(text for _, text in records))
    cursor = 0
    order = [doc["heading"], doc["intro"], doc["before"], doc["caption"], *[row[0] for row in doc["rows"]], doc["after"]]
    for item in order:
        position = document_text.find(compact(item), cursor)
        if position < 0:
            order_correct = False
            break
        cursor = position + len(compact(item))
    else:
        order_correct = True
    result = {"group": doc["id"], "split": doc["split"], "format": Path(doc["filename"]).suffix,
              "critical_recall": (sum(checks) + sum(row_checks)) / (len(checks) + len(row_checks)),
              "row_relation_recall": statistics.mean(row_checks), "reading_order_correct": float(order_correct),
              "critical_checks": checks, "row_checks": row_checks,
              "cell_coordinate_accuracy": None, "merged_header_correct": None, "continuation_correct": None,
              "heading_detected": None}
    if parsed is None:
        return result
    matching_rows, correctly_mapped = [], 0
    for values in doc["rows"]:
        candidates = [block for block in parsed.blocks if block.kind == "table_row" and match_parts(block.text, values)]
        matching_rows.append(candidates[0] if len(candidates) == 1 else None)
        if len(candidates) == 1:
            block = candidates[0]
            for column, value in enumerate(values, 1):
                correctly_mapped += any(cell.column == column and cell.last_column == column
                                       and compact(block.text[cell.start:cell.end]) == compact(value) for cell in block.cells)
    result["cell_coordinate_accuracy"] = correctly_mapped / (len(doc["rows"]) * len(doc["header"]))
    result["heading_detected"] = float(any(block.kind == "heading" and compact(doc["heading"]) in compact(block.text)
                                          for block in parsed.blocks))
    if doc["merged_header"]:
        result["merged_header_correct"] = float(any(
            block.kind == "table_row" and block.header and any(
                cell.column == 2 and cell.last_column == 3 and block.text[cell.start:cell.end] == "电气参数" for cell in block.cells)
            and any(cell.column == 4 and cell.last_column == 5 and block.text[cell.start:cell.end] == "使用条件" for cell in block.cells)
            for block in parsed.blocks))
    if page_one:
        first, second = matching_rows[:2]
        result["continuation_correct"] = float(bool(first and second) and (
            (first.table_id == second.table_id) == doc["repeated_header"]))
    return result


def location_checks(chunks, records, parsed):
    if parsed is None:
        return 0, 0
    pages = dict(records)
    by_id = {block.block_id: block for block in parsed.blocks}
    valid = checked = 0
    for chunk in chunks:
        text, structure = chunk["text"], chunk["structure"]
        validate_structure(text, structure)
        page_text = pages[chunk["metadata"].get("page")]
        checked += 1
        valid += page_text[structure["record_start"]:structure["record_end"]] == text
        for block in structure["blocks"]:
            source = by_id[block["block_id"]]
            left, right = block["start_char"], block["end_char"]
            checked += 1
            valid += text[left:right] == source.text[block["block_start"]:block["block_end"]]
            citation = {"quote": text[left:right], "start_char": left, "end_char": right}
            mapped = citation_locations(text, {STRUCTURE_METADATA: json.dumps(structure)}, citation)
            checked += 1
            valid += bool(mapped) and any(location["block_id"] == source.block_id and
                                         location["block_start"] == block["block_start"] and
                                         location["block_end"] == block["block_end"] for location in mapped)
            for cell in block["cells"]:
                cell_left, cell_right = cell["start_char"], cell["end_char"]
                origin_left = block["block_start"] + cell_left - left
                origin_right = block["block_start"] + cell_right - left
                checked += 1
                valid += (text[cell_left:cell_right] == source.text[origin_left:origin_right]
                          and any(original.column == cell["column"] and original.last_column == cell["last_column"]
                                  and original.source_row == cell["source_row"] and original.start == cell["start"]
                                  and original.end == cell["end"] for original in source.cells))
            for cell in block.get("empty_cells", []):
                checked += 1
                valid += any(original.column == cell["column"] and original.last_column == cell["last_column"]
                             and original.source_row == cell["source_row"] and original.start == cell["start"]
                             and original.end == cell["end"] == cell["start"] for original in source.cells)
    return checked, valid


def canonical_page_characters(chunks):
    """Count each canonical character once, even in overlapping BGE windows."""
    pages = collections.defaultdict(dict)
    for chunk in chunks:
        positions = pages[chunk["metadata"].get("page")]
        for offset, character in enumerate(chunk["text"], chunk["structure"]["record_start"]):
            if positions.setdefault(offset, character) != character:
                raise ValueError("Inconsistent overlapping canonical text")
    return {page: collections.Counter(compact("".join(positions[i] for i in sorted(positions))))
            for page, positions in pages.items()}


def layout_preservation(previous, current):
    rows = []
    for document in sorted(set(previous) | set(current)):
        before = canonical_page_characters(previous.get(document, []))
        after = canonical_page_characters(current.get(document, []))
        for page in sorted(set(before) | set(after), key=lambda value: value or 0):
            original, revised = before.get(page, collections.Counter()), after.get(page, collections.Counter())
            rows.append({"document": document, "page": page, "original_characters": sum(original.values()),
                         "candidate_characters": sum(revised.values()), "missing": sum((original - revised).values()),
                         "added": sum((revised - original).values())})
    return rows
