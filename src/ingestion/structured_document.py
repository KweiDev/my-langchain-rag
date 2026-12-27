"""Loss-aware, CPU document parsing with canonical text and structural locations.

BGE token windowing cuts the
canonical page/document text. Table and paragraph locations are retained even
when an evidence block crosses a chunk boundary.
"""

import asyncio
import io
import json
import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from src.ingestion.document_processor import BGEChunkProcessor

STRUCTURE_REVISION = "g1-structured-parser-v3"
STRUCTURE_METADATA = "_rag_structure"


@dataclass(frozen=True)
class Cell:
    column: int
    last_column: int
    source_row: int
    start: int
    end: int
    bbox: tuple | None = None


@dataclass(frozen=True)
class Block:
    text: str
    kind: str = "paragraph"
    page: int | None = None
    section: tuple = ()
    table_id: str | None = None
    row: int | None = None
    header: bool = False
    cells: tuple = ()
    bbox: tuple | None = None
    source_index: int | None = None
    block_id: str = ""
    layout_region: int | None = None


@dataclass
class ParsedDocument:
    blocks: list[Block]
    warnings: list[dict] = field(default_factory=list)
    separator: str = "\n\n"

    def __post_init__(self):
        self.blocks = [replace(block, block_id=f"b{index:06d}") for index, block in enumerate(self.blocks, 1)]

    def records(self):
        """Return page-local canonical text and block ranges, in reading order."""
        groups = {}
        for block in self.blocks:
            groups.setdefault(block.page, []).append(block)
        for page, blocks in groups.items():
            pieces, ranges, offset = [], [], 0
            separator = "\n" if page is not None else self.separator
            for block in blocks:
                if pieces:
                    offset += len(separator)
                ranges.append((offset, offset + len(block.text), block))
                pieces.append(block.text)
                offset += len(block.text)
            yield page, separator.join(pieces), ranges


def normalized_chars(text):
    return Counter(character for character in unicodedata.normalize("NFKC", text) if not character.isspace())


def _table_row(values, positions, *, table_id, row, section=(), page=None, header=False, bbox=None, render="pipe"):
    """Render a row with explicit column separators and track each cell's source range."""
    prefix, separator, suffix = ("| ", " | ", " |") if render == "pipe" else ("", "\n", "")
    body, cells, offset = [], [], len(prefix)
    for value, (column, last_column, source_row, cell_bbox) in zip(values, positions, strict=True):
        text = value.strip()
        cells.append(Cell(column, last_column, source_row, offset, offset + len(text), cell_bbox))
        body.append(text)
        offset += len(text) + len(separator)
    return Block(prefix + separator.join(body) + suffix, "table_row", page, section,
                 table_id, row, header, tuple(cells), bbox)


def _header_hint(values):
    labels = {"型号", "设备型号", "产品型号", "规格", "参数", "项目", "单位", "序号", "名称", "model", "parameter"}
    return bool(values) and unicodedata.normalize("NFKC", values[0]).strip().casefold() in labels


def _set_heading(section, level, text):
    return (*section[:max(0, level - 1)], text)


def parse_docx(content):
    from docx import Document
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = Document(io.BytesIO(content))
    blocks, warnings, section, table_count = [], [], (), 0

    def cell_text(cell):
        # Preserve nested content in its parent cell. Its internal grid is not
        # represented as a top-level table and is explicitly flagged below.
        pieces = []
        for child in cell._tc.iterchildren():
            if child.tag == qn("w:p"):
                pieces.append(Paragraph(child, cell).text)
            elif child.tag == qn("w:tbl"):
                for nested_row in Table(child, cell).rows:
                    pieces.append(" | ".join(cell_text(nested_cell) for nested_cell in nested_row.cells))
        return "\n".join(pieces)

    for index, element in enumerate(document.element.body.iterchildren(), 1):
        if element.tag == qn("w:p"):
            paragraph = Paragraph(element, document)
            text = paragraph.text.strip()
            if not text:
                continue
            style = paragraph.style.style_id if paragraph.style else ""
            heading = re.fullmatch(r"Heading([1-9])", style)
            kind = "paragraph"
            if heading:
                section = _set_heading(section, int(heading.group(1)), text)
                kind = "heading"
            elif paragraph._p.pPr is not None and paragraph._p.pPr.numPr is not None:
                kind = "list_item"
            blocks.append(Block(text, kind, section=section, source_index=index))
        elif element.tag == qn("w:tbl"):
            table_count += 1
            table = Table(element, document)
            table_id = f"docx-t{table_count:04d}"
            origins = {}
            for row_index, row in enumerate(table.rows, 1):
                groups = []
                first_column = getattr(row, "grid_cols_before", 0) + 1
                for column, cell in enumerate(row.cells, first_column):
                    if groups and groups[-1][0]._tc is cell._tc:
                        groups[-1][2] = column
                    else:
                        groups.append([cell, column, column])
                values, positions = [], []
                for cell, first, last in groups:
                    values.append(cell_text(cell))
                    origin = origins.setdefault(cell._tc, row_index)
                    positions.append((first, last, origin, None))
                    if cell.tables:
                        warnings.append({"kind": "nested_table", "table_id": table_id, "row": row_index})
                if not values:
                    continue
                row_properties = row._tr.trPr
                header_property = row_properties.find(qn("w:tblHeader")) if row_properties is not None else None
                explicit_header = header_property is not None and header_property.get(qn("w:val"), "1") not in {"0", "false", "off"}
                blocks.append(replace(_table_row(values, positions, table_id=table_id, row=row_index,
                                                 section=section, header=explicit_header or row_index == 1 and _header_hint(values)),
                                      source_index=index))
    return ParsedDocument(blocks, warnings)


def _pipe_cells(line, row):
    pipes = [m.start() for m in re.finditer(r"(?<!\\)\|", line)]
    cells = []
    for column, (start, end) in enumerate(zip(pipes, pipes[1:], strict=False), 1):
        value = line[start + 1:end]
        left = start + 1 + len(value) - len(value.lstrip())
        right = max(left, start + 1 + len(value.rstrip()))
        cells.append(Cell(column, column, row, left, right))
    return tuple(cells)


def parse_text(text):
    """Recognize explicit Markdown headings and delimited tables without inferring columns from prose."""
    lines = text.splitlines()
    blocks, section, table_count, table_id, row = [], (), 0, None, 0
    for index, raw in enumerate(lines):
        line = raw.strip()
        pipe_row = line.startswith("|") and line.endswith("|") and len(_pipe_cells(line, 1)) >= 2
        separator = pipe_row and all(re.fullmatch(r":?[-]{3,}:?", line[c.start:c.end]) for c in _pipe_cells(line, 1))
        next_line = lines[index + 1].strip() if index + 1 < len(lines) else ""
        next_cells = _pipe_cells(next_line, 1) if next_line.startswith("|") and next_line.endswith("|") else ()
        starts_table = pipe_row and len(next_cells) >= 2 and all(
            re.fullmatch(r":?[-]{3,}:?", next_line[c.start:c.end]) for c in next_cells)
        if starts_table:
            table_count += 1
            table_id, row = f"txt-t{table_count:04d}", 0
        if pipe_row and table_id:
            row += int(not separator)
            blocks.append(Block(line, "table_separator" if separator else "table_row", section=section,
                                table_id=table_id, row=row, header=starts_table,
                                cells=() if separator else _pipe_cells(line, row), source_index=index + 1))
            continue
        table_id = None
        if not line:
            continue
        heading = re.match(r"^(#{1,6})\s+(.+)$", line)
        if heading:
            section = _set_heading(section, len(heading[1]), heading[2])
        blocks.append(Block(line, "heading" if heading else "paragraph", section=section, source_index=index + 1))
    return ParsedDocument(blocks, separator="\n")


def _inside(word, bbox):
    x = (word["x0"] + word["x1"]) / 2
    y = (word["top"] + word["bottom"]) / 2
    return bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]


def _overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _word_lines(words):
    groups = []
    for word in sorted(words, key=lambda value: (value["top"], value["x0"])):
        if not groups or abs(word["top"] - groups[-1][0]["top"]) > 3:
            groups.append([])
        groups[-1].append(word)
    for group in groups:
        group.sort(key=lambda word: word["x0"])
        bbox = (min(w["x0"] for w in group), min(w["top"] for w in group),
                max(w["x1"] for w in group), max(w["bottom"] for w in group))
        yield " ".join(w["text"] for w in group), bbox


def _pdf_whitespace(items, axis, minimum):
    """Find genuinely empty strips. Accepted table rectangles are indivisible."""
    intervals = sorted((box[axis], box[axis + 2]) for box, _, _ in items)
    if not intervals:
        return []
    gaps, right = [], intervals[0][1]
    for left, end in intervals[1:]:
        if left - right >= minimum:
            gaps.append((left - right, (left + right) / 2))
        right = max(right, end)
    return sorted(gaps, reverse=True)


def _pdf_split(items, axis, cut):
    # Only called with a completely empty strip; no rectangle may cross it.
    return ([item for item in items if item[0][axis + 2] <= cut],
            [item for item in items if item[0][axis] >= cut])


def _pdf_column_support(left, right, height):
    """Require two substantial, vertically overlapping text regions.

    This excludes isolated page numbers, marginal labels and many aligned
    key/value lines from being treated as independent columns.
    """
    boxes = []
    for side in (left, right):
        words = [box for box, kind, _ in side if kind == "word"]
        if len(words) < 3:
            return False
        lines = sorted({round(box[1] / max(height, 3)) for box in words})
        width = max(box[2] for box in words) - min(box[0] for box in words)
        if len(lines) < 3 or width < max(48, 4 * height):
            return False
        boxes.append((min(box[1] for box in words), max(box[3] for box in words)))
    return min(boxes[0][1], boxes[1][1]) - max(boxes[0][0], boxes[1][0]) >= 3 * height


def _pdf_regions(words, table_events, protected_boxes=()):
    """Conservative XY cuts: columns first, spanning blocks in separate bands.

    Leaves without a verified gutter retain geometric line order. A horizontal
    split is used only if it exposes a verified column layout in a child.
    """
    items = [((word["x0"], word["top"], word["x1"], word["bottom"]), "word", word) for word in words]
    items.extend((data[0].bbox, "table", data) for _, _, _, data in table_events)
    # Unverified tables retain all their original words, including their row
    # associations. Their rectangles constrain cuts but emit no extra text.
    items.extend((box, "protected", None) for box in protected_boxes)
    height = max(3, statistics.median([w["bottom"] - w["top"] for w in words] or [6]))

    def partition(region, depth=0):
        if depth >= 8 or len(region) < 6:
            return [region], 0
        for _, cut in _pdf_whitespace(region, 0, max(12, 2 * height)):
            left, right = _pdf_split(region, 0, cut)
            if not _pdf_column_support(left, right, height):
                continue
            a, ac = partition(left, depth + 1)
            b, bc = partition(right, depth + 1)
            return a + b, ac + bc + 1
        # Avoid exponential searches over normal paragraph line breaks. A
        # substantial horizontal blank band may separate a spanning title or
        # table from a multi-column body.
        if depth < 4:
            for _, cut in _pdf_whitespace(region, 1, max(9, 1.25 * height))[:4]:
                top, bottom = _pdf_split(region, 1, cut)
                # Require direct evidence of a gutter on at least one side.
                if not any(_pdf_column_support(*_pdf_split(side, 0, x), height)
                           for side in (top, bottom)
                           for _, x in _pdf_whitespace(side, 0, max(12, 2 * height))):
                    continue
                a, ac = partition(top, depth + 1)
                b, bc = partition(bottom, depth + 1)
                if ac + bc:
                    return a + b, ac + bc
        return [region], 0

    regions, cuts = partition(items)
    events_by_region = []
    for region in regions:
        events = [(box[1], box[0], "table", data) for box, kind, data in region if kind == "table"]
        events.extend((bbox[1], bbox[0], "line", (line, bbox))
                      for line, bbox in _word_lines([data for _, kind, data in region if kind == "word"]))
        events_by_region.append(sorted(events, key=lambda event: event[:2]))
    return events_by_region, cuts


def _caption(text):
    match = re.match(r"^(?:表|Table)\s*([A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)*)\s*", text, re.IGNORECASE)
    return (match[1].casefold(), bool(re.search(r"续|continued", text, re.IGNORECASE))) if match else (None, False)


def parse_pdf(content, pages=None, *, table_format="pipe"):
    """Extract ruled tables and geometrically ordered text; fall back when cell coverage is uncertain."""
    import pdfplumber

    if table_format not in {"pipe", "lines"}:
        raise ValueError("Unknown PDF table format")
    blocks, warnings, section, previous_tables = [], [], (), {}
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        selected = set(pages) if pages is not None else None
        for page_number, page in enumerate(pdf.pages, 1):
            if selected is not None and page_number not in selected:
                continue
            try:
                words = page.extract_words(x_tolerance=3, y_tolerance=3)
                if not words:
                    warnings.append({"kind": "no_extractable_text", "page": page_number})
                    continue
                accepted, events, protected = [], [], []
                try:
                    tables = page.find_tables()
                except (ValueError, IndexError, TypeError) as exc:
                    warnings.append({"kind": "table_detection_failed", "page": page_number, "error_type": type(exc).__name__})
                    tables = []
                for table in tables:
                    rows = table.extract()
                    if len(rows) < 2 or max(map(len, rows), default=0) < 2:
                        continue
                    if len(rows) != len(table.rows) or any(len(row) != len(layout.cells) for row, layout in zip(rows, table.rows, strict=True)):
                        warnings.append({"kind": "table_grid_uncertain", "page": page_number})
                        protected.append(table.bbox)
                        continue
                    if any(_overlap(table.bbox, bbox) for bbox in accepted):
                        warnings.append({"kind": "overlapping_table_regions", "page": page_number})
                        protected.append(table.bbox)
                        continue
                    expected = normalized_chars(" ".join(word["text"] for word in words if _inside(word, table.bbox)))
                    observed = normalized_chars(" ".join(cell or "" for row in rows for cell in row))
                    if not expected or expected - observed:
                        # Dropping the region would silently lose numeric labels or footnotes.
                        warnings.append({"kind": "table_text_coverage_uncertain", "page": page_number})
                        protected.append(table.bbox)
                        continue
                    accepted.append(table.bbox)
                    events.append((table.bbox[1], table.bbox[0], "table", (table, rows)))
                outside = [word for word in words if not any(_inside(word, bbox) for bbox in accepted)]
                regions, cuts = _pdf_regions(outside, events, protected)
                if cuts:
                    warnings.append({"kind": "pdf_layout_columns", "page": page_number,
                                     "column_cuts": cuts, "regions": len(regions)})
                    # Text in different panels may refer to unrelated sections.
                    section = ()
                ordered_events = []
                for index, region in enumerate(regions):
                    if index:
                        ordered_events.append((0, 0, "region_boundary", None))
                    ordered_events.extend(region)
                last_caption = (None, False)
                table_count = 0
                region_number = 0
                for _, _, kind, data in ordered_events:
                    if kind == "region_boundary":
                        section, last_caption = (), (None, False)
                        region_number += 1
                        continue
                    if kind == "line":
                        line, bbox = data
                        caption = _caption(line)
                        if caption[0]:
                            last_caption = caption
                        elif last_caption[0]:
                            last_caption = (None, False)
                        # Adopt only explicit numbered heading-like lines; retain all other text verbatim.
                        heading = re.match(r"^(\d+(?:\.\d+){1,4})\s+([^\d].{1,90})$", line)
                        block_kind = "paragraph"
                        if heading and not re.search(r"[。；！？]$", line):
                            section = _set_heading(section, heading[1].count(".") + 1, line)
                            block_kind = "heading"
                        blocks.append(Block(line, block_kind, page_number, section, bbox=bbox,
                                            layout_region=region_number if cuts else None))
                        continue
                    table, rows = data
                    table_count += 1
                    table_id = f"pdf-p{page_number:04d}-t{table_count:03d}"
                    header_values = tuple((cell or "").strip() for cell in rows[0])
                    caption_id, continuation = last_caption
                    previous = previous_tables.get(caption_id) if caption_id else None
                    if continuation and previous and previous[0] == page_number - 1 and previous[1] == header_values and all(
                        abs(left - right) <= 5 for left, right in zip(previous[2], (table.bbox[0], table.bbox[2]), strict=True)
                    ):
                        table_id = previous[3]
                    elif continuation:
                        warnings.append({"kind": "unverified_table_continuation", "page": page_number})
                    if caption_id:
                        previous_tables[caption_id] = (page_number, header_values, (table.bbox[0], table.bbox[2]), table_id)
                    last_caption = (None, False)
                    for row_number, values in enumerate(rows, 1):
                        bboxes = table.rows[row_number - 1].cells
                        positions = [(column, column, row_number, tuple(box) if box else None)
                                     for column, box in enumerate(bboxes, 1)]
                        # Keep explicit delimiters for incomplete grids so empty
                        # terminal cells survive the chunker's whitespace trim.
                        render = table_format if all((value or "").strip() for value in values) else "pipe"
                        blocks.append(replace(_table_row([value or "" for value in values], positions, table_id=table_id,
                                                 row=row_number, section=section, page=page_number,
                                                 header=(row_number == 1 and _header_hint(header_values)),
                                                 bbox=tuple(table.rows[row_number - 1].bbox), render=render),
                                              layout_region=region_number if cuts else None))
                if cuts:
                    section = ()
            finally:
                page.close()
    return ParsedDocument(blocks, warnings)


def parse_file(content, filename, pages=None, *, pdf_table_format="pipe"):
    suffix = Path(filename).suffix.lower()
    if suffix == ".docx":
        return parse_docx(content)
    if suffix == ".pdf":
        return parse_pdf(content, pages, table_format=pdf_table_format)
    if suffix in {".txt", ".md"}:
        return parse_text(content.decode("utf-8-sig"))
    raise ValueError(f"Unsupported structured file type: {suffix}; use PDF, DOCX, TXT or Markdown")


def chunk_structure(start, end, ranges):
    result = []
    for left, right, block in ranges:
        if left >= end or right <= start:
            continue
        begin, finish = max(start, left), min(end, right)
        info = {"block_id": block.block_id, "kind": block.kind, "page": block.page,
                "section": block.section, "table_id": block.table_id, "row": block.row,
                "header": block.header, "bbox": block.bbox, "source_index": block.source_index,
                "start_char": begin - start, "end_char": finish - start,
                "block_start": begin - left, "block_end": finish - left, "block_length": len(block.text),
                "cells": []}
        for cell in block.cells:
            if not 0 <= cell.start <= cell.end <= len(block.text):
                raise ValueError("Invalid source cell offsets")
            cell_start, cell_end = left + cell.start, left + cell.end
            if cell_start == cell_end:
                # Retain the grid slot (including merged/empty positions) as
                # structural metadata, without inventing a literal evidence span.
                if begin <= cell_start < finish:
                    info.setdefault("empty_cells", []).append(asdict(cell))
                continue
            visible_start, visible_end = max(begin, cell_start), min(finish, cell_end)
            if visible_start < visible_end:
                info["cells"].append({**asdict(cell), "start_char": visible_start - start,
                                      "end_char": visible_end - start,
                                      "complete": visible_start == cell_start and visible_end == cell_end})
        result.append(info)
    return {"revision": STRUCTURE_REVISION, "record_start": start, "record_end": end, "blocks": result}


def validate_structure(text, structure):
    """Validate every canonical chunk range before publishing it as source evidence."""
    if (structure.get("revision") != STRUCTURE_REVISION
            or structure["record_end"] - structure["record_start"] != len(text)
            or not structure["blocks"]):
        raise ValueError("Invalid structured document revision or chunk range")
    for block in structure["blocks"]:
        start, end = block["start_char"], block["end_char"]
        if (not 0 <= start < end <= len(text)
                or not 0 <= block["block_start"] < block["block_end"] <= block["block_length"]
                or end - start != block["block_end"] - block["block_start"]):
            raise ValueError("Invalid structured block offsets")
        for cell in block["cells"]:
            source_start = block["block_start"] + cell["start_char"] - start
            source_end = block["block_start"] + cell["end_char"] - start
            if (not start <= cell["start_char"] < cell["end_char"] <= end
                    or not 0 <= cell["start"] <= source_start < source_end <= cell["end"] <= block["block_length"]
                    or cell["complete"] != (source_start == cell["start"] and source_end == cell["end"])):
                raise ValueError("Invalid structured cell offsets")
        for cell in block.get("empty_cells", []):
            if not block["block_start"] <= cell["start"] == cell["end"] < block["block_end"]:
                raise ValueError("Invalid empty cell position")


def citation_locations(text, metadata, citation):
    """Locate a verified literal quote in canonical source blocks, without generating evidence."""
    encoded = metadata.get(STRUCTURE_METADATA)
    if not encoded:
        return []
    structure = json.loads(encoded)
    validate_structure(text, structure)
    quote = citation.get("quote", "")
    start, end = citation.get("start_char"), citation.get("end_char")
    if not isinstance(start, int) or not isinstance(end, int):
        start = text.find(quote)
        if not quote or start < 0 or text.find(quote, start + 1) >= 0:
            return []
        end = start + len(quote)
    if not 0 <= start < end <= len(text) or text[start:end] != quote:
        return []
    locations = []
    for block in structure["blocks"]:
        left, right = max(start, block["start_char"]), min(end, block["end_char"])
        if left >= right:
            continue
        locations.append({"block_id": block["block_id"], "kind": block["kind"], "page": block["page"],
                          "section": block["section"], "table_id": block["table_id"], "row": block["row"],
                          "source_index": block["source_index"], "bbox": block["bbox"],
                          "block_start": block["block_start"] + left - block["start_char"],
                          "block_end": block["block_start"] + right - block["start_char"],
                          "cells": [cell for cell in block["cells"] if cell["start_char"] < right and cell["end_char"] > left]})
    return locations


class StructuredBGEChunkProcessor(BGEChunkProcessor):
    """Keep token boundaries and attach a versioned source-location map."""

    def __init__(self, chunk_size=256, chunk_overlap=32, tokenizer=None, *, pdf_table_format="pipe",
                 chunk_mode="fixed", context_mode="none", context_tokens=128):
        super().__init__(chunk_size, chunk_overlap, tokenizer)
        self.pdf_table_format = pdf_table_format
        self.chunk_mode = chunk_mode
        self.context_mode = context_mode
        self.context_tokens = context_tokens

    def process_parsed(self, parsed, metadata=None):
        from src.ingestion.retrieval_context import ContextBuilder
        from src.ingestion.structured_chunking import structure_ranges
        from src.retrieval.embeddings import bge_tokenizer

        tokenizer = self.tokenizer or bge_tokenizer()
        context = ContextBuilder(parsed, self.context_mode, self.context_tokens, tokenizer) if self.context_mode != "none" else None
        chunks = []
        for page, text, ranges in parsed.records():
            location = dict(metadata or {})
            if page is not None:
                location["page"] = page
            boundaries = (structure_ranges(text, ranges, tokenizer, self.chunk_size, self.chunk_overlap)
                          if self.chunk_mode == "layout" else self._chunk_ranges(text))
            for start, end in boundaries:
                if start >= end:
                    continue
                raw = text[start:end]
                # A boundary can fall within an unusual tokenizer wordpiece.
                # Verify the actual independently tokenized input size.
                if len(tokenizer(raw, add_special_tokens=True, truncation=False, verbose=False)["input_ids"]) > 512:
                    raise ValueError("Structured chunk exceeds the BGE input limit")
                structure = chunk_structure(start, end, ranges)
                chunk = {"text": raw, "metadata": location.copy(), "structure": structure}
                if context is not None:
                    chunk["retrieval_context"] = context.build(raw, structure)
                chunks.append(chunk)
        for index, chunk in enumerate(chunks):
            chunk["metadata"].update(chunk_index=index, total_chunks=len(chunks))
        if chunks and parsed.warnings:
            chunks[0]["structure"]["document_warnings"] = parsed.warnings
        return chunks

    def process_text(self, text, metadata=None):
        return self.process_parsed(parse_text(text), metadata)

    async def process_file(self, content, filename):
        parsed = await asyncio.to_thread(parse_file, content, filename, pdf_table_format=self.pdf_table_format)
        return await asyncio.to_thread(self.process_parsed, parsed, {"source": filename})
