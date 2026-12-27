"""Build retrieval text while keeping canonical evidence in its source chunk."""

import re
import unicodedata
from collections import defaultdict
from itertools import groupby

CONTEXT_REVISION = "g2-source-context-v1"
CONTEXT_METADATA = "_rag_retrieval_context"
CONTINUATION_MODES = ("continuation", "continuation_only")
CONTEXT_MODES = ("none", "verified", *CONTINUATION_MODES)


def reference(block, cell=None):
    start, end = (0, len(block.text)) if cell is None else (cell.start, cell.end)
    return {"block_id": block.block_id, "page": block.page, "table_id": block.table_id,
            "start": start, "end": end, "quote": block.text[start:end],
            **({"column": cell.column} if cell is not None else {})}


def item_text(item):
    refs = item["sources"]
    if item["kind"] in {"row_fields", "continuation_fields"}:
        return "；".join(f"{label['quote']}：{value['quote']}" for label, value in zip(refs[::2], refs[1::2], strict=True))
    return refs[0]["quote"]


def context_prefix(context):
    return "\n".join(item_text(item) for item in context.get("items", [])) if context else ""


def retrieval_text(text, context=None):
    prefix = context_prefix(context)
    return f"{prefix}\n{text}" if prefix else text


def validate_retrieval_context(context, mode):
    if (not isinstance(context, dict) or context.get("revision") != CONTEXT_REVISION
            or context.get("mode") != mode or mode not in CONTEXT_MODES[1:] or not isinstance(context.get("items"), list)):
        raise ValueError("Invalid structured retrieval context")
    for item in context["items"]:
        kind, refs = item.get("kind"), item.get("sources")
        if kind not in {"heading", "caption", "header", "row_fields", "continuation_header", "continuation_fields"} or not refs:
            raise ValueError("Invalid context item")
        if kind.startswith("continuation_") and mode not in CONTINUATION_MODES:
            raise ValueError("Unapproved continuation retrieval context")
        if mode == "continuation_only" and not kind.startswith("continuation_"):
            raise ValueError("Expected a continuation retrieval hint")
        for ref in refs:
            if (not isinstance(ref.get("quote"), str) or not ref["quote"].strip() or not ref.get("block_id")
                    or type(ref.get("start")) is not int or type(ref.get("end")) is not int
                    or ref["start"] < 0 or ref["end"] - ref["start"] != len(ref["quote"])):
                raise ValueError("Invalid context source reference")
        if kind.endswith("fields"):
            if len(refs) % 2:
                raise ValueError("Invalid context field pairs")
            for label, value in zip(refs[::2], refs[1::2], strict=True):
                if type(label.get("column")) is not int or label["column"] != value.get("column"):
                    raise ValueError("Context field columns disagree")
                if kind == "row_fields" and label["table_id"] != value["table_id"]:
                    raise ValueError("Unrelated table field")
                if kind == "continuation_fields" and (type(label["page"]) is not int or value["page"] != label["page"] + 1):
                    raise ValueError("Continuation field is not on the next page")
        elif len(refs) != 1:
            raise ValueError("Context source must be a single original block")


def verify_context_sources(chunks, mode):
    """Verify all retrieval hints against canonical chunks of this one document."""
    index = defaultdict(list)
    for chunk in chunks:
        for block in chunk["structure"]["blocks"]:
            index[block["block_id"]].append((block, chunk["text"][block["start_char"]:block["end_char"]]))
    checked = 0
    for chunk in chunks:
        context = chunk.get("retrieval_context")
        validate_retrieval_context(context, mode)
        visible = {block["block_id"]: block for block in chunk["structure"]["blocks"]}
        for item in context["items"]:
            target = visible.get(item.get("target"))
            if target is None:
                raise ValueError("Context target is absent from its canonical chunk")
            if mode == "continuation_only" and (target["kind"] != "table_row" or target["header"]
                    or target["block_start"] != 0 or target["block_end"] != target["block_length"]):
                raise ValueError("Continuation hints require a complete data row in the canonical chunk")
            for ref in item["sources"]:
                covered = set()
                spans = index.get(ref["block_id"], [])
                if not spans or any(block["page"] != ref["page"] or block["table_id"] != ref["table_id"] for block, _ in spans):
                    raise ValueError("Context refers to a different or unknown source block")
                for block, text in spans:
                    start, end = max(ref["start"], block["block_start"]), min(ref["end"], block["block_end"])
                    if start >= end:
                        continue
                    if text[start - block["block_start"]:end - block["block_start"]] != ref["quote"][start - ref["start"]:end - ref["start"]]:
                        raise ValueError("Context quote disagrees with canonical source")
                    covered.update(range(start - ref["start"], end - ref["start"]))
                if any(i not in covered and not char.isspace() for i, char in enumerate(ref["quote"])):
                    raise ValueError("Context quote includes text missing from the document")
                if "column" in ref and not any(cell["column"] == ref["column"] and cell["start"] == ref["start"]
                                                and cell["end"] == ref["end"] for block, _ in spans for cell in block["cells"]):
                    raise ValueError("Context reference does not match a source cell")
                checked += 1
            if item["kind"].endswith("fields") and any(ref["block_id"] != item["target"] for ref in item["sources"][1::2]):
                raise ValueError("Context fields do not refer to their target data row")
            if item["kind"].endswith("fields") and (target["kind"] != "table_row" or target["header"]
                    or any(not index[ref["block_id"]][0][0]["header"] for ref in item["sources"][::2])):
                raise ValueError("Context field labels must originate in a recognized header")
            if item["kind"].endswith("header") and not index[item["sources"][0]["block_id"]][0][0]["header"]:
                raise ValueError("Context header must originate in a recognized header")
            if item["kind"] == "heading" and index[item["sources"][0]["block_id"]][0][0]["kind"] != "heading":
                raise ValueError("Context heading must originate in a recognized heading")
            if item["kind"] == "header" and item["sources"][0]["table_id"] != target["table_id"]:
                raise ValueError("Context header refers to an unrelated table")
            if item["kind"] == "continuation_header" and (type(target["page"]) is not int
                    or item["sources"][0]["page"] != target["page"] - 1):
                raise ValueError("Context continuation header is not on the preceding page")
    return checked


def _caption_identity(block):
    from src.ingestion.structured_document import _caption

    if block is None:
        return None, False, None
    identifier, _ = _caption(block.text)
    if identifier is None:
        return None, False, None
    normalized = unicodedata.normalize("NFKC", block.text).casefold()
    marker = re.search(r"(?:\(\s*(?:续(?:表)?|continued)\s*\)|\s+(?:续表|continued))\s*$", normalized)
    return identifier, marker is not None, re.sub(r"\s+", "", normalized[:marker.start()] if marker else normalized)


def _columns(block):
    if not block or not block.cells or any(cell.column != cell.last_column for cell in block.cells):
        return None
    return tuple(cell.column for cell in block.cells)


def _grid_matches(header, row):
    columns = _columns(header)
    if columns is None or columns != _columns(row):
        return False
    return all(a.bbox and b.bbox and abs(a.bbox[0] - b.bbox[0]) <= 1 and abs(a.bbox[2] - b.bbox[2]) <= 1
               for a, b in zip(header.cells, row.cells, strict=True))


def _meaningful_heading(text):
    title = re.sub(r"^[#\s\d.、]+", "", text).strip()
    title = re.sub(r"^第[\d一二三四五六七八九十百]+[章节篇]\s*", "", title).strip()
    return len(title) >= 3 and title not in {"工作手册", "说明书", "用户手册", "操作手册", "产品手册", "前言", "目录", "概述", "其他", "附录"}


class ContextBuilder:
    """Identify explicit headings, captions and trustworthy table-field labels."""

    def __init__(self, parsed, mode, budget, tokenizer):
        if mode not in CONTEXT_MODES[1:]:
            raise ValueError("Invalid context mode")
        self.mode, self.budget, self.tokenizer = mode, budget, tokenizer
        self.blocks = {block.block_id: block for block in parsed.blocks}
        self.indices = {block.block_id: i for i, block in enumerate(parsed.blocks)}
        self.headings = [block for block in parsed.blocks if block.kind == "heading" and _meaningful_heading(block.text)]
        self.captions, self.headers = {}, {}
        prior_groups = []
        for key, group in groupby(parsed.blocks, key=lambda b: (b.page, b.table_id) if b.table_id else None):
            group = list(group)
            if key is None:
                continue
            rows = [b for b in group if b.kind == "table_row"]
            if not rows:
                continue
            first = self.indices[group[0].block_id]
            previous = parsed.blocks[first - 1] if first else None
            caption = previous if previous and previous.page == rows[0].page and previous.layout_region == rows[0].layout_region and _caption_identity(previous)[0] else None
            local_headers = [b for b in rows if b.header]
            inherited = None
            # For retrieval only: require an explicit same-caption continuation,
            # adjacent physical page, a unique prior matched table, and every
            # column's exact geometry. Table IDs and evidence stay separate.
            caption_id, continued, caption_text = _caption_identity(caption)
            if mode in CONTINUATION_MODES and not local_headers and continued and type(rows[0].page) is int:
                candidates = [(headers, old_rows) for old_caption, headers, old_rows in prior_groups
                              if old_rows[0].page == rows[0].page - 1 and _caption_identity(old_caption)[0] == caption_id
                              and _caption_identity(old_caption)[2] == caption_text]
                if len(candidates) == 1 and candidates[0][0]:
                    candidate = candidates[0][0][-1]
                    if all(_grid_matches(candidate, row) for row in rows):
                        inherited = candidate
            for row in rows:
                if caption:
                    self.captions[row.block_id] = caption
                if row.header:
                    continue
                matching = [h for h in local_headers if self.indices[h.block_id] < self.indices[row.block_id]
                            and _columns(h) is not None and _columns(h) == _columns(row)]
                if matching:
                    self.headers[row.block_id] = (matching[-1], False)
                elif inherited:
                    self.headers[row.block_id] = (inherited, True)
            prior_groups.append((caption, local_headers, rows))

    def _fits(self, raw, items):
        context = {"items": items}
        prefix = context_prefix(context)
        return (len(self.tokenizer(prefix, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]) <= self.budget
                and len(self.tokenizer(retrieval_text(raw, context), add_special_tokens=True, truncation=False, verbose=False)["input_ids"]) <= 512)

    def build(self, raw, structure):
        continuation_only = self.mode == "continuation_only"
        mapped = structure["blocks"]
        selected = [self.blocks[info["block_id"]] for info in mapped]
        full = {info["block_id"] for info in mapped if info["block_start"] == 0 and info["block_end"] == info["block_length"]}
        fields, headers, captions, items = [], [], [], []
        for row in selected:
            if not continuation_only and row.block_id in self.captions:
                captions.append({"kind": "caption", "sources": [reference(self.captions[row.block_id])], "target": row.block_id})
            if row.block_id not in self.headers:
                continue
            header, inherited = self.headers[row.block_id]
            if continuation_only and (not inherited or row.block_id not in full):
                continue
            headers.append({"kind": "continuation_header" if inherited else "header", "sources": [reference(header)], "target": row.block_id})
            if row.block_id not in full:
                continue
            pairs = []
            for label, value in zip(header.cells, row.cells, strict=True):
                if header.text[label.start:label.end].strip() and row.text[value.start:value.end].strip():
                    pairs.extend((reference(header, label), reference(row, value)))
            if pairs:
                fields.append({"kind": "continuation_fields" if inherited else "row_fields", "sources": pairs, "target": row.block_id})
        # Do not favor the first model merely because its representation fits
        # ahead of the others. When all complete rows do not fit, use headers.
        if fields and self._fits(raw, fields):
            items.extend(fields)
        seen = {item_text(item) for item in items}
        for item in ([] if items and len(fields) == len(headers) else headers) + captions:
            text = item_text(item)
            if text not in raw and text not in seen and self._fits(raw, items + [item]):
                items.append(item)
                seen.add(text)
        shared = list(selected[0].section) if selected and not continuation_only else []
        for block in selected[1:]:
            shared = shared[:next((i for i, (a, b) in enumerate(zip(shared, block.section)) if a != b), min(len(shared), len(block.section)))]
        if shared:
            preceding = [heading for heading in self.headings if heading.text in shared and self.indices[heading.block_id] <= self.indices[selected[0].block_id]]
            if preceding:
                heading = preceding[-1]
                item = {"kind": "heading", "sources": [reference(heading)], "target": selected[0].block_id}
                if heading.text not in raw and heading.text not in seen and self._fits(raw, items + [item]):
                    items.append(item)
        context = {"revision": CONTEXT_REVISION, "mode": self.mode, "items": items}
        validate_retrieval_context(context, self.mode)
        return context
