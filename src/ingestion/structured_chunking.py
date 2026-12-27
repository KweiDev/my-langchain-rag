"""Layout-aware boundaries that preserve canonical source text."""

from bisect import bisect_left, bisect_right
from itertools import groupby

CHUNKING_REVISION = "g2-layout-row-boundaries-v1"


def structure_ranges(text, ranges, tokenizer, chunk_size, overlap):
    """Pack page-local blocks, keeping short rows and proven layout regions intact."""
    for _, region_iterator in groupby(ranges, key=lambda entry: entry[2].layout_region):
        region = list(region_iterator)
        left, right = region[0][0], region[-1][1]
        local = text[left:right]
        offsets = [(start, end) for start, end in tokenizer(local, add_special_tokens=False, truncation=False,
                                                           return_offsets_mapping=True, verbose=False)["offset_mapping"] if end > start]
        if not offsets:
            continue
        starts, ends = [a for a, _ in offsets], [b for _, b in offsets]
        block_ends, heading_ends, protected_rows, cell_ends = set(), set(), [], set()
        for a, b, block in region:
            begin, finish = bisect_left(starts, a - left), bisect_right(ends, b - left)
            if finish <= begin:
                continue
            block_ends.add(finish)
            if block.kind == "heading":
                heading_ends.add(finish)
            if block.kind == "table_row":
                if finish - begin <= chunk_size:
                    protected_rows.append((begin, finish))
                else:
                    cell_ends.update(bisect_right(ends, a - left + cell.end) for cell in block.cells if cell.end > cell.start)

        def row_at_boundary(boundary):
            return next(((a, b) for a, b in protected_rows if a < boundary < b), None)

        start = 0
        while start < len(offsets):
            end = min(start + chunk_size, len(offsets))
            if end < len(offsets):
                protected = row_at_boundary(end)
                if protected:
                    end = protected[0]
                else:
                    minimum = start + max(overlap + 1, chunk_size * 5 // 8)
                    # Prefer complete rows/paragraphs. For oversized rows use a
                    # cell boundary where one fits, then fall back to tokens.
                    preferred = [cut for cut in block_ends | cell_ends if minimum <= cut <= end
                                 and cut not in heading_ends and not row_at_boundary(cut)]
                    if preferred:
                        end = max(preferred)
                    else:
                        for cut in range(end, minimum - 1, -1):
                            if cut in heading_ends or row_at_boundary(cut):
                                continue
                            char_end, next_start = ends[cut - 1], starts[cut]
                            if local[char_end - 1] in "。！？；.!?" or "\n" in local[char_end:next_start]:
                                end = cut
                                break
            if end <= start:
                raise ValueError("Structured chunking failed to advance")
            raw_start, raw_end = offsets[start][0], offsets[end - 1][1]
            raw = local[raw_start:raw_end]
            yield left + raw_start + len(raw) - len(raw.lstrip()), left + raw_start + len(raw.rstrip())
            if end == len(offsets):
                break
            next_start = max(start + 1, end - overlap)
            protected = row_at_boundary(next_start)
            # Avoid a partial repeated row; the preceding chunk already
            # contains that row. Long rows retain normal token overlap.
            if protected:
                next_start = protected[1]
            start = next_start
