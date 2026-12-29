"""The page of the text layer from an answer of PaddleOCR-VL.

A layout answer gives the text and the box of each block of the page, and no line or word
geometry. A spotting answer gives the text and the box of each line, and the words of each line
are spread across its box. In the mode ``combined`` a block takes the spotted lines that lie in
it. A block with text and no spotted line takes the lines that its text is estimated to fill,
from the length of the text and the shape of the box, and the words of each line are spread
across the line.

The server joins a paragraph that goes on in another column into a merged group: the first block
of the group holds the whole text, and each other block of the group is blank. Where none of the
blocks of such a group holds a spotted line, its text is spread over the boxes of its blocks by
their areas. Each border between two boxes lies at the break between two words or two reading
lines nearest to its share, or at the share itself where no such break lies within _CUT_REACH
characters. The plain text and the markdown keep the paragraph whole.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any

from paperless_paddleocr.paddle_engine.geometry import BBox, poly_to_bbox
from paperless_paddleocr.paddle_engine.hocr import (
    Block,
    BuiltPage,
    Line,
    Page,
    order_page,
    words_from_text,
)
from paperless_paddleocr.paddle_engine.layout import group_into_lines, reading_blocks

#: PaddleOCR-VL returns no confidence for a word, and the text layer needs an ``x_wconf``.
VL_CONFIDENCE = 95

_OCR_SYSTEM = "PaddleOCR-VL via paperless-paddleocr"

#: A glyph is about half as wide as its font size, and the next line starts
#: about 1.2 font sizes lower. The two give the number of lines that a text
#: of a known length fills in a box of a known shape.
_GLYPH_WIDTH = 0.5
_LINE_PITCH = 1.2

#: A border between two boxes of a merged group moves to a break between two words or two
#: reading lines within this many characters of its share. A cut inside a word costs a search
#: hit in a PDF viewer, and a text without spaces, such as Chinese, has no break near most
#: shares, so its border falls at the share itself.
_CUT_REACH = 16

#: The request asks for no image, so the link that the server writes for an
#: image, a chart or a seal block leads nowhere.
_IMAGE_LINK = re.compile(r"!\[[^\]]*\]\(imgs/[^)]*\)\n*")


@dataclass
class _LayoutBlock:
    """A block of a layout answer with the spotted lines that it takes."""

    box: BBox
    label: str
    group: int
    reading: list[str]  # the rows of a table, or the lines of the content
    table: bool
    spotted: list[Line] = field(default_factory=list)


def build_page(
    layout: dict[str, Any] | None,
    spotting: dict[str, Any] | None,
    width: int,
    height: int,
    lang: str,
) -> BuiltPage:
    """The page of one pass, where None stands for the answer of a request that the mode leaves out.

    With a layout answer, the page holds its blocks in list order, each with the spotted lines
    that lie in it, and the plain text and the markdown are those of the layout answer. A
    spotting answer alone gives one line for each item, ordered by order_page, and no markdown.
    """
    if layout is not None:
        return _blocks_page(layout, _spotting_lines(spotting), width, height, lang)
    page = Page(width=width, height=height, lang=lang, ocr_system=_OCR_SYSTEM)
    page.blocks = [Block(box=line.box, lines=[line]) for line in _spotting_lines(spotting)]
    return BuiltPage(page=page, text=order_page(page))


def _spotting_lines(result: dict[str, Any] | None) -> list[Line]:
    """A line for each item of a spotting answer with more than white space, at its polygon.

    None stands for a mode without a spotting request and gives no line.
    """
    if result is None:
        return []
    pruned = result["prunedResult"]
    # The server empties the items of a page image of one colour, such as an empty page of a
    # PDF, and its JSON writer then leaves the field out.
    if "spotting_res" not in pruned:
        return []
    spotting = pruned["spotting_res"]
    lines: list[Line] = []
    for text, poly in zip(spotting["rec_texts"], spotting["rec_polys"], strict=True):
        if not text.strip():
            continue
        lines.append(_line(text, poly_to_bbox(poly)))
    return lines


def _line(text: str, box: BBox) -> Line:
    """The line of a PaddleOCR-VL text, with its words spread across the box."""
    words = words_from_text(text, box, VL_CONFIDENCE)
    return Line(box=box, confidence=VL_CONFIDENCE, text=text, words=words)


def _blocks_page(
    result: dict[str, Any], spotted: list[Line], width: int, height: int, lang: str
) -> BuiltPage:
    """The blocks of a layout answer in list order, each with the spotted lines that it takes.

    A spotted line goes to the first block of the list that holds its center. A block with text
    and no spotted line takes the lines that its text is estimated to fill. A spotted line in no
    block follows the blocks in a block of its own, and the plain text leaves it out.

    The server writes the whole text of a merged group, a paragraph that goes on in another
    column, into the first block of the group and leaves each other block of the group blank.
    Where no block of the group holds a spotted line, its text is spread over the boxes of the
    group by their areas, and each block takes the estimated lines of its part. Each border
    between two parts lies at the break between two words or two reading lines nearest to its
    share, or at the share itself where no such break lies within _CUT_REACH characters. The
    plain text and the markdown keep the paragraph whole.
    """
    page = Page(width=width, height=height, lang=lang, ocr_system=_OCR_SYSTEM)
    blocks = [_layout_block(block) for block in result["prunedResult"]["parsing_res_list"]]
    stray: list[Line] = []
    for line in spotted:
        cx = (line.box[0] + line.box[2]) / 2
        cy = (line.box[1] + line.box[3]) / 2
        for block in blocks:
            x0, y0, x1, y1 = block.box
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                block.spotted.append(line)
                break
        else:
            stray.append(line)
    texts = ["\n".join(block.reading) for block in blocks if block.reading]
    for block, part in zip(blocks, _block_parts(blocks), strict=True):
        if block.spotted:
            # reading_blocks cuts a run of rows at a gutter between two sides of running
            # text, and so reads a table whose cells hold such text down its columns.
            rows = group_into_lines(block.spotted, bbox_of=lambda line: line.box)
            page.blocks.append(Block(box=block.box, lines=[line for row in rows for line in row]))
        elif part:
            lines = _estimated_lines(block.box, part, table=block.table)
            page.blocks.append(Block(box=block.box, lines=lines))
    for group in reading_blocks(stray, bbox_of=lambda line: line.box):
        page.blocks.extend(Block(box=line.box, lines=[line]) for row in group for line in row)
    markdown = _IMAGE_LINK.sub("", result["markdown"]["text"]).strip()
    return BuiltPage(page=page, text="\n\n".join(texts), markdown=markdown or None)


def _layout_block(block: dict[str, Any]) -> _LayoutBlock:
    x0, y0, x1, y1 = block["block_bbox"]
    label, content = block["block_label"], block["block_content"]
    rows = _table_rows(content) if label == "table" else None
    return _LayoutBlock(
        box=(int(x0), int(y0), int(x1), int(y1)),
        label=label,
        group=block["group_id"],
        reading=_text_lines(content) if rows is None else rows,
        table=rows is not None,
    )


def _block_parts(blocks: list[_LayoutBlock]) -> list[list[str]]:
    """The reading lines that the line estimate of each block takes.

    A block outside a merged group takes its own reading lines. A merged group is a block of the
    label text with text and the blocks that directly follow it, are blank, have the label text
    and carry its group_id, where none of these blocks holds a spotted line. Its text is spread
    over the boxes of the group.
    """
    parts = [block.reading for block in blocks]
    start = 0
    while start < len(blocks):
        end = start + 1
        # The server merges blocks of the label text alone. It counts the number of a group
        # before it drops a figure inside a table and gives a block without a group its index
        # after the drop, so behind such a figure two neighbours of different groups can carry
        # one group_id.
        if blocks[start].label == "text" and blocks[start].reading:
            while (
                end < len(blocks)
                and not blocks[end].reading
                and blocks[end].label == "text"
                and blocks[end].group == blocks[start].group
            ):
                end += 1
        group = blocks[start:end]
        if len(group) > 1 and not any(block.spotted for block in group):
            parts[start:end] = _spread(blocks[start].reading, [block.box for block in group])
        start = end
    return parts


def _spread(reading: list[str], boxes: list[BBox]) -> list[list[str]]:
    """The reading lines of each box of a merged group, cut at the shares of the box areas."""
    # Offsets run over the reading lines with nothing between two lines, so the length of the
    # text is the one that _wrap counts.
    starts = list(itertools.accumulate(map(len, reading[:-1]), initial=0))
    length = sum(map(len, reading))
    breaks = sorted(
        starts[1:]
        + [
            start + space.start()
            for start, line in zip(starts, reading, strict=True)
            for space in re.finditer(r"\s+", line)
        ]
    )
    areas = [max(x1 - x0, 1) * max(y1 - y0, 1) for x0, y0, x1, y1 in boxes]
    total = sum(areas)
    borders = [0]
    for upto in itertools.accumulate(areas[:-1]):
        share = length * upto / total
        near = [offset for offset in breaks if abs(offset - share) <= _CUT_REACH]
        borders.append(min(near, key=lambda offset: abs(offset - share)) if near else round(share))
    borders.append(length)
    parts: list[list[str]] = []
    for begin, end in itertools.pairwise(borders):
        pieces = (
            line[max(begin - start, 0) : max(end - start, 0)].strip()
            for start, line in zip(starts, reading, strict=True)
        )
        parts.append([piece for piece in pieces if piece])
    return parts


def _table_rows(content: str) -> list[str] | None:
    """The text of each row of the HTML table of a table block, or None where it holds no cell.

    The server keeps the answer of the model as the content of a table block when the answer
    holds no table cell, and that content is read as the text of each other block.
    """
    parser = _TableRows()
    parser.feed(content)
    parser.close()
    if not any(parser.rows):
        return None
    rows = (" ".join(cell for cell in map(str.strip, row) if cell) for row in parser.rows)
    return [row for row in rows if row]


def _text_lines(content: str) -> list[str]:
    return [line for line in map(str.strip, content.splitlines()) if line]


class _TableRows(HTMLParser):
    """The text of each cell of an HTML table, row by row."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._in_cell = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            self.rows[-1].append("")
            self._in_cell = True

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th"):
            self._in_cell = False

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self.rows[-1][-1] += data


def _estimated_lines(box: BBox, lines: list[str], *, table: bool) -> list[Line]:
    """The lines of the text layer that the reading lines of a block fill in its box.

    A table row is one line across the box. The lines share the height of the box in equal
    slices.
    """
    x0, y0, x1, y1 = box
    height = max(y1 - y0, 1)
    if table:
        rows = [(line.split(), 1.0) for line in lines]
    else:
        # The rule of _wrap divides by the width and takes a square root, so a box
        # without width or with swapped sides would fail the document.
        rows = _wrap(lines, max(x1 - x0, 1), height)
    estimated: list[Line] = []
    for i, (words, share) in enumerate(rows):
        # Each boundary is computed on its own, so the rounding of one slice does
        # not carry into the next.
        ly0 = y0 + (i * height) // len(rows)
        ly1 = y0 + ((i + 1) * height) // len(rows)
        lx1 = x0 + round((x1 - x0) * share)
        # The renderer of ocrmypdf drops a line that is higher than wide where its text needs
        # more than ten times its width at its height, as an unspaced text that _wrap keeps on
        # one line in a tall box does. A square line can come out a rounding error higher than
        # wide in the points of the renderer, so a line stays a pixel lower than wide.
        line_box = (x0, ly0, lx1, min(ly1, ly0 + lx1 - x0 - 1))
        estimated.append(_line(" ".join(words), line_box))
    return estimated


def _wrap(lines: list[str], width: int, height: int) -> list[tuple[list[str], float]]:
    """Break each reading line into the lines it most likely fills in a box of this shape.

    PaddleOCR-VL returns a paragraph as one reading line with the box of the
    whole block. A text layer line of that shape holds glyphs that are far
    narrower than they are high, and a text extractor then finds no gap
    between the words. Each entry is a line of the text layer: its words and
    the share of the box width that it fills.
    """
    total = sum(len(line) for line in lines)
    # n lines of total / n characters each: a glyph is width * n / total wide,
    # so the lines are n * _LINE_PITCH * (width * n / total) / _GLYPH_WIDTH high.
    fitted = math.sqrt(total * height * _GLYPH_WIDTH / (_LINE_PITCH * width))
    per_line = total / max(fitted, 1.0)
    rows: list[tuple[list[str], float]] = []
    for line in lines:
        words = line.split()
        count = min(len(words), max(1, round(len(line) / per_line)))
        target = len(line) / count
        parts: list[list[str]] = [[]]
        used = 0
        for word in words:
            # A word moves to the next line when more than half of it is past the target.
            if parts[-1] and len(parts) < count and used + len(word) / 2 > target:
                parts.append([])
                used = 0
            parts[-1].append(word)
            used += len(word) + 1
        lengths = [sum(len(word) for word in part) + len(part) - 1 for part in parts]
        longest = max(lengths)
        rows.extend((part, length / longest) for part, length in zip(parts, lengths, strict=True))
    return rows
