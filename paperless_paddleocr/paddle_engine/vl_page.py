"""The page of the text layer from an answer of PaddleOCR-VL.

A layout answer gives the text and the box of each block of the page, and no line or word
geometry. A spotting answer gives the text and the box of each line. In the mode ``combined`` the
spotting answer gives the places of the lines and the layout answer their words: the text of a
block is split over the spotted lines that lie in the block, each line with the part that its
spotted text matches. A spotted line without layout text is left out. A block with text and no
spotted line takes the lines that its text is estimated to fill, from the length of the text and
the shape of the box. The words of each line are spread across the box of the line.

The server joins a paragraph that goes on in another column into a merged group: the first block
of the group holds the whole text, and each other block of the group is blank. In ``combined``
the text of such a group is split over the spotted lines of all its blocks. Where none of the
blocks holds a spotted line, the text is spread over the boxes of the blocks by their areas. The
plain text and the markdown keep the paragraph whole.
"""

from __future__ import annotations

import difflib
import itertools
import math
import re
import unicodedata
from collections.abc import Iterator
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
from paperless_paddleocr.paddle_engine.layout import group_into_lines

#: PaddleOCR-VL returns no confidence for a word, and the text layer needs an ``x_wconf``.
VL_CONFIDENCE = 95

_OCR_SYSTEM = "PaddleOCR-VL via paperless-paddleocr"

#: A glyph is about half as wide as its font size, and the next line starts
#: about 1.2 font sizes lower. The two give the number of lines that a text
#: of a known length fills in a box of a known shape.
_GLYPH_WIDTH = 0.5
_LINE_PITCH = 1.2

#: A border between two parts of a text, for two boxes of a merged group or for two spotted
#: lines, moves to a break within this many characters. A cut inside a word costs a search hit in
#: a PDF viewer, and a text without spaces, such as Chinese, has no break near most borders, so a
#: border there stays where it is.
_CUT_REACH = 16

#: The request asks for no image, so the link that the server writes for an
#: image, a chart or a seal block leads nowhere.
_IMAGE_LINK = re.compile(r"!\[[^\]]*\]\(imgs/[^)]*\)\n*")

#: The text and the box of a line of a spotting answer.
_Spotted = tuple[str, BBox]


@dataclass
class _LayoutBlock:
    """A block of a layout answer with the spotted lines that it takes."""

    box: BBox
    label: str
    group: int
    reading: list[str]  # the rows of a table, or the lines of the content
    table: bool
    spotted: list[_Spotted] = field(default_factory=list)


def build_page(
    layout: dict[str, Any] | None,
    spotting: dict[str, Any] | None,
    width: int,
    height: int,
    lang: str,
) -> BuiltPage:
    """The page of one pass, where None stands for the answer of a request that the mode leaves out.

    With a layout answer, the page holds its blocks in list order, the words of each on the
    places of the spotted lines that lie in it, and the plain text and the markdown are those of
    the layout answer. A spotting answer alone gives one line for each item, ordered by
    order_page, and no markdown.
    """
    if layout is not None:
        return _blocks_page(layout, _spotted_lines(spotting), width, height, lang)
    page = Page(width=width, height=height, lang=lang, ocr_system=_OCR_SYSTEM)
    page.blocks = [
        Block(box=box, lines=[_line(text, box)]) for text, box in _spotted_lines(spotting)
    ]
    return BuiltPage(page=page, text=order_page(page))


def _spotted_lines(result: dict[str, Any] | None) -> list[_Spotted]:
    """The text and the box of each item of a spotting answer with more than white space.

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
    return [
        (text, poly_to_bbox(poly))
        for text, poly in zip(spotting["rec_texts"], spotting["rec_polys"], strict=True)
        if text.strip()
    ]


def _line(text: str, box: BBox) -> Line:
    """The line of a PaddleOCR-VL text, with its words spread across the box."""
    words = words_from_text(text, box, VL_CONFIDENCE)
    return Line(box=box, confidence=VL_CONFIDENCE, text=text, words=words)


def _blocks_page(
    result: dict[str, Any], spotted: list[_Spotted], width: int, height: int, lang: str
) -> BuiltPage:
    """The blocks of a layout answer in list order, each with the lines that _group_lines gives it.

    A spotted line goes to the first block of the list that holds its center, and one that no
    block holds is left out. A block without a line is left out of the page as well. The plain
    text holds the text of each block, and a paragraph that the server joined into a merged group
    stays whole there and in the markdown.
    """
    page = Page(width=width, height=height, lang=lang, ocr_system=_OCR_SYSTEM)
    blocks = [_layout_block(block) for block in result["prunedResult"]["parsing_res_list"]]
    for text, box in spotted:
        cx = (box[0] + box[2]) / 2
        cy = (box[1] + box[3]) / 2
        for block in blocks:
            x0, y0, x1, y1 = block.box
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                block.spotted.append((text, box))
                break
    for group in _merged_groups(blocks):
        for block, lines in zip(group, _group_lines(group), strict=True):
            if lines:
                page.blocks.append(Block(box=block.box, lines=lines))
    texts = ["\n".join(block.reading) for block in blocks if block.reading]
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


def _merged_groups(blocks: list[_LayoutBlock]) -> Iterator[list[_LayoutBlock]]:
    """The blocks in list order, a merged group together and each other block alone.

    A merged group is a block of the label text with text and the blocks that directly follow it,
    are blank, have the label text and carry its group_id. The server writes the whole text of
    the group into its first block.
    """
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
        yield blocks[start:end]
        start = end


def _group_lines(group: list[_LayoutBlock]) -> list[list[Line]]:
    """The lines of each block of a group that _merged_groups gives.

    The text of the group is split over the spotted lines of all its blocks, in the order of the
    blocks, and a spotted line whose part is empty gives no line. A table block with a spotted
    line keeps the words of the spotting answer. A group without a spotted line takes estimated
    lines, those of a merged group from the part of the text that _spread gives each block.
    """
    first = group[0]
    # reading_blocks cuts a run of rows at a gutter between two sides of running text, and so
    # reads a table whose cells hold such text down its columns.
    spotted = [
        list(itertools.chain(*group_into_lines(block.spotted, bbox_of=lambda line: line[1])))
        for block in group
    ]
    if not any(spotted):
        merged = len(group) > 1
        parts = (
            _spread(first.reading, [block.box for block in group]) if merged else [first.reading]
        )
        return [
            _estimated_lines(block.box, part, table=block.table)
            for block, part in zip(group, parts, strict=True)
        ]
    if first.table:
        return [[_line(text, box) for text, box in spotted[0]]]
    seen = [text for lines in spotted for text, _ in lines]
    split = iter(_split(" ".join(first.reading), seen))
    return [
        [_placed_line(part, line) for line in lines if (part := next(split))] for lines in spotted
    ]


def _split(text: str, spotted: list[str]) -> list[str]:
    """The part of the text for each of the spotted texts, cut where the two match.

    The parts hold the whole text once, in its order. The match fixes the border between two
    parts where the last matched character of the text before it and the first one behind it are
    neighbours or have white space alone between them. Each other border lies halfway between
    those two characters and moves to the nearest break within _CUT_REACH characters, but not
    past a fixed border. A break is a run of white space or the place behind a hyphen between two
    word characters, since the layout answer joins a word broken at the end of a line with its
    hyphen.
    """
    joined = "".join(spotted)
    # From 200 characters on, the default of autojunk leaves out of the match each character that
    # stands for more than one percent of the text, which is each common letter.
    matcher = difflib.SequenceMatcher(None, _folded(joined), _folded(text), autojunk=False)
    place = {
        match.a + i: match.b + i
        for match in matcher.get_matching_blocks()
        for i in range(match.size)
    }
    breaks = [found.start() for found in re.finditer(r"\s+|(?<=\w-)(?=\w)", text)]
    shares: list[float] = []
    fixed = [0, len(text)]
    for end in itertools.accumulate(map(len, spotted[:-1])):
        before = next((place[i] + 1 for i in range(end - 1, -1, -1) if i in place), 0)
        after = next((place[i] for i in range(end, len(joined)) if i in place), len(text))
        if text[before:after].strip():
            shares.append((before + after) / 2)
        else:
            # A break in reach would move this border off the end of its line, and a short line
            # would lose its text.
            shares.append(before)
            fixed.append(before)
    borders = [0]
    for share in shares:
        low = max(border for border in fixed if border <= share)
        high = min(border for border in fixed if border >= share)
        borders.append(_border(share, [offset for offset in breaks if low <= offset <= high]))
    borders.append(len(text))
    return [text[begin:end].strip() for begin, end in itertools.pairwise(borders)]


def _folded(text: str) -> str:
    """The text without case and accents, one character for each, so that the offsets stay."""
    return "".join(unicodedata.normalize("NFD", char)[0].casefold()[0] for char in text)


def _border(share: float, breaks: list[int]) -> int:
    """The break nearest to the share, or the share where none lies within _CUT_REACH characters."""
    near = [offset for offset in breaks if abs(offset - share) <= _CUT_REACH]
    return min(near, key=lambda offset: abs(offset - share)) if near else round(share)


def _placed_line(text: str, spotted: _Spotted) -> Line:
    """The line of a layout text on the place of a spotted line."""
    seen, box = spotted
    return _line(text, _low_box(box) if len(text) > len(seen) else box)


def _low_box(box: BBox) -> BBox:
    """The box, with its height cut to a pixel less than its width."""
    # The renderer of ocrmypdf drops a line that is higher than wide where its text needs more
    # than ten times its width at its height, as a paragraph on the box of one digit does, or an
    # unspaced text that _wrap keeps on one line in a tall box. A square line can come out a
    # rounding error higher than wide in the points of the renderer, so a line stays a pixel
    # lower than wide.
    x0, y0, x1, y1 = box
    return (x0, y0, x1, min(y1, y0 + x1 - x0 - 1))


def _spread(reading: list[str], boxes: list[BBox]) -> list[list[str]]:
    """The reading lines of each box of a merged group, cut at the shares of the box areas.

    Each border between two boxes lies at the break between two words or two reading lines
    nearest to its share, or at the share itself where no such break lies within _CUT_REACH
    characters.
    """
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
        borders.append(_border(length * upto / total, breaks))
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
        estimated.append(_line(" ".join(words), _low_box((x0, ly0, lx1, ly1))))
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
