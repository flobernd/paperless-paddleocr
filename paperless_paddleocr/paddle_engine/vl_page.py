"""The page of the text layer from an answer of PaddleOCR-VL.

A layout answer gives the text and the box of each block of the page, and no line or word
geometry. A spotting answer gives the text and the box of each line. In the mode ``combined`` the
spotting answer gives the places of the lines and the layout answer their words: the text of a
block is split over the spotted lines that lie in the block, each line with the part that its
spotted text matches. The text of a table is split cell by cell. A spotted line without layout
text is left out. A block with text and no spotted line takes the lines that its text is
estimated to fill, from the length of the text and the shape of the box. The words of each line
are spread across the box of the line.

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
from collections.abc import Iterable
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any

from paperless_paddleocr.paddle_engine.geometry import BBox, numbers_to_bbox, poly_to_bbox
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

#: A border between two boxes of a merged group, or one between two spotted lines that the match
#: leaves open, moves to a break within this many characters. A cut inside a word costs a search
#: hit in a PDF viewer, and a text without spaces, such as Chinese, has no break near most
#: borders, so a border there stays where it is.
_CUT_REACH = 16

#: The request asks for no image, so the link that the server writes for an
#: image, a chart or a seal block leads nowhere.
_IMAGE_LINK = re.compile(r"!\[[^\]]*\]\(imgs/[^)]*\)\n*")

#: The text and the box of a line of a spotting answer.
_Spotted = tuple[str, BBox]

#: The cell of each spotted line of a printed row of a table, or None for a line without one.
_Cells = list[int | None]


@dataclass
class _LayoutBlock:
    """A block of a layout answer with the spotted lines that it takes."""

    box: BBox
    group: int | None  # the group_id of a block of the label text, None in another block
    reading: list[str]  # the rows of a table, or the lines of the content
    rows: list[list[str]]  # the cells of each row of a table, none in another block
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
    label, content, group = block["block_label"], block["block_content"], block["group_id"]
    rows = _table_rows(content) if label == "table" else None
    return _LayoutBlock(
        box=numbers_to_bbox(block["block_bbox"]),
        # The server merges blocks of the label text alone.
        group=group if label == "text" else None,
        reading=_stripped(content.splitlines())
        if rows is None
        else [" ".join(row) for row in rows],
        rows=rows or [],
    )


def _merged_groups(blocks: list[_LayoutBlock]) -> list[list[_LayoutBlock]]:
    """The blocks in list order, a merged group together and each other block alone.

    A merged group is a block of the label text with text and the blocks that directly follow it,
    are blank, have the label text and carry its group_id. The server writes the whole text of
    the group into its first block.
    """
    groups: list[list[_LayoutBlock]] = []
    for block in blocks:
        first = groups[-1][0] if groups else block
        # The server counts the number of a group before it drops a figure inside a table and
        # gives a block without a group its index after the drop, so behind such a figure two
        # neighbours of different groups can carry one group_id.
        if (
            first.reading
            and not block.reading
            and first.group is not None
            and first.group == block.group
        ):
            groups[-1].append(block)
        else:
            groups.append([block])
    return groups


def _group_lines(group: list[_LayoutBlock]) -> list[list[Line]]:
    """The lines of each block of a group that _merged_groups gives.

    The text of the group is split over the spotted lines of all its blocks, in the order of the
    blocks, and a spotted line whose part is empty gives no line. A table block with a spotted
    line takes the lines of _table_lines. A group without a spotted line takes estimated lines,
    those of each block from the part of the text that _spread gives it.
    """
    first = group[0]
    # reading_blocks cuts a run of rows at a gutter between two sides of running text, and so
    # reads a table whose cells hold such text down its columns.
    printed = [group_into_lines(block.spotted, bbox_of=lambda line: line[1]) for block in group]
    spotted = [list(itertools.chain(*rows)) for rows in printed]
    if not any(spotted):
        parts = _spread(first.reading, [block.box for block in group])
        return [
            _estimated_lines(block.box, part, table=bool(block.rows))
            for block, part in zip(group, parts, strict=True)
        ]
    if first.rows:
        return [_table_lines(printed[0], first.rows)]
    seen = [text for lines in spotted for text, _ in lines]
    split = iter(_split(" ".join(first.reading), seen))
    return [
        [_placed_line(part, line) for line in lines if (part := next(split))] for lines in spotted
    ]


def _table_lines(printed: list[list[_Spotted]], table: list[list[str]]) -> list[Line]:
    """The lines of a table from its printed rows of spotted lines and the cells of its rows.

    The text of a cell is split over the spotted lines that _place_rows gives it, and the lines
    stand cell by cell. The text of a cell without a line goes whole behind the text of the last
    cell before it that has one, or in front of the first such cell where none comes before it.
    A spotted line without a cell gives no line.
    """
    places = _place_rows(
        [[_letters(seen) for seen, _ in lines] for lines in printed],
        [[_letters(text) for text in contents] for contents in table],
    )
    held: dict[tuple[int, int], list[_Spotted]] = {}
    for spotted, (row, cells) in zip(printed, places, strict=True):
        for line, cell in zip(spotted, cells, strict=True):
            if cell is not None:
                held.setdefault((row, cell), []).append(line)
    ahead: list[str] = []
    texts: list[str] = []
    taken: list[_Spotted] = []
    for row, contents in enumerate(table):
        for cell, text in enumerate(contents):
            lines = held.get((row, cell), [])
            if lines:
                texts += _split(text, [seen for seen, _ in lines])
                taken += lines
            elif texts:
                texts[-1] += f" {text}"
            else:
                ahead.append(text)
    texts[0] = " ".join([*ahead, texts[0]])
    return [
        _placed_line(text.strip(), line) for text, line in zip(texts, taken, strict=True) if text
    ]


def _place_rows(printed: list[list[str]], table: list[list[str]]) -> list[tuple[int, _Cells]]:
    """The table row of each printed row and the cells of its lines, from the letters of both.

    The printed rows keep their order, and several of them stand on one table row where a cell
    wraps. The choice with the most shared characters wins, and of those with the same count the
    one with the most table rows, since two equal rows would otherwise share the first. Where that
    count is equal too, the one that puts lines on the most cells wins, since the first line of a
    wrapped row would otherwise stay on a row above that holds its text. Where the three counts are
    equal, a printed row stays on the table row of the one above it.
    """
    # A table row takes a run of printed rows, or an empty run where its lines are missing. A cell
    # with several lines counts once in its run, so the counts of the runs add up.
    # best[p] holds the printed rows from p on, on the table rows below the current one: their
    # shared characters, the counts of their table rows and of the cells that take a line, and the
    # end of their first run. Below the last table row a printed row has no place.
    best: list[tuple[float, int, int, int]] = [(-math.inf, 0, 0, 0)] * len(printed) + [(0, 0, 0, 0)]
    places: list[list[tuple[int, _Cells]]] = [[]] * len(best)
    for t in reversed(range(len(table))):
        here = [_place_lines(lines, table[t]) for lines in printed]
        # The starts rise, so that best[end] still holds the table rows below this one alone.
        for start in range(len(printed)):
            runs = [(*best[start][:3], start)]
            shared = 0
            taken: set[int] = set()
            for end, (more, cells) in enumerate(here[start:], start + 1):
                shared += more
                taken.update(cell for cell in cells if cell is not None)
                behind = best[end]
                runs.append((shared + behind[0], 1 + behind[1], len(taken) + behind[2], end))
            # On equal counts the end decides, so the longest run wins.
            best[start] = max(runs)
            end = best[start][3]
            places[start] = [(t, cells) for _, cells in here[start:end]] + places[end]
    return places[0]


def _place_lines(lines: list[str], cells: list[str]) -> tuple[int, _Cells]:
    """The characters that the lines of a printed row share with their cells, and those cells.

    The lines take the cells from left to right, one on a cell, so that they share the most
    characters. A line can stay without a cell, as where the row has more lines than cells. Of
    two choices with the same count, the one that puts a line on a cell wins.
    """
    # best[c] holds the lines behind the current one on the cells from c on.
    best: list[tuple[int, _Cells]] = [(0, [])] * (len(cells) + 1)
    for line in reversed(lines):
        behind, best = best, [(best[-1][0], [None, *best[-1][1]])]
        for c in reversed(range(len(cells))):
            here = (_shared(line, cells[c]) + behind[c + 1][0], [c, *behind[c + 1][1]])
            without = (behind[c][0], [None, *behind[c][1]])
            best.insert(0, max(here, best[0], without, key=lambda choice: choice[0]))
    return best[0]


def _shared(line: str, cell: str) -> int:
    """The count of characters in the runs that the letters of a line and of a cell share.

    A run of one character counts only where one of the two has fewer than three, because longer
    texts share single letters by chance.
    """
    least = 1 if min(len(line), len(cell)) < 3 else 2
    # The match takes longer than this search, and most pairs of a table share no such run.
    if not any(line[i : i + least] in cell for i in range(len(line) - least + 1)):
        return 0
    return sum(match.size for match in _matches(line, cell) if match.size >= least)


def _matches(a: str, b: str) -> list[difflib.Match]:
    """The matching runs of both texts, in the order of the texts."""
    # From 200 characters of b on, the default of autojunk leaves out of the match each character
    # that stands for more than one percent of b, which is each common letter.
    return difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()


def _letters(text: str) -> str:
    """The letters and digits of the text, without case and accents."""
    return re.sub(r"[\W_]", "", _folded(text))


def _split(text: str, spotted: list[str]) -> list[str]:
    """The part of the text for each of the spotted texts, cut where the two match.

    The parts hold the whole text once, in its order. The match fixes the border between two
    parts where the last matched character of the text before it and the first one behind it are
    neighbours or have white space alone between them. Each other border lies halfway between
    those two characters and moves to the nearest break within _CUT_REACH characters, but not to a
    fixed border or past one. A break is a run of white space or the place behind a hyphen between
    two word characters, since the layout answer joins a word broken at the end of a line with its
    hyphen.
    """
    # In most scripts the layout text holds a space between two lines. Joined with nothing, the lines
    # 1 and 11 read as 111, and the match takes their first two digits for the 11 of the text.
    joined = " ".join(spotted)
    place = {
        match.a + i: match.b + i
        for match in _matches(_folded(joined), _folded(text))
        for i in range(match.size)
    }
    breaks = [found.start() for found in re.finditer(r"\s+|(?<=\w-)(?=\w)", text)]
    shares: list[float] = []
    fixed = [0, len(text)]
    for start in itertools.accumulate(len(line) + 1 for line in spotted[:-1]):
        # The space of the join in front of the line that starts here belongs to neither line.
        before = next((place[i] + 1 for i in range(start - 2, -1, -1) if i in place), 0)
        after = next((place[i] for i in range(start, len(joined)) if i in place), len(text))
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
        # On the fixed border itself, an open one would leave the line between them without text.
        borders.append(_border(share, [offset for offset in breaks if low < offset < high]))
    borders.append(len(text))
    return [text[begin:end].strip() for begin, end in itertools.pairwise(borders)]


def _folded(text: str) -> str:
    """The text without case and accents, one character for each, so that the offsets stay."""
    return "".join(_unaccented(char).casefold()[0] for char in text)


def _unaccented(char: str) -> str:
    """The character without its accents, which are the combining marks of its decomposed form."""
    decomposed = unicodedata.normalize("NFD", char)
    # A Hangul syllable decomposes into its letters, and different syllables share the first one.
    accents_alone = all(unicodedata.category(other).startswith("M") for other in decomposed[1:])
    return decomposed[0] if accents_alone else char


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
    """The reading lines of each box of a group, cut at the shares of the box areas.

    Each border between two boxes lies at the break between two words or two reading lines
    nearest to its share, or at the share itself where no such break lies within _CUT_REACH
    characters.
    """
    # Offsets run over the reading lines with nothing between two lines, so the length of the
    # text is the one that _wrap counts.
    *starts, length = itertools.accumulate(map(len, reading), initial=0)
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
            line[max(begin - start, 0) : max(end - start, 0)]
            for start, line in zip(starts, reading, strict=True)
        )
        parts.append(_stripped(pieces))
    return parts


def _table_rows(content: str) -> list[list[str]] | None:
    """The cells with text of each row of the HTML table of a table block, or None without a cell.

    The server keeps the answer of the model as the content of a table block when the answer
    holds no table cell, and that content is read as the text of each other block.
    """
    parser = _TableRows()
    parser.feed(content)
    parser.close()
    if not any(parser.rows):
        return None
    return [row for row in map(_stripped, parser.rows) if row]


def _stripped(texts: Iterable[str]) -> list[str]:
    """The texts without the white space around them, those of white space alone left out."""
    return [text for text in map(str.strip, texts) if text]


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
    # The rule of _wrap divides by the width and takes a square root, so a box
    # without width or with swapped sides would fail the document.
    rows = [(line, 1.0) for line in lines] if table else _wrap(lines, max(x1 - x0, 1), height)
    estimated: list[Line] = []
    for i, (text, share) in enumerate(rows):
        # Each boundary is computed on its own, so the rounding of one slice does
        # not carry into the next.
        ly0 = y0 + (i * height) // len(rows)
        ly1 = y0 + ((i + 1) * height) // len(rows)
        lx1 = x0 + round((x1 - x0) * share)
        estimated.append(_line(text, _low_box((x0, ly0, lx1, ly1))))
    return estimated


def _wrap(lines: list[str], width: int, height: int) -> list[tuple[str, float]]:
    """Break each reading line into the lines it most likely fills in a box of this shape.

    PaddleOCR-VL returns a paragraph as one reading line with the box of the
    whole block. A text layer line of that shape holds glyphs that are far
    narrower than they are high, and a text extractor then finds no gap
    between the words. Each entry is a line of the text layer: its text and
    the share of the box width that it fills.
    """
    total = sum(len(line) for line in lines)
    # n lines of total / n characters each: a glyph is width * n / total wide,
    # so the lines are n * _LINE_PITCH * (width * n / total) / _GLYPH_WIDTH high.
    fitted = math.sqrt(total * height * _GLYPH_WIDTH / (_LINE_PITCH * width))
    per_line = total / max(fitted, 1.0)
    rows: list[tuple[str, float]] = []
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
        texts = [" ".join(part) for part in parts]
        longest = max(map(len, texts))
        rows.extend((text, len(text) / longest) for text in texts)
    return rows
