"""The page of the text layer from an answer of PaddleOCR-VL.

A layout answer gives the text and the box of each block of the page, and no line or word
geometry. The lines of a block are estimated from the length of its text and the shape of its
box, and the words of each line are spread across the line.
"""

from __future__ import annotations

import math
import re
from html.parser import HTMLParser
from typing import Any

from paperless_paddleocr.paddle_engine.geometry import BBox
from paperless_paddleocr.paddle_engine.hocr import Block, BuiltPage, Line, Page, words_from_text

#: PaddleOCR-VL returns no confidence for a word, and the text layer needs an ``x_wconf``.
VL_CONFIDENCE = 95

_OCR_SYSTEM = "PaddleOCR-VL via paperless-paddleocr"

#: A glyph is about half as wide as its font size, and the next line starts
#: about 1.2 font sizes lower. The two give the number of lines that a text
#: of a known length fills in a box of a known shape.
_GLYPH_WIDTH = 0.5
_LINE_PITCH = 1.2

#: The request asks for no image, so the link that the server writes for an
#: image, a chart or a seal block leads nowhere.
_IMAGE_LINK = re.compile(r"!\[[^\]]*\]\(imgs/[^)]*\)\n*")


def layout_page(result: dict[str, Any], width: int, height: int, lang: str) -> BuiltPage:
    """The page of a layout answer: blocks in list order, estimated lines, its plain text and markdown."""
    page = Page(width=width, height=height, lang=lang, ocr_system=_OCR_SYSTEM)
    texts: list[str] = []
    for block in result["prunedResult"]["parsing_res_list"]:
        table = block["block_label"] == "table"
        lines = _reading_lines(block["block_content"], table=table)
        if not lines:
            continue
        x0, y0, x1, y1 = block["block_bbox"]
        box = (int(x0), int(y0), int(x1), int(y1))
        page.blocks.append(Block(box=box, lines=_estimated_lines(box, lines, table=table)))
        texts.append("\n".join(lines))
    markdown = _IMAGE_LINK.sub("", result["markdown"]["text"]).strip()
    return BuiltPage(page=page, text="\n\n".join(texts), markdown=markdown or None)


def _reading_lines(content: str, *, table: bool) -> list[str]:
    if table:
        parser = _TableRows()
        parser.feed(content)
        parser.close()
        rows = (" ".join(cell for cell in map(str.strip, row) if cell) for row in parser.rows)
    else:
        rows = (line.strip() for line in content.splitlines())
    return [row for row in rows if row]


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
        line_box = (x0, ly0, x0 + round((x1 - x0) * share), ly1)
        text = " ".join(words)
        estimated.append(
            Line(
                box=line_box,
                confidence=VL_CONFIDENCE,
                text=text,
                words=words_from_text(text, line_box, VL_CONFIDENCE),
            )
        )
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
