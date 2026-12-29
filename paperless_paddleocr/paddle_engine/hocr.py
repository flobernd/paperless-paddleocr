"""Typed OCR document model and hOCR / sidecar serialisation.

The page builders (:mod:`ocr_page`, :mod:`vl_page` and the multi-language
merge in :mod:`merge`) populate a :class:`Page` and hand it here, and this
module is the single place that knows the hOCR wire format. The output is
plain hOCR/XHTML so ocrmypdf's ``HocrParser`` can render the invisible text
layer.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

from paperless_paddleocr.paddle_engine.geometry import BBox, estimate_word_boxes
from paperless_paddleocr.paddle_engine.layout import fit_baseline, reading_blocks

_XML_INVALID_RE = re.compile(r"[^\x09\x0a\x0d\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")

#: The part of the height of a line box below the baseline: the descent of Noto Sans Regular over
#: the sum of its ascent and its descent, 1069 and 293 of 1000 units. The renderer of ocrmypdf
#: 17.12.1 raises the text of a line without a baseline by the same share.
_DESCENT_SHARE = 293 / 1362


@dataclass(frozen=True)
class Word:
    """One recognised word and its pixel box."""

    text: str
    box: BBox
    confidence: int  # 0–100, serialised as x_wconf


@dataclass
class Line:
    """A reading line: its box, its words, and its fitted baseline.

    ``text`` is the canonical recognised text for the sidecar. It is kept
    separate from ``words`` because some engines return an authoritative
    line transcription whose spacing differs from a naive word join.

    ``baseline`` is ``(slope, constant)`` in hOCR-relative form: ``slope``
    is the baseline gradient and ``constant`` is its y at the line box's
    left edge, measured down from the line box bottom. The default
    ``(0.0, 0.0)`` is a flat baseline on the box bottom. The box holds the
    descenders of the text, so :func:`render_hocr` writes the baseline
    higher by their share of the height that the box has without the rise
    of the slope.
    """

    box: BBox
    text: str
    words: list[Word] = field(default_factory=list)
    baseline: tuple[float, float] = (0.0, 0.0)


@dataclass
class Block:
    """Lines that the hOCR groups as one paragraph.

    A builder without layout regions gives each line a block of its own.
    """

    box: BBox
    lines: list[Line] = field(default_factory=list)


@dataclass
class Page:
    """A single OCR'd page, ready to serialise."""

    width: int
    height: int
    lang: str  # code of the language setting, such as deu, by which ocrmypdf picks the font
    blocks: list[Block] = field(default_factory=list)


@dataclass
class BuiltPage:
    """A page of the text layer, its plain text and, from a layout answer, its markdown."""

    page: Page
    text: str
    markdown: str | None = None


def words_from_text(text: str, box: BBox, confidence: int) -> list[Word]:
    """Words of ``text`` spread across ``box`` for a line without usable word boxes.

    The list stands from left to right, so a text that runs from the right has its first word at
    the right edge of ``box`` and at the end of the list. ocrmypdf before 17.14 writes the space
    behind a word only where the next word of the list starts to the right of it.
    """
    tokens = text.split()
    if _runs_from_the_right(text):
        tokens.reverse()
    return [
        Word(tok, b, confidence)
        for tok, b in zip(tokens, estimate_word_boxes(tokens, box), strict=False)
    ]


def _runs_from_the_right(text: str) -> bool:
    """Whether the first character of ``text`` with a strong direction runs from right to left."""
    directions = map(unicodedata.bidirectional, text)
    return next((kind for kind in directions if kind in ("L", "R", "AL")), "L") != "L"


def words_baseline(words: Sequence[Word], box: BBox) -> tuple[float, float]:
    """The line fitted to the bottom centres of the word boxes, in the form of ``Line.baseline``.

    No words give a flat baseline on the box bottom.
    """
    if not words:
        return 0.0, 0.0
    slope, intercept = fit_baseline([((w.box[0] + w.box[2]) / 2, w.box[3]) for w in words])
    return slope, slope * box[0] + intercept - box[3]


def clean_text(text: str) -> str:
    """Remove the code points XML 1.0 forbids, lone surrogates included.

    ocrmypdf parses the hOCR with ElementTree, which rejects a document
    containing one, and a lone surrogate cannot be encoded as UTF-8.
    """
    return _XML_INVALID_RE.sub("", text)


def clamp_box(box: BBox, width: int, height: int) -> BBox:
    """Clamp ``box`` to a ``width`` by ``height`` page, keeping at least one pixel.

    An estimated word box can come out zero-width, and an engine can
    report a box that is inverted or past the page edge. ocrmypdf drops
    a line whose box has a negative coordinate or is inverted, and does
    not render a line of zero height.
    """
    x0 = min(max(box[0], 0), width - 1)
    y0 = min(max(box[1], 0), height - 1)
    x1 = min(width, max(box[2], x0 + 1))
    y1 = min(height, max(box[3], y0 + 1))
    return (x0, y0, x1, y1)


def _attr(value: str) -> str:
    return escape(value, {'"': "&quot;"})


def _format_bbox(box: BBox) -> str:
    x0, y0, x1, y1 = box
    return f"bbox {x0} {y0} {x1} {y1}"


def _bbox(box: BBox, page: Page) -> str:
    return _format_bbox(clamp_box(box, page.width, page.height))


def _baseline(line: Line, left: int, bottom: int) -> str:
    slope, constant = line.baseline
    # The box of a line holds the descenders of its text, and each builder puts or fits the
    # baseline on the bottom of the box. The box of a sloped line holds the rise of the slope too,
    # which is no part of the height of the text.
    rise = abs(slope) * (line.box[2] - line.box[0])
    constant -= _DESCENT_SHARE * (line.box[3] - line.box[1] - rise)
    # hOCR places the baseline relative to the bottom-left corner of the written
    # bbox, so the constant is shifted to the clamped box to keep the baseline in place.
    constant += (line.box[3] - bottom) + slope * (left - line.box[0])
    return f"baseline {slope:.6f} {constant:.0f}"


def render_hocr(page: Page) -> str:
    """Serialise a :class:`Page` to an hOCR/XHTML string.

    The language is the code of the language setting as the page holds it,
    the code that the hOCR of Tesseract carries, because ocrmypdf selects the
    font of the text layer by that code. It is attribute-escaped, so no code
    of the setting can break out of ``lang="…"``.
    """
    lang = _attr(page.lang)
    out: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Transitional//EN"',
        '    "http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd">',
        '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en" lang="en">',
        "<head>",
        "<title></title>",
        '<meta http-equiv="content-type" content="text/html; charset=utf-8" />',
        '<meta name="ocr-system" content="paperless-paddleocr" />',
        '<meta name="ocr-capabilities" content="ocr_page ocr_carea ocr_par ocr_line ocrx_word" />',
        "</head>",
        "<body>",
        '<div class="ocr_page" id="page_1" '
        f'title="{_format_bbox((0, 0, page.width, page.height))}">',
    ]

    word_no = 0
    line_no = 0
    for block_no, block in enumerate(page.blocks, start=1):
        block_bbox = _bbox(block.box, page)
        out.append(f'<div class="ocr_carea" id="carea_{block_no}" title="{block_bbox}">')
        out.append(f'<p class="ocr_par" id="par_{block_no}" lang="{lang}" title="{block_bbox}">')
        for line in block.lines:
            line_no += 1
            x0, y0, x1, y1 = clamp_box(line.box, page.width, page.height)
            out.append(
                f'<span class="ocr_line" id="line_{line_no}" '
                f'title="{_format_bbox((x0, y0, x1, y1))}; {_baseline(line, x0, y1)}">',
            )
            last = len(line.words) - 1
            for i, word in enumerate(line.words):
                word_no += 1
                out.append(
                    f'<span class="ocrx_word" id="word_{word_no}" '
                    f'title="{_bbox(word.box, page)}; x_wconf {word.confidence}">'
                    f"{escape(clean_text(word.text))}</span>",
                )
                if i < last:
                    out.append(" ")
            out.append("</span>")
        out.append("</p>")
        out.append("</div>")

    out.extend(["</div>", "</body>", "</html>"])
    return "\n".join(out)


def plain_text(blocks: Iterable[Iterable[str]]) -> str:
    """The plain text of a page from the lines of each of its blocks.

    The blank line between two blocks gives paperless-ngx paragraphs.
    """
    return "\n\n".join("\n".join(lines) for lines in blocks)


def order_page(page: Page) -> str:
    """Reorder page.blocks in banded reading order and return the sidecar text.

    Line.text stays authoritative for the sidecar because engines may space
    a line differently from a naive word join (CJK has no inter-word
    spaces). The hOCR is reordered too so the text layer and the sidecar
    agree on reading order.
    """
    grouped = reading_blocks(page.blocks, bbox_of=lambda b: b.box)
    ordered = [blk for group in grouped for row in group for blk in row]
    page.blocks = ordered
    return plain_text(
        [line.text for row in group for blk in row for line in blk.lines if line.text]
        for group in grouped
    )


def write_document(page: Page, hocr_path: Path, text_path: Path, *, sidecar: str) -> None:
    """Write the hOCR document and its reading-ordered ``sidecar`` text to disk."""
    hocr_path.write_text(render_hocr(page), encoding="utf-8")
    text_path.write_text(clean_text(sidecar), encoding="utf-8")
