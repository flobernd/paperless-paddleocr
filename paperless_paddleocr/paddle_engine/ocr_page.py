"""The page of the text layer from an answer of the PaddleOCR OCR pipeline.

The answer holds the coordinates of the image that the client sent, so its boxes reach the
page unscaled.
"""

from __future__ import annotations

from typing import Any

from paperless_paddleocr.paddle_engine.geometry import BBox, poly_to_bbox, union_boxes
from paperless_paddleocr.paddle_engine.hocr import (
    Block,
    BuiltPage,
    Line,
    Page,
    Word,
    order_page,
    words_baseline,
    words_from_text,
)

OCR_SYSTEM = "PaddleOCR via paperless-paddleocr"


def build_page(pruned: dict[str, Any], width: int, height: int, lang: str) -> BuiltPage:
    """The page of an answer of the OCR pipeline, ordered, with its plain text."""
    page = Page(width=width, height=height, lang=lang, ocr_system=OCR_SYSTEM)
    token_lines = pruned.get("text_word", [])
    token_boxes = pruned.get("text_word_boxes", [])
    lines = zip(pruned["rec_texts"], pruned["rec_scores"], pruned["rec_polys"], strict=True)
    for idx, (text, score, poly) in enumerate(lines):
        if not text:
            continue
        box = poly_to_bbox(poly)
        confidence = int(score * 100)
        tokens = token_lines[idx] if idx < len(token_lines) else []
        boxes = token_boxes[idx] if idx < len(token_boxes) else []
        # An Arabic recognition model gives the text of a line in reading order and its tokens
        # with the letters of each word reversed, so no search finds the words of such tokens.
        if boxes and "".join(tokens) == text:
            words = [
                Word(word, word_box, confidence) for word, word_box in _token_words(tokens, boxes)
            ]
        else:
            words = words_from_text(text, box, confidence)
        line = Line(
            box=box,
            confidence=confidence,
            text=text,
            words=words,
            baseline=words_baseline(words, box),
        )
        page.blocks.append(Block(box=box, lines=[line]))
    return BuiltPage(page=page, text=order_page(page))


def _token_words(tokens: list[str], boxes: list[Any]) -> list[tuple[str, BBox]]:
    """The words of the tokens of a line, each with the union of the boxes of its tokens.

    A token is a piece of a word, white space, or a separator with white space after it, such
    as ", ", and its box is the four numbers ``x0, y0, x1, y1``. White space at the start of a
    token ends the word before it, and white space at its end ends the word that its text
    completes, so a separator stays with the word before it.
    """
    words: list[tuple[list[str], list[BBox]]] = [([], [])]
    for token, (x0, y0, x1, y1) in zip(tokens, boxes, strict=True):
        if token[:1].isspace():
            words.append(([], []))
        piece = token.strip()
        if piece:
            words[-1][0].append(piece)
            # The hOCR parser of ocrmypdf matches whole numbers alone in a bbox.
            words[-1][1].append((int(x0), int(y0), int(x1), int(y1)))
        if token[-1:].isspace():
            words.append(([], []))
    return [("".join(pieces), union_boxes(piece_boxes)) for pieces, piece_boxes in words if pieces]
