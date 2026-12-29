"""The choice and the merge of the pages that the passes over several servers give.

When :class:`~paperless_paddleocr.paddle_engine.PaddleOCREngine` runs one pass
for each ``ocr`` entry of the server list, :func:`combine` makes one page of the
passes, which are keyed by the URL of their server. The ``winner`` strategy picks
the pass with the highest score, the sum of the confidence of each word times the
count of its letters and digits, and gives the page of that pass as it stands.
The ``merge`` strategy keeps the word boxes of all passes that survive an NMS, in
which a word with a letter or a digit goes before a word of punctuation alone and
the confidence orders the words of each kind, and builds a page from the words
that remain.
"""

from __future__ import annotations

import logging

from paperless_paddleocr.paddle_engine.geometry import BBox, union_boxes
from paperless_paddleocr.paddle_engine.hocr import (
    Block,
    BuiltPage,
    Line,
    Page,
    Word,
    clamp_box,
    clean_text,
    words_baseline,
)
from paperless_paddleocr.paddle_engine.layout import reading_blocks

log = logging.getLogger("paperless.paddleocr.merge")

_NMS_IOU_THRESHOLD = 0.5

#: Band height for the NMS index. Any value gives the same result, since a
#: kept word is indexed into every band it touches. A value near a word
#: height keeps each band's list short.
_NMS_BAND_PX = 32


def combine(passes: dict[str, BuiltPage], strategy: str) -> BuiltPage:
    """The page of several passes, keyed by the URL of their server, by ``strategy``."""
    per_pass_words = {url: _page_words(built.page) for url, built in passes.items()}
    if strategy == "winner":
        return passes[_winner(per_pass_words)]
    # The passes read one image under one language setting, so any page gives both.
    page = next(iter(passes.values())).page
    return _merge_page(per_pass_words, width=page.width, height=page.height, lang=page.lang)


def _page_words(page: Page) -> list[Word]:
    """Every word of ``page`` that has text, in the block order of the hOCR of its pass.

    It takes a page that :func:`~paperless_paddleocr.paddle_engine.hocr.order_page`
    has put in reading order. The merge sorts stably, so the word order
    decides its ties. Boxes are clamped to the page and texts cleaned and
    stripped here, ahead of the merge, because the merged lines derive their
    boxes, baselines and word spacing from these words.
    """
    words: list[Word] = []
    for block in page.blocks:
        for line in block.lines:
            for word in line.words:
                text = clean_text(word.text).strip()
                if text:
                    box = clamp_box(word.box, page.width, page.height)
                    words.append(Word(text, box, word.confidence))
    return words


def _winner(per_pass_words: dict[str, list[Word]]) -> str:
    """The key, the URL of a server, of the pass whose words have the highest score.

    The score of a pass is the sum of the confidence of each word times the
    count of its letters and digits. A server whose model lacks the script of
    a line can read the line as punctuation alone, with a confidence as high
    as the other server gives the line, and such a word adds nothing to the
    score of its pass.
    """
    scores = {
        url: sum(w.confidence * _alnum_count(w.text) for w in words)
        for url, words in per_pass_words.items()
    }
    winner_url = max(scores, key=lambda url: scores[url])
    log.info(
        "multi-server winner: the server at %s (score=%d, %d words). Other scores: %s",
        winner_url,
        scores[winner_url],
        len(per_pass_words[winner_url]),
        {url: s for url, s in scores.items() if url != winner_url},
    )
    return winner_url


def _merge_page(
    per_pass_words: dict[str, list[Word]], *, width: int, height: int, lang: str
) -> BuiltPage:
    """The page and the sidecar of the NMS merge, labelled with the language ``lang``.

    The blank line between two blocks of the sidecar gives paperless-ngx paragraphs.
    """
    flat = [w for words in per_pass_words.values() for w in words]
    merged = _nms_merge(flat)
    log.debug(
        "merge: %d total words from %d passes → %d after NMS",
        len(flat),
        len(per_pass_words),
        len(merged),
    )
    blocks = [
        [_line(words) for words in block]
        for block in reading_blocks(merged, bbox_of=lambda w: w.box)
    ]
    page = Page(
        width=width,
        height=height,
        lang=lang,
        ocr_system="paperless-paddleocr multi-lang merge",
        blocks=[Block(box=line.box, lines=[line]) for block in blocks for line in block],
    )
    text = "\n\n".join("\n".join(line.text for line in block) for block in blocks)
    return BuiltPage(page=page, text=text)


def _line(words: list[Word]) -> Line:
    """The line of ``words``, which stand from left to right.

    A line of several words gives ocrmypdf the baseline of the line and a PDF viewer a sane
    text selection.
    """
    box = union_boxes(w.box for w in words)
    return Line(
        box=box,
        confidence=round(sum(w.confidence for w in words) / len(words)),
        text=" ".join(w.text for w in words),
        words=words,
        baseline=words_baseline(words, box),
    )


def _iou(a: BBox, b: BBox) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def _alnum_count(text: str) -> int:
    return sum(ch.isalnum() for ch in text)


def _nms_merge(words: list[Word]) -> list[Word]:
    """Greedy NMS by rank, then re-order for reading.

    A word with a letter or a digit goes before each word of punctuation
    alone, whatever their confidences, and the descending confidence orders
    the words of each kind. The surviving words come back in the order of
    :func:`layout.reading_blocks`. :func:`_merge_page` runs it once more to
    build the page, and the order of this run settles the ties between words
    with one bottom edge.
    """
    # Kept words are indexed by the horizontal bands they touch. IoU is zero
    # for vertically disjoint boxes, so a candidate only needs the kept words
    # of its own bands and the outcome matches a scan over all of them.
    bands: dict[int, list[Word]] = {}
    kept: list[Word] = []
    # A server whose model lacks the script of a line can read the line as
    # punctuation alone, over the box of the line and with a confidence as high
    # as the other server gives the line. Ranking each word with a letter or a
    # digit first keeps the line.
    for candidate in sorted(
        words, key=lambda w: (_alnum_count(w.text) > 0, w.confidence), reverse=True
    ):
        _x0, y0, _x1, y1 = candidate.box
        touched = range(min(y0, y1) // _NMS_BAND_PX, max(y0, y1) // _NMS_BAND_PX + 1)
        if any(
            _iou(candidate.box, k.box) >= _NMS_IOU_THRESHOLD
            for b in touched
            for k in bands.get(b, ())
        ):
            continue
        kept.append(candidate)
        for b in touched:
            bands.setdefault(b, []).append(candidate)

    return [
        w for block in reading_blocks(kept, bbox_of=lambda w: w.box) for line in block for w in line
    ]
