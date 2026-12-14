"""The engine must emit hOCR blocks and sidecar in banded reading order.

The stub server answers with the lines of a letter-shaped page (two-column
header above a full-width body), interleaved, the way PaddleOCR reports
regions.
"""

from __future__ import annotations

import types
from typing import Any

from PIL import Image
from stub_paddleocr import ocr_answer

from paperless_paddleocr.paddle_engine.engine import PaddleOCREngine


def _letter_page() -> dict[str, Any]:
    """The prunedResult of an OCR answer with one line of one token for each region."""
    regions: list[tuple[str, tuple[int, int, int, int]]] = []
    for i in range(3):
        y0, y1 = i * 30, i * 30 + 20
        regions.append((f"sender{i + 1}", (0, y0, 160, y1)))
        regions.append((f"recipient{i + 1}", (240, y0, 400, y1)))
    for i in range(3):
        y0, y1 = 130 + i * 30, 150 + i * 30
        regions.append((f"body{i + 1}", (0, y0, 400, y1)))
    return {
        "rec_texts": [text for text, _ in regions],
        "rec_scores": [0.9 for _ in regions],
        "rec_polys": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1]] for _, (x0, y0, x1, y1) in regions],
        "text_word": [[text] for text, _ in regions],
        "text_word_boxes": [[list(box)] for _, box in regions],
    }


def test_generate_hocr_orders_blocks_and_sidecar(tmp_path, stub):
    stub.answers["ocr"] = ocr_answer(_letter_page())
    img = tmp_path / "page.png"
    Image.new("RGB", (400, 300), "white").save(img)
    out_hocr, out_text = tmp_path / "o.hocr", tmp_path / "o.txt"
    options = types.SimpleNamespace(
        paddle_servers=stub.url("/v2/models/ocr/infer"), paddle_timeout=5, languages=["eng"]
    )

    PaddleOCREngine.generate_hocr(img, out_hocr, out_text, options)

    assert out_text.read_text(encoding="utf-8") == (
        "sender1\nsender2\nsender3\n\nrecipient1\nrecipient2\nrecipient3\n\nbody1\nbody2\nbody3\n"
    )
    hocr = out_hocr.read_text(encoding="utf-8")
    assert hocr.index("sender3") < hocr.index("recipient1") < hocr.index("body1")
