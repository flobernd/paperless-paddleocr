"""The engine must emit hOCR blocks and sidecar in banded reading order.

The stub server answers with the lines of a letter-shaped page (two-column
header above a full-width body), interleaved, the way PaddleOCR reports
regions.
"""

from __future__ import annotations

from typing import Any

from stub_paddleocr import ocr_answer, pruned_page


def _letter_page() -> dict[str, Any]:
    """The prunedResult of an OCR answer with one line of one token for each region."""
    regions: list[tuple[str, tuple[int, int, int, int], float]] = []
    for i in range(3):
        y0, y1 = i * 30, i * 30 + 20
        regions.append((f"sender{i + 1}", (0, y0, 140, y1), 0.9))
        regions.append((f"recipient{i + 1}", (260, y0, 400, y1), 0.9))
    for i in range(3):
        y0, y1 = 130 + i * 30, 150 + i * 30
        regions.append((f"body{i + 1}", (0, y0, 400, y1), 0.9))
    return pruned_page(*regions)


def test_generate_hocr_orders_blocks_and_sidecar(run_engine, stub):
    stub.answers["ocr"] = ocr_answer(_letter_page())

    out_hocr, sidecar = run_engine(stub.url("/v2/models/ocr/infer"), (400, 300))

    assert sidecar == (
        "sender1\nsender2\nsender3\n\nrecipient1\nrecipient2\nrecipient3\n\nbody1\nbody2\nbody3\n"
    )
    hocr = out_hocr.read_text(encoding="utf-8")
    assert hocr.index("sender3") < hocr.index("recipient1") < hocr.index("body1")
