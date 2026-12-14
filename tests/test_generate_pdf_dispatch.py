"""Regression test for ``generate_pdf`` after the ocrmypdf>=17 rewrite.

``generate_pdf`` parses the hOCR with ``HocrParser`` and renders a real
text-only PDF via ``Fpdf2PdfRenderer`` (ocrmypdf 17 removed the old
``ocrmypdf.hocrtransform.HocrTransform``). The renderer is *not* stubbed, so
this test fails loudly if the ocrmypdf hOCR→PDF surface drifts again.
"""

from __future__ import annotations

import types

from PIL import Image
from stub_paddleocr import ocr_answer

from paperless_paddleocr.paddle_engine import PaddleOCREngine


def _tiny_png(path):
    Image.new("RGB", (120, 40), "white").save(path, dpi=(300, 300))


def test_generate_pdf_renders_a_textonly_pdf(tmp_path, stub):
    img = tmp_path / "page.png"
    _tiny_png(img)
    out_pdf = tmp_path / "out.pdf"
    out_text = tmp_path / "out.txt"
    stub.answers["ocr"] = ocr_answer(
        {
            "rec_texts": ["hallo welt"],
            "rec_scores": [0.95],
            "rec_polys": [[[4, 4], [110, 4], [110, 30], [4, 30]]],
            "text_word": [["hallo", " ", "welt"]],
            "text_word_boxes": [[[4, 4, 54, 30], [54, 4, 60, 30], [60, 4, 110, 30]]],
        }
    )

    options = types.SimpleNamespace(
        paddle_servers=stub.url("/v2/models/ocr/infer"), paddle_timeout=5, languages=["deu"]
    )

    # Call exactly as ocrmypdf's textonly-pdf pipeline does: on the instance.
    engine = PaddleOCREngine()
    engine.generate_pdf(img, out_pdf, out_text, options)

    data = out_pdf.read_bytes()
    assert data.startswith(b"%PDF"), "generate_pdf must emit a real PDF"
    assert data.rstrip().endswith(b"%%EOF"), "PDF must be well-formed"
    assert out_text.read_text(encoding="utf-8") == "hallo welt"
