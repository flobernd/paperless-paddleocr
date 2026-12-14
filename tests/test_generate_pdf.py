"""Regression test for ``generate_pdf`` after the ocrmypdf>=17 rewrite.

``generate_pdf`` parses the hOCR with ``HocrParser`` and renders a real
text-only PDF via ``Fpdf2PdfRenderer`` (ocrmypdf 17 removed the old
``ocrmypdf.hocrtransform.HocrTransform``). The renderer is *not* stubbed, so
this test fails loudly if the ocrmypdf hOCR→PDF surface drifts again.
"""

from __future__ import annotations

import types

from pdfminer.high_level import extract_text
from PIL import Image
from stub_paddleocr import ocr_answer, vl_answer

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
    assert out_text.read_text(encoding="utf-8") == "hallo welt\n"


def test_unspaced_part_of_a_tall_follower_box_stays_in_the_pdf_text(tmp_path, stub):
    img = tmp_path / "page.png"
    Image.new("RGB", (800, 500), "white").save(img, dpi=(300, 300))
    out_pdf = tmp_path / "out.pdf"
    # By the areas of the boxes, 355 by 50 and 355 by 450 pixels, the first block of the
    # merged group keeps 20 characters and the follower takes the other 180 on one line.
    stub.answers["layout"] = vl_answer(
        {
            "parsing_res_list": [
                {
                    "block_label": "text",
                    "block_content": "a" * 20 + "b" * 180,
                    "block_bbox": [0, 0, 355, 50],
                    "group_id": 0,
                },
                {
                    "block_label": "text",
                    "block_content": "",
                    "block_bbox": [400, 0, 755, 450],
                    "group_id": 0,
                },
            ]
        }
    )
    options = types.SimpleNamespace(
        paddle_servers=stub.url("/layout-parsing"),
        paddle_timeout=5,
        languages=["eng"],
        paddle_vl_mode="layout",
    )

    PaddleOCREngine().generate_pdf(img, out_pdf, tmp_path / "out.txt", options)

    assert extract_text(out_pdf).split() == ["a" * 20, "b" * 180]
