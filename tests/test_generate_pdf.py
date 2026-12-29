"""Tests of ``generate_pdf`` through the hOCR parser and the PDF renderer of ocrmypdf.

The renderer is not stubbed, so a change of its hOCR surface, or of the lines that it writes
into the PDF, fails here.
"""

from __future__ import annotations

import pikepdf
import pytest
from pdfminer.high_level import extract_pages, extract_text
from pdfminer.layout import LTChar
from stub_paddleocr import ocr_answer, pruned_page, quad, vl_answer

_DESCRIPTION = "Wartung der Heizungsanlage einschließlich Prüfung der Umwälzpumpe"


def test_generate_pdf_renders_a_textonly_pdf(run_engine, stub):
    stub.answers["ocr"] = ocr_answer(
        {
            "rec_texts": ["hallo welt"],
            "rec_scores": [0.95],
            "rec_polys": [[[4, 4], [110, 4], [110, 30], [4, 30]]],
            "text_word": [["hallo", " ", "welt"]],
            "text_word_boxes": [[[4, 4, 54, 30], [54, 4, 60, 30], [60, 4, 110, 30]]],
        }
    )

    out_pdf, sidecar = run_engine(
        stub.url("/v2/models/ocr/infer"), (120, 40), "generate_pdf", dpi=200, languages=["deu"]
    )

    assert extract_text(out_pdf).split() == ["hallo", "welt"]
    with pikepdf.open(out_pdf) as pdf:
        [page] = pdf.pages
        drawn = [
            (str(operator), list(operands))
            for operands, operator in pikepdf.parse_content_stream(page, "Do Tr")
        ]
        media_box = [float(value) for value in page.mediabox]
    # Do draws an image, and text in the rendering mode 3 is invisible.
    assert drawn == [("Tr", [3])]
    # A PNG holds its resolution in pixels per metre, so 200 dpi reads back as 199.9996.
    assert media_box == pytest.approx([0, 0, 43.2, 14.4], abs=0.01)
    assert sidecar == "hallo welt\n"


def test_text_of_a_page_image_with_a_resolution_of_zero_stays_in_the_pdf(run_engine, stub):
    stub.answers["ocr"] = ocr_answer(pruned_page(("hallo", (4, 4, 54, 30), 0.95)))

    out_pdf, _ = run_engine(stub.url("/v2/models/ocr/infer"), (120, 40), "generate_pdf", dpi=0)

    assert extract_text(out_pdf).split() == ["hallo"]


def test_unspaced_part_of_a_tall_follower_box_stays_in_the_pdf_text(run_engine, stub):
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

    out_pdf, _ = run_engine(
        stub.url("/layout-parsing"), (800, 500), "generate_pdf", paddle_vl_mode="layout"
    )

    assert extract_text(out_pdf).split() == ["a" * 20, "b" * 180]


def _text_on_a_narrow_digit(run_engine, stub, label: str, content: str) -> str:
    """The text of the PDF for a block whose one spotted line is the digit 1, higher than wide.

    The words of the block start at one pixel of the narrow box, and the renderer then writes no
    space between the digit and the word behind it.
    """
    stub.answers["layout"] = vl_answer(
        {
            "parsing_res_list": [
                {
                    "block_label": label,
                    "block_content": content,
                    "block_bbox": [0, 0, 600, 60],
                    "group_id": 0,
                }
            ]
        }
    )
    stub.answers["spotting"] = vl_answer(
        {"spotting_res": {"rec_texts": ["1"], "rec_polys": [quad(10, 10, 30, 44)]}}
    )

    out_pdf, _ = run_engine(
        stub.url("/layout-parsing"), (600, 200), "generate_pdf", paddle_vl_mode="combined"
    )

    return " ".join(extract_text(out_pdf).split())


def test_text_without_a_spotted_line_stays_in_the_pdf_text_behind_a_narrow_digit(run_engine, stub):
    text = _text_on_a_narrow_digit(run_engine, stub, "text", f"1 {_DESCRIPTION}")

    assert text.endswith(_DESCRIPTION)


def test_table_cell_without_a_line_stays_in_the_pdf_text_behind_a_narrow_digit(run_engine, stub):
    content = f"<table><tr><td>1</td><td>{_DESCRIPTION}</td></tr></table>"

    text = _text_on_a_narrow_digit(run_engine, stub, "table", content)

    assert text.endswith(_DESCRIPTION)


def test_table_cell_stays_in_the_pdf_text_behind_its_own_narrow_digit(run_engine, stub):
    content = f"<table><tr><td>1 {_DESCRIPTION}</td></tr></table>"

    text = _text_on_a_narrow_digit(run_engine, stub, "table", content)

    assert text.endswith(_DESCRIPTION)


def test_text_of_a_line_leaves_room_for_its_descenders_in_the_box(run_engine, stub):
    stub.answers["spotting"] = vl_answer(
        {"spotting_res": {"rec_texts": ["Lorem"], "rec_polys": [quad(100, 100, 500, 200)]}}
    )

    out_pdf, _ = run_engine(
        stub.url("/layout-parsing"), (600, 300), "generate_pdf", paddle_vl_mode="spotting"
    )

    [page] = extract_pages(out_pdf)
    sizes = {
        round(char.size, 2)
        for box in page
        for line in box
        for char in line
        if isinstance(char, LTChar)
    }
    # The box is 100 px high, which is 24 pt at 300 dpi, and the descenders take 22 of the 100 px.
    # The test compares a set, because the releases of ocrmypdf differ in whether a space follows
    # the last word.
    assert sizes == {18.72}
