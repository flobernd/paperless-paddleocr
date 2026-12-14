"""layout_page turns layoutParsingResults[0] of a layout answer into a page with its plain text and markdown."""

from __future__ import annotations

from stub_paddleocr import fixture_answer

from paperless_paddleocr.paddle_engine.vl_page import layout_page


def test_paragraph_block_fills_the_lines_its_shape_gives():
    result = {
        "prunedResult": {
            "parsing_res_list": [
                {
                    "block_label": "text",
                    "block_content": "one two three four five six seven eight",
                    "block_bbox": [0, 0, 100, 120],
                }
            ]
        },
        "markdown": {"text": "one two three four five six seven eight"},
    }

    built = layout_page(result, 200, 200, "en")

    [block] = built.page.blocks
    assert [(line.text, line.box) for line in block.lines] == [
        ("one two", (0, 0, 64, 30)),
        ("three four", (0, 30, 91, 60)),
        ("five six", (0, 60, 73, 90)),
        ("seven eight", (0, 90, 100, 120)),
    ]
    assert built.text == "one two three four five six seven eight"


def test_table_block_gives_one_line_for_each_row():
    result = fixture_answer("layout")["result"]["layoutParsingResults"][0]
    rows = [
        "Quarter Visits Parts (EUR) Labour (EUR)",
        "Q1 12 1,480.50 3,200.00",
        "Q2 9 960.00 2,410.75",
        "Q3 14 2,115.20 3,890.00",
        "Q4 11 1,302.10 2,975.40",
    ]

    built = layout_page(result, 1654, 2339, "en")

    assert "\n".join(rows) in built.text.split("\n\n")
    [table] = [block for block in built.page.blocks if block.box == (147, 686, 1472, 1011)]
    assert [line.text for line in table.lines] == rows


def test_blank_block_gives_no_text_and_no_block():
    result = {
        "prunedResult": {
            "parsing_res_list": [
                {"block_label": "image", "block_content": "", "block_bbox": [10, 10, 190, 150]},
                {
                    "block_label": "text",
                    "block_content": "Caption",
                    "block_bbox": [10, 160, 90, 180],
                },
            ]
        },
        "markdown": {"text": "Caption"},
    }

    built = layout_page(result, 200, 200, "en")

    assert [[line.text for line in block.lines] for block in built.page.blocks] == [["Caption"]]
    assert built.text == "Caption"


def test_markdown_leaves_out_the_image_link():
    result = {
        "prunedResult": {"parsing_res_list": []},
        "markdown": {"text": "# Title\n\nBody text.\n\n![](imgs/a.jpg)\n\nEnd."},
    }

    built = layout_page(result, 200, 200, "en")

    assert built.markdown == "# Title\n\nBody text.\n\nEnd."
