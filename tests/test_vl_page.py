"""build_page turns layoutParsingResults[0] of PaddleOCR-VL answers into a page with its plain
text and, from a layout answer, its markdown.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from stub_paddleocr import fixture_answer

from paperless_paddleocr.paddle_engine.hocr import BuiltPage
from paperless_paddleocr.paddle_engine.vl_page import build_page

_SENTENCE = "one two three four five six seven eight"


def _block(label: str, content: str, bbox: list[int], group_id: int = 0) -> dict[str, Any]:
    return {
        "block_label": label,
        "block_content": content,
        "block_bbox": bbox,
        "group_id": group_id,
    }


def _layout(*blocks: dict[str, Any], markdown: str = "") -> dict[str, Any]:
    return {"prunedResult": {"parsing_res_list": list(blocks)}, "markdown": {"text": markdown}}


def _spotting(*items: tuple[str, list[list[int]]]) -> dict[str, Any]:
    return {
        "prunedResult": {
            "spotting_res": {
                "rec_texts": [text for text, _ in items],
                "rec_polys": [poly for _, poly in items],
            }
        }
    }


def _block_texts(built: BuiltPage) -> list[str]:
    return [" ".join(line.text for line in block.lines) for block in built.page.blocks]


def test_paragraph_block_fills_the_lines_its_shape_gives():
    result = _layout(_block("text", _SENTENCE, [0, 0, 100, 120]))

    built = build_page(result, None, 200, 200, "en")

    [block] = built.page.blocks
    assert [(line.text, line.box) for line in block.lines] == [
        ("one two", (0, 0, 64, 30)),
        ("three four", (0, 30, 91, 60)),
        ("five six", (0, 60, 73, 90)),
        ("seven eight", (0, 90, 100, 120)),
    ]
    assert built.text == _SENTENCE


def test_table_block_gives_one_line_for_each_row():
    result = fixture_answer("layout")["result"]["layoutParsingResults"][0]
    rows = [
        "Quarter Visits Parts (EUR) Labour (EUR)",
        "Q1 12 1,480.50 3,200.00",
        "Q2 9 960.00 2,410.75",
        "Q3 14 2,115.20 3,890.00",
        "Q4 11 1,302.10 2,975.40",
    ]

    built = build_page(result, None, 1654, 2339, "en")

    assert "\n".join(rows) in built.text.split("\n\n")
    [table] = [block for block in built.page.blocks if block.box == (147, 686, 1472, 1011)]
    assert [line.text for line in table.lines] == rows


def test_table_block_without_a_cell_reads_its_content_as_text():
    result = _layout(
        _block("table", "<table><tr><td></td><td> </td></tr></table>", [0, 0, 100, 20]),
        _block("table", _SENTENCE, [0, 40, 100, 160]),
    )

    built = build_page(result, None, 200, 200, "en")

    assert [line.text for block in built.page.blocks for line in block.lines] == [
        "one two",
        "three four",
        "five six",
        "seven eight",
    ]
    assert built.text == _SENTENCE


def test_blank_block_gives_no_text_and_no_block():
    result = _layout(
        _block("image", "", [10, 10, 190, 150]),
        _block("text", "Caption", [10, 160, 90, 180]),
    )

    built = build_page(result, None, 200, 200, "en")

    assert [[line.text for line in block.lines] for block in built.page.blocks] == [["Caption"]]
    assert built.text == "Caption"


def test_markdown_leaves_out_the_image_link():
    result = _layout(markdown="# Title\n\nBody text.\n\n![](imgs/a.jpg)\n\nEnd.")

    built = build_page(result, None, 200, 200, "en")

    assert built.markdown == "# Title\n\nBody text.\n\nEnd."


def test_spotting_item_gives_one_line_of_its_words():
    result = _spotting(
        ("Paperless servat omnia documenta", [[100, 202], [500, 200], [502, 240], [100, 242]])
    )

    built = build_page(None, result, 1000, 1000, "en")

    [block] = built.page.blocks
    [line] = block.lines
    assert line.box == (100, 200, 502, 242)
    assert [word.text for word in line.words] == ["Paperless", "servat", "omnia", "documenta"]
    assert all(
        100 <= x0 <= x1 <= 502 and 200 <= y0 <= y1 <= 242
        for x0, y0, x1, y1 in (word.box for word in line.words)
    )
    assert built.text == "Paperless servat omnia documenta"


def test_spotting_item_listed_before_a_higher_one_reads_after_it():
    result = _spotting(
        ("Lower line", [[100, 150], [600, 150], [600, 190], [100, 190]]),
        ("Upper line", [[100, 100], [600, 100], [600, 140], [100, 140]]),
    )

    built = build_page(None, result, 1000, 1000, "en")

    assert built.text == "Upper line\nLower line"


def test_spotting_table_reads_its_cells_row_by_row():
    result = fixture_answer("spotting")["result"]["layoutParsingResults"][0]

    built = build_page(None, result, 1654, 2339, "en")

    assert built.text.splitlines() == [
        "Annual service report 2026",
        "The maintenance team visited each site twice this year and",
        "replaced the worn filter units before the winter season began.",
        "Paperless servat omnia documenta, and the archive now holds",
        "every signed protocol of the visits in a searchable form.",
        "No site reported an outage after the second visit.",
        "Costs by quarter",
        "Quarter",
        "Visits",
        "Parts(EUR)",
        "Labour(EUR)",
        "Q1",
        "12",
        "1,480.50",
        "3,200.00",
        "Q2",
        "9",
        "960.00",
        "2,410.75",
        "Q3",
        "14",
        "2,115.20",
        "3,890.00",
        "Q4",
        "11",
        "1,302.10",
        "2,975.40",
        "The fourth quarter closed below the planned budget, because",
        "two sites needed no replacement parts. The next report follows",
        "in January 2027 with the figures of the complete year.",
    ]


def test_spotting_answer_without_spotting_res_has_no_line():
    result = {"prunedResult": {"parsing_res_list": []}}

    built = build_page(None, result, 1000, 1000, "en")

    assert built.page.blocks == []
    assert built.text == ""


def test_combined_block_without_a_line_takes_estimated_lines():
    layout = _layout(
        _block("text", "Upper block", [100, 100, 600, 140]),
        _block("text", "Lower block", [100, 500, 600, 540]),
    )
    spotting = _spotting(("Upper line", [[110, 105], [590, 105], [590, 135], [110, 135]]))

    built = build_page(layout, spotting, 1000, 1000, "en")

    assert [
        (block.box, [(line.text, line.box) for line in block.lines]) for block in built.page.blocks
    ] == [
        ((100, 100, 600, 140), [("Upper line", (110, 105, 590, 135))]),
        ((100, 500, 600, 540), [("Lower block", (100, 500, 600, 540))]),
    ]


def test_combined_line_in_no_block_comes_last_and_stays_out_of_the_text():
    layout = _layout(_block("text", "Upper block", [100, 100, 600, 140]))
    spotting = _spotting(
        ("Upper line", [[110, 105], [590, 105], [590, 135], [110, 135]]),
        ("Stray line", [[100, 800], [600, 800], [600, 840], [100, 840]]),
    )

    built = build_page(layout, spotting, 1000, 1000, "en")

    assert [line.text for block in built.page.blocks for line in block.lines] == [
        "Upper line",
        "Stray line",
    ]
    assert built.text == "Upper block"


def test_combined_table_block_reads_its_cells_row_by_row():
    layout = fixture_answer("layout")["result"]["layoutParsingResults"][0]
    spotting = fixture_answer("spotting")["result"]["layoutParsingResults"][0]

    built = build_page(layout, spotting, 1654, 2339, "en")

    [table] = [block for block in built.page.blocks if block.box == (147, 686, 1472, 1011)]
    assert [line.text for line in table.lines] == [
        "Quarter",
        "Visits",
        "Parts(EUR)",
        "Labour(EUR)",
        "Q1",
        "12",
        "1,480.50",
        "3,200.00",
        "Q2",
        "9",
        "960.00",
        "2,410.75",
        "Q3",
        "14",
        "2,115.20",
        "3,890.00",
        "Q4",
        "11",
        "1,302.10",
        "2,975.40",
    ]


def test_merged_groups_of_the_saved_answer_spread_over_their_boxes():
    fixture = Path(__file__).parent / "fixtures" / "layout-merged-groups.json"
    blocks = json.loads(fixture.read_text(encoding="utf-8"))
    result = _layout(*blocks)

    built = build_page(result, None, 1524, 1368, "en")

    assert [
        [(len(line.text), line.box) for line in block.lines] for block in built.page.blocks
    ] == [
        [(37, (7, 1303, 361, 1351))],
        [(73, (389, 198, 741, 295))],
        [(163, (388, 1135, 743, 1351))],
        [(219, (770, 774, 1124, 1062))],
        [(55, (770, 1277, 1124, 1352))],
        [(9, (1154, 773, 1332, 797))],
    ]


def test_merged_text_with_spaces_keeps_its_words_whole():
    result = _layout(
        _block("text", _SENTENCE, [0, 0, 100, 120], 0),
        _block("text", "", [200, 0, 300, 120], 0),
    )

    built = build_page(result, None, 400, 200, "en")

    assert _block_texts(built) == ["one two three four", "five six seven eight"]
    assert built.text == _SENTENCE


def test_merged_group_of_three_boxes_puts_each_border_at_the_share_up_to_it():
    result = _layout(
        _block("text", _SENTENCE, [0, 0, 100, 120], 0),
        _block("text", "", [200, 0, 300, 120], 0),
        _block("text", "", [0, 140, 400, 200], 0),
    )

    built = build_page(result, None, 400, 200, "en")

    assert _block_texts(built) == ["one two", "three four", "five six seven eight"]


def test_merged_text_far_from_a_break_is_cut_at_the_share():
    result = _layout(
        _block("text", "字" * 80 + "\n" + "字" * 20, [0, 0, 100, 120], 0),
        _block("text", "", [200, 0, 300, 120], 0),
    )

    built = build_page(result, None, 400, 200, "en")

    assert [[len(line.text) for line in block.lines] for block in built.page.blocks] == [
        [50],
        [30, 20],
    ]


@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param(
            _block("text", _SENTENCE, [0, 0, 100, 120], 0),
            _block("text", "", [200, 0, 300, 120], 1),
            id="another group_id",
        ),
        pytest.param(
            _block("text", _SENTENCE, [0, 0, 100, 120], 0),
            _block("image", "", [200, 0, 300, 120], 0),
            id="image follower",
        ),
        pytest.param(
            _block("paragraph_title", _SENTENCE, [0, 0, 100, 120], 0),
            _block("text", "", [200, 0, 300, 120], 0),
            id="heading first",
        ),
    ],
)
def test_blank_block_outside_the_group_takes_no_text(first, second):
    built = build_page(_layout(first, second), None, 400, 200, "en")

    assert _block_texts(built) == [_SENTENCE]


def test_combined_group_with_a_spotted_line_keeps_the_whole_text_in_the_first_box():
    layout = _layout(
        _block("text", _SENTENCE, [0, 0, 100, 120], 0),
        _block("text", "", [200, 0, 300, 120], 0),
    )
    spotting = _spotting(("five six seven eight", [[210, 40], [290, 40], [290, 80], [210, 80]]))

    built = build_page(layout, spotting, 400, 200, "en")

    first, second = built.page.blocks
    assert " ".join(line.text for line in first.lines) == _SENTENCE
    assert [(line.text, line.box) for line in second.lines] == [
        ("five six seven eight", (210, 40, 290, 80))
    ]
