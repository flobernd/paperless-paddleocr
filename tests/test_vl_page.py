"""build_page turns layoutParsingResults[0] of PaddleOCR-VL answers into a page with its plain
text and, from a layout answer, its markdown.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from stub_paddleocr import fixture_answer, quad

from paperless_paddleocr.paddle_engine.geometry import BBox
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


def _table(*rows: tuple[str, ...]) -> dict[str, Any]:
    """The layout answer of one table in a box of 600 by 200 pixels."""
    cells = ("".join(f"<td>{cell}</td>" for cell in row) for row in rows)
    content = "".join(f"<tr>{row}</tr>" for row in cells)
    return _layout(_block("table", f"<table>{content}</table>", [0, 0, 600, 200]))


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


def _line_words(built: BuiltPage) -> list[tuple[str, BBox]]:
    """The words of each line of the page, which the PDF holds, and the box of the line."""
    return [
        (" ".join(word.text for word in line.words), line.box)
        for block in built.page.blocks
        for line in block.lines
    ]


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


def test_first_word_of_a_right_to_left_line_stands_at_its_right_edge():
    built = build_page(None, _spotting(("שלום לך", quad(0, 0, 130, 10))), 200, 200, "he")

    [block] = built.page.blocks
    [line] = block.lines
    # The words weigh 4 and 2 letters and the gap half a letter, so a letter takes 20 px.
    assert [(word.text, word.box) for word in line.words] == [
        ("לך", (0, 0, 40, 10)),
        ("שלום", (50, 0, 130, 10)),
    ]
    assert built.text == "שלום לך"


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
        ((100, 100, 600, 140), [("Upper block", (110, 105, 590, 135))]),
        ((100, 500, 600, 540), [("Lower block", (100, 500, 600, 540))]),
    ]


def test_combined_block_puts_its_own_words_on_the_place_of_each_spotted_line():
    content = "Die Prüfung der Rückschlagventile beginnt im März und endet für alle Öfen im Mai"
    layout = _layout(_block("text", content, [0, 0, 500, 100]))
    spotting = _spotting(
        ("Die Prufung der beginnt", quad(10, 10, 310, 40)),
        ("im Marz und endet fur alle Ofen im Mai", quad(10, 60, 490, 90)),
    )

    built = build_page(layout, spotting, 500, 100, "de")

    assert _line_words(built) == [
        ("Die Prüfung der Rückschlagventile beginnt", (10, 10, 310, 40)),
        ("im März und endet für alle Öfen im Mai", (10, 60, 490, 90)),
    ]


def test_combined_word_joined_with_its_hyphen_stands_on_two_lines():
    layout = _layout(_block("text", "Die neue Umwälz-pumpe läuft", [0, 0, 500, 100]))
    spotting = _spotting(
        ("Die neue Umwal2", quad(10, 10, 310, 40)),
        ("pumpe lauft", quad(10, 60, 210, 90)),
    )

    built = build_page(layout, spotting, 500, 100, "de")

    assert _line_words(built) == [
        ("Die neue Umwälz-", (10, 10, 310, 40)),
        ("pumpe läuft", (10, 60, 210, 90)),
    ]


def test_combined_text_around_one_space_is_cut_at_the_end_of_each_spotted_line():
    layout = _layout(_block("text", "天地玄黃宇宙洪荒 日月盈昃辰宿列張", [0, 0, 200, 200]))
    spotting = _spotting(
        ("天地玄黃", quad(10, 0, 190, 40)),
        ("宇宙洪荒", quad(10, 50, 190, 90)),
        ("日月盈昃", quad(10, 100, 190, 140)),
        ("辰宿列張", quad(10, 150, 190, 190)),
    )

    built = build_page(layout, spotting, 200, 200, "ch")

    assert _line_words(built) == [
        ("天地玄黃", (10, 0, 190, 40)),
        ("宇宙洪荒", (10, 50, 190, 90)),
        ("日月盈昃", (10, 100, 190, 140)),
        ("辰宿列張", (10, 150, 190, 190)),
    ]


def test_combined_misread_end_of_a_line_leaves_the_next_line_its_text():
    # The one break of the text is the end of the second line, which the match fixes, and it lies
    # in reach of the border that the misread character leaves open.
    layout = _layout(_block("text", "天地玄黃宇宙洪荒 日月盈昃", [0, 0, 200, 150]))
    spotting = _spotting(
        ("天地口", quad(10, 0, 190, 40)),
        ("黃宇宙洪荒", quad(10, 50, 190, 90)),
        ("日月盈昃", quad(10, 100, 190, 140)),
    )

    built = build_page(layout, spotting, 200, 150, "ch")

    assert _line_words(built) == [
        ("天地", (10, 0, 190, 40)),
        ("玄黃宇宙洪荒", (10, 50, 190, 90)),
        ("日月盈昃", (10, 100, 190, 140)),
    ]


def test_combined_misread_end_of_a_line_leaves_that_line_its_text():
    # The one break of the text is the end of the first line, which the match fixes, and it lies in
    # reach of the border that the misread character leaves open.
    layout = _layout(_block("text", "日月盈昃 天地玄黃宇宙", [0, 0, 200, 150]))
    spotting = _spotting(
        ("日月盈昃", quad(10, 0, 190, 40)),
        ("天口", quad(10, 50, 190, 90)),
        ("玄黃宇宙", quad(10, 100, 190, 140)),
    )

    built = build_page(layout, spotting, 200, 150, "ch")

    assert _line_words(built) == [
        ("日月盈昃", (10, 0, 190, 40)),
        ("天", (10, 50, 190, 90)),
        ("地玄黃宇宙", (10, 100, 190, 140)),
    ]


def test_combined_two_short_numbers_stand_on_their_own_lines():
    layout = _layout(_block("text", "1 11", [0, 0, 100, 100]))
    spotting = _spotting(("1", quad(10, 10, 40, 30)), ("11", quad(10, 50, 60, 70)))

    built = build_page(layout, spotting, 100, 100, "en")

    assert _line_words(built) == [("1", (10, 10, 40, 30)), ("11", (10, 50, 60, 70))]


def test_combined_line_that_holds_its_own_digit_keeps_the_box_of_the_digit():
    layout = _layout(_block("text", "7", [0, 0, 100, 100]))
    spotting = _spotting(("7", quad(10, 10, 30, 44)))

    built = build_page(layout, spotting, 100, 100, "en")

    assert _line_words(built) == [("7", (10, 10, 30, 44))]


def test_combined_line_without_layout_text_is_in_neither_text():
    layout = _layout(
        _block("text", "Upper block", [100, 100, 600, 140]),
        _block("image", "", [100, 300, 600, 700]),
    )
    spotting = _spotting(
        ("Upper line", quad(110, 105, 590, 135)),
        ("Picture line", quad(200, 400, 500, 440)),
        ("Stray line", quad(100, 800, 600, 840)),
    )

    built = build_page(layout, spotting, 1000, 1000, "en")

    assert _line_words(built) == [("Upper block", (110, 105, 590, 135))]
    assert built.text == "Upper block"


def test_combined_table_block_reads_its_cells_row_by_row():
    layout = fixture_answer("layout")["result"]["layoutParsingResults"][0]
    spotting = fixture_answer("spotting")["result"]["layoutParsingResults"][0]

    built = build_page(layout, spotting, 1654, 2339, "en")

    [table] = [block for block in built.page.blocks if block.box == (147, 686, 1472, 1011)]
    assert [(line.text, line.box) for line in table.lines[2:4]] == [
        ("Parts (EUR)", (823, 706, 990, 739)),
        ("Labour (EUR)", (1154, 706, 1352, 739)),
    ]
    assert [line.text for line in table.lines] == [
        "Quarter",
        "Visits",
        "Parts (EUR)",
        "Labour (EUR)",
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


def test_combined_wrapped_cell_stands_on_its_lines_beside_the_amount_of_its_row():
    layout = _table(
        ("Dichtungssatz für Rücklauf und Zulauf", "38,40 €"), ("Anfahrt zum Kunden", "35,00 €")
    )
    spotting = _spotting(
        ("Dichtungssatz fur", quad(10, 10, 300, 40)),
        ("38,40€", quad(410, 10, 500, 40)),
        ("Rucklauf und Zulauf", quad(10, 60, 330, 90)),
        ("Anfahrt zum Kunden", quad(10, 110, 310, 140)),
        ("35,00€", quad(410, 110, 500, 140)),
    )

    built = build_page(layout, spotting, 600, 200, "de")

    assert _line_words(built) == [
        ("Dichtungssatz für", (10, 10, 300, 40)),
        ("Rücklauf und Zulauf", (10, 60, 330, 90)),
        ("38,40 €", (410, 10, 500, 40)),
        ("Anfahrt zum Kunden", (10, 110, 310, 140)),
        ("35,00 €", (410, 110, 500, 140)),
    ]


def test_combined_table_row_with_more_spotted_lines_than_cells_keeps_its_words():
    layout = _table(("Anfahrt", "35,00 €"))
    spotting = _spotting(
        ("Anfahrt", quad(10, 10, 150, 40)),
        ("35,00", quad(410, 10, 480, 40)),
        ("€", quad(490, 10, 510, 40)),
    )

    built = build_page(layout, spotting, 600, 200, "de")

    assert _line_words(built) == [
        ("Anfahrt", (10, 10, 150, 40)),
        ("35,00 €", (410, 10, 480, 40)),
    ]


def test_combined_table_cell_without_a_line_goes_whole_behind_the_cell_before_it():
    layout = _table(("Filter unit", "Replacement of the unit on the roof", "EUR 12,50"))
    spotting = _spotting(
        ("Filter unit", quad(10, 10, 150, 40)),
        ("EUR 12,50", quad(410, 10, 530, 40)),
    )

    built = build_page(layout, spotting, 600, 200, "en")

    assert _line_words(built) == [
        ("Filter unit Replacement of the unit on the roof", (10, 10, 150, 40)),
        ("EUR 12,50", (410, 10, 530, 40)),
    ]


def test_combined_first_table_cell_without_a_line_goes_in_front_of_the_next_one():
    layout = _table(("7", "Filter unit"))
    spotting = _spotting(("Filter unit", quad(100, 10, 240, 40)))

    built = build_page(layout, spotting, 600, 200, "en")

    assert _line_words(built) == [("7 Filter unit", (100, 10, 240, 40))]


def test_combined_two_equal_table_rows_keep_the_lines_of_each_row():
    layout = _table(("Fee", "10.00"), ("Fee", "10.00"))
    spotting = _spotting(
        ("Fee", quad(10, 10, 60, 40)),
        ("10.00", quad(410, 10, 500, 40)),
        ("Fee", quad(10, 60, 60, 90)),
        ("10.00", quad(410, 60, 500, 90)),
    )

    built = build_page(layout, spotting, 600, 200, "en")

    assert _line_words(built) == [
        ("Fee", (10, 10, 60, 40)),
        ("10.00", (410, 10, 500, 40)),
        ("Fee", (10, 60, 60, 90)),
        ("10.00", (410, 60, 500, 90)),
    ]


def test_combined_two_wrapped_table_rows_with_one_description_keep_the_lines_of_each_row():
    layout = _table(("Service fee", "$10.00"), ("Service fee", "$1.00"))
    spotting = _spotting(
        ("Service", quad(10, 10, 110, 40)),
        ("$10.00", quad(410, 10, 500, 40)),
        ("fee", quad(10, 60, 50, 90)),
        ("Service", quad(10, 110, 110, 140)),
        ("$1.00", quad(410, 110, 490, 140)),
        ("fee", quad(10, 160, 50, 190)),
    )

    built = build_page(layout, spotting, 600, 200, "en")

    assert _line_words(built) == [
        ("Service", (10, 10, 110, 40)),
        ("fee", (10, 60, 50, 90)),
        ("$10.00", (410, 10, 500, 40)),
        ("Service", (10, 110, 110, 140)),
        ("fee", (10, 160, 50, 190)),
        ("$1.00", (410, 110, 490, 140)),
    ]


def test_combined_table_cell_takes_a_line_that_shares_no_character_with_it():
    layout = _table(("1",))
    spotting = _spotting(("I", quad(10, 10, 30, 40)))

    built = build_page(layout, spotting, 600, 200, "en")

    assert _line_words(built) == [("1", (10, 10, 30, 40))]


def test_combined_table_cells_of_one_digit_stand_on_the_lines_with_their_own_digits():
    layout = _table(("1", "2", "3", "3,50"))
    spotting = _spotting(
        ("2", quad(110, 10, 130, 40)),
        ("3", quad(210, 10, 230, 40)),
        ("3,50", quad(410, 10, 500, 40)),
    )

    built = build_page(layout, spotting, 600, 200, "en")

    # The first line holds more text than its spotted line, so its box is cut to a pixel less
    # high than wide.
    assert _line_words(built) == [
        ("1 2", (110, 10, 130, 29)),
        ("3", (210, 10, 230, 40)),
        ("3,50", (410, 10, 500, 40)),
    ]


def test_combined_korean_table_cell_stands_on_the_line_with_its_own_syllables():
    layout = _table(("규격",))
    spotting = _spotting(("가격", quad(10, 10, 70, 40)), ("규격", quad(410, 10, 470, 40)))

    built = build_page(layout, spotting, 600, 200, "korean")

    assert _line_words(built) == [("규격", (410, 10, 470, 40))]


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
        pytest.param(
            _block("paragraph_title", _SENTENCE, [0, 0, 100, 120], 0),
            _block("image", "", [200, 0, 300, 120], 0),
            id="image behind a heading",
        ),
    ],
)
def test_blank_block_outside_the_group_takes_no_text(first, second):
    built = build_page(_layout(first, second), None, 400, 200, "en")

    assert _block_texts(built) == [_SENTENCE]


def test_combined_group_with_one_spotted_line_puts_its_whole_text_there():
    layout = _layout(
        _block("text", _SENTENCE, [0, 0, 100, 120], 0),
        _block("text", "", [200, 0, 300, 120], 0),
    )
    spotting = _spotting(("five six seven eight", quad(210, 40, 290, 80)))

    built = build_page(layout, spotting, 400, 200, "en")

    assert _line_words(built) == [(_SENTENCE, (210, 40, 290, 80))]


def test_combined_group_puts_each_part_on_the_spotted_line_of_its_block():
    layout = _layout(
        _block("text", _SENTENCE, [0, 0, 100, 120], 0),
        _block("text", "", [200, 0, 300, 120], 0),
    )
    spotting = _spotting(
        ("one two three", quad(10, 40, 90, 80)),
        ("four five six seven eight", quad(210, 40, 290, 80)),
    )

    built = build_page(layout, spotting, 400, 200, "en")

    assert _line_words(built) == [
        ("one two three", (10, 40, 90, 80)),
        ("four five six seven eight", (210, 40, 290, 80)),
    ]
