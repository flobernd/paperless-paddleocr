"""build_page turns the prunedResult of an answer of the OCR pipeline into a page of the text layer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from stub_paddleocr import fixture_answer

from paperless_paddleocr.paddle_engine.hocr import render_hocr
from paperless_paddleocr.paddle_engine.ocr_page import build_page


def test_tokens_with_separators_join_into_words_with_union_boxes():
    pruned = fixture_answer("ocr")["result"]["ocrResults"][0]["prunedResult"]

    built = build_page(pruned, 1654, 2339, "en")

    [line] = [
        line
        for block in built.page.blocks
        for line in block.lines
        if line.text == "Lorem ipsum dolor sit amet, consectetur"
    ]
    assert [word.text for word in line.words] == [
        "Lorem",
        "ipsum",
        "dolor",
        "sit",
        "amet,",
        "consectetur",
    ]
    assert line.words[4].box == (561, 155, 654, 194)


def test_token_box_in_decimal_numbers_gives_a_word_bbox_of_whole_numbers():
    pruned = {
        "rec_texts": ["amet"],
        "rec_scores": [0.9],
        "rec_polys": [[[160, 155], [253, 155], [253, 194], [160, 194]]],
        "text_word": [["amet"]],
        "text_word_boxes": [[[160.0, 155.0, 253.0, 194.0]]],
    }

    built = build_page(pruned, 1000, 1000, "en")

    assert 'title="bbox 160 155 253 194; x_wconf 90"' in render_hocr(built.page)


def test_line_without_token_fields_takes_the_words_of_its_text():
    pruned = {
        "rec_texts": ["Lorem ipsum"],
        "rec_scores": [0.9],
        "rec_polys": [[[100, 100], [300, 100], [300, 140], [100, 140]]],
    }

    built = build_page(pruned, 1000, 1000, "en")

    [line] = [line for block in built.page.blocks for line in block.lines]
    assert line.box == (100, 100, 300, 140)
    assert [word.text for word in line.words] == ["Lorem", "ipsum"]
    for word in line.words:
        x0, y0, x1, y1 = word.box
        assert 100 <= x0 < x1 <= 300
        assert 100 <= y0 < y1 <= 140


def test_line_whose_tokens_do_not_spell_it_takes_the_words_of_its_text():
    pruned = {
        "rec_texts": ["الاستشارة"],
        "rec_scores": [0.9],
        "rec_polys": [[[100, 100], [300, 100], [300, 140], [100, 140]]],
        "text_word": [["ةراشتسالا"]],
        "text_word_boxes": [[[100, 100, 300, 140]]],
    }

    built = build_page(pruned, 1000, 1000, "ar")

    [line] = [line for block in built.page.blocks for line in block.lines]
    assert [word.text for word in line.words] == ["الاستشارة"]


def test_line_baseline_follows_its_token_boxes():
    pruned = {
        "rec_texts": ["a b c"],
        "rec_scores": [0.9],
        "rec_polys": [[[0, 2], [140, 2], [140, 30], [0, 30]]],
        "text_word": [["a ", "b ", "c"]],
        "text_word_boxes": [[[0, 10, 40, 30], [50, 6, 90, 26], [100, 2, 140, 22]]],
    }

    built = build_page(pruned, 200, 100, "en")

    [line] = [line for block in built.page.blocks for line in block.lines]
    # The bottom edges climb 4 px over the 50 px between the token centres.
    assert line.baseline[0] == pytest.approx(-0.08)


def test_three_columns_with_narrow_gutters_read_column_by_column():
    # The answer of the server for an A4 page at 200 dpi with three columns of 40 lines and
    # gutters of 30 px, which measure 20 and 22 px between the boxes of its lines, 0.83 and
    # 0.92 times their median height of 24 px.
    fixture = Path(__file__).parent / "fixtures" / "three-columns-ocr.json"
    pruned = json.loads(fixture.read_text(encoding="utf-8"))

    built = build_page(pruned, 1654, 2339, "en")

    blocks = [block.splitlines() for block in built.text.split("\n\n")]
    assert [(len(lines), lines[0], lines[-1]) for lines in blocks] == [
        (40, "label report index and are number", "summary sender must"),
        (40, "page will tag to form header folder", "were date line"),
        (40, "bank searchable tag will text date", "at by form"),
    ]
