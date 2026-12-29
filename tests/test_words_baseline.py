"""Unit test for hocr.words_baseline straight-baseline fitting."""

from __future__ import annotations

from paperless_paddleocr.paddle_engine.hocr import Word, words_baseline


def test_words_baseline_flat_line_sits_on_box_bottom():
    words = [Word("a", (0, 10, 40, 30), 90), Word("b", (50, 10, 90, 30), 90)]
    slope, constant = words_baseline(words, (0, 10, 90, 30))
    assert abs(slope) < 1e-9
    assert abs(constant) < 1e-9


def test_words_baseline_follows_the_climb_of_the_word_bottoms():
    # The bottom centres (110, 40), (130, 30) and (150, 20) lie on y = 95 - x / 2, which is at 45
    # on the left edge of the line box, 5 px below its bottom.
    words = [
        Word("a", (100, 20, 120, 40), 90),
        Word("b", (120, 10, 140, 30), 90),
        Word("c", (140, 0, 160, 20), 90),
    ]
    slope, constant = words_baseline(words, (100, 0, 160, 40))
    assert abs(slope + 0.5) < 1e-9
    assert abs(constant - 5.0) < 1e-9


def test_words_baseline_no_words_is_flat():
    assert words_baseline([], (0, 0, 100, 20)) == (0.0, 0.0)
