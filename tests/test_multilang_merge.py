"""Coverage for the passes of PaddleOCREngine.generate_hocr over several ocr servers.

Each pass is a stub server whose answer holds the words that the test gives, so the NMS
merge, the preparation of each page's words and the choice of the winner in
paddle_engine.merge run on the pages that OCR answers give.
"""

from __future__ import annotations

import types
from pathlib import Path

import pytest
from stub_paddleocr import ocr_answer, pruned_page

from paperless_paddleocr import ocrmypdf_plugin
from paperless_paddleocr.paddle_engine.hocr import Page, Word, write_document
from paperless_paddleocr.paddle_engine.layout import reading_blocks
from paperless_paddleocr.paddle_engine.merge import _merged_page

#: The one line of a page that has two spaces, where a join of its words has one.
_SPACED = {
    "rec_texts": ["a  b"],
    "rec_scores": [0.9],
    "rec_polys": [[[0, 0], [60, 0], [60, 10], [0, 10]]],
    "text_word": [["a", "  ", "b"]],
    "text_word_boxes": [[[0, 0, 20, 10], [20, 0, 40, 10], [40, 0, 60, 10]]],
}


def _merged_hocr(words: list[Word], hocr_lang: str) -> Page:
    """The page that ``_merged_page`` builds for ``words`` on a 200x100 image."""
    return _merged_page(
        reading_blocks(words, bbox_of=lambda w: w.box), 200, 100, hocr_lang=hocr_lang
    )


def _hocr_words(hocr: Path) -> list[str]:
    from lxml import html

    tree = html.parse(str(hocr))
    return ["".join(s.itertext()) for s in tree.findall('.//{*}span[@class="ocrx_word"]')]


def _opts(**extra) -> types.SimpleNamespace:
    return types.SimpleNamespace(**extra)


@pytest.fixture
def generate(make_stub, run_engine):
    """Run the engine on a page of ``size`` pixels with one ocr stub for each answer of ``passes``.

    The call returns the path of the hOCR, the text of the sidecar and the stubs.
    """

    def run(strategy, passes, size=(200, 100)):
        stubs = []
        for pruned in passes:
            server = make_stub()
            server.answers["ocr"] = ocr_answer(pruned)
            stubs.append(server)
        servers = ",".join(server.url("/v2/models/ocr/infer") for server in stubs)
        out_hocr, sidecar = run_engine(servers, size, paddle_multi_lang_strategy=strategy)
        return out_hocr, sidecar, stubs

    return run


def test_winner_keeps_the_pass_with_the_higher_score(generate):
    passes = [
        pruned_page(("cat", (0, 0, 50, 20), 0.6)),
        pruned_page(("Katze", (0, 0, 50, 20), 0.95)),
    ]
    out_hocr, sidecar, stubs = generate("winner", passes)
    assert _hocr_words(out_hocr) == ["Katze"]
    assert sidecar == "Katze\n"
    assert [len(server.received) for server in stubs] == [1, 1]


def test_winner_weighs_each_word_by_its_letters_and_digits(generate):
    # The first pass has the highest sum of confidences and a comma with no letter or
    # digit. The third has the most letters and digits. A word that ends with a period
    # still counts its letters and digits.
    passes = [
        pruned_page(
            ("a.", (0, 0, 20, 20), 0.99),
            ("b.", (40, 0, 60, 20), 0.99),
            (",", (80, 0, 90, 20), 0.99),
        ),
        pruned_page(("ab12.", (0, 40, 80, 60), 0.6)),
        pruned_page(("abcde", (100, 40, 180, 60), 0.3)),
    ]
    out_hocr, _, _ = generate("winner", passes)
    assert _hocr_words(out_hocr) == ["ab12."]


def test_winner_sums_the_scores_of_the_words_of_a_pass(generate):
    # The first pass sums 2 * 60 + 2 * 60 = 240 against 3 * 70 = 210. Its highest word score and
    # its mean are both 120.
    passes = [
        pruned_page(("ab", (0, 0, 40, 20), 0.6), ("cd", (60, 0, 100, 20), 0.6)),
        pruned_page(("abc", (0, 0, 100, 20), 0.7)),
    ]
    out_hocr, _, _ = generate("winner", passes)
    assert _hocr_words(out_hocr) == ["ab", "cd"]


def test_merge_keeps_highest_confidence_box_per_location(generate):
    passes = [
        # Same location: the second pass wins on confidence. The second word of the first
        # pass is elsewhere on the page and must survive the NMS.
        pruned_page(("cat", (0, 0, 50, 20), 0.6), ("extra", (100, 50, 150, 70), 0.8)),
        pruned_page(("Katze", (0, 0, 50, 20), 0.95)),
    ]
    out_hocr, _, _ = generate("merge", passes)
    assert sorted(_hocr_words(out_hocr)) == ["Katze", "extra"]


def test_merge_drops_a_word_from_half_of_the_joint_area_on(generate):
    # The boxes of the upper pair share 30 of the 70 px that they cover together, and the boxes
    # of the lower pair 35 of 65 px.
    passes = [
        pruned_page(("apart", (0, 0, 50, 20), 0.9), ("weaker", (0, 40, 50, 60), 0.8)),
        pruned_page(("beside", (20, 0, 70, 20), 0.8), ("stronger", (15, 40, 65, 60), 0.9)),
    ]
    out_hocr, _, _ = generate("merge", passes)
    assert sorted(_hocr_words(out_hocr)) == ["apart", "beside", "stronger"]


def test_merge_stores_the_text_of_two_columns_column_by_column(generate):
    passes = [
        pruned_page(
            ("left1", (0, 0, 70, 20), 0.9),
            ("more", (80, 0, 160, 20), 0.9),
            ("left2", (0, 30, 160, 50), 0.9),
            ("left3", (0, 60, 160, 80), 0.9),
        ),
        pruned_page(
            ("right1", (280, 0, 440, 20), 0.9),
            ("right2", (280, 30, 440, 50), 0.9),
            ("right3", (280, 60, 440, 80), 0.9),
        ),
    ]
    _, sidecar, _ = generate("merge", passes, (440, 100))
    assert sidecar == "left1 more\nleft2\nleft3\n\nright1\nright2\nright3\n"


def test_merge_leaves_out_a_word_that_is_empty_after_cleaning(generate):
    passes = [
        pruned_page(("Cat", (0, 0, 40, 20), 0.9), ("\x00", (50, 0, 90, 20), 0.9)),
        pruned_page(),
    ]
    out_hocr, _, _ = generate("merge", passes)
    assert _hocr_words(out_hocr) == ["Cat"]


def test_merge_cleans_word_text_before_stripping_it(generate):
    # The NUL stops strip() from reaching the space until the text is cleaned.
    passes = [pruned_page(("\x00 Cat\n", (0, 0, 40, 20), 0.9)), pruned_page()]
    out_hocr, _, _ = generate("merge", passes)
    assert _hocr_words(out_hocr) == ["Cat"]


def test_merge_compares_boxes_clamped_to_the_page(generate):
    # A word box can run past the right edge of the 200 px page. Clamped, the box of the
    # second pass covers the word of the first and wins the NMS.
    passes = [
        pruned_page(("Cat", (150, 0, 200, 20), 0.9)),
        pruned_page(("Katze", (150, 0, 420, 20), 0.95)),
    ]
    out_hocr, _, _ = generate("merge", passes)
    assert _hocr_words(out_hocr) == ["Katze"]


def test_merge_breaks_a_confidence_tie_in_reading_order(generate):
    # PaddleOCR lists lines in detection order. These two overlap past the NMS threshold
    # with equal confidence, so the word that reads first wins.
    passes = [
        pruned_page(("second", (2, 1, 52, 21), 0.9), ("first", (0, 0, 50, 20), 0.9)),
        pruned_page(),
    ]
    out_hocr, _, _ = generate("merge", passes)
    assert _hocr_words(out_hocr) == ["first"]


def test_merge_ranks_a_word_with_a_letter_or_a_digit_before_punctuation(generate):
    # The first pass reads the two boxes of the second pass as punctuation alone, at a
    # higher confidence, so a rank by confidence alone keeps the punctuation. Katze, ends
    # with a mark, which a rank that asks isalnum() of the whole word counts as
    # punctuation. 2026 holds digits alone, which a rank by letters counts as punctuation.
    # The third word of the first pass overlaps nothing, so a merge that drops each word
    # of punctuation alone loses it.
    passes = [
        pruned_page(
            (",", (0, 0, 50, 20), 0.99),
            (".", (0, 40, 50, 60), 0.99),
            (".", (100, 70, 150, 90), 0.99),
        ),
        pruned_page(("Katze,", (0, 0, 50, 20), 0.97), ("2026", (0, 40, 50, 60), 0.97)),
    ]
    out_hocr, _, _ = generate("merge", passes)
    assert sorted(_hocr_words(out_hocr)) == [".", "2026", "Katze,"]


def test_check_options_rejects_unknown_strategy():
    with pytest.raises(ValueError, match="paddle_multi_lang_strategy"):
        ocrmypdf_plugin.check_options(_opts(paddle_multi_lang_strategy="vote"))


def test_single_server_keeps_the_engine_sidecar(generate):
    _, sidecar, _ = generate("winner", [_SPACED])
    assert sidecar == "a  b\n"


def test_winner_writes_the_line_text_of_the_winning_page(generate):
    _, sidecar, _ = generate("winner", [pruned_page(), _SPACED])
    assert sidecar == "a  b\n"


def test_winner_orders_the_winning_page_as_a_single_pass_does(generate):
    # One row, read B C A. A and B share a bottom edge, so the rows depend on the order
    # the lines arrive in, and a page ordered twice reads B A C.
    passes = [
        pruned_page(
            ("A", (100, 0, 150, 20), 0.9),
            ("B", (0, 14, 40, 20), 0.9),
            ("C", (50, 17, 90, 23), 0.9),
        ),
        pruned_page(),
    ]
    _, sidecar, _ = generate("winner", passes)
    assert sidecar == "B\nC\nA\n"


def test_merged_line_carries_the_slope_of_its_word_bottoms(generate):
    from lxml import html

    passes = [
        pruned_page(
            ("a", (0, 10, 40, 30), 0.9),
            ("b", (50, 6, 90, 26), 0.9),
            ("c", (100, 2, 140, 22), 0.9),
        ),
        pruned_page(),
    ]
    out_hocr, _, _ = generate("merge", passes)
    [line] = html.parse(str(out_hocr)).findall('.//{*}span[@class="ocr_line"]')
    # The bottom edges climb 4 px over the 50 px between the word centres.
    assert "; baseline -0.080000 " in line.get("title")


def test_merged_hocr_groups_words_into_lines(tmp_path):
    from lxml import html

    out = tmp_path / "m.hocr"
    words = [
        Word("hello", (0, 0, 50, 20), 90),
        Word("world", (60, 0, 110, 20), 90),
        Word("below", (0, 40, 50, 60), 90),
    ]
    write_document(_merged_hocr(words, "deu"), out, tmp_path / "m.txt", sidecar="")
    tree = html.parse(str(out))
    lines = tree.findall('.//{*}span[@class="ocr_line"]')
    assert len(lines) == 2  # not one line per word
    first_line_words = ["".join(s.itertext()) for s in lines[0].findall("{*}span")]
    assert first_line_words == ["hello", "world"]
