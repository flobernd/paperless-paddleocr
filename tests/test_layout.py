"""Unit tests for paddle_engine.layout line and column reconstruction.

Test items are bare ``BBox`` tuples, and the identity ``_box`` adapter keeps
the cases readable.
"""

from __future__ import annotations

from paperless_paddleocr.paddle_engine.layout import (
    fit_baseline,
    group_into_lines,
    reading_blocks,
)


def _box(b):
    return b


# --- fit_baseline ---------------------------------------------------------


def test_fit_baseline_sloped_line():
    # points lie exactly on y = 2x + 10
    slope, intercept = fit_baseline([(0.0, 10.0), (10.0, 30.0), (20.0, 50.0)])
    assert abs(slope - 2.0) < 1e-9
    assert abs(intercept - 10.0) < 1e-9


def test_fit_baseline_single_point_is_flat():
    assert fit_baseline([(7.0, 42.0)]) == (0.0, 42.0)


def test_fit_baseline_empty_is_zero():
    assert fit_baseline([]) == (0.0, 0.0)


def test_fit_baseline_all_same_x_is_flat_through_mean():
    slope, intercept = fit_baseline([(5.0, 10.0), (5.0, 20.0), (5.0, 30.0)])
    assert slope == 0.0
    assert abs(intercept - 20.0) < 1e-9


# --- group_into_lines -----------------------------------------------------


def test_group_into_lines_two_separate_lines_ordered():
    a1, a2 = (0, 10, 40, 30), (50, 10, 90, 30)
    b1, b2 = (0, 60, 40, 80), (50, 60, 90, 80)
    # deliberately shuffled input
    lines = group_into_lines([b2, a2, b1, a1], bbox_of=_box)
    assert lines == [[a1, a2], [b1, b2]]


def test_group_into_lines_mixed_font_sizes_share_one_line():
    normal = (0, 10, 40, 30)  # height 20, bottom 30
    tall = (50, 0, 90, 30)  # height 30, bottom 30, the same baseline
    assert group_into_lines([normal, tall], bbox_of=_box) == [[normal, tall]]


def test_group_into_lines_merges_a_jitter_split_line():
    # the greedy overlap pass splits these, and the merge pass recombines them
    left = (0, 10, 40, 30)  # baseline 30
    right = (50, 18, 90, 38)  # baseline 38, overlaps too little to join
    assert group_into_lines([left, right], bbox_of=_box) == [[left, right]]


def test_group_into_lines_handles_a_slightly_rotated_page():
    top = [
        (0, 10, 40, 30),
        (60, 14, 100, 34),
        (120, 18, 160, 38),
        (180, 22, 220, 42),
        (240, 26, 280, 46),
        (300, 30, 340, 50),
    ]
    bottom = [
        (0, 210, 40, 230),
        (60, 214, 100, 234),
        (120, 218, 160, 238),
        (180, 222, 220, 242),
        (240, 226, 280, 246),
        (300, 230, 340, 250),
    ]
    assert group_into_lines(top + bottom, bbox_of=_box) == [top, bottom]


def test_group_into_lines_keeps_two_rows_apart_where_a_tall_label_touches_the_lower_one():
    # Two rows of a table, a label and an amount each. The box of the tall label reaches 1 px
    # into the amount of the lower row, so the overlap pass puts the label into that row, and
    # the baseline of the upper amount takes it back.
    rent, rent_amount = (0, 0, 100, 40), (150, 6, 250, 35)
    fees, fees_amount = (0, 42, 100, 54), (150, 39, 250, 53)
    lines = group_into_lines([rent, rent_amount, fees, fees_amount], bbox_of=_box)
    assert lines == [[rent, rent_amount], [fees, fees_amount]]


def test_group_into_lines_word_with_no_overlap_starts_its_own_row():
    # A tall first row and a small word far below it. The small word overlaps
    # nothing, but its height (20) is under OVERLAP_TOLERANCE * 60, so a row
    # test without the overlap check glues the small word into the first row.
    title = (0, 0, 200, 60)
    page_number = (0, 200, 20, 220)
    assert group_into_lines([title, page_number], bbox_of=_box) == [[title], [page_number]]


def test_skewed_line_reads_after_a_short_line_sitting_above_it():
    # A gently sloped line in a right-hand column plus a short word fully
    # above it. The sloped row's baseline extrapolated to x=0 (about 98) is
    # smaller than the short row's local baseline (110), so an order by the
    # intercept reads the sloped line first even though it sits below.
    line_a = [(1550, 110, 1650, 130), (1950, 118, 2050, 138), (2350, 126, 2450, 146)]
    word_b = (1550, 90, 1650, 110)
    lines = group_into_lines([*line_a, word_b], bbox_of=_box)
    flat = [w for line in lines for w in line]
    assert flat == [word_b, *line_a]


# --- reading_blocks -------------------------------------------------------


def _two_col_rows(count, y_start=0):
    left, right, items = [], [], []
    for i in range(count):
        y0, y1 = y_start + i * 30, y_start + i * 30 + 20
        lw, rw = (0, y0, 160, y1), (240, y0, 400, y1)
        items += [lw, rw]
        left.append([lw])
        right.append([rw])
    return items, left, right


def test_reading_blocks_empty_and_single():
    assert reading_blocks([], bbox_of=_box) == []
    assert reading_blocks([(0, 0, 10, 10)], bbox_of=_box) == [[[(0, 0, 10, 10)]]]


def test_reading_blocks_header_columns_above_full_width_body():
    # The head of a business letter: the sender block and the recipient block side by side
    # above a body of the full width read block by block before the body.
    items, left, right = _two_col_rows(4)
    body = [(0, 130, 400, 150), (0, 160, 400, 180), (0, 190, 400, 210)]
    blocks = reading_blocks(items + body, bbox_of=_box)
    assert blocks == [left, right, [[b] for b in body]]


def test_reading_blocks_full_width_title_precedes_columns():
    title = (0, -40, 400, -20)
    items, left, right = _two_col_rows(9)
    blocks = reading_blocks([title, *items], bbox_of=_box)
    assert blocks == [[[title]], left, right]


def test_reading_blocks_row_across_a_gutter_ends_the_columns_above_it():
    upper, upper_left, upper_right = _two_col_rows(4)
    across = [(0, 120, 160, 140), (150, 120, 250, 140), (240, 120, 400, 140)]
    lower, lower_left, lower_right = _two_col_rows(4, y_start=150)
    blocks = reading_blocks(upper + across + lower, bbox_of=_box)
    assert blocks == [upper_left, upper_right, [across], lower_left, lower_right]


def test_reading_blocks_short_side_by_side_run_stays_flow():
    # Two rows with text on both sides of a gap of 9 line heights give it an evidence of 18,
    # above EVIDENCE_FLOOR, and the third row holds text on the right alone. Two evidence rows
    # are fewer than MIN_BAND_ROWS, so the count of evidence rows alone keeps the three rows in
    # one block, read line by line.
    items = [
        (0, 0, 160, 20),
        (340, 0, 500, 20),
        (0, 30, 160, 50),
        (340, 30, 500, 50),
        (340, 60, 500, 80),
    ]
    blocks = reading_blocks(items, bbox_of=_box)
    assert blocks == [[[items[0], items[1]], [items[2], items[3]], [items[4]]]]


def _column(x0, x1, count, top=0):
    """The boxes of count lines from x0 to x1, 20 px high at a pitch of 30 px from top down."""
    return [(x0, top + i * 30, x1, top + i * 30 + 20) for i in range(count)]


def _lines(column):
    """The block of a column whose rows hold one box each."""
    return [[box] for box in column]


def _across(*columns):
    """The one block of columns of equal length read row by row."""
    return [list(row) for row in zip(*columns, strict=True)]


def test_reading_blocks_gutter_of_one_line_height_reads_by_column_over_16_rows():
    # The gutter of 20 px is one line height and 3.2% of the 620 px span of the page. Sixteen
    # rows give it an evidence of 16, the floor.
    left, right = _column(0, 300, 16), _column(320, 620, 16)
    assert reading_blocks(left + right, bbox_of=_box) == [_lines(left), _lines(right)]


def test_reading_blocks_gutter_of_one_line_height_reads_across_over_15_rows():
    left, right = _column(0, 300, 15), _column(320, 620, 15)
    assert reading_blocks(left + right, bbox_of=_box) == [_across(left, right)]


def test_reading_blocks_gutter_of_0_6_line_heights_reads_by_column():
    left, right = _column(0, 300, 34), _column(312, 612, 34)
    assert reading_blocks(left + right, bbox_of=_box) == [_lines(left), _lines(right)]


def test_reading_blocks_gap_of_0_5_line_heights_reads_across():
    # 34 rows give the gap an evidence of 17, above the floor, so its width alone decides.
    left, right = _column(0, 300, 34), _column(310, 610, 34)
    assert reading_blocks(left + right, bbox_of=_box) == [_across(left, right)]


def test_reading_blocks_line_that_leaves_less_than_the_minimum_width_ends_the_strip():
    # The line below the left column ends 10 px left of the right column, which is under
    # 0.6 line heights and over the 8 px of MIN_GUTTER_PX.
    items, left, right = _two_col_rows(34)
    line = (0, 1020, 230, 1040)
    assert reading_blocks([*items, line], bbox_of=_box) == [left, right, [[line]]]


def test_reading_blocks_rows_of_a_label_and_a_value_read_by_row():
    # A label of 3 line heights is shorter than running text, and a value of 7 is longer.
    labels, values = _column(0, 60, 4), _column(160, 300, 4)
    assert reading_blocks(labels + values, bbox_of=_box) == [_across(labels, values)]


def test_reading_blocks_blocks_of_long_lines_read_as_blocks():
    # The last line of each block is short, as the last line of a paragraph is.
    left = [(0, 0, 160, 20), (0, 30, 160, 50), (0, 60, 160, 80), (0, 90, 60, 110)]
    right = [(260, 0, 420, 20), (260, 30, 420, 50), (260, 60, 420, 80), (260, 90, 320, 110)]
    assert reading_blocks(left + right, bbox_of=_box) == [_lines(left), _lines(right)]


def test_reading_blocks_table_rows_with_a_long_first_cell_read_by_row():
    # The two cells right of the first gap are 160 px long together and cover 42% of their
    # part of the row.
    cells = [_column(0, 200, 6), _column(260, 380, 6), _column(600, 640, 6)]
    items = [box for column in cells for box in column]
    assert reading_blocks(items, bbox_of=_box) == [_across(*cells)]


def test_reading_blocks_cuts_the_tallest_gutter_first():
    # The shape of a news page: two columns of the full height beside a caption above two
    # more columns. The gutter between the lower columns is the widest, so an order by
    # evidence alone cuts it first.
    first, second = _column(0, 200, 14), _column(230, 430, 14)
    caption = _column(460, 890, 2)
    third, fourth = _column(460, 630, 12, top=60), _column(690, 890, 12, top=60)
    blocks = reading_blocks(first + second + caption + third + fourth, bbox_of=_box)
    assert blocks == [_lines(first), _lines(second), _lines(caption), _lines(third), _lines(fourth)]


def test_reading_blocks_line_two_line_heights_below_two_blocks_reads_after_both():
    items, left, right = _two_col_rows(4)
    line = (0, 150, 160, 170)
    assert reading_blocks([*items, line], bbox_of=_box) == [left, right, [[line]]]


def test_reading_blocks_line_one_line_height_below_two_blocks_joins_the_left_block():
    items, left, right = _two_col_rows(4)
    line = (0, 130, 160, 150)
    assert reading_blocks([*items, line], bbox_of=_box) == [[*left, [line]], right]


def test_reading_blocks_gap_between_two_tall_items_is_no_gutter():
    # The gap of 30 px is under 0.6 times the height of the two items and ends at the right
    # edge of the gutter below them. Measured against the line height of the page, it would
    # be a strip that goes on down that gutter.
    tall = [(0, 0, 210, 60), (240, 0, 400, 60)]
    items, left, right = _two_col_rows(11, y_start=70)
    assert reading_blocks(tall + items, bbox_of=_box) == [[tall], left, right]


def test_reading_blocks_row_below_two_columns_with_a_gap_inside_the_gutter_stays_whole():
    # The gap of the last row starts at the left edge of the gutter and ends 2 line heights
    # left of its right edge.
    items, left, right = _two_col_rows(8)
    row = [(0, 240, 160, 260), (200, 240, 400, 260)]
    assert reading_blocks(items + row, bbox_of=_box) == [left, right, [row]]


def test_reading_blocks_strip_goes_on_in_each_clear_part_of_a_row():
    # The second row of the left column holds a gap as wide as the gutter, so the strip that
    # starts at the first row goes on in that gap and in the gutter.
    left = [
        [(0, 0, 60, 20)],
        [(0, 30, 100, 50), (140, 30, 300, 50)],
        [(0, 60, 300, 80)],
        [(0, 90, 300, 110)],
        [(0, 120, 300, 140)],
        [(0, 150, 300, 170)],
        [(0, 180, 300, 200)],
        [(0, 210, 300, 230)],
        [(0, 240, 300, 260)],
    ]
    right = [
        (340, 0, 640, 20),
        (340, 30, 640, 50),
        (340, 60, 640, 80),
        (340, 90, 640, 110),
        (340, 120, 640, 140),
        (340, 150, 640, 170),
        (340, 180, 640, 200),
        (340, 210, 640, 230),
        (340, 240, 640, 260),
    ]
    items = [box for row in left for box in row] + right
    assert reading_blocks(items, bbox_of=_box) == [left, _lines(right)]


def test_reading_blocks_strip_goes_on_in_the_clear_part_left_of_a_word_gap():
    # The boxes of the test above reflected at x 320: the gutter is the left one of the two
    # clear parts of the second row.
    left = _column(0, 300, 9)
    right = [
        [(580, 0, 640, 20)],
        [(340, 30, 500, 50), (540, 30, 640, 50)],
        [(340, 60, 640, 80)],
        [(340, 90, 640, 110)],
        [(340, 120, 640, 140)],
        [(340, 150, 640, 170)],
        [(340, 180, 640, 200)],
        [(340, 210, 640, 230)],
        [(340, 240, 640, 260)],
    ]
    items = left + [box for row in right for box in row]
    assert reading_blocks(items, bbox_of=_box) == [_lines(left), right]


def test_reading_blocks_table_whose_halves_add_up_to_running_text_reads_by_row():
    # Four cells of 3 line heights at gaps of 2 line heights: each half of a row holds 6 line
    # heights of text over 75% of its part of the row, and no run of 5 line heights.
    cells = [_column(0, 60, 8), _column(100, 160, 8), _column(200, 260, 8), _column(300, 360, 8)]
    items = [box for column in cells for box in column]
    assert reading_blocks(items, bbox_of=_box) == [_across(*cells)]


def test_reading_blocks_columns_whose_lines_share_no_row_read_by_column():
    # The lines of the right column sit 15 px lower, three quarters of a line height, so each
    # line stands in a row of its own.
    left, right = _column(0, 300, 20), _column(360, 660, 20, top=15)
    assert reading_blocks(left + right, bbox_of=_box) == [_lines(left), _lines(right)]


def test_reading_blocks_line_clear_above_two_columns_reads_first():
    # The line ends 10 px above the first row of the columns, so the two rows do not overlap,
    # and the white space right of the line starts no strip.
    line = (0, -30, 200, -10)
    items, left, right = _two_col_rows(8)
    assert reading_blocks([line, *items], bbox_of=_box) == [[[line]], left, right]


def test_reading_blocks_column_beside_a_tall_first_line_on_its_left_reads_whole():
    # The tall line shares a row with the second right line, and the first right line stands in
    # a row above that overlaps it. The second right line ends 10 px short of the first, the
    # shape at which a start that takes a gap only where each of the two rows gives one of its
    # edges starts the gutter one row lower.
    left = [(0, 0, 200, 45), *_column(0, 200, 3, top=60)]
    right = [(300, 0, 500, 20), (300, 30, 490, 50), *_column(300, 500, 3, top=60)]
    assert reading_blocks(left + right, bbox_of=_box) == [_lines(left), _lines(right)]


def test_reading_blocks_column_beside_a_box_atop_its_left_neighbour_reads_whole():
    # The box of 90 px sorts by its baseline below the rows of the first three right lines,
    # and its row overlaps each of them.
    left = [(0, 0, 200, 90), *_column(0, 200, 4, top=120)]
    right = _column(300, 500, 8)
    assert reading_blocks(left + right, bbox_of=_box) == [_lines(left), _lines(right)]


def test_reading_blocks_box_beside_three_lines_reads_by_column():
    # The box shares a row with the third line, and that row overlaps the rows of the first two
    # lines. The row of the first line is no neighbour of it, so it gives evidence only through
    # an overlapping row further down, and the gutter needs all three evidence rows.
    box = (0, 0, 200, 80)
    lines = _column(320, 520, 3)
    assert reading_blocks([box, *lines], bbox_of=_box) == [[[box]], _lines(lines)]


def test_reading_blocks_two_blocks_above_a_form_read_as_blocks():
    # The form stands 1.5 line heights below the blocks, so the strip between the blocks runs
    # on over its five rows, and the four rows of running text of each side are under half of
    # the nine rows of the strip.
    sender, recipient = _column(0, 160, 4), _column(240, 400, 4)
    labels, values = _column(0, 60, 5, top=140), _column(340, 400, 5, top=140)
    blocks = reading_blocks(sender + recipient + labels + values, bbox_of=_box)
    assert blocks == [_lines(sender), _lines(recipient), _across(labels, values)]
