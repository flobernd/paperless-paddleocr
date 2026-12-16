"""Tesseract-grade line and column reconstruction.

The multi-language merge hands over a loose bag of recognised words, a
PaddleOCR-VL page its spotting lines, and ``hocr.order_page`` the blocks of a
page. This module rebuilds the reading structure: which items share a line,
which lines form a column within a vertical band, and the order to read them
in.

The rows follow the row-finding of Tesseract's ``textord/makerow.cpp``,
operating on the boxes of words, lines or blocks rather than on
connected-component blobs. The columns come from the gutters of the page: a
gutter is a strip of white space between two columns of running text over a
run of rows, and :func:`reading_blocks` states what makes a strip a gutter.
The public functions are generic over the caller's item type through
``bbox_of(item) -> BBox``, which gives the axis-aligned box of an item, so
:mod:`hocr`, :mod:`merge` and :mod:`vl_page` need no shared base class.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cache
from itertools import combinations, pairwise
from typing import Any

from paperless_paddleocr.paddle_engine.geometry import BBox

#: A word's vertical band may stick out of its row's band by this fraction
#: of the row height and still join it. Tesseract ``textord_overlap_x``.
OVERLAP_TOLERANCE = 0.375

#: In the reassignment pass a word moves to a better-fitting baseline only
#: when the predicted-vs-actual gap is within this fraction of its height.
REASSIGN_TOLERANCE = 0.5

#: Two rows merge when their mean baselines sit within this fraction of the
#: shorter row's height.
MERGE_TOLERANCE = 0.5


def fit_baseline(points: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """Ordinary-least-squares fit of ``y = slope * x + intercept``.

    Minimises vertical residuals, which gives the maximum-likelihood baseline
    under Gaussian box noise. Degenerate input (fewer than two points, or every
    point sharing one x) returns a flat line through the mean y.
    """
    n = len(points)
    if n == 0:
        return 0.0, 0.0
    sx = sum(x for x, _ in points)
    sy = sum(y for _, y in points)
    if n == 1:
        return 0.0, float(sy)
    sxx = sum(x * x for x, _ in points)
    sxy = sum(x * y for x, y in points)
    denom = n * sxx - sx * sx
    if denom == 0:
        return 0.0, sy / n
    slope = (n * sxy - sx * sy) / denom
    intercept = (sy - slope * sx) / n
    return slope, intercept


def fit_hocr_baseline(points: Sequence[tuple[float, float]], box: BBox) -> tuple[float, float]:
    """Fit ``points`` and express the baseline relative to ``box`` as hOCR does.

    Returns ``(slope, constant)`` where ``constant`` is the fitted y at the
    box's left edge, measured up from the box bottom. No points gives a flat
    baseline on the box bottom.
    """
    if not points:
        return 0.0, 0.0
    slope, intercept = fit_baseline(points)
    return slope, slope * box[0] + intercept - box[3]


@dataclass
class _Span:
    """One input item plus the geometry the row algorithm needs."""

    item: Any
    bbox: BBox
    baseline_y: float
    x_center: float
    height: float


@dataclass
class _Row:
    """A growing reading row: its members, vertical band, and baseline fit."""

    spans: list[_Span] = field(default_factory=list)
    y0: float = 0.0
    y1: float = 0.0
    slope: float = 0.0
    intercept: float = 0.0

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)

    @property
    def mean_baseline(self) -> float:
        return sum(s.baseline_y for s in self.spans) / len(self.spans)

    def append_extend(self, span: _Span) -> None:
        """Add a span during the greedy pass and grow the vertical band."""
        if not self.spans:
            self.y0, self.y1 = float(span.bbox[1]), float(span.bbox[3])
        else:
            self.y0 = min(self.y0, span.bbox[1])
            self.y1 = max(self.y1, span.bbox[3])
        self.spans.append(span)

    def refresh(self) -> None:
        """Recompute the vertical band and baseline fit from current members."""
        self.y0 = float(min(s.bbox[1] for s in self.spans))
        self.y1 = float(max(s.bbox[3] for s in self.spans))
        self.slope, self.intercept = fit_baseline([(s.x_center, s.baseline_y) for s in self.spans])

    def predict(self, x: float) -> float:
        """Baseline y predicted at horizontal position ``x``."""
        return self.slope * x + self.intercept


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    """Length of the overlap of intervals ``[a0, a1]`` and ``[b0, b1]``."""
    return max(0.0, min(a1, b1) - max(a0, b0))


def _make_spans[T](
    items: Sequence[T],
    bbox_of: Callable[[T], BBox],
) -> list[_Span]:
    spans: list[_Span] = []
    for item in items:
        box = bbox_of(item)
        x0, y0, x1, y1 = box
        spans.append(
            _Span(
                item=item,
                bbox=box,
                baseline_y=float(y1),
                x_center=(x0 + x1) / 2.0,
                height=max(1.0, float(y1 - y0)),
            ),
        )
    return spans


def _assign_overlap_rows(spans: list[_Span]) -> list[_Row]:
    """Step 2: greedy overlap row assignment (Tesseract ``most_overlapping_row``)."""
    rows: list[_Row] = []
    for span in sorted(spans, key=lambda s: s.baseline_y):
        best_row: _Row | None = None
        best_ov = 0.0
        for row in rows:
            ov = _overlap(span.bbox[1], span.bbox[3], row.y0, row.y1)
            if best_row is None or ov > best_ov:
                best_row, best_ov = row, ov
        # A row candidate needs actual vertical overlap: with best_ov == 0 the
        # tolerance test degenerates to a pure height comparison and glues
        # isolated small words (page numbers, footnote marks) onto whichever
        # row happens to be first in the list.
        if best_row is not None and best_ov > 0.0:
            non_overlap = span.height - best_ov
            if non_overlap <= OVERLAP_TOLERANCE * best_row.height:
                best_row.append_extend(span)
                continue
        new_row = _Row()
        new_row.append_extend(span)
        rows.append(new_row)
    return rows


def _reassign(rows: list[_Row]) -> list[_Row]:
    """Step 4: move each word to its best-fitting baseline (Tesseract ``cleanup_rows``)."""
    buckets: list[list[_Span]] = [[] for _ in rows]
    for cur_idx, row in enumerate(rows):
        for span in row.spans:
            best_idx = cur_idx
            best_dist = abs(span.baseline_y - rows[cur_idx].predict(span.x_center))
            for idx, other in enumerate(rows):
                dist = abs(span.baseline_y - other.predict(span.x_center))
                if dist < best_dist:
                    best_dist, best_idx = dist, idx
            target = best_idx if best_dist <= REASSIGN_TOLERANCE * span.height else cur_idx
            buckets[target].append(span)
    rebuilt = [_Row(spans=bucket) for bucket in buckets if bucket]
    for row in rebuilt:
        row.refresh()
    return rebuilt


def _merge_rows(rows: list[_Row]) -> list[_Row]:
    """Step 5: merge rows split by the greedy pass (Tesseract ``expand_rows``)."""
    merged: list[_Row] = []
    for row in sorted(rows, key=lambda r: r.mean_baseline):
        if merged:
            prev = merged[-1]
            limit = MERGE_TOLERANCE * min(prev.height, row.height)
            if abs(prev.mean_baseline - row.mean_baseline) < limit:
                prev.spans.extend(row.spans)
                prev.refresh()
                continue
        merged.append(row)
    return merged


def _order(rows: list[_Row]) -> list[list[_Span]]:
    """Step 6: rows top-to-bottom, spans left-to-right.

    Sorted by mean member baseline rather than the fitted intercept: the
    intercept extrapolates to x = 0, which on a skewed page shifts long rows
    by slope * x relative to short rows evaluated at their own position.
    The mean baseline compares rows in the same frame the merge pass uses.
    """
    ordered = sorted(rows, key=lambda r: r.mean_baseline)
    return [sorted(row.spans, key=lambda s: s.bbox[0]) for row in ordered]


def _group_spans[T](
    items: Sequence[T],
    bbox_of: Callable[[T], BBox],
) -> list[list[_Span]]:
    spans = _make_spans(items, bbox_of)
    if not spans:
        return []
    if len(spans) == 1:
        return [spans]
    rows = _assign_overlap_rows(spans)
    for row in rows:
        row.refresh()
    rows = _reassign(rows)
    rows = _merge_rows(rows)
    return _order(rows)


def group_into_lines[T](
    items: Sequence[T],
    bbox_of: Callable[[T], BBox],
) -> list[list[T]]:
    """Cluster loose words into reading lines, ordered top-to-bottom.

    Each returned line's items are ordered left-to-right. The original
    ``items`` are returned untouched, and no new objects are constructed.
    """
    return [[s.item for s in row] for row in _group_spans(items, bbox_of)]


#: Two items of a row whose gap is under this fraction of the height of the taller one belong to
#: one run of text, as two words of a line do, so the gap between two words of a headline is
#: measured against the headline. A gutter is at least this many line heights wide.
MIN_GAP_RATIO = 0.6

#: Absolute floor for a gutter width, in pixels.
MIN_GUTTER_PX = 8

#: White space of this many line heights between two rows ends a strip, so a line that stands
#: apart below two blocks, such as the subject below two address blocks, reads after both.
STRIP_BREAK_RATIO = 2.0

#: The text on the right of an evidence row starts within this many line heights of the strip.
#: The lines of a column start at one left edge, while the gaps between the words of justified
#: text start anywhere.
EDGE_TOLERANCE = 0.5

#: A strip needs this many evidence rows to be a gutter, whatever its width.
MIN_BAND_ROWS = 3

#: The width of a gutter in line heights times the count of its evidence rows reaches this
#: floor, because a wide gap is rare by chance over a few rows and a narrow one over many.
EVIDENCE_FLOOR = 16.0

#: A row of running text holds runs of text at least this many line heights long together,
#: longer than most labels, numbers and dates.
RUNNING_TEXT_LENGTH = 5.0

#: A row of running text has runs that cover at least this share of the row from the start of
#: its first run to the end of its last, a share that the cells of a table row with three
#: columns or more stay under.
RUNNING_TEXT_FILL = 0.5

#: A side of a gutter holds running text where at least this share of its rows does, so the
#: short last line of a paragraph does not keep a column from being cut.
RUNNING_TEXT_ROWS = 0.5

#: Two items of a row whose gap is under this fraction of the height of the taller one belong
#: to one joined run, as the words of a justified line do, while the cells of a table row
#: stand further apart.
RUNNING_TEXT_JOIN = 1.5

#: A side of a gutter holds running text only where at least this share of its rows holds a
#: joined run of RUNNING_TEXT_LENGTH line heights. The cells of half a table row can add up
#: to that length, and a justified line of a few long words can leave gaps as wide as those
#: of a table, so a share of the rows tells a column of text from half a table.
RUNNING_TEXT_JOINED_ROWS = 0.25


@dataclass(frozen=True)
class _Gutter:
    """A strip of white space over ``rows[top:bottom]`` from ``lo`` to ``hi``.

    ``evidence`` counts its evidence rows.
    """

    top: int
    bottom: int
    lo: float
    hi: float
    evidence: int


def _runs(row: list[_Span], ratio: float) -> list[tuple[float, float]]:
    """The x ranges of the runs of text of a row, from left to right.

    An item joins the run before it where its gap to that run is under ``ratio`` times the
    larger of its height and the height of the item read just before it.
    """
    runs: list[tuple[float, float]] = []
    previous_height = 0.0
    for span in row:
        x0, x1 = span.bbox[0], span.bbox[2]
        if runs and x0 - runs[-1][1] < ratio * max(previous_height, span.height):
            runs[-1] = (runs[-1][0], max(runs[-1][1], x1))
        else:
            runs.append((x0, x1))
        previous_height = span.height
    return runs


def _clear_parts(
    runs: list[tuple[float, float]], lo: float, hi: float, min_width: float
) -> list[tuple[float, float]]:
    """The parts of the range from ``lo`` to ``hi`` into which no run reaches.

    Each part is at least ``min_width`` wide, and the parts come from left to right.
    """
    parts: list[tuple[float, float]] = []
    cursor = lo
    for x0, x1 in runs:
        if x1 <= lo:
            continue
        if x0 >= hi:
            break
        if x0 - cursor >= min_width:
            parts.append((cursor, x0))
        cursor = max(cursor, x1)
    if hi - cursor >= min_width:
        parts.append((cursor, hi))
    return parts


def _cross_gaps(
    upper: list[tuple[float, float]], lower: list[tuple[float, float]], min_width: float
) -> list[tuple[float, float]]:
    """The gaps that the runs of two rows leave clear.

    Each gap is at least ``min_width`` wide, and the gaps come from left to right.
    """
    clusters: list[tuple[float, float]] = []
    for x0, x1 in sorted(upper + lower):
        if clusters and x0 < clusters[-1][1]:
            clusters[-1] = (clusters[-1][0], max(clusters[-1][1], x1))
        else:
            clusters.append((x0, x1))
    return [
        (left[1], right[0]) for left, right in pairwise(clusters) if right[0] - left[1] >= min_width
    ]


def _strips(
    rows: list[list[_Span]],
    tops: list[int],
    bottoms: list[int],
    overlapping: list[list[int]],
    line_height: float,
) -> set[tuple[int, int, float, float]]:
    """Each strip of a region as ``(top, bottom, lo, hi)``.

    A strip is the range from ``lo`` to ``hi`` over ``rows[top:bottom]``, into which no run of
    text of those rows reaches. ``tops`` and ``bottoms`` hold the vertical extent of each row,
    and ``overlapping[i]`` lists the rows that overlap row ``i`` vertically.
    """
    min_width = max(MIN_GUTTER_PX, MIN_GAP_RATIO * line_height)
    runs = [_runs(row, MIN_GAP_RATIO) for row in rows]
    strips: set[tuple[int, int, float, float]] = set()
    for top, row_runs in enumerate(runs):
        starts = {
            (left[1], right[0])
            for left, right in pairwise(row_runs)
            if right[0] - left[1] >= min_width
        }
        # The lines of two offset columns, and a tall heading and the lines beside it, fall
        # into rows that overlap, so their gutter starts at the upper one of two such rows.
        for other in overlapping[top]:
            if other > top:
                starts |= set(_cross_gaps(row_runs, runs[other], min_width))
        pending = [(top + 1, lo, hi) for lo, hi in starts]
        queued: set[tuple[int, float, float]] = set()
        while pending:
            k, lo, hi = pending.pop()
            while k < len(rows) and tops[k] - bottoms[k - 1] < STRIP_BREAK_RATIO * line_height:
                parts = _clear_parts(runs[k], lo, hi, min_width)
                if not parts:
                    break
                for part in parts[1:]:
                    if (k + 1, *part) not in queued:
                        queued.add((k + 1, *part))
                        pending.append((k + 1, *part))
                # The rows above start their text on the right at hi and are no evidence at an
                # edge further left, so the strip as it stood is a strip of its own.
                if any(hi - part_hi > EDGE_TOLERANCE * line_height for _, part_hi in parts):
                    strips.add((top, k, lo, hi))
                lo, hi = parts[0]
                k += 1
            strips.add((top, k, lo, hi))
    return strips


def _gutters(rows: list[list[_Span]], line_height: float) -> list[_Gutter]:
    """The gutters of a region in the order in which they cut it.

    The gutter over the most rows comes first, so a gutter that spans the page cuts it before a
    gutter inside one of its columns.
    """
    tops = [min(s.bbox[1] for s in row) for row in rows]
    bottoms = [max(s.bbox[3] for s in row) for row in rows]
    # The rows stand in the order of their baselines, so the row of a tall heading can come
    # after rows of the lines beside it and overlap rows that are not its neighbours.
    overlapping: list[list[int]] = [[] for _ in rows]
    for upper, lower in combinations(range(len(rows)), 2):
        if tops[lower] < bottoms[upper]:
            overlapping[upper].append(lower)
            overlapping[lower].append(upper)

    # Strips that share an edge share the evidence test of each row.
    @cache
    def on_left(r: int, lo: float) -> bool:
        return any(s.bbox[2] <= lo for s in rows[r])

    @cache
    def starts_at(r: int, hi: float) -> bool:
        right = [s.bbox[0] for s in rows[r] if s.bbox[0] >= hi]
        return bool(right) and min(right) - hi <= EDGE_TOLERANCE * line_height

    gutters: list[_Gutter] = []
    for top, bottom, lo, hi in _strips(rows, tops, bottoms, overlapping, line_height):
        evidence, last = 0, top
        for r in range(top, bottom):
            # The line on the left of two offset columns, or a heading beside several lines,
            # stands in a row that overlaps this one.
            left = on_left(r, lo) or any(
                top <= o < bottom and on_left(o, lo) for o in overlapping[r]
            )
            if left and starts_at(r, hi):
                evidence += 1
                last = r
        if evidence >= MIN_BAND_ROWS and (hi - lo) / line_height * evidence >= EVIDENCE_FLOOR:
            gutters.append(_Gutter(top, bottom, lo, hi, evidence))
            # The short cells of a form right below two blocks of text can keep the sides of
            # their shared strip from holding running text, so the strip up to its last
            # evidence row is a gutter of its own, tried after the full one.
            if last + 1 < bottom:
                gutters.append(_Gutter(top, last + 1, lo, hi, evidence))
    gutters.sort(key=lambda g: (g.top - g.bottom, -(g.hi - g.lo) * g.evidence, g.lo, g.top))
    return gutters


def _row_text(row: list[_Span], line_height: float) -> tuple[bool, bool]:
    """The two tests of running text on a row of one side of a gutter.

    The first tells whether the row holds long runs that cover it, the second whether it holds
    one long joined run.
    """
    runs = _runs(row, MIN_GAP_RATIO)
    text = sum(x1 - x0 for x0, x1 in runs)
    extent = runs[-1][1] - runs[0][0]
    filled = text >= RUNNING_TEXT_LENGTH * line_height and text >= RUNNING_TEXT_FILL * extent
    longest = max(x1 - x0 for x0, x1 in _runs(row, RUNNING_TEXT_JOIN))
    return filled, longest >= RUNNING_TEXT_LENGTH * line_height


def _cut(rows: list[list[_Span]], line_height: float) -> list[list[list[_Span]]]:
    """The blocks of a region in reading order.

    The first gutter with running text on both sides cuts the region into the rows above it, the
    text on its left, the text on its right and the rows below it, each cut in the same way. A
    side holds running text where a share of its rows holds long runs that cover the row, and a
    share holds one long joined run, so the short cells of a form or a table do not count.
    """
    if len(rows) < MIN_BAND_ROWS:
        return [rows]

    # Candidate gutters that share an edge share the side test of each row.
    @cache
    def row_text(r: int, edge: float, is_left: bool) -> tuple[bool, bool] | None:
        side = [s for s in rows[r] if (s.bbox[2] <= edge if is_left else s.bbox[0] >= edge)]
        return _row_text(side, line_height) if side else None

    def running_text(gutter: _Gutter, is_left: bool) -> bool:
        edge = gutter.lo if is_left else gutter.hi
        tests = [
            test
            for r in range(gutter.top, gutter.bottom)
            if (test := row_text(r, edge, is_left)) is not None
        ]
        filled = sum(f for f, _ in tests)
        joined = sum(j for _, j in tests)
        count = len(tests)
        return filled >= RUNNING_TEXT_ROWS * count and joined >= RUNNING_TEXT_JOINED_ROWS * count

    for gutter in _gutters(rows, line_height):
        if running_text(gutter, is_left=True) and running_text(gutter, is_left=False):
            band = rows[gutter.top : gutter.bottom]
            left = [[s for s in row if s.bbox[2] <= gutter.lo] for row in band]
            right = [[s for s in row if s.bbox[0] >= gutter.hi] for row in band]
            left = [row for row in left if row]
            right = [row for row in right if row]
            regions = (rows[: gutter.top], left, right, rows[gutter.bottom :])
            return [block for region in regions if region for block in _cut(region, line_height)]
    return [rows]


def _band_blocks(rows: list[list[_Span]]) -> list[list[list[_Span]]]:
    """The blocks of the rows of a page in reading order, cut at its gutters."""
    line_height = statistics.median(s.height for row in rows for s in row)
    return _cut(rows, line_height)


def reading_blocks[T](
    items: Sequence[T],
    bbox_of: Callable[[T], BBox],
) -> list[list[list[T]]]:
    """Blocks of reading lines in reading order.

    A gutter is a strip of white space at least ``MIN_GAP_RATIO`` line
    heights wide, where a line height is the median height of the items of
    the page. The strip starts at a row with text on both of its sides, or
    at the upper one of two rows that overlap and both leave it clear, as
    the lines of two offset columns and a tall heading beside the lines of
    the next column do. It runs down through each row that leaves part of
    it clear, also a row with text on one side alone. It ends above a row
    that fills it and above white space of ``STRIP_BREAK_RATIO`` line
    heights between two rows. The strip is a gutter where ``MIN_BAND_ROWS``
    rows or more have text on the left, in the row or in a row of the strip
    that overlaps it, and have their text on the right start at its right
    edge, and its width in line heights times the count of those rows
    reaches ``EVIDENCE_FLOOR``. The strip of a gutter up to the last of
    those rows is a gutter as well, so the short cells of a form right
    below two blocks of text do not keep the blocks from being cut.

    The tallest gutter whose two sides hold running text cuts the page, and
    the rows above it, the text on its left, the text on its right and the
    rows below it read in that order, each cut in the same way. A side holds
    running text where half of its rows hold text at least
    ``RUNNING_TEXT_LENGTH`` line heights long that covers half of the row,
    and a quarter of its rows hold one run of that length whose gaps are
    under ``RUNNING_TEXT_JOIN`` heights, so the short cells of a form or a
    table read by row. A page without such a gutter is one flow block, so
    plain documents are unaffected.
    """
    rows = _group_spans(items, bbox_of)
    if not rows:
        return []
    return [[[s.item for s in row] for row in block] for block in _band_blocks(rows)]
