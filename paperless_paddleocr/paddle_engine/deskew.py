"""Projection-profile skew estimation for ocrmypdf's deskew hook.

The classic Postl method: rotate a downscaled binarised page through
candidate angles and score how sharply ink concentrates into rows (sum of
squared differences of adjacent row-ink counts). Text lines give a strong
peak at the deskewed angle. The estimator uses PIL and numpy alone, so it is
exact to test in CI.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

#: Scans are rarely skewed beyond a few degrees. A wider search would start
#: locking onto rotated tables and figures instead of the text body.
MAX_SKEW_DEGREES = 5.0
_COARSE_STEP = 0.5
_FINE_STEP = 0.1
#: Skew is a property of the whole page, so full resolution adds cost and no signal.
_TARGET_WIDTH = 1200


def _score(img: Image.Image, angle: float) -> float:
    rotated = img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)
    # Row brightness rather than row ink: the adjacent-row differences only
    # flip sign, so the squared score is identical and no int64 page copy
    # is needed.
    profile = np.asarray(rotated).sum(axis=1, dtype=np.int64)
    diff = profile[1:] - profile[:-1]
    return float((diff * diff).sum())


def estimate_skew(input_file: Path) -> float:
    """Degrees to rotate counterclockwise so text lines run horizontally."""
    with Image.open(input_file) as raw:
        gray = raw.convert("L")
        if gray.width > _TARGET_WIDTH:
            height = max(1, round(gray.height * _TARGET_WIDTH / gray.width))
            gray = gray.resize((_TARGET_WIDTH, height))
        # A global mean threshold is enough: the score only needs ink rows to
        # dominate background rows, not a clean segmentation.
        arr = np.asarray(gray)
        binary = Image.fromarray(np.where(arr < arr.mean(), np.uint8(0), np.uint8(255)))

    def score(angle: float) -> float:
        return _score(binary, angle)

    # max returns the first of equal scores, so a tie keeps no rotation in the
    # coarse pass and the coarse winner in the fine pass.
    steps = int(MAX_SKEW_DEGREES / _COARSE_STEP)
    coarse = [i * _COARSE_STEP for i in range(-steps, steps + 1) if i != 0]
    coarse_winner = max([0.0, *coarse], key=score)

    fine_span = int(_COARSE_STEP / _FINE_STEP)
    fine = [
        round(coarse_winner + i * _FINE_STEP, 1) for i in range(-fine_span + 1, fine_span) if i != 0
    ]
    in_range = [angle for angle in fine if abs(angle) <= MAX_SKEW_DEGREES]
    best_angle = max([coarse_winner, *in_range], key=score)

    # A best fit at the search boundary means that the true angle is outside
    # the range. Rotating by the clamped value would make things worse.
    if abs(best_angle) >= MAX_SKEW_DEGREES:
        return 0.0
    return best_angle
