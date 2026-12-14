"""The orientation of a page, from the orientation and script detection of the Tesseract program.

paperless-paddleocr takes the orientation of a page from the ``tesseract`` program, which the
paperless-ngx image ships with ``osd.traineddata`` for its built-in Tesseract parser. A run of
``tesseract --psm 0`` is a fast local probe, and the PaddleOCR servers still read the text. The
output is read as ocrmypdf's Tesseract engine (``ocrmypdf._exec.tesseract``) reads it, so
``PAPERLESS_OCR_ROTATE_PAGES_THRESHOLD`` compares the same confidence as with the built-in parser.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

log = logging.getLogger("paperless.paddleocr.osd")

#: OSD only classifies the orientation, a fraction of the work of a full OCR pass. The limit keeps
#: a hung tesseract process from stalling the Celery worker.
_TIMEOUT_SECONDS = 60.0

#: A missing or broken program fails each page in the same way, so the process warns once.
_osd_warned = False


def _parse_tesseract_output(output: bytes) -> dict[str, str]:
    """The ``key: value`` lines, split as ocrmypdf's ``_parse_tesseract_output`` splits them."""
    fields: dict[str, str] = {}
    for line in output.decode(errors="replace").splitlines():
        parts = line.strip().split(":", maxsplit=2)
        if len(parts) == 2:
            fields[parts[0].strip()] = parts[1].strip()
    return fields


def _first_failure() -> bool:
    """Whether the program fails for the first time in this process, which marks the failure seen."""
    global _osd_warned
    first = not _osd_warned
    _osd_warned = True
    return first


def detect_orientation(input_file: Path) -> tuple[int, float]:
    """Clockwise degrees (0, 90, 180, 270) that the text is turned, with the confidence of Tesseract.

    A failure of the program answers upright with confidence 0, so the page keeps its stored
    orientation. Rotation is on by default in paperless-ngx, and a host install without the OSD
    data would otherwise fail each document.
    """
    try:
        proc = subprocess.run(
            ["tesseract", "-l", "osd", "--psm", "0", str(input_file), "stdout"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=_TIMEOUT_SECONDS,
        )
    except FileNotFoundError:
        if _first_failure():
            log.warning(
                "PAPERLESS_OCR_ROTATE_PAGES is set, but the tesseract program is not available "
                "for orientation detection. Pages keep their stored orientation."
            )
        else:
            log.debug("The tesseract program is still not available for orientation detection.")
        return 0, 0.0
    except subprocess.CalledProcessError as e:
        text: str = e.output.decode(errors="replace").strip()
        # Tesseract ends with an error for these ordinary pages, such as a blank one.
        if "Too few characters. Skipping this page" in text or "Image too large" in text:
            log.debug("tesseract OSD skipped this page: %s", text)
            return 0, 0.0
        if _first_failure():
            log.warning(
                "tesseract OSD failed (exit %s). Pages keep their stored orientation. Output: %s",
                e.returncode,
                text[:200],
            )
        else:
            log.debug("tesseract OSD failed again (exit %s).", e.returncode)
        return 0, 0.0
    except subprocess.TimeoutExpired:
        log.debug("tesseract OSD ran past %s seconds.", _TIMEOUT_SECONDS)
        return 0, 0.0

    fields = _parse_tesseract_output(proc.stdout)
    angle = int(fields.get("Orientation in degrees", 0))
    confidence = float(fields.get("Orientation confidence", 0.0))
    return angle, confidence
