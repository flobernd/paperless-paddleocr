"""ocrmypdf plugin that binds the paperless-paddleocr engine.

This module is the one loaded by ``ocrmypdf.ocr(plugins=[…])`` when the
paperless parser in :mod:`paperless_paddleocr.parser` invokes ocrmypdf. Its
:func:`add_options`, :func:`check_options` and :func:`get_ocr_engine`
hookimpls register the ``--paddle-servers`` /
``--paddle-multi-lang-strategy`` / ``--paddle-vl-mode`` /
``--paddle-content-format`` / ``--paddle-timeout`` options of the ocrmypdf
command line and bind the engine,
:class:`paperless_paddleocr.paddle_engine.PaddleOCREngine`, a client of the
PaddleOCR servers of the server list. That one class also runs the passes of
several ``ocr`` servers, and :mod:`paperless_paddleocr.paddle_engine.merge`
chooses or merges their pages.

Why this plugin is only invoked when paperless explicitly asks for it: the
engine lives inside this package (see :mod:`paperless_paddleocr.paddle_engine`)
rather than being published as a standalone ocrmypdf plugin, so ocrmypdf's
entry-point auto-discovery never registers it. PaddleOCR is only
used when our paperless parser passes
``plugins=["paperless_paddleocr.ocrmypdf_plugin"]`` to ``ocrmypdf.ocr()`` -
calls from paperless's built-in Tesseract parser are unaffected.
"""

from __future__ import annotations

from typing import Any

import ocrmypdf

from paperless_paddleocr import (
    CONTENT_FORMATS,
    DEFAULT_CONTENT_FORMAT,
    DEFAULT_STRATEGY,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_VL_MODE,
    STRATEGY_CHOICES,
    VL_MODES,
)
from paperless_paddleocr.paddle_engine import PaddleOCREngine, servers

# ----------------------------------------------------------------------
# Plugin hookimpls
# ----------------------------------------------------------------------


@ocrmypdf.hookimpl
def add_options(parser: Any) -> None:
    """Register the ``--paddle-*`` options of the ocrmypdf command line.

    From ocrmypdf 17.4.0 on, the Python API stores an unknown keyword such as
    ``paddle_servers`` without a check against this parser.
    """
    paddle = parser.add_argument_group(
        "PaddleOCR",
        "Options for PaddleOCR engine",
    )
    paddle.add_argument(
        "--paddle-servers",
        default="",
        dest="paddle_servers",
        metavar="LIST",
        help=(
            "Comma-separated list of PaddleOCR servers. Each entry is a URL or "
            "kind=URL with the kind 'ocr' (the general OCR pipeline) or 'vl' "
            "(the PaddleOCR-VL API). A URL whose path ends with "
            "/v2/models/ocr/infer is an ocr entry, and one whose path ends with "
            "/layout-parsing is a vl entry. A vl entry is the only entry of its list."
        ),
    )
    paddle.add_argument(
        "--paddle-multi-lang-strategy",
        choices=STRATEGY_CHOICES,
        default=DEFAULT_STRATEGY,
        dest="paddle_multi_lang_strategy",
        help=(
            "How to combine the passes of several ocr servers: 'winner' "
            "(default, keep the pass with the highest aggregate confidence) "
            "or 'merge' (NMS-merge the word boxes of all passes)."
        ),
    )
    paddle.add_argument(
        "--paddle-vl-mode",
        choices=VL_MODES,
        default=DEFAULT_VL_MODE,
        dest="paddle_vl_mode",
        help=(
            "The requests of a page to a vl server: 'combined' (default, the "
            "layout request for the blocks and the spotting request for the "
            "lines), 'layout' (the layout request alone) or 'spotting' (the "
            "spotting request alone, with no markdown)."
        ),
    )
    paddle.add_argument(
        "--paddle-content-format",
        choices=CONTENT_FORMATS,
        default=DEFAULT_CONTENT_FORMAT,
        dest="paddle_content_format",
        help=(
            "Document content stored by paperless: plain text (default) or the "
            "markdown of each page where its vl server answers with one."
        ),
    )
    paddle.add_argument(
        "--paddle-timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        dest="paddle_timeout",
        metavar="SECONDS",
        help=(
            "Seconds each wait for data from a server may last before the "
            f"document fails (default: {DEFAULT_TIMEOUT_SECONDS})."
        ),
    )


def _checked_choice(
    options: Any, name: str, variable: str, choices: tuple[str, ...], default: str
) -> str:
    # argparse validates `choices=` on CLI usage, but the Python API
    # (ocrmypdf.ocr(paddle_vl_mode=…)) skips that check. An unknown value fails
    # here, where it would otherwise fall through to another variant
    # (combined for the VL mode).
    value = getattr(options, name, default)
    if value not in choices:
        raise ValueError(
            f"{variable} (option {name}) has the unknown value {value!r}. "
            f"Valid choices: {list(choices)}."
        )
    return value


@ocrmypdf.hookimpl
def check_options(options: Any) -> None:
    """Validate the PaddleOCR options, with no process and no request to a server."""
    _checked_choice(
        options,
        "paddle_content_format",
        "PAPERLESS_PADDLEOCR_CONTENT_FORMAT",
        CONTENT_FORMATS,
        DEFAULT_CONTENT_FORMAT,
    )
    _checked_choice(
        options,
        "paddle_multi_lang_strategy",
        "PAPERLESS_PADDLEOCR_MULTI_LANG_STRATEGY",
        STRATEGY_CHOICES,
        DEFAULT_STRATEGY,
    )
    _checked_choice(
        options, "paddle_vl_mode", "PAPERLESS_PADDLEOCR_VL_MODE", VL_MODES, DEFAULT_VL_MODE
    )

    # A quoted number in PAPERLESS_OCR_USER_ARGS reaches this check as a str,
    # and the comparison alone would fail it with a TypeError that names no
    # setting.
    timeout = getattr(options, "paddle_timeout", DEFAULT_TIMEOUT_SECONDS)
    if not isinstance(timeout, int | float) or timeout < 1:
        raise ValueError(
            f"PAPERLESS_PADDLEOCR_TIMEOUT (option paddle_timeout) is {timeout!r}. "
            "Set it to a number of seconds of 1 or more."
        )

    # The parser passes the value of PAPERLESS_OCR_USER_ARGS with its JSON type,
    # and parse_servers would fail a JSON array with an AttributeError that
    # names no setting.
    server_list = getattr(options, "paddle_servers", "")
    if not isinstance(server_list, str):
        raise ValueError(
            "PAPERLESS_PADDLEOCR_SERVERS (option paddle_servers) holds a "
            f"{type(server_list).__name__}. Write the server list as one string of "
            "comma-separated entries, in PAPERLESS_OCR_USER_ARGS as well."
        )
    servers.parse_servers(server_list)


@ocrmypdf.hookimpl(tryfirst=True)
def get_ocr_engine() -> Any:
    """Return the PaddleOCR engine.

    ``tryfirst=True`` makes this hookimpl run before the built-in Tesseract
    plugin's ``get_ocr_engine``; ocrmypdf's ``firstresult=True`` policy then
    short-circuits, so Tesseract never gets a chance to claim the engine.
    """
    return PaddleOCREngine()
