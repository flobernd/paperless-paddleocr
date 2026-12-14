"""PaddleOCR provider for paperless-ngx."""

from __future__ import annotations

from typing import Final

__version__ = "0.3.0"

# One home for the option defaults the parser, the ocrmypdf plugin and the
# engine all read. This module stays free of package imports on purpose:
# paperless imports the parser at startup, where loading the plugin would
# load ocrmypdf, which the upstream parser imports only when it parses.
STRATEGY_CHOICES: Final[tuple[str, ...]] = ("merge", "winner")
DEFAULT_STRATEGY: Final[str] = "winner"
CONTENT_FORMATS: Final[tuple[str, ...]] = ("markdown", "text")
DEFAULT_CONTENT_FORMAT: Final[str] = "text"
# The limit that the PaddleOCR-VL server applies to each block of a layout
# request that names none, so an installation that sets nothing gets the
# answers of a request without the field.
DEFAULT_LAYOUT_MAX_NEW_TOKENS: Final[int] = 4096
# The server's default of 4096 new tokens cuts off the last lines of a page of
# 150 lines with no error. The vLLM server of PaddleOCR 3.8.0 allows 16384
# tokens for the prompt, which holds the image tokens of the page, and the
# answer together.
DEFAULT_SPOTTING_MAX_NEW_TOKENS: Final[int] = 8192
DEFAULT_TIMEOUT_SECONDS: Final[int] = 600
DEFAULT_VL_MODE: Final[str] = "combined"
VL_MODES: Final[tuple[str, ...]] = ("combined", "layout", "spotting")

# Each row: the option, its environment variable, its choices and its default.
CHOICE_OPTIONS: Final[tuple[tuple[str, str, tuple[str, ...], str], ...]] = (
    (
        "paddle_content_format",
        "PAPERLESS_PADDLEOCR_CONTENT_FORMAT",
        CONTENT_FORMATS,
        DEFAULT_CONTENT_FORMAT,
    ),
    (
        "paddle_multi_lang_strategy",
        "PAPERLESS_PADDLEOCR_MULTI_LANG_STRATEGY",
        STRATEGY_CHOICES,
        DEFAULT_STRATEGY,
    ),
    ("paddle_vl_mode", "PAPERLESS_PADDLEOCR_VL_MODE", VL_MODES, DEFAULT_VL_MODE),
)
