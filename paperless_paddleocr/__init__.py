"""PaddleOCR provider for paperless-ngx."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

__version__ = "0.3.1"

# The parser, the ocrmypdf plugin and the engine read each option from its one
# instance here. This module stays free of package imports on purpose:
# paperless imports the parser at startup, where loading the plugin would
# load ocrmypdf, which the upstream parser imports only when it parses.


@dataclass(frozen=True)
class Option[T: (int, str)]:
    """An option of the ocrmypdf plugin, with its environment variable and its default."""

    name: str
    variable: str
    default: T
    choices: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return f"{self.variable} (option {self.name})"

    def of(self, options: Any) -> T:
        """The value in ``options``, or the default where the caller of ocrmypdf names none."""
        return getattr(options, self.name, self.default)


CONTENT_FORMAT: Final[Option[str]] = Option(
    "paddle_content_format",
    "PAPERLESS_PADDLEOCR_CONTENT_FORMAT",
    default="text",
    choices=("markdown", "text"),
)
# The limit that the PaddleOCR-VL server applies to each block of a layout
# request that names none, so an installation that sets nothing gets the
# answers of a request without the field.
LAYOUT_MAX_NEW_TOKENS: Final[Option[int]] = Option(
    "paddle_layout_max_new_tokens", "PAPERLESS_PADDLEOCR_LAYOUT_MAX_NEW_TOKENS", default=4096
)
MARKDOWN_IGNORE_LABELS: Final[Option[str]] = Option(
    "paddle_markdown_ignore_labels", "PAPERLESS_PADDLEOCR_MARKDOWN_IGNORE_LABELS", default=""
)
MULTI_LANG_STRATEGY: Final[Option[str]] = Option(
    "paddle_multi_lang_strategy",
    "PAPERLESS_PADDLEOCR_MULTI_LANG_STRATEGY",
    default="winner",
    choices=("merge", "winner"),
)
SERVERS: Final[Option[str]] = Option("paddle_servers", "PAPERLESS_PADDLEOCR_SERVERS", default="")
# The server's default of 4096 new tokens cuts off the last lines of a page of
# 150 lines with no error. The vLLM server of PaddleOCR 3.8.0 allows 16384
# tokens for the prompt, which holds the image tokens of the page, and the
# answer together.
SPOTTING_MAX_NEW_TOKENS: Final[Option[int]] = Option(
    "paddle_spotting_max_new_tokens", "PAPERLESS_PADDLEOCR_SPOTTING_MAX_NEW_TOKENS", default=8192
)
TIMEOUT: Final[Option[int]] = Option("paddle_timeout", "PAPERLESS_PADDLEOCR_TIMEOUT", default=600)
VL_MODE: Final[Option[str]] = Option(
    "paddle_vl_mode",
    "PAPERLESS_PADDLEOCR_VL_MODE",
    default="combined",
    choices=("combined", "layout", "spotting"),
)

OPTIONS: Final[tuple[Option[int] | Option[str], ...]] = (
    CONTENT_FORMAT,
    LAYOUT_MAX_NEW_TOKENS,
    MARKDOWN_IGNORE_LABELS,
    MULTI_LANG_STRATEGY,
    SERVERS,
    SPOTTING_MAX_NEW_TOKENS,
    TIMEOUT,
    VL_MODE,
)
