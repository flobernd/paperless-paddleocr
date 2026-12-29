"""PaddleOCR provider for paperless-ngx."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

__version__ = "0.4.0"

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
LAYOUT_OPTIONS: Final[Option[str]] = Option(
    "paddle_layout_options", "PAPERLESS_PADDLEOCR_LAYOUT_OPTIONS", default=""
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
OCR_OPTIONS: Final[Option[str]] = Option(
    "paddle_ocr_options", "PAPERLESS_PADDLEOCR_OCR_OPTIONS", default=""
)
SERVERS: Final[Option[str]] = Option("paddle_servers", "PAPERLESS_PADDLEOCR_SERVERS", default="")
# The server's default of 4096 new tokens cuts off the last lines of a page of
# 150 lines with no error. The vLLM server of PaddleOCR 3.8.0 allows 16384
# tokens for the prompt, which holds the image tokens of the page, and the
# answer together.
SPOTTING_MAX_NEW_TOKENS: Final[Option[int]] = Option(
    "paddle_spotting_max_new_tokens", "PAPERLESS_PADDLEOCR_SPOTTING_MAX_NEW_TOKENS", default=8192
)
SPOTTING_OPTIONS: Final[Option[str]] = Option(
    "paddle_spotting_options", "PAPERLESS_PADDLEOCR_SPOTTING_OPTIONS", default=""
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
    LAYOUT_OPTIONS,
    MARKDOWN_IGNORE_LABELS,
    MULTI_LANG_STRATEGY,
    OCR_OPTIONS,
    SERVERS,
    SPOTTING_MAX_NEW_TOKENS,
    SPOTTING_OPTIONS,
    TIMEOUT,
    VL_MODE,
)


@dataclass(frozen=True)
class RequestFields:
    """The fields of a request, against which the JSON value of ``option`` is checked.

    ``refused`` maps a field to the option that sets it, or to ``None`` where no
    option does. ``known`` holds the other fields that take effect in the request.
    """

    option: Option[str]
    refused: dict[str, Option[int] | Option[str] | None]
    known: frozenset[str]


# The plugin writes a refused field itself or does not read what the field asks for.
_REFUSED_BY_ALL: Final[dict[str, None]] = {
    "file": None,
    "fileType": None,
    "logId": None,
    "useDocOrientationClassify": None,
    "useDocUnwarping": None,
    "visualize": None,
}

# formatBlockContent puts markup into the text that the plugin stores.
_REFUSED_BY_VL: Final[dict[str, Option[int] | Option[str] | None]] = {
    **_REFUSED_BY_ALL,
    "formatBlockContent": None,
    "markdownIgnoreLabels": MARKDOWN_IGNORE_LABELS,
    "mergeTables": None,
    "outputFormats": None,
    "prettifyMarkdown": None,
    "promptLabel": None,
    "relevelTitles": None,
    "restructurePages": None,
    "returnMarkdownImages": None,
    "useLayoutDetection": None,
}

_MODEL_FIELDS: Final[frozenset[str]] = frozenset(
    {"repetitionPenalty", "temperature", "topP", "vlmExtraArgs"}
)

REQUEST_FIELDS: Final[tuple[RequestFields, ...]] = (
    RequestFields(
        LAYOUT_OPTIONS,
        refused={**_REFUSED_BY_VL, "maxNewTokens": LAYOUT_MAX_NEW_TOKENS},
        known=_MODEL_FIELDS
        | {
            "layoutDeformConfThresh",
            "layoutDeformMinKeystone",
            "layoutDeformMinRoll",
            "layoutDeformMinShear",
            "layoutMergeBboxesMode",
            "layoutNms",
            "layoutShapeMode",
            "layoutSplitFormula",
            "layoutThreshold",
            "layoutUnclipRatio",
            "maxPixels",
            "mergeLayoutBlocks",
            "minPixels",
            "showFormulaNumber",
            "useChartRecognition",
            "useLayoutDeform",
            "useOcrForImageBlock",
            "useSealRecognition",
        },
    ),
    RequestFields(
        OCR_OPTIONS,
        refused={**_REFUSED_BY_ALL, "returnWordBox": None},
        known=frozenset(
            {
                "textDetBoxThresh",
                "textDetLimitSideLen",
                "textDetLimitType",
                "textDetThresh",
                "textDetUnclipRatio",
                "textRecScoreThresh",
                "useTextlineOrientation",
            }
        ),
    ),
    RequestFields(
        SPOTTING_OPTIONS,
        refused={**_REFUSED_BY_VL, "maxNewTokens": SPOTTING_MAX_NEW_TOKENS},
        known=_MODEL_FIELDS,
    ),
)
