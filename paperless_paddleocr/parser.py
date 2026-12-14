"""Paperless-ngx parser plugin that runs ocrmypdf with the PaddleOCR engine.

:class:`PaperlessPaddleParser` subclasses paperless-ngx's Tesseract parser and
overrides ``construct_ocrmypdf_parameters`` and ``extract_text``, so each
paperless-ngx version keeps its own parse flow, image handling, PDF/A
conversion and ``OCR_MODE`` semantics. The first override adds this package's
ocrmypdf plugin and passes the ``paddle_content_format``,
``paddle_layout_max_new_tokens``, ``paddle_markdown_ignore_labels``,
``paddle_multi_lang_strategy``, ``paddle_servers``,
``paddle_spotting_max_new_tokens``, ``paddle_timeout`` and ``paddle_vl_mode``
options.

In redo mode the parent takes the document text from the archive, because
ocrmypdf blanks the visible text of a page before the engine reads it. The
override of ``extract_text`` returns the sidecar of a redo run when the
markdown format is set and the archive keeps no text of the input. The
ocrmypdf plugin reports the pages that keep such text for that purpose, in a
file beside the sidecar.

The plugin relies on four contracts of the parent's parse method:

* It calls the builder for each ocrmypdf run, the safe-fallback run
  included, so each run loads the PaddleOCR engine.
* It calls ``extract_text`` with the sidecar file of the run that just
  ended, in a scratch directory that no other document uses.
* It takes the document text from the sidecar file when there is one, and
  ocrmypdf assembles that file from the text the engine writes per page.
* Its exception handling decides which errors fail the consumption and
  which ones start the fallback run.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Final

from paperless.models import ModeChoices
from paperless.parsers.tesseract import RasterisedDocumentParser
from paperless.version import __version__ as _host_version

from paperless_paddleocr import (
    CHOICE_OPTIONS,
    DEFAULT_LAYOUT_MAX_NEW_TOKENS,
    DEFAULT_SPOTTING_MAX_NEW_TOKENS,
    DEFAULT_TIMEOUT_SECONDS,
    __version__,
)
from paperless_paddleocr.env import env_choice, env_int, env_str

logger = logging.getLogger("paperless.parsing.paddleocr")

_BUILDER_HOOK_PRESENT: Final[bool] = hasattr(
    RasterisedDocumentParser, "construct_ocrmypdf_parameters"
)
_BUILDER_HOOK_MISSING: Final[str] = (
    "paperless-ngx's RasterisedDocumentParser no longer defines "
    "construct_ocrmypdf_parameters, so paperless-paddleocr cannot attach its engine"
)
# The module stays importable so that a broken install cannot pass unnoticed.
# The registry logs a failed import once and then gives each document to
# Tesseract, whereas a parser that fails at construction fails each
# consumption with this message.
if not _BUILDER_HOOK_PRESENT:
    logger.error(_BUILDER_HOOK_MISSING)

_TESTED_MAJOR: Final[int] = 3
if _host_version[0] > _TESTED_MAJOR:
    logger.warning(
        "paperless-ngx %s is newer than the major release %d that paperless-paddleocr was tested with.",
        ".".join(map(str, _host_version)),
        _TESTED_MAJOR,
    )

_OCRMYPDF_PLUGIN_MODULE: Final[str] = "paperless_paddleocr.ocrmypdf_plugin"

_SKIP_MARKER: Final[str] = "[OCR skipped on page"


def _mask_report_path(sidecar_file: Path) -> Path:
    return sidecar_file.with_name(f"{sidecar_file.name}.mask.json")


def _user_plugins(value: Any) -> list[Any]:
    """The ``plugins`` value of the user args as a list, without this package's plugin.

    ocrmypdf accepts a single string or path as ``plugins``, so a bare one must
    not expand per character. The parser lists its own plugin first, and
    pluggy rejects a module registered twice.
    """
    if value is None:
        return []
    items = [value] if isinstance(value, str | Path) else list(value)
    return [item for item in items if str(item) != _OCRMYPDF_PLUGIN_MODULE]


class PaperlessPaddleParser(RasterisedDocumentParser):
    """OCR parser using PaddleOCR via ocrmypdf (drop-in for the Tesseract parser)."""

    name: str = "Paperless-ngx PaddleOCR Parser"
    version: str = __version__
    author: str = "Florian Bernd"
    url: str = "https://github.com/flobernd/paperless-paddleocr"
    uses_remote_service: bool = True

    @classmethod
    def score(
        cls,
        mime_type: str,
        filename: str,
        path: Path | None = None,
    ) -> int | None:
        if mime_type not in cls.supported_mime_types():
            return None
        # Default 15 beats Tesseract's 10 - once installed, PaddleOCR wins.
        return env_int("PAPERLESS_PADDLEOCR_SCORE", default=15)

    def __init__(self, logging_group: object | None = None) -> None:
        # The guard raises before the parent creates its scratch directory,
        # which no __exit__ would remove after a failed construction.
        if not _BUILDER_HOOK_PRESENT:
            raise RuntimeError(_BUILDER_HOOK_MISSING)
        super().__init__(logging_group)
        self.log = logger

        # Plugin-specific env vars, read once per parser instance.
        self._choices: dict[str, str] = {
            option: env_choice(variable, choices, default)
            for option, variable, choices, default in CHOICE_OPTIONS
        }
        self._layout_max_new_tokens: int = env_int(
            "PAPERLESS_PADDLEOCR_LAYOUT_MAX_NEW_TOKENS", DEFAULT_LAYOUT_MAX_NEW_TOKENS
        )
        self._markdown_ignore_labels: str = env_str("PAPERLESS_PADDLEOCR_MARKDOWN_IGNORE_LABELS")
        self._servers: str = env_str("PAPERLESS_PADDLEOCR_SERVERS")
        self._spotting_max_new_tokens: int = env_int(
            "PAPERLESS_PADDLEOCR_SPOTTING_MAX_NEW_TOKENS", DEFAULT_SPOTTING_MAX_NEW_TOKENS
        )
        self._timeout: int = env_int("PAPERLESS_PADDLEOCR_TIMEOUT", DEFAULT_TIMEOUT_SECONDS)

    def construct_ocrmypdf_parameters(
        self,
        input_file: Path,
        mime_type: str,
        output_file: Path,
        sidecar_file: Path,
        **kwargs: Any,
    ) -> dict[str, Any]:
        # A later paperless-ngx release can add a keyword to its call of the
        # builder. The keyword reaches the parent's builder unchanged, and a
        # list of named keywords here would raise TypeError for each document.
        args: dict[str, Any] = super().construct_ocrmypdf_parameters(
            input_file,
            mime_type,
            output_file,
            sidecar_file,
            **kwargs,
        )

        args["plugins"] = [_OCRMYPDF_PLUGIN_MODULE, *_user_plugins(args.get("plugins"))]

        # The inherited parse method logs these arguments at debug level, and
        # paperless writes debug messages to its log file by default.
        if "paddle_vl_api_key" in args:
            del args["paddle_vl_api_key"]
            self.log.warning(
                "Ignoring paddle_vl_api_key from the OCR user args. "
                "Remove the key from PAPERLESS_OCR_USER_ARGS.",
            )

        # A user arg keeps precedence over these environment values.
        for option, value in self._choices.items():
            args.setdefault(option, value)
        args.setdefault("paddle_layout_max_new_tokens", self._layout_max_new_tokens)
        args.setdefault("paddle_markdown_ignore_labels", self._markdown_ignore_labels)
        args.setdefault("paddle_servers", self._servers)
        args.setdefault("paddle_spotting_max_new_tokens", self._spotting_max_new_tokens)
        args.setdefault("paddle_timeout", self._timeout)
        # The validate hook writes to this path, so a path from the user args
        # would let it overwrite a file that the worker can write.
        args.pop("paddle_mask_report", None)
        # Set after the user arguments, so that the report lies where
        # extract_text looks for it.
        if self.settings.mode == ModeChoices.REDO:
            report = _mask_report_path(sidecar_file)
            # A report that an earlier run left at this path must not speak
            # for this one, in which the hook can end without a report.
            report.unlink(missing_ok=True)
            args["paddle_mask_report"] = str(report)
        return args

    def extract_text(self, sidecar_file: Path | None, pdf_file: Path) -> str | None:
        # The parent reads no sidecar in redo mode, because a page with blanked
        # text has only the rest of its text there.
        if sidecar_file is not None and self.settings.mode == ModeChoices.REDO:
            text = self._whole_sidecar(sidecar_file)
            if text:
                self.log.debug("Using text from sidecar file")
                return text
        return super().extract_text(sidecar_file, pdf_file)

    def _whole_sidecar(self, sidecar_file: Path) -> str | None:
        """The post-processed sidecar text when the archive holds no other text, else ``None``."""
        try:
            report = json.loads(_mask_report_path(sidecar_file).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if report != {"masked": []} or not sidecar_file.is_file():
            return None
        try:
            # paperless-ngx moved post_process_text to another module in 3.0.5
            # and kept the name importable from the tesseract module. A release
            # that drops the name fails this import, which costs the markdown
            # content of redo mode. At the head of this module the same failure
            # would cost the parser, because the registry passes it over.
            from paperless.parsers.tesseract import (
                post_process_text,
                read_file_handle_unicode_errors,
            )
        except ImportError:
            return None
        text = read_file_handle_unicode_errors(sidecar_file)
        # ocrmypdf writes the marker for a page that got no OCR. Such a page keeps
        # its old text layer, which the report takes for stripped.
        if _SKIP_MARKER in text:
            return None
        return post_process_text(text)
