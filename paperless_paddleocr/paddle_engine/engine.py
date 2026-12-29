"""The ocrmypdf ``OcrEngine`` of paperless-paddleocr, a client of PaddleOCR servers.

This is the public surface of the package. ocrmypdf drives OCR through
:class:`PaddleOCREngine`. Each entry of the server list ``paddle_servers`` gives
one pass over a page: ``client`` sends the requests of the entry to its server,
and ``ocr_page`` or ``vl_page`` builds the page from the answers. The passes of
several ``ocr`` entries are combined by a strategy of ``merge``, and ``hocr`` and
``pdf`` hold the wire formats.
"""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any

from ocrmypdf.pluginspec import OcrEngine, OrientationConfidence
from PIL import Image

from paperless_paddleocr import (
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
    Option,
    __version__,
)
from paperless_paddleocr.paddle_engine import client, merge, ocr_page, osd, pdf, vl_page
from paperless_paddleocr.paddle_engine.hocr import BuiltPage, write_document
from paperless_paddleocr.paddle_engine.servers import Server, parse_servers

log = logging.getLogger("paperless.paddleocr.engine")


def _fields(option: Option[str], options: Any) -> dict[str, Any]:
    # check_options has refused each value that is no JSON object before the first page.
    return json.loads(option.of(options) or "{}")


def _page_of(
    server: Server, image: bytes, width: int, height: int, lang: str, options: Any
) -> BuiltPage:
    """The page of one pass: the requests of the entry, as ``paddle_vl_mode`` selects them for vl."""
    timeout = TIMEOUT.of(options)
    if server.kind == "ocr":
        pruned = client.ocr_result(server, image, timeout, fields=_fields(OCR_OPTIONS, options))
        return ocr_page.build_page(pruned, width, height, lang)
    mode = VL_MODE.of(options)
    layout = spotting = None
    if mode != "spotting":
        tokens = LAYOUT_MAX_NEW_TOKENS.of(options)
        labels = MARKDOWN_IGNORE_LABELS.of(options).split(",")
        ignore_labels = [label.strip() for label in labels if label.strip()]
        layout = client.layout_result(
            server,
            image,
            timeout,
            max_new_tokens=tokens,
            ignore_labels=ignore_labels,
            fields=_fields(LAYOUT_OPTIONS, options),
        )
    if mode != "layout":
        tokens = SPOTTING_MAX_NEW_TOKENS.of(options)
        spotting = client.spotting_result(
            server,
            image,
            timeout,
            max_new_tokens=tokens,
            fields=_fields(SPOTTING_OPTIONS, options),
        )
    return vl_page.build_page(layout, spotting, width, height, lang)


def _combined_page(
    passes: dict[str, BuiltPage], options: Any, width: int, height: int, lang: str
) -> BuiltPage:
    """The page of several passes, keyed by the URL of their server, by the strategy option."""
    strategy = MULTI_LANG_STRATEGY.of(options)
    log.info("PaddleOCR passes on %d servers, strategy=%s", len(passes), strategy)
    per_pass_words = {url: merge.page_words(built.page) for url, built in passes.items()}
    if strategy == "winner":
        return passes[merge.winner(per_pass_words)]
    return merge.merge_page(per_pass_words, width, height, lang)


def _sidecar(built: BuiltPage, options: Any) -> str:
    # ocrmypdf joins the page texts with a form feed, which paperless-ngx turns into a
    # space and removes after a line break. One line break therefore starts the next page
    # on a line of its own, and a blank line starts it as a paragraph of its own.
    if CONTENT_FORMAT.of(options) != "markdown":
        return f"{built.text}\n" if built.text else built.text
    sidecar = built.markdown or built.text
    return f"{sidecar}\n\n" if sidecar else sidecar


class PaddleOCREngine(OcrEngine):
    """PaddleOCR implementation of ocrmypdf's ``OcrEngine``."""

    @staticmethod
    def version() -> str:
        # No answer of a server names the release of the server, so the engine
        # reports the release of the plugin.
        return __version__

    @staticmethod
    def creator_tag(options: Any) -> str:
        return f"paperless-paddleocr {PaddleOCREngine.version()}"

    def __str__(self) -> str:
        return PaddleOCREngine.creator_tag(None)

    @staticmethod
    def languages(options: Any) -> set[str]:
        # The servers read each script without a language setting, and ocrmypdf
        # refuses a document in a language that this set lacks.
        return set(options.languages) | {"eng"}

    @staticmethod
    def get_orientation(input_file: Path, options: Any) -> OrientationConfidence:
        angle, confidence = osd.detect_orientation(input_file)
        return OrientationConfidence(angle=angle, confidence=confidence)

    @staticmethod
    def get_deskew(input_file: Path, options: Any) -> float:
        from paperless_paddleocr.paddle_engine import deskew

        try:
            return deskew.estimate_skew(input_file)
        except Exception:
            log.exception("Deskew estimation failed for %s. The page is not deskewed.", input_file)
            return 0.0

    @staticmethod
    def generate_hocr(
        input_file: Path,
        output_hocr: Path,
        output_text: Path,
        options: Any,
    ) -> None:
        """Write the hOCR and the sidecar text of ``input_file`` from the servers of the list.

        Each entry of ``paddle_servers`` gives one pass over the page, in the
        order of the list, and the page carries the first code of the language
        setting. One entry writes the page of its pass. Several entries, which
        are all ``ocr`` entries, are combined based on the
        ``paddle_multi_lang_strategy`` option, which the paperless parser sets
        from ``PAPERLESS_PADDLEOCR_MULTI_LANG_STRATEGY``:

        * ``winner`` (default) - write the page of the pass with the highest
          score, the sum of the confidence of each word times the count of its
          letters and digits, as a run with its server alone writes it.
          More consistent on documents whose pages are single-script.
        * ``merge`` - NMS-merge word boxes from all passes, where a word with
          a letter or a digit goes before a word of punctuation alone and the
          confidence orders the words of each kind.

        The sidecar is the plain text of the page, which ends with a line
        break. With the ``paddle_content_format`` ``markdown`` it is the
        markdown of the page where the page has one, and it ends with a blank
        line.

        The first request that fails raises its ``ServerError``, which names
        the URL of its server, and fails the document.
        """
        servers = parse_servers(SERVERS.of(options))
        image = input_file.read_bytes()
        with Image.open(io.BytesIO(image)) as img:
            width, height = img.size
        lang = options.languages[0]
        passes = {
            server.url: _page_of(server, image, width, height, lang, options) for server in servers
        }
        if len(passes) == 1:
            [built] = passes.values()
        else:
            built = _combined_page(passes, options, width, height, lang)
        write_document(built.page, output_hocr, output_text, sidecar=_sidecar(built, options))

    @staticmethod
    def generate_pdf(
        input_file: Path,
        output_pdf: Path,
        output_text: Path,
        options: Any,
    ) -> None:
        """Render OCR output as a text-only PDF."""
        output_hocr = output_pdf.with_suffix(".hocr")
        PaddleOCREngine.generate_hocr(input_file, output_hocr, output_text, options)
        pdf.render_textonly(input_file, output_hocr, output_pdf)
