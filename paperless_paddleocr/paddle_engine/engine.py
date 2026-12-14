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
import logging
from pathlib import Path
from typing import Any

from ocrmypdf.pluginspec import OcrEngine, OrientationConfidence
from PIL import Image

from paperless_paddleocr import (
    DEFAULT_CONTENT_FORMAT,
    DEFAULT_LAYOUT_MAX_NEW_TOKENS,
    DEFAULT_SPOTTING_MAX_NEW_TOKENS,
    DEFAULT_STRATEGY,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_VL_MODE,
    __version__,
)
from paperless_paddleocr.paddle_engine import client, merge, ocr_page, osd, pdf, vl_page
from paperless_paddleocr.paddle_engine.hocr import BuiltPage, write_document
from paperless_paddleocr.paddle_engine.servers import Server, parse_servers

log = logging.getLogger("paperless.paddleocr.engine")


def _page_of(
    server: Server, image: bytes, width: int, height: int, lang: str, options: Any
) -> BuiltPage:
    """The page of one pass: the requests of the entry, as ``paddle_vl_mode`` selects them for vl."""
    timeout = getattr(options, "paddle_timeout", DEFAULT_TIMEOUT_SECONDS)
    if server.kind == "ocr":
        return ocr_page.build_page(client.ocr_result(server, image, timeout), width, height, lang)
    layout_tokens = getattr(options, "paddle_layout_max_new_tokens", DEFAULT_LAYOUT_MAX_NEW_TOKENS)
    spotting_tokens = getattr(
        options, "paddle_spotting_max_new_tokens", DEFAULT_SPOTTING_MAX_NEW_TOKENS
    )
    labels = getattr(options, "paddle_markdown_ignore_labels", "").split(",")
    ignore_labels = [label.strip() for label in labels if label.strip()]
    mode = getattr(options, "paddle_vl_mode", DEFAULT_VL_MODE)
    if mode == "layout":
        layout = client.layout_result(
            server, image, timeout, max_new_tokens=layout_tokens, ignore_labels=ignore_labels
        )
        return vl_page.layout_page(layout, width, height, lang)
    if mode == "spotting":
        spotting = client.spotting_result(server, image, timeout, max_new_tokens=spotting_tokens)
        return vl_page.spotting_page(spotting, width, height, lang)
    layout = client.layout_result(
        server, image, timeout, max_new_tokens=layout_tokens, ignore_labels=ignore_labels
    )
    spotting = client.spotting_result(server, image, timeout, max_new_tokens=spotting_tokens)
    return vl_page.combined_page(layout, spotting, width, height, lang)


def _combined_page(
    passes: dict[str, BuiltPage], options: Any, width: int, height: int, lang: str
) -> BuiltPage:
    """The page of several passes, keyed by the URL of their server, by the strategy option."""
    strategy = getattr(options, "paddle_multi_lang_strategy", DEFAULT_STRATEGY)
    log.info("PaddleOCR passes on %d servers, strategy=%s", len(passes), strategy)
    per_pass_words = {url: merge.page_words(built.page) for url, built in passes.items()}
    if strategy == "winner":
        return passes[merge.winner(per_pass_words)]
    return merge.merge_page(per_pass_words, width, height, lang)


def _sidecar(built: BuiltPage, options: Any) -> str:
    # ocrmypdf joins the page texts with a form feed, which paperless-ngx turns into a
    # space and removes after a line break. One line break therefore starts the next page
    # on a line of its own, and a blank line starts it as a paragraph of its own.
    if getattr(options, "paddle_content_format", DEFAULT_CONTENT_FORMAT) != "markdown":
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
        servers = parse_servers(options.paddle_servers)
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
