"""ocrmypdf plugin that binds the paperless-paddleocr engine.

This module is the one loaded by ``ocrmypdf.ocr(plugins=[…])`` when the
paperless parser in :mod:`paperless_paddleocr.parser` invokes ocrmypdf. Its
:func:`add_options`, :func:`check_options` and :func:`get_ocr_engine`
hookimpls register the ``--paddle-content-format`` /
``--paddle-layout-max-new-tokens`` / ``--paddle-markdown-ignore-labels`` /
``--paddle-multi-lang-strategy`` / ``--paddle-servers`` /
``--paddle-spotting-max-new-tokens`` / ``--paddle-timeout`` /
``--paddle-vl-mode`` options of the ocrmypdf command line and bind the engine,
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

The :func:`validate` hookimpl writes the mask report of a run in a redo
installation: the pages on which the archive can keep text of the input. The
parser reads the report to decide whether the sidecar holds the whole text of
the document.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import ocrmypdf
import pikepdf

from paperless_paddleocr import (
    CHOICE_OPTIONS,
    CONTENT_FORMATS,
    DEFAULT_CONTENT_FORMAT,
    DEFAULT_LAYOUT_MAX_NEW_TOKENS,
    DEFAULT_SPOTTING_MAX_NEW_TOKENS,
    DEFAULT_STRATEGY,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_VL_MODE,
    STRATEGY_CHOICES,
    VL_MODES,
)
from paperless_paddleocr.paddle_engine import PaddleOCREngine, servers

log = logging.getLogger("paperless.paddleocr.plugin")

#: ocrmypdf strips an old invisible text layer inside a Form XObject from this
#: release on. An older release leaves it in the archive, beside the new layer.
_STRIPS_NESTED_TEXT = (17, 11)

#: The operators of a content stream that show text.
_SHOWS_TEXT = "Tj TJ ' \""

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
            "(default, keep the pass with the highest score, the sum of the "
            "confidence of each word times the count of its letters and digits) "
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
        "--paddle-layout-max-new-tokens",
        type=int,
        default=DEFAULT_LAYOUT_MAX_NEW_TOKENS,
        dest="paddle_layout_max_new_tokens",
        metavar="TOKENS",
        help=(
            "The most tokens that the model of a vl server writes for each block "
            f"of a layout request (default: {DEFAULT_LAYOUT_MAX_NEW_TOKENS})."
        ),
    )
    paddle.add_argument(
        "--paddle-spotting-max-new-tokens",
        type=int,
        default=DEFAULT_SPOTTING_MAX_NEW_TOKENS,
        dest="paddle_spotting_max_new_tokens",
        metavar="TOKENS",
        help=(
            "The most tokens that the model of a vl server writes for the page "
            f"of a spotting request (default: {DEFAULT_SPOTTING_MAX_NEW_TOKENS})."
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
        "--paddle-markdown-ignore-labels",
        default="",
        dest="paddle_markdown_ignore_labels",
        metavar="LIST",
        help=(
            "Comma-separated list of the block labels that the markdown of a "
            "layout answer leaves out, such as 'header,footer'. The list "
            "overrides markdown_ignore_labels of the pipeline file of the vl "
            "server (default: empty, which keeps each block)."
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
) -> None:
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


@ocrmypdf.hookimpl
def check_options(options: Any) -> None:
    """Validate the PaddleOCR options, with no process and no request to a server."""
    for option, variable, choices, default in CHOICE_OPTIONS:
        _checked_choice(options, option, variable, choices, default)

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
            f"{servers.SETTING} holds a {type(server_list).__name__}. "
            "Write the server list as one string of comma-separated entries, "
            "in PAPERLESS_OCR_USER_ARGS as well."
        )
    servers.parse_servers(server_list)

    # A JSON array in PAPERLESS_OCR_USER_ARGS would fail the split of the engine
    # with an AttributeError that names no setting.
    labels = getattr(options, "paddle_markdown_ignore_labels", "")
    if not isinstance(labels, str):
        raise ValueError(
            "PAPERLESS_PADDLEOCR_MARKDOWN_IGNORE_LABELS (option "
            f"paddle_markdown_ignore_labels) holds a {type(labels).__name__}. "
            "Write the labels as one string of comma-separated labels, "
            "in PAPERLESS_OCR_USER_ARGS as well."
        )


def _form_xobjects(holder: Any, seen: set[tuple[int, int]]) -> Iterator[Any]:
    """Each Form XObject that a page or a form can draw, each one once.

    These are the forms in its resources and the transparency group of each
    soft mask there.
    """
    # The page tree is not followed: the hook opens the document with
    # inherit_page_attributes, so each page holds the resources it inherits.
    resources = holder.get("/Resources", {})
    # Read from the dictionaries, because Page.form_xobjects of pikepdf finds
    # nothing in a stream without /Subtype /Form, and poppler draws a mask
    # group without it.
    forms = [
        xobject
        for xobject in resources.get("/XObject", {}).values()
        # A missing /Subtype counts as /Form. Ghostscript draws such a stream
        # as a form when the PDF/A conversion goes on after an error.
        if xobject.get("/Subtype", pikepdf.Name.Form) == pikepdf.Name.Form
    ]
    for state in resources.get("/ExtGState", {}).values():
        mask = state.get("/SMask")
        # The name /None in place of the dictionary stands for no mask.
        if isinstance(mask, pikepdf.Dictionary):
            forms.append(mask.G)
    for form in forms:
        if form.objgen not in seen:
            seen.add(form.objgen)
            yield form
            yield from _form_xobjects(form, seen)


def _keeps_text(pdf: Any, page: Any) -> bool:
    """Whether a redo run can leave text of the input on a page.

    ocrmypdf strips the invisible text of a page before it adds the new layer,
    and its releases differ in the text that they strip. So the stripper of the
    installed release runs here on the open document, which changes no file,
    and an operator that shows text afterwards is text that the archive keeps.
    The stripper reads the content of the page and the forms that the content
    draws. It does not reach the group of a soft mask, which pdftotext reads,
    so each operator there counts. The same holds for a stream without
    /Subtype, which Ghostscript can draw as a form. A page that has an
    annotation counts whatever the annotation holds.
    """
    # A reader can draw an annotation from its entries without a content
    # stream, and ocrmypdf strips no annotation, so a page that has one counts.
    # An empty array holds none.
    if page.obj.get("/Annots"):
        return True
    # A private function of ocrmypdf. A release that renames it fails this
    # import inside the guard of the hook, which costs the report. At the head
    # of the module the same failure would cost the plugin.
    from ocrmypdf._graft import strip_invisible_text

    strip_invisible_text(pdf, page)
    streams = [page, *_form_xobjects(page.obj, set())]
    return any(pikepdf.parse_content_stream(stream, _SHOWS_TEXT) for stream in streams)


def _masked_pages(pdfinfo: Any, options: Any) -> list[int] | None:
    """The pages, counted from 1, on which the archive can keep text of the input.

    ``None`` stands for a run that gets no report. A forced run turns each page
    into an image, which leaves no text of the input. A redo run keeps the
    visible text of a page, which ocrmypdf blanks on the image for the engine
    (``create_ocr_image``), and the invisible text that its stripper leaves in
    place. The sidecar holds neither. A page with an annotation or with text in
    a soft mask is listed as well, even where the page shows such text and the
    engine reads it: the page test does not look at an annotation and does not
    tell visible text in a mask from the invisible kind.
    """
    if getattr(options, "force_ocr", False):
        return []
    if not getattr(options, "redo_ocr", False):
        return None
    with pikepdf.open(pdfinfo.filename, inherit_page_attributes=True) as pdf:
        return [
            number
            for number, (info, page) in enumerate(
                zip(pdfinfo.pages, pdf.pages, strict=True), start=1
            )
            if info is None
            or any(True for _ in info.get_textareas(visible=True, corrupt=None))
            or _keeps_text(pdf, page)
        ]


# trylast, so that the mode is the one that the validate hook of each other
# plugin leaves behind.
@ocrmypdf.hookimpl(trylast=True)
def validate(pdfinfo: Any, options: Any) -> None:
    """Report to the parser the pages on which the archive can keep text of the input.

    In redo mode the parser stores the markdown sidecar only when the report
    lists no page, so a run without a report keeps the text of the archive.
    """
    # The parser passes the path through the Python API alone, which stores the
    # keyword without a registered option (see add_options).
    path = getattr(options, "paddle_mask_report", None)
    if not path:
        return
    try:
        if getattr(options, "paddle_content_format", DEFAULT_CONTENT_FORMAT) != "markdown":
            return
        release = tuple(int(part) for part in ocrmypdf.__version__.split(".")[:2])
        if release < _STRIPS_NESTED_TEXT:
            return
        masked = _masked_pages(pdfinfo, options)
        if masked is not None:
            Path(path).write_text(json.dumps({"masked": masked}), encoding="utf-8")
    except Exception:
        log.exception(
            "Could not report the pages that keep text of the input. "
            "The stored content stays the text of the archive."
        )


@ocrmypdf.hookimpl(tryfirst=True)
def get_ocr_engine() -> Any:
    """Return the PaddleOCR engine.

    ``tryfirst=True`` makes this hookimpl run before the ``get_ocr_engine`` of
    the built-in Tesseract plugin. The ``firstresult=True`` policy of ocrmypdf
    then stops at the first result, so Tesseract never gets a chance to claim
    the engine.
    """
    return PaddleOCREngine()
