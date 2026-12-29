"""Smoke test executed inside the paperless-ngx Docker image.

This is *not* collected by pytest (filename is not ``test_*``). It is run
directly by ``.github/workflows/smoke.yml`` with the real paperless-ngx
runtime on ``PYTHONPATH``. Its job is to catch the failure modes the
lightweight unit suite cannot:

* the ``paperless_ngx.parsers`` entry point is actually discoverable, and
  resolves to :class:`PaperlessPaddleParser`
* ``paperless_paddleocr.ocrmypdf_plugin`` imports and the ocrmypdf hookimpl
  wiring binds our engine
* ``paperless_paddleocr.parser`` imports cleanly against the *real*
  paperless-ngx API surface (``paperless.models``,
  ``paperless.parsers.tesseract``, ``paperless.version``) - i.e. paperless
  has not renamed/moved anything the parser depends on
* the parser subclasses the upstream Tesseract parser, and the arguments its
  builder returns carry the options from the environment, keep the user args'
  precedence and carry neither the value of
  ``PAPERLESS_PADDLEOCR_AUTH_HEADER`` nor ``paddle_vl_api_key``
* one page goes through the parser, ocrmypdf and the plugin to the stub
  PaddleOCR server of ``stub_paddleocr.py``, once for an ``ocr`` and once for
  a ``vl`` entry: the content and the text layer of the archive hold the
  phrase of the stub, the content in the markdown format holds its heading,
  and a server that does not answer fails the document with its URL
* a ``redo`` run with the markdown format stores the markdown of each page
  of a scan, and keeps the text of the archive where ocrmypdf skipped a page
  or left text of the input in the archive, and where the ``validate`` hook
  of the plugin fails
* a scan with a form field, which ocrmypdf refuses in a ``redo`` run and
  paperless-ngx then runs as in ``force`` mode, gets the markdown of each page
* the Tesseract program of the image reads a page turned upside down as
  180 degrees
* the registry gives a PDF to the parser only while remote parsers are
  allowed.

The stub answers on the loopback address from a thread of this process, so
the test needs no PaddleOCR server.

Exit code is non-zero on the first failed check so the workflow fails loudly.
"""

from __future__ import annotations

import importlib.metadata
import sys
from pathlib import Path
from typing import Any

import stub_paddleocr
from e2e import make_test_page

#: The words of the old text layer that the redo checks give a scan.
OLD_LAYER = "OLDLAYER zebra quartz"


def _fail(msg: str) -> None:
    print(f"  FAIL  {msg}", flush=True)
    sys.exit(1)


def _ok(msg: str) -> None:
    print(f"  PASS  {msg}", flush=True)


def check_entry_point() -> None:
    eps = importlib.metadata.entry_points(group="paperless_ngx.parsers")
    names = {ep.name: ep for ep in eps}
    if "paddleocr" not in names:
        _fail(f"entry point 'paddleocr' not found in paperless_ngx.parsers ({sorted(names)})")
    target = names["paddleocr"].value
    if "PaperlessPaddleParser" not in target:
        _fail(f"entry point 'paddleocr' resolves to unexpected target: {target!r}")
    _ok(f"entry point discoverable: paddleocr -> {target}")


def check_plugin_wiring() -> None:
    from paperless_paddleocr.ocrmypdf_plugin import get_ocr_engine
    from paperless_paddleocr.paddle_engine import PaddleOCREngine

    engine = get_ocr_engine()
    if not isinstance(engine, PaddleOCREngine):
        _fail(f"get_ocr_engine() returned {type(engine).__name__}, expected PaddleOCREngine")
    _ok("ocrmypdf plugin wiring OK")


def check_parser_imports() -> None:
    # Importing the parser exercises each of its `from paperless...` imports
    # against the real paperless-ngx install.
    import django

    django.setup()

    from paperless_paddleocr.parser import PaperlessPaddleParser

    mimes = PaperlessPaddleParser.supported_mime_types()
    if "application/pdf" not in mimes:
        _fail(f"application/pdf missing from supported_mime_types(): {mimes}")
    score = PaperlessPaddleParser.score("application/pdf", "doc.pdf")
    if score is None or score <= 10:
        _fail(f"score() should beat Tesseract's 10, got {score!r}")
    _ok(f"parser imports against real paperless-ngx; score={score}")


def _expect(args: dict, key: str, expected: object) -> None:
    if args.get(key) != expected:
        _fail(f"args[{key!r}] = {args.get(key)!r}, expected {expected!r}")


def check_parser_contract() -> None:
    # Runs after django.setup() in check_parser_imports.
    import os
    import tempfile
    from unittest import mock

    from django.test import override_settings
    from paperless.parsers.tesseract import RasterisedDocumentParser
    from PIL import Image

    from paperless_paddleocr.parser import PaperlessPaddleParser

    if not issubclass(PaperlessPaddleParser, RasterisedDocumentParser):
        _fail("PaperlessPaddleParser does not subclass RasterisedDocumentParser")
    if "construct_ocrmypdf_parameters" not in PaperlessPaddleParser.__dict__:
        _fail("PaperlessPaddleParser does not override construct_ocrmypdf_parameters")

    module = "paperless_paddleocr.ocrmypdf_plugin"
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        png = tmp / "page.png"
        Image.new("RGB", (300, 300), "white").save(png, dpi=(72, 72))

        def build(**kwargs: bool) -> dict:
            with PaperlessPaddleParser() as parser:
                return parser.construct_ocrmypdf_parameters(
                    png,
                    "image/png",
                    tmp / "out.pdf",
                    tmp / "sidecar.txt",
                    **kwargs,
                )

        # Values other than the defaults, so a misspelled key fails. The
        # parser reads the environment when it is constructed.
        servers = "ocr=http://ocr.invalid/a, ocr=http://ocr.invalid/b"
        environment = {
            "PAPERLESS_PADDLEOCR_AUTH_HEADER": "X-Token: smoke-secret",
            "PAPERLESS_PADDLEOCR_CONTENT_FORMAT": "markdown",
            "PAPERLESS_PADDLEOCR_LAYOUT_MAX_NEW_TOKENS": "6000",
            "PAPERLESS_PADDLEOCR_LAYOUT_OPTIONS": '{"layoutNms": true}',
            "PAPERLESS_PADDLEOCR_MARKDOWN_IGNORE_LABELS": "header, footer",
            "PAPERLESS_PADDLEOCR_MULTI_LANG_STRATEGY": "merge",
            "PAPERLESS_PADDLEOCR_OCR_OPTIONS": '{"textDetThresh": 0.2}',
            "PAPERLESS_PADDLEOCR_SCORE": "20",
            "PAPERLESS_PADDLEOCR_SERVERS": servers,
            "PAPERLESS_PADDLEOCR_SPOTTING_MAX_NEW_TOKENS": "12000",
            "PAPERLESS_PADDLEOCR_SPOTTING_OPTIONS": '{"temperature": 0.5}',
            "PAPERLESS_PADDLEOCR_TIMEOUT": "30",
            "PAPERLESS_PADDLEOCR_VL_MODE": "spotting",
        }
        with mock.patch.dict(os.environ, environment):
            args = build()
            score = PaperlessPaddleParser.score("application/pdf", "doc.pdf")
        _expect(args, "plugins", [module])
        _expect(args, "paddle_content_format", "markdown")
        _expect(args, "paddle_layout_max_new_tokens", 6000)
        _expect(args, "paddle_layout_options", '{"layoutNms": true}')
        _expect(args, "paddle_markdown_ignore_labels", "header, footer")
        _expect(args, "paddle_multi_lang_strategy", "merge")
        _expect(args, "paddle_ocr_options", '{"textDetThresh": 0.2}')
        _expect(args, "paddle_servers", servers)
        _expect(args, "paddle_spotting_max_new_tokens", 12000)
        _expect(args, "paddle_spotting_options", '{"temperature": 0.5}')
        _expect(args, "paddle_timeout", 30)
        _expect(args, "paddle_vl_mode", "spotting")
        # The parse method of the parent logs this text of the arguments at
        # debug level, and paperless writes debug messages to its log file.
        if "smoke-secret" in str(args):
            _fail("the ocrmypdf arguments carry the value of PAPERLESS_PADDLEOCR_AUTH_HEADER")
        _ok("builder adds the plugin and the options from the environment, not the header")
        if score != 20:
            _fail(f"score() = {score!r}, expected the 20 of PAPERLESS_PADDLEOCR_SCORE")
        _ok("score() returns the value of PAPERLESS_PADDLEOCR_SCORE")

        # OcrConfig reads settings.OCR_USER_ARGS, which paperless fills from
        # PAPERLESS_OCR_USER_ARGS once at import, so the environment cannot
        # change it here.
        user_args = (
            '{"paddle_vl_mode": "layout", "paddle_vl_api_key": "leak", '
            '"plugins": "paperless_paddleocr.ocrmypdf_plugin"}'
        )
        with override_settings(OCR_USER_ARGS=user_args):
            args = build()
        _expect(args, "paddle_vl_mode", "layout")
        if "paddle_vl_api_key" in args:
            _fail("the ocrmypdf arguments carry paddle_vl_api_key")
        _expect(args, "plugins", [module])
        _ok("user args keep precedence, except for the API key, and list the plugin once")

        args = build(skip_text=True)
        _expect(args, "skip_text", True)
        _ok("builder hands its keywords to the upstream builder")
        # Built outside the patched environment, like an installation that sets
        # neither limit.
        _expect(args, "paddle_layout_max_new_tokens", 4096)
        _expect(args, "paddle_spotting_max_new_tokens", 8192)
        _ok("builder passes the default token limit of each request")

        user_args = '{"plugins": ["paperless_paddleocr.ocrmypdf_plugin", "other_plugin"]}'
        with override_settings(OCR_USER_ARGS=user_args):
            args = build()
        _expect(args, "plugins", [module, "other_plugin"])
        _ok("user plugin list is kept, with this plugin listed once")


def check_document_run() -> None:
    # Runs after django.setup() in check_parser_imports.
    import os
    import tempfile
    from unittest import mock

    from documents.parsers import ParseError

    from paperless_paddleocr.parser import PaperlessPaddleParser

    def parse(png: Path, environment: dict[str, str]) -> tuple[str, str]:
        """The content and the text of the archive of one run of the parser."""
        # patch.dict undoes each change to the environment, the one of the
        # parse method (OMP_THREAD_LIMIT) included, also when the parse raises.
        # The parser reads the environment when it is constructed.
        with mock.patch.dict(os.environ, environment), PaperlessPaddleParser() as parser:
            parser.parse(png, "image/png")
            archive_text = parser.extract_text(None, parser.get_archive_path())
            return parser.get_text(), archive_text or ""

    phrase = stub_paddleocr.PHRASE
    with tempfile.TemporaryDirectory() as tmp_name, stub_paddleocr.StubServer() as stub:
        png = Path(tmp_name) / "page.png"
        make_test_page.write_page(png)

        for kind, path in (("ocr", "/v2/models/ocr/infer"), ("vl", "/layout-parsing")):
            content, archive_text = parse(png, {"PAPERLESS_PADDLEOCR_SERVERS": stub.url(path)})
            if phrase not in content:
                _fail(f"the content of the {kind} run lacks {phrase!r}: {content!r}")
            if phrase not in archive_text:
                _fail(f"the archive of the {kind} run lacks {phrase!r}: {archive_text!r}")
            _ok(f"one page reaches the {kind} stub, and its content and archive hold the phrase")

        markdown = {
            "PAPERLESS_PADDLEOCR_CONTENT_FORMAT": "markdown",
            "PAPERLESS_PADDLEOCR_SERVERS": stub.url("/layout-parsing"),
        }
        content, _ = parse(png, markdown)
        if stub_paddleocr.HEADING not in content:
            _fail(f"the markdown content lacks {stub_paddleocr.HEADING!r}: {content!r}")
        _ok("the markdown content holds the heading of the vl stub")

        # Nothing listens on the discard port 9, so the connection is refused.
        try:
            parse(png, {"PAPERLESS_PADDLEOCR_SERVERS": "http://127.0.0.1:9/layout-parsing"})
        except ParseError as e:
            error = str(e)
        else:
            _fail("parse succeeded although the server does not answer")
        if "127.0.0.1:9" not in error:
            _fail(f"the ParseError does not name the server: {error!r}")
        _ok(f"a server that does not answer fails the document: {error.splitlines()[0]}")


def _write_scan(path: Path, pages: int = 1) -> Path:
    """Write a PDF whose pages are images of the test page and hold no text."""
    from PIL import Image

    png = path.with_suffix(".png")
    make_test_page.write_page(png)
    with Image.open(png) as page:
        page.save(
            path,
            "PDF",
            resolution=make_test_page.DPI,
            save_all=True,
            append_images=[page] * (pages - 1),
        )
    return path


def _fonts(pdf: Any) -> Any:
    """The font resource ``/FSmoke`` of the text that the redo checks write."""
    import pikepdf

    font = pdf.make_indirect(
        pikepdf.Dictionary(
            Type=pikepdf.Name.Font,
            Subtype=pikepdf.Name.Type1,
            BaseFont=pikepdf.Name.Helvetica,
            Encoding=pikepdf.Name.WinAnsiEncoding,
        )
    )
    return pikepdf.Dictionary(FSmoke=font)


def _add_old_layer(
    pdf_path: Path, *, page: int = 0, where: str = "page", kept: bool = False
) -> None:
    """Give a page the words of OLD_LAYER in a place where its image does not show them.

    ``where`` names the place. Each place but ``annotation`` holds the words
    as the invisible text layer of an earlier OCR run. Text rendering mode 3
    of the PDF specification draws nothing, which is how a text layer hides
    its words. ocrmypdf strips such a layer in a redo run. With ``kept`` the
    text object leaves that mode and shows a space before it ends, and
    ocrmypdf then leaves its words in the archive.

    * ``annotation``: a FreeText annotation without an appearance stream. A
      reader draws its words from its entries, here in white.
    * ``form``: the layer in a Form XObject that a second Form XObject draws.
    * ``mask``: the layer in a form that the transparency group of a soft mask
      draws. The group has no ``/Subtype``, which a reader of the archive does
      not need to draw it. ocrmypdf strips nothing there.
    * ``page``: the layer in the content of the page. The page also gets an
      empty ``/Annots`` array, which is no annotation. The check for the
      markdown of a scan needs the array, because it fails for a rule that
      takes the entry itself for an annotation.
    * ``stream``: the layer in a stream without ``/Subtype`` that the page
      draws like a form. ocrmypdf strips nothing there, and Ghostscript draws
      the stream as a form when the PDF/A conversion goes on after an error.
    """
    import pikepdf

    with pikepdf.open(pdf_path, allow_overwriting_input=True) as pdf:
        target = pdf.pages[page]
        if where == "annotation":
            note = pikepdf.Dictionary(
                Type=pikepdf.Name.Annot,
                Subtype=pikepdf.Name.FreeText,
                Rect=[72, 72, 372, 122],
                # The print flag. The PDF/A conversion drops an annotation without it.
                F=4,
                Contents=pikepdf.String(OLD_LAYER),
                # White, so that the page image does not show the words.
                DA=pikepdf.String("/Helv 14 Tf 1 g"),
            )
            target.obj.Annots = pikepdf.Array([pdf.make_indirect(note)])
            pdf.save(pdf_path)
            return

        visible_end = "0 Tr ( ) Tj " if kept else ""
        ops = f"BT /FSmoke 14 Tf 3 Tr 72 72 Td ({OLD_LAYER}) Tj {visible_end}ET\n"
        fonts = _fonts(pdf)

        def form(content: bytes, **resources):
            stream = pdf.make_stream(content)
            stream.Type = pikepdf.Name.XObject
            stream.Subtype = pikepdf.Name.Form
            stream.BBox = target.mediabox
            stream.Resources = pikepdf.Dictionary(**resources)
            return stream

        if where == "form":
            inner = form(ops.encode("ascii"), Font=fonts)
            outer = form(b"q /Inner Do Q\n", XObject=pikepdf.Dictionary(Inner=inner))
            target.obj.Resources.XObject.OldLayer = outer
            target.contents_add(pdf.make_stream(b"q /OldLayer Do Q\n"))
        elif where == "mask":
            inner = form(ops.encode("ascii"), Font=fonts)
            group = form(b"q /Inner Do Q\n", XObject=pikepdf.Dictionary(Inner=inner))
            del group.Type, group.Subtype
            group.Group = pikepdf.Dictionary(
                S=pikepdf.Name.Transparency, CS=pikepdf.Name.DeviceGray
            )
            mask = pikepdf.Dictionary(S=pikepdf.Name.Luminosity, G=group)
            target.obj.Resources.ExtGState = pikepdf.Dictionary(
                OldLayer=pikepdf.Dictionary(SMask=mask)
            )
            # The PDF/A conversion drops a mask that nothing is painted through.
            target.contents_add(pdf.make_stream(b"q /OldLayer gs 1 g 0 0 1 1 re f Q\n"))
        elif where == "stream":
            layer = form(ops.encode("ascii"), Font=fonts)
            del layer.Type, layer.Subtype
            target.obj.Resources.XObject.OldLayer = layer
            target.contents_add(pdf.make_stream(b"q /OldLayer Do Q\n"))
        else:
            target.obj.Resources.Font = fonts
            target.contents_add(pdf.make_stream(b"q " + ops.encode("ascii") + b"Q\n"))
            target.obj.Annots = pikepdf.Array()
        pdf.save(pdf_path)


def _add_visible_text(pdf_path: Path, *, page: int) -> None:
    """Draw the words of OLD_LAYER on a page in text rendering mode 0, which shows them."""
    import pikepdf

    with pikepdf.open(pdf_path, allow_overwriting_input=True) as pdf:
        target = pdf.pages[page]
        target.obj.Resources.Font = _fonts(pdf)
        ops = f"q BT /FSmoke 14 Tf 0 Tr 72 72 Td ({OLD_LAYER}) Tj ET Q\n"
        target.contents_add(pdf.make_stream(ops.encode("ascii")))
        pdf.save(pdf_path)


def _add_form_field(pdf_path: Path) -> None:
    """Give the first page a text field, which makes the PDF a fillable form."""
    import pikepdf

    with pikepdf.open(pdf_path, allow_overwriting_input=True) as pdf:
        field = pdf.make_indirect(
            pikepdf.Dictionary(
                Type=pikepdf.Name.Annot,
                Subtype=pikepdf.Name.Widget,
                Rect=[72, 72, 272, 92],
                FT=pikepdf.Name.Tx,
                T=pikepdf.String("name"),
            )
        )
        pdf.pages[0].obj.Annots = pikepdf.Array([field])
        pdf.Root.AcroForm = pikepdf.Dictionary(Fields=pikepdf.Array([field]))
        pdf.save(pdf_path)


def check_redo_content() -> None:
    # Runs after django.setup() in check_parser_imports.
    import os
    import tempfile
    from unittest import mock

    import ocrmypdf
    from django.test import override_settings
    from documents.parsers import ParseError

    from paperless_paddleocr import ocrmypdf_plugin
    from paperless_paddleocr.parser import PaperlessPaddleParser

    with tempfile.TemporaryDirectory() as tmp_name, stub_paddleocr.StubServer() as stub:
        tmp = Path(tmp_name)
        markdown = {
            "PAPERLESS_PADDLEOCR_CONTENT_FORMAT": "markdown",
            "PAPERLESS_PADDLEOCR_SERVERS": stub.url("/layout-parsing"),
        }

        def redo(pdf: Path, **ocr_settings: str) -> tuple[str, str]:
            """The content and the text of the archive of one redo run of the parser."""
            with (
                override_settings(OCR_MODE="redo", **ocr_settings),
                mock.patch.dict(os.environ, markdown),
                PaperlessPaddleParser() as parser,
            ):
                try:
                    parser.parse(pdf, "application/pdf")
                except ParseError as e:
                    _fail(f"the redo run of {pdf.name} failed: {e}")
                archive_text = parser.extract_text(None, parser.get_archive_path())
                return parser.get_text(), archive_text or ""

        # ocrmypdf blanks the visible text of a page on the image for the
        # engine, so the sidecar lacks it.
        visible = _write_scan(tmp / "visible.pdf", pages=2)
        _add_visible_text(visible, page=1)
        content, archive_text = redo(visible)
        if OLD_LAYER not in archive_text:
            _fail(
                "the archive text lacks the visible text, so this check needs another "
                f"input: {archive_text!r}"
            )
        if OLD_LAYER not in content:
            _fail(f"the redo content lacks the visible text of a page: {content!r}")
        _ok("redo keeps the visible text of a page")

        # ocrmypdf leaves a page outside the page range as it is, old text layer
        # included, and the parser learns that from the marker in the sidecar alone.
        skipped = _write_scan(tmp / "skipped.pdf", pages=2)
        _add_old_layer(skipped, page=1)
        content, _ = redo(skipped, OCR_USER_ARGS='{"pages": "1"}')
        if OLD_LAYER not in content:
            _fail(f"the redo content lacks the text of a page that ocrmypdf skipped: {content!r}")
        _ok("redo keeps the text of a page that ocrmypdf skipped")

        # The hook writes no report with an older ocrmypdf, so that the content of
        # each redo run stays the text of the archive.
        release = tuple(int(part) for part in ocrmypdf.__version__.split(".")[:2])
        if release < (17, 11):
            print(
                "  SKIP  the redo checks of the markdown content need ocrmypdf 17.11 or "
                f"newer, and this image has {ocrmypdf.__version__}",
                flush=True,
            )
            return

        layered = _write_scan(tmp / "layered.pdf", pages=2)
        _add_old_layer(layered)
        content, _ = redo(layered)
        # The blank line ahead of the heading comes only from the end of the page
        # before it, so the check needs a scan of two pages.
        if f"\n\n{stub_paddleocr.HEADING}" not in content:
            _fail(f"the redo content of a scan is not the markdown of each page: {content!r}")
        _ok("redo stores the markdown of a scan with an old invisible text layer")

        # The sidecar never holds old text that ocrmypdf leaves in the archive.
        # ocrmypdf strips no annotation, no soft mask and no stream without
        # /Subtype, so the words stay there without the visible end of a kept layer.
        # The PDF/A conversion fails at a stream without /Subtype unless this user
        # argument lets it go on, which paperless-ngx advises in its log.
        go_on = {"OCR_USER_ARGS": '{"continue_on_soft_render_error": true}'}
        for where, place, kept, ocr_settings in (
            ("page", "the page", True, {}),
            ("form", "a Form XObject", True, {}),
            ("annotation", "an annotation", False, {}),
            ("mask", "a soft mask", False, {}),
            ("stream", "a stream without /Subtype", False, go_on),
        ):
            scan = _write_scan(tmp / f"kept-{where}.pdf")
            _add_old_layer(scan, where=where, kept=kept)
            content, archive_text = redo(scan, **ocr_settings)
            if OLD_LAYER not in archive_text:
                _fail(
                    f"the archive text lacks the old text in {place}, "
                    f"so this check needs another input: {archive_text!r}"
                )
            if OLD_LAYER not in content:
                _fail(f"the redo content lacks old text that ocrmypdf left in {place}: {content!r}")
            _ok(f"redo keeps old text that ocrmypdf leaves in {place}")

        # The error stands in for the page analysis of an ocrmypdf release that
        # changed what the hook reads.
        failure = AttributeError("the page analysis of another ocrmypdf release")
        with mock.patch.object(ocrmypdf_plugin, "_keeps_input_text", side_effect=failure):
            content, _ = redo(layered)
        if stub_paddleocr.PHRASE not in content or stub_paddleocr.HEADING in content:
            _fail(
                f"the redo content after a failed hook is not the text of the archive: {content!r}"
            )
        _ok("a hook that fails leaves the document with the text of the archive")

        # ocrmypdf refuses a redo run of a PDF with a fillable form, and paperless-ngx
        # then runs the file again as in force mode. That run turns each page into an
        # image, so the archive keeps no text of the input.
        form = _write_scan(tmp / "form.pdf", pages=2)
        _add_form_field(form)
        content, _ = redo(form)
        if f"\n\n{stub_paddleocr.HEADING}" not in content:
            _fail(
                "the content of the forced run after a refused redo run is not the "
                f"markdown of each page: {content!r}"
            )
        _ok("a scan with a form field gets the markdown of the forced run")


def check_rotation() -> None:
    import tempfile

    from PIL import Image

    from paperless_paddleocr.paddle_engine import PaddleOCREngine

    with tempfile.TemporaryDirectory() as tmp_name:
        upright, turned = Path(tmp_name) / "upright.png", Path(tmp_name) / "turned.png"
        make_test_page.write_page(upright)
        with Image.open(upright) as image:
            image.rotate(180).save(turned, dpi=(make_test_page.DPI, make_test_page.DPI))
        orientation = PaddleOCREngine.get_orientation(turned, None)
    if orientation.angle != 180:
        _fail(f"a page turned by 180 degrees reads as {orientation}")
    _ok(f"the Tesseract program reads a page turned upside down as {orientation}")


def check_registry() -> None:
    # Runs after django.setup() in check_parser_imports.
    import inspect

    from paperless.parsers.registry import get_parser_registry
    from paperless.version import __version__ as host_version

    from paperless_paddleocr.parser import PaperlessPaddleParser

    registry = get_parser_registry()
    if registry.get_parser_for_file("application/pdf", "doc.pdf") is not PaperlessPaddleParser:
        _fail("the registry does not give a PDF to the PaddleOCR parser")
    # paperless-ngx 3.0 predates the allow_remote keyword, so only 3.0 skips
    # the second query. A later release without it fails, or the run against
    # :latest would stop checking the flag once upstream drops or renames it.
    if "allow_remote" in inspect.signature(registry.get_parser_for_file).parameters:
        local = registry.get_parser_for_file("application/pdf", "doc.pdf", allow_remote=False)
        if local is PaperlessPaddleParser:
            _fail("the registry gives a PDF to the PaddleOCR parser without remote parsers")
        _ok("the registry gives a PDF to the parser only while remote parsers are allowed")
    elif host_version[:2] != (3, 0):
        _fail(
            f"the registry of paperless-ngx {'.'.join(map(str, host_version))} has no "
            "allow_remote keyword, so the check cannot ask it to leave out "
            "remote parsers"
        )
    else:
        _ok("the registry gives a PDF to the parser, and 3.0 has no allow_remote keyword")


def main() -> None:
    print("== paperless-paddleocr smoke test ==", flush=True)
    check_entry_point()
    check_plugin_wiring()
    check_parser_imports()
    check_parser_contract()
    check_document_run()
    check_redo_content()
    check_rotation()
    check_registry()
    print("== all smoke checks passed ==", flush=True)


if __name__ == "__main__":
    main()
