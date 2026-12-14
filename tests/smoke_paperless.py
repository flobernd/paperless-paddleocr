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
  paperless-ngx API surface (``paperless.parsers.tesseract``,
  ``paperless.version``) - i.e. paperless has not renamed/moved anything
  the parser depends on
* the parser subclasses the upstream Tesseract parser and declares itself a
  remote service, and the arguments its builder returns carry the options
  from the environment, keep the user args' precedence and carry neither the
  value of ``PAPERLESS_PADDLEOCR_AUTH_HEADER`` nor ``paddle_vl_api_key``
* one page goes through the parser, ocrmypdf and the plugin to the stub
  PaddleOCR server of ``stub_paddleocr.py``, once for an ``ocr`` and once for
  a ``vl`` entry: the content and the text layer of the archive hold the
  phrase of the stub, the content in the markdown format holds its heading,
  and a server that does not answer fails the document with its URL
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
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

_TESTS = Path(__file__).resolve().parent


def _fail(msg: str) -> None:
    print(f"  FAIL  {msg}", flush=True)
    sys.exit(1)


def _ok(msg: str) -> None:
    print(f"  PASS  {msg}", flush=True)


def _load(name: str, path: Path) -> ModuleType:
    # By path, because neither tests/ nor tests/e2e/ is a package. The module
    # enters sys.modules before it runs, since dataclasses looks a class's
    # module up there to resolve the string annotations of the stub.
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        _fail(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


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
    if PaperlessPaddleParser.uses_remote_service is not True:
        _fail("uses_remote_service is not True")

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
            "PAPERLESS_PADDLEOCR_MULTI_LANG_STRATEGY": "merge",
            "PAPERLESS_PADDLEOCR_SERVERS": servers,
            "PAPERLESS_PADDLEOCR_TIMEOUT": "30",
            "PAPERLESS_PADDLEOCR_VL_MODE": "spotting",
        }
        with mock.patch.dict(os.environ, environment):
            args = build()
        _expect(args, "plugins", [module])
        _expect(args, "paddle_content_format", "markdown")
        _expect(args, "paddle_multi_lang_strategy", "merge")
        _expect(args, "paddle_servers", servers)
        _expect(args, "paddle_timeout", 30)
        _expect(args, "paddle_vl_mode", "spotting")
        # The parse method of the parent logs this text of the arguments at
        # debug level, and paperless writes debug messages to its log file.
        if "smoke-secret" in str(args):
            _fail("the ocrmypdf arguments carry the value of PAPERLESS_PADDLEOCR_AUTH_HEADER")
        _ok("builder adds the plugin and the options from the environment, not the header")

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

    stub_paddleocr = _load("stub_paddleocr", _TESTS / "stub_paddleocr.py")
    make_test_page = _load("make_test_page", _TESTS / "e2e" / "make_test_page.py")

    def parse(png: Path, environment: dict[str, str]) -> tuple[str, str]:
        """The content and the text of the archive of one run of the parser."""
        # patch.dict undoes each change to the environment, the one of the
        # parse method (OMP_THREAD_LIMIT) included, also when a check exits.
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


def check_rotation() -> None:
    import tempfile

    from PIL import Image

    from paperless_paddleocr.paddle_engine import PaddleOCREngine

    make_test_page = _load("make_test_page", _TESTS / "e2e" / "make_test_page.py")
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
    check_rotation()
    check_registry()
    print("== all smoke checks passed ==", flush=True)


if __name__ == "__main__":
    main()
