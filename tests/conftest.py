"""Fixtures that start the stub PaddleOCR server of stub_paddleocr.py and run the engine."""

from __future__ import annotations

import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from stub_paddleocr import StubServer

# Python takes a cached module for current while the whole seconds of the mtime and the size of
# its source match, so a module that a run changes and restores within one second at the same
# size would keep the bytecode of the change.
sys.dont_write_bytecode = True


@pytest.fixture
def stub() -> Iterator[StubServer]:
    with StubServer() as server:
        yield server


@pytest.fixture
def make_stub() -> Iterator[Callable[[], StubServer]]:
    started: list[StubServer] = []

    def start() -> StubServer:
        server = StubServer()
        started.append(server)
        return server

    yield start
    for server in started:
        server.close()


@pytest.fixture
def run_engine(tmp_path: Path) -> Callable[..., tuple[Path, str]]:
    """Run a method of the engine on a white page of ``size`` pixels at ``dpi``.

    The call returns the path of the output and the text of the sidecar. Where the call names none,
    the resolution is 300 dpi, the timeout 5 seconds and the language ``eng``.
    """
    # At the head of this module the import would run before sys.dont_write_bytecode is set, and
    # it would write the bytecode of the package.
    from paperless_paddleocr.paddle_engine import PaddleOCREngine

    def run(
        servers: str,
        size: tuple[int, int],
        method: str = "generate_hocr",
        *,
        dpi: int = 300,
        **options: Any,
    ) -> tuple[Path, str]:
        image = tmp_path / "page.png"
        Image.new("RGB", size, "white").save(image, dpi=(dpi, dpi))
        output = tmp_path / f"page.{method.removeprefix('generate_')}"
        sidecar = tmp_path / "page.txt"
        namespace = types.SimpleNamespace(
            **({"paddle_servers": servers, "paddle_timeout": 5, "languages": ["eng"]} | options)
        )
        # ocrmypdf calls both methods on an instance, generate_pdf for its renderer sandwich.
        getattr(PaddleOCREngine(), method)(image, output, sidecar, namespace)
        return output, sidecar.read_text(encoding="utf-8")

    return run
