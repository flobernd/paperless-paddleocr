"""Fixtures that start the stub PaddleOCR server of stub_paddleocr.py."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator

import pytest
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
