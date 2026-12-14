"""Fixtures that start the stub PaddleOCR server of stub_paddleocr.py."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest
from stub_paddleocr import StubServer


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
