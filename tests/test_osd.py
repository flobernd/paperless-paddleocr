"""Orientation by the Tesseract program: the reading of its output and its failures."""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from paperless_paddleocr.paddle_engine import osd

PAGE = Path("page.png")


@pytest.fixture(autouse=True)
def _reset_warn_once() -> Iterator[None]:
    osd._osd_warned = False
    yield
    osd._osd_warned = False


def _tesseract(
    monkeypatch: pytest.MonkeyPatch,
    *,
    output: bytes = b"",
    returncode: int = 0,
    raises: BaseException | None = None,
) -> None:
    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if raises is not None:
            raise raises
        if returncode:
            raise subprocess.CalledProcessError(returncode, args, output=output)
        return subprocess.CompletedProcess(args, returncode, stdout=output)

    monkeypatch.setattr(subprocess, "run", fake_run)


def _warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.levelno >= logging.WARNING]


def test_reads_orientation_not_rotate(monkeypatch):
    _tesseract(
        monkeypatch,
        output=(
            b"Page number: 0\n"
            b"Orientation in degrees: 90\n"
            b"Rotate: 270\n"
            b"Orientation confidence: 7.5\n"
            b"Script: Latin\n"
        ),
    )
    assert osd.detect_orientation(PAGE) == (90, 7.5)


def test_too_few_characters_is_an_upright_page_without_a_warning(monkeypatch, caplog):
    _tesseract(monkeypatch, returncode=1, output=b"Too few characters. Skipping this page\n")
    with caplog.at_level(logging.WARNING):
        assert osd.detect_orientation(PAGE) == (0, 0.0)
    assert _warnings(caplog) == []


def test_missing_program_warns_once_over_two_pages(monkeypatch, caplog):
    _tesseract(monkeypatch, raises=FileNotFoundError("tesseract"))
    with caplog.at_level(logging.WARNING):
        assert osd.detect_orientation(PAGE) == (0, 0.0)
        assert osd.detect_orientation(PAGE) == (0, 0.0)
    assert len(_warnings(caplog)) == 1


def test_missing_osd_data_warns_once_with_the_output(monkeypatch, caplog):
    _tesseract(
        monkeypatch, returncode=1, output=b"Error, unable to open data file osd.traineddata\n"
    )
    with caplog.at_level(logging.WARNING):
        assert osd.detect_orientation(PAGE) == (0, 0.0)
    [warning] = _warnings(caplog)
    assert "osd.traineddata" in warning.getMessage()


def test_run_past_the_time_limit_is_upright(monkeypatch):
    _tesseract(monkeypatch, raises=subprocess.TimeoutExpired(cmd="tesseract", timeout=60))
    assert osd.detect_orientation(PAGE) == (0, 0.0)
