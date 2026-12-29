"""A stub of both kinds of PaddleOCR server on the loopback address, for the tests and the smoke test.

It answers with the saved answers of real servers of release 3.8.0 in ``fixtures/`` until a test
sets an answer of its own, and it records each request that it receives. It uses the standard
library alone, because the smoke test loads it by its path in the paperless-ngx image.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PHRASE = "Paperless servat omnia documenta"
HEADING = "## Annual service report 2026"

_FIXTURES = Path(__file__).parent / "fixtures"
_FIXTURE_FILES = {
    "layout": "structured-layout.json",
    "ocr": "plain-ocr-envelope.json",
    "spotting": "structured-spotting.json",
}


def fixture_answer(kind: str) -> dict[str, Any]:
    """The answer object of the saved answer of "ocr", "layout" or "spotting", unwrapped from its envelope."""
    answer = json.loads((_FIXTURES / _FIXTURE_FILES[kind]).read_text(encoding="utf-8"))
    if kind == "ocr":
        answer = json.loads(answer["outputs"][0]["data"][0])
    return answer


def ocr_answer(pruned: dict[str, Any]) -> dict[str, Any]:
    """An answer object of the OCR pipeline with errorCode 0 around this prunedResult."""
    return {
        "logId": "stub",
        "result": {"ocrResults": [{"prunedResult": pruned}]},
        "errorCode": 0,
        "errorMsg": "Success",
    }


def quad(x0: int, y0: int, x1: int, y1: int) -> list[list[int]]:
    """The polygon of this box in an answer: its corners from the top left one on, clockwise."""
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def pruned_page(*words: tuple[str, tuple[int, int, int, int], float]) -> dict[str, Any]:
    """The prunedResult of the OCR pipeline with one line of one token for each word.

    A word is its text, its box and its score.
    """
    return {
        "rec_texts": [text for text, _, _ in words],
        "rec_scores": [score for _, _, score in words],
        "rec_polys": [quad(*box) for _, box, _ in words],
        "text_word": [[text] for text, _, _ in words],
        "text_word_boxes": [[list(box)] for _, box, _ in words],
    }


def vl_answer(pruned: dict[str, Any], markdown: str = "") -> dict[str, Any]:
    """An answer object of PaddleOCR-VL with errorCode 0 around this prunedResult and markdown text."""
    return {
        "logId": "stub",
        "result": {
            "layoutParsingResults": [{"prunedResult": pruned, "markdown": {"text": markdown}}]
        },
        "errorCode": 0,
        "errorMsg": "Success",
    }


@dataclass
class Received:
    method: str  # "POST", or "GET" after a redirect
    path: str
    headers: dict[str, str]  # names in lower case
    body: Any  # the JSON body as sent, the Triton envelope for an ocr request, None for a GET


class StubServer:
    """One started stub. Set its fields before the request that they shape."""

    def __init__(self) -> None:
        self.received: list[Received] = []
        self.answers: dict[str, dict[str, Any]] = {
            kind: fixture_answer(kind) for kind in _FIXTURE_FILES
        }
        self.status = 200
        self.raw: bytes | None = None
        self.location: str | None = None
        self.delay = 0.0
        # Seconds after the headers of the answer until the stub ends the connection without
        # the body that the headers announce, or None for an answer with its body.
        self.body_wait: float | None = None
        self._closed = threading.Event()
        self._server = _Server(self)
        # A short poll interval keeps close from waiting up to half a second for the loop.
        threading.Thread(target=self._server.serve_forever, args=(0.05,), daemon=True).start()

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}{path}"

    def close(self) -> None:
        self._closed.set()
        self._server.shutdown()
        self._server.server_close()

    def __enter__(self) -> StubServer:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class _Server(ThreadingHTTPServer):
    def __init__(self, stub: StubServer) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.stub = stub


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "inputs" in body:
            kind = "ocr"
        elif body.get("promptLabel") == "spotting":
            kind = "spotting"
        else:
            kind = "layout"
        self._answer(body, kind)

    def do_GET(self) -> None:
        # A redirect of urllib turns the POST into a GET without a body.
        self._answer(None, "layout")

    def _answer(self, body: Any, kind: str) -> None:
        stub = self.server.stub
        headers = {name.lower(): value for name, value in self.headers.items()}
        stub.received.append(Received(self.command, self.path, headers, body))
        if stub._closed.wait(stub.delay):
            return
        if stub.location is not None:
            self.send_response(302)
            self.send_header("Location", stub.location)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if stub.raw is not None:
            payload = stub.raw
        elif kind == "ocr":
            envelope = {
                "model_name": "ocr",
                "model_version": "1",
                "outputs": [
                    {
                        "name": "output",
                        "datatype": "BYTES",
                        "shape": [1, 1],
                        "data": [json.dumps(stub.answers["ocr"])],
                    }
                ],
            }
            payload = json.dumps(envelope).encode()
        else:
            payload = json.dumps(stub.answers[kind]).encode()
        self.send_response(stub.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if stub.body_wait is not None:
            stub._closed.wait(stub.body_wait)
            return
        self.wfile.write(payload)
