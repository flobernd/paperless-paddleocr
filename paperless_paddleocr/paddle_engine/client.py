"""The requests to the two kinds of PaddleOCR server, and the translation of their failures."""

from __future__ import annotations

import base64
import http.client
import json
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from paperless_paddleocr import SERVERS, TIMEOUT
from paperless_paddleocr.env import env_str
from paperless_paddleocr.paddle_engine.servers import Server

_AUTH_HEADER = "PAPERLESS_PADDLEOCR_AUTH_HEADER"


class ServerError(RuntimeError):
    """A request to a PaddleOCR server failed. The text names the URL of the server."""


def ocr_result(
    server: Server, image: bytes, timeout: float, *, fields: dict[str, Any]
) -> dict[str, Any]:
    """The prunedResult of the OCR pipeline for one page image.

    ``fields`` takes precedence over the fields of the plugin, so the operator can turn on
    ``useTextlineOrientation``.
    """
    body = _body(server, image, {"returnWordBox": True, "useTextlineOrientation": False, **fields})
    return _post(server, body, timeout, ("result", "ocrResults", 0, "prunedResult"))


def layout_result(
    server: Server,
    image: bytes,
    timeout: float,
    *,
    max_new_tokens: int,
    ignore_labels: list[str],
    fields: dict[str, Any],
) -> dict[str, Any]:
    """layoutParsingResults[0] of a layout request: its prunedResult and its markdown.

    ``ignore_labels`` replaces ``markdown_ignore_labels`` of the pipeline file of
    the server. The empty list stays out of the request, so that the file decides.
    ``fields`` holds the further fields of the request.
    """
    own_fields: dict[str, Any] = {"maxNewTokens": max_new_tokens}
    if ignore_labels:
        own_fields["markdownIgnoreLabels"] = ignore_labels
    return _layout_parsing(server, image, timeout, own_fields | fields)


def spotting_result(
    server: Server,
    image: bytes,
    timeout: float,
    *,
    max_new_tokens: int,
    fields: dict[str, Any],
) -> dict[str, Any]:
    """layoutParsingResults[0] of a spotting request, which carries ``fields`` as well."""
    own_fields = {
        "useLayoutDetection": False,
        "promptLabel": "spotting",
        "maxNewTokens": max_new_tokens,
    }
    return _layout_parsing(server, image, timeout, own_fields | fields)


def _layout_parsing(
    server: Server, image: bytes, timeout: float, fields: dict[str, Any]
) -> dict[str, Any]:
    """layoutParsingResults[0] of a request to a vl server, which carries ``fields`` as well."""
    body = _body(
        server, image, {"prettifyMarkdown": False, "returnMarkdownImages": False, **fields}
    )
    return _post(server, body, timeout, ("result", "layoutParsingResults", 0))


def _body(server: Server, image: bytes, fields: dict[str, Any]) -> bytes:
    """The encoded body of a request, in the Triton envelope for the kind ``ocr``.

    These bytes are the one base64 copy of the page that a request holds while it
    waits for the answer.
    """
    body = {
        "file": base64.b64encode(image).decode("ascii"),
        "fileType": 1,
        "useDocOrientationClassify": False,
        "useDocUnwarping": False,
        "visualize": False,
        **fields,
    }
    if server.kind == "ocr":
        body = {
            "inputs": [
                {"name": "input", "shape": [1, 1], "datatype": "BYTES", "data": [json.dumps(body)]}
            ],
            "outputs": [{"name": "output"}],
        }
    return json.dumps(body).encode()


def _post(
    server: Server, body: bytes, timeout: float, page: tuple[str | int, ...]
) -> dict[str, Any]:
    # Read before the try below, which would take the ValueError of a malformed
    # value for a failed request.
    header = _auth_header()
    try:
        request = Request(
            server.url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        if header is not None:
            # urllib hands each header of add_header to the target of a redirect, on
            # another host as well, and an authenticating proxy can redirect a request
            # without a valid login to a login host that the server list does not name.
            request.add_unredirected_header(*header)
        with urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except HTTPError as error:
        raise ServerError(
            f"The PaddleOCR server at {server.url} answered with HTTP {error.code}"
            f"{_error_message(error)}."
        ) from error
    except (OSError, http.client.HTTPException, ValueError) as error:
        cause = getattr(error, "reason", error)
        if isinstance(cause, TimeoutError):
            raise ServerError(
                f"The PaddleOCR server at {server.url} sent no data for {timeout:g} s. "
                f"Raise {TIMEOUT.variable} for a server that needs longer, or check that the "
                f"server runs and that {SERVERS.variable} names its URL."
            ) from error
        if isinstance(cause, http.client.BadStatusLine):
            # The text of a BadStatusLine is the raw line of the peer, line ends
            # included, and repr escapes them.
            cause = repr(cause)
        raise ServerError(
            f"The request to the PaddleOCR server at {server.url} failed ({cause}). "
            f"Check that the server runs and that {SERVERS.variable} names its URL."
        ) from error
    return _read_answer(server, raw, page)


def _auth_header() -> tuple[str, str] | None:
    value = env_str(_AUTH_HEADER)
    if not value:
        return None
    name, colon, content = value.partition(":")
    # The message leaves the value out, because it reaches the log. http.client would
    # quote a value with a line break in an error of its own.
    if not colon or not name.strip() or not content.strip() or "\r" in value or "\n" in value:
        raise ValueError(
            f"{_AUTH_HEADER} has to hold one header as 'Name: value' on one line, with a "
            "name and a value. Its value is left out of this message."
        )
    return name.strip(), content.strip()


def _error_message(error: HTTPError) -> str:
    # A body that stalls or breaks off leaves the status as the whole message.
    try:
        body = json.loads(error.read())
    except (OSError, http.client.HTTPException, ValueError):
        return ""
    message = body.get("errorMsg") if isinstance(body, dict) else None
    return f": {message}" if isinstance(message, str) else ""


def _read_answer(server: Server, raw: bytes, page: tuple[str | int, ...]) -> dict[str, Any]:
    try:
        answer = json.loads(raw)
        if server.kind == "ocr":
            answer = json.loads(answer["outputs"][0]["data"][0])
        code = answer["errorCode"]
        if code == 0:
            result = answer
            for key in page:
                result = result[key]
            if not isinstance(result, dict):
                raise TypeError("the page of the answer is no JSON object")
            return result
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise ServerError(
            f"The server at {server.url} gave no answer of a PaddleOCR server of the kind "
            f"{server.kind}. Check the entry of {SERVERS.variable} for this server: its kind and "
            "its URL."
        ) from error
    raise ServerError(
        f"The PaddleOCR server at {server.url} answered with errorCode {code}: "
        f"{answer.get('errorMsg', '')}"
    )
