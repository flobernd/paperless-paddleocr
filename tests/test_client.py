"""The requests of the client: what a server receives, and the error of each failed request."""

from __future__ import annotations

import base64
import json
import socket
from functools import partial

import pytest
from stub_paddleocr import fixture_answer

from paperless_paddleocr.paddle_engine.client import ServerError, layout_result, ocr_result
from paperless_paddleocr.paddle_engine.servers import Server

AUTH_HEADER = "PAPERLESS_PADDLEOCR_AUTH_HEADER"
IMAGE = b"page image"

default_layout_result = partial(layout_result, max_new_tokens=4096, ignore_labels=[], fields={})
default_ocr_result = partial(ocr_result, fields={})


def test_ocr_request_goes_in_the_triton_envelope(stub):
    page = default_ocr_result(Server("ocr", stub.url("/v2/models/ocr/infer")), IMAGE, 5)

    [received] = stub.received
    envelope_input = received.body["inputs"][0]
    assert envelope_input["name"] == "input"
    assert envelope_input["datatype"] == "BYTES"
    assert envelope_input["shape"] == [1, 1]
    body = json.loads(envelope_input["data"][0])
    assert body["returnWordBox"] is True
    assert body["useDocOrientationClassify"] is False
    assert body["useDocUnwarping"] is False
    assert body["useTextlineOrientation"] is False
    assert body["visualize"] is False
    assert base64.b64decode(body["file"]) == IMAGE
    assert (
        page["rec_texts"]
        == fixture_answer("ocr")["result"]["ocrResults"][0]["prunedResult"]["rec_texts"]
    )
    assert page["rec_texts"][0] == "Lorem ipsum dolor sit amet, consectetur"


def test_proxy_receives_the_header_at_the_path_of_the_entry(stub, monkeypatch):
    monkeypatch.setenv(AUTH_HEADER, "Authorization: Bearer a:b")

    default_layout_result(Server("vl", stub.url("/rewritten")), IMAGE, 5)

    [received] = stub.received
    assert received.path == "/rewritten"
    assert received.headers["authorization"] == "Bearer a:b"


def test_redirect_does_not_carry_the_header(stub, make_stub, monkeypatch):
    monkeypatch.setenv(AUTH_HEADER, "Authorization: Bearer s3")
    second = make_stub()
    stub.location = second.url("/login")

    default_layout_result(Server("vl", stub.url("/layout-parsing")), IMAGE, 5)

    [first] = stub.received
    assert first.headers["authorization"] == "Bearer s3"
    [redirected] = second.received
    assert redirected.method == "GET"
    assert redirected.path == "/login"
    assert "authorization" not in redirected.headers


@pytest.mark.parametrize("value", ["s3cret", "X-Token: s3\ncret"])
def test_malformed_header_names_the_variable_and_not_the_value(stub, monkeypatch, value):
    monkeypatch.setenv(AUTH_HEADER, value)

    with pytest.raises(ValueError) as refused:
        default_layout_result(Server("vl", stub.url("/layout-parsing")), IMAGE, 5)

    assert AUTH_HEADER in str(refused.value)
    assert "s3" not in str(refused.value)
    assert stub.received == []


def test_error_answer_under_http_200_raises_its_message(stub):
    stub.answers["ocr"] = {"errorCode": 500, "errorMsg": "boom", "logId": "x", "result": None}
    url = stub.url("/v2/models/ocr/infer")

    with pytest.raises(ServerError) as failed:
        default_ocr_result(Server("ocr", url), IMAGE, 5)

    assert "boom" in str(failed.value)
    assert url in str(failed.value)


def test_http_error_status_keeps_the_message_of_its_body(stub):
    stub.status = 503
    stub.raw = b'{"errorCode": 503, "errorMsg": "busy", "result": null}'
    url = stub.url("/layout-parsing")

    with pytest.raises(ServerError) as failed:
        default_layout_result(Server("vl", url), IMAGE, 5)

    assert url in str(failed.value)
    # The port of the URL can hold the digits 503 as well.
    assert "503" in str(failed.value).replace(url, "")
    assert "busy" in str(failed.value)


def test_refused_connection_names_the_server_list_setting():
    # The kernel refuses each connection to a port that a socket holds without listening,
    # and the open socket keeps another process from taking the port during the call.
    with socket.socket() as bound:
        bound.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{bound.getsockname()[1]}/v2/models/ocr/infer"

        with pytest.raises(ServerError) as failed:
            default_ocr_result(Server("ocr", url), IMAGE, 5)

    assert url in str(failed.value)
    assert "PAPERLESS_PADDLEOCR_SERVERS" in str(failed.value)


@pytest.mark.parametrize("body_wait", [0.0, 2.0], ids=["cut-off", "past-the-timeout"])
def test_http_error_status_without_its_body_names_the_server(stub, body_wait):
    stub.status = 503
    stub.body_wait = body_wait
    url = stub.url("/layout-parsing")

    with pytest.raises(ServerError) as failed:
        default_layout_result(Server("vl", url), IMAGE, 0.5)

    assert url in str(failed.value)
    assert "503" in str(failed.value).replace(url, "")


@pytest.mark.parametrize(
    ("request_page", "kind", "path", "raw"),
    [
        (default_layout_result, "vl", "/layout-parsing", b"<html><body>Login</body></html>"),
        (default_layout_result, "vl", "/layout-parsing", b"{}"),
        (default_layout_result, "vl", "/layout-parsing", b'{"errorCode": 0, "result": {}}'),
        (
            default_layout_result,
            "vl",
            "/layout-parsing",
            b'{"errorCode": 0, "result": {"layoutParsingResults": [null]}}',
        ),
        (default_ocr_result, "ocr", "/v2/models/ocr/infer", b"{}"),
    ],
)
def test_page_of_a_proxy_names_the_setting(stub, request_page, kind, path, raw):
    stub.raw = raw
    url = stub.url(path)

    with pytest.raises(ServerError) as failed:
        request_page(Server(kind, url), IMAGE, 5)

    assert url in str(failed.value)
    assert "PAPERLESS_PADDLEOCR_SERVERS" in str(failed.value)
