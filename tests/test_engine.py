"""PaddleOCREngine runs a pass for each entry of the server list against the stub server."""

from __future__ import annotations

import json
import re
import types
from pathlib import Path

import pytest
from lxml import html
from stub_paddleocr import quad, vl_answer

from paperless_paddleocr import ocrmypdf_plugin
from paperless_paddleocr.paddle_engine import PaddleOCREngine
from paperless_paddleocr.paddle_engine.client import ServerError

#: The size of the page of the saved answers.
SAVED_SIZE = (1654, 2339)

_PAGE_FIELDS = {
    "fileType": 1,
    "useDocOrientationClassify": False,
    "useDocUnwarping": False,
    "visualize": False,
}
_REQUEST_FIELDS = {
    "layout": {
        **_PAGE_FIELDS,
        "maxNewTokens": 4096,
        "prettifyMarkdown": False,
        "returnMarkdownImages": False,
    },
    "spotting": {
        **_PAGE_FIELDS,
        "useLayoutDetection": False,
        "promptLabel": "spotting",
        "maxNewTokens": 8192,
    },
}

#: A layout answer whose list order puts the lower block first.
_LOWER_THEN_UPPER = {
    "parsing_res_list": [
        {
            "block_label": "text",
            "block_content": "Lower block",
            "block_bbox": [100, 500, 600, 540],
            "group_id": 0,
        },
        {
            "block_label": "text",
            "block_content": "Upper block",
            "block_bbox": [100, 100, 600, 140],
            "group_id": 1,
        },
    ]
}


def _hocr_words(hocr: Path) -> list[str]:
    tree = html.fromstring(hocr.read_bytes())
    return ["".join(span.itertext()) for span in tree.findall('.//{*}span[@class="ocrx_word"]')]


@pytest.mark.parametrize(
    ("mode", "requests"),
    [("combined", ["layout", "spotting"]), ("layout", ["layout"]), ("spotting", ["spotting"])],
)
def test_each_mode_sends_the_requests_of_that_mode_alone(run_engine, stub, mode, requests):
    run_engine(
        stub.url("/layout-parsing"),
        SAVED_SIZE,
        languages=["eng", "deu"],
        paddle_vl_mode=mode,
    )

    assert len(stub.received) == len(requests)
    for received, request in zip(stub.received, requests, strict=True):
        fields = _REQUEST_FIELDS[request]
        assert {key: received.body.get(key) for key in fields} == fields
        assert "markdownIgnoreLabels" not in received.body
        assert received.headers.get("content-type") == "application/json"


def test_token_limits_reach_the_body_of_their_request(run_engine, stub):
    run_engine(
        stub.url("/layout-parsing"),
        SAVED_SIZE,
        paddle_vl_mode="combined",
        paddle_layout_max_new_tokens=6000,
        paddle_spotting_max_new_tokens=12000,
    )

    sent = [(r.body.get("promptLabel"), r.body.get("maxNewTokens")) for r in stub.received]
    assert sent == [(None, 6000), ("spotting", 12000)]


def test_markdown_ignore_labels_reach_the_layout_body_as_a_list(run_engine, stub):
    run_engine(
        stub.url("/layout-parsing"),
        SAVED_SIZE,
        paddle_vl_mode="layout",
        paddle_markdown_ignore_labels="header, footer",
    )

    [received] = stub.received
    assert received.body["markdownIgnoreLabels"] == ["header", "footer"]


def test_fields_of_a_vl_option_reach_the_body_of_their_request_alone(run_engine, stub):
    run_engine(
        stub.url("/layout-parsing"),
        SAVED_SIZE,
        paddle_vl_mode="combined",
        paddle_layout_options='{"layoutNms": true}',
        paddle_spotting_options='{"temperature": 0.5}',
    )

    layout, spotting = (received.body for received in stub.received)
    assert layout.get("layoutNms") is True
    assert "temperature" not in layout
    assert spotting.get("temperature") == 0.5
    assert "layoutNms" not in spotting


def test_ocr_option_counts_over_the_textline_orientation_of_the_plugin(run_engine, stub):
    run_engine(
        stub.url("/v2/models/ocr/infer"),
        SAVED_SIZE,
        paddle_ocr_options='{"useTextlineOrientation": true}',
    )

    [received] = stub.received
    body = json.loads(received.body["inputs"][0]["data"][0])
    assert body["useTextlineOrientation"] is True


def test_unknown_field_name_is_warned_of_and_sent(run_engine, stub, caplog):
    servers = stub.url("/layout-parsing")
    value = '{"layoutNms": true, "useOcrForImageBlok": true}'

    ocrmypdf_plugin.check_options(
        types.SimpleNamespace(paddle_servers=servers, paddle_layout_options=value)
    )
    run_engine(servers, SAVED_SIZE, paddle_vl_mode="layout", paddle_layout_options=value)

    [warning] = caplog.messages
    assert "PAPERLESS_PADDLEOCR_LAYOUT_OPTIONS" in warning
    assert "useOcrForImageBlok" in warning
    [received] = stub.received
    assert received.body.get("useOcrForImageBlok") is True


def test_layout_page_keeps_the_order_of_the_block_list(run_engine, stub):
    stub.answers["layout"] = vl_answer(_LOWER_THEN_UPPER)

    hocr, sidecar = run_engine(stub.url("/layout-parsing"), (1000, 1000), paddle_vl_mode="layout")

    assert _hocr_words(hocr) == ["Lower", "block", "Upper", "block"]
    assert sidecar == "Lower block\n\nUpper block\n"


def test_combined_page_keeps_the_order_of_the_block_list(run_engine, stub):
    stub.answers["layout"] = vl_answer(_LOWER_THEN_UPPER)
    stub.answers["spotting"] = vl_answer(
        {
            "spotting_res": {
                "rec_texts": ["Upper line", "Lower line"],
                "rec_polys": [quad(110, 105, 590, 135), quad(110, 505, 590, 535)],
            }
        }
    )

    hocr, sidecar = run_engine(stub.url("/layout-parsing"), (1000, 1000), paddle_vl_mode="combined")

    assert _hocr_words(hocr) == ["Lower", "block", "Upper", "block"]
    assert sidecar == "Lower block\n\nUpper block\n"


def test_markdown_sidecar_ends_with_a_blank_line(run_engine, stub):
    body = {
        "block_label": "text",
        "block_content": "Body",
        "block_bbox": [100, 100, 600, 140],
        "group_id": 0,
    }
    stub.answers["layout"] = vl_answer({"parsing_res_list": [body]}, "# Title\n\nBody\n")

    _, sidecar = run_engine(
        stub.url("/layout-parsing"),
        (1000, 1000),
        paddle_vl_mode="layout",
        paddle_content_format="markdown",
    )

    assert sidecar == "# Title\n\nBody\n\n"


_SPOTTING_WITH_MARKDOWN = vl_answer(
    {
        "spotting_res": {
            "rec_texts": ["first line", "second line"],
            "rec_polys": [quad(100, 100, 600, 140), quad(100, 200, 600, 240)],
        }
    },
    "MARKDOWN",
)
_LAYOUT_WITHOUT_MARKDOWN = vl_answer(
    {
        "parsing_res_list": [
            {
                "block_label": "text",
                "block_content": "Body",
                "block_bbox": [100, 100, 600, 140],
                "group_id": 0,
            }
        ]
    },
    "  \n",
)


@pytest.mark.parametrize(
    ("entry", "mode", "answers", "size", "expected"),
    [
        pytest.param(
            "/v2/models/ocr/infer",
            "combined",
            {},
            SAVED_SIZE,
            r"Lorem ipsum dolor sit amet, consectetur\n.*proident\.\n\n",
            id="ocr",
        ),
        pytest.param(
            "/layout-parsing",
            "spotting",
            {"spotting": _SPOTTING_WITH_MARKDOWN},
            (1000, 1000),
            r"first line\nsecond line\n\n",
            id="spotting",
        ),
        pytest.param(
            "/layout-parsing",
            "layout",
            {"layout": _LAYOUT_WITHOUT_MARKDOWN},
            (1000, 1000),
            r"Body\n\n",
            id="layout-with-blank-markdown",
        ),
    ],
)
def test_page_without_markdown_stores_its_plain_text(
    run_engine, stub, entry, mode, answers, size, expected
):
    stub.answers.update(answers)

    _, sidecar = run_engine(
        stub.url(entry),
        size,
        paddle_vl_mode=mode,
        paddle_content_format="markdown",
    )

    assert re.fullmatch(expected, sidecar, re.DOTALL), sidecar


def test_timeout_option_limits_the_wait_for_a_server(run_engine, stub):
    stub.delay = 2.0

    with pytest.raises(ServerError) as failed:
        run_engine(stub.url("/v2/models/ocr/infer"), SAVED_SIZE, paddle_timeout=1)

    assert "PAPERLESS_PADDLEOCR_TIMEOUT" in str(failed.value)
    assert "PAPERLESS_PADDLEOCR_SERVERS" in str(failed.value)


def test_hocr_carries_the_first_language_code(run_engine, stub, make_stub):
    second = make_stub()
    servers = f"{stub.url('/v2/models/ocr/infer')},{second.url('/v2/models/ocr/infer')}"

    hocr, _ = run_engine(
        servers,
        SAVED_SIZE,
        languages=["chi_sim", "eng"],
        paddle_multi_lang_strategy="merge",
    )

    pars = html.fromstring(hocr.read_bytes()).findall('.//{*}p[@class="ocr_par"]')
    assert {par.get("lang") for par in pars} == {"chi_sim"}


def test_page_title_holds_the_width_then_the_height_of_the_image(run_engine, stub):
    hocr, _ = run_engine(stub.url("/v2/models/ocr/infer"), (300, 200))

    [page] = html.fromstring(hocr.read_bytes()).findall('.//{*}div[@class="ocr_page"]')
    assert page.get("title") == "bbox 0 0 300 200"


def test_languages_reports_each_requested_code():
    options = types.SimpleNamespace(languages=["deu", "chi_sim"])

    assert {"deu", "chi_sim"} <= PaddleOCREngine.languages(options)
