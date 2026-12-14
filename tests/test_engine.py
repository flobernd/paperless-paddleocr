"""PaddleOCREngine runs a pass for each entry of the server list against the stub server."""

from __future__ import annotations

import re
import types
from pathlib import Path
from typing import Any

import pytest
from lxml import html
from PIL import Image
from stub_paddleocr import vl_answer

from paperless_paddleocr.paddle_engine import PaddleOCREngine
from paperless_paddleocr.paddle_engine.client import ServerError

#: The size of the page of the saved answers.
SAVED_WIDTH, SAVED_HEIGHT = 1654, 2339

_PAGE_FIELDS = {"useDocOrientationClassify": False, "useDocUnwarping": False, "visualize": False}
_REQUEST_FIELDS = {
    "layout": {
        **_PAGE_FIELDS,
        "markdownIgnoreLabels": [],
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
        {"block_label": "text", "block_content": "Lower block", "block_bbox": [100, 500, 600, 540]},
        {"block_label": "text", "block_content": "Upper block", "block_bbox": [100, 100, 600, 140]},
    ]
}


def _generate(
    tmp_path: Path, servers: str, *, width: int, height: int, **options: Any
) -> tuple[str, str]:
    """The hOCR and the sidecar of a white page of this size, with the options of the stub servers."""
    png = tmp_path / "page.png"
    Image.new("RGB", (width, height), "white").save(png)
    out_hocr, out_text = tmp_path / "page.hocr", tmp_path / "page.txt"
    namespace = types.SimpleNamespace(
        **({"paddle_servers": servers, "paddle_timeout": 5, "languages": ["eng"]} | options)
    )
    PaddleOCREngine.generate_hocr(png, out_hocr, out_text, namespace)
    return out_hocr.read_text(encoding="utf-8"), out_text.read_text(encoding="utf-8")


def _hocr_words(hocr: str) -> list[str]:
    tree = html.fromstring(hocr.encode())
    return ["".join(span.itertext()) for span in tree.findall('.//{*}span[@class="ocrx_word"]')]


def _poly(x0: int, y0: int, x1: int, y1: int) -> list[list[int]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


@pytest.mark.parametrize(
    ("mode", "requests"),
    [("combined", ["layout", "spotting"]), ("layout", ["layout"]), ("spotting", ["spotting"])],
)
def test_each_mode_sends_the_requests_of_that_mode_alone(tmp_path, stub, mode, requests):
    _generate(
        tmp_path,
        stub.url("/layout-parsing"),
        width=SAVED_WIDTH,
        height=SAVED_HEIGHT,
        languages=["eng", "deu"],
        paddle_vl_mode=mode,
    )

    assert len(stub.received) == len(requests)
    for received, request in zip(stub.received, requests, strict=True):
        fields = _REQUEST_FIELDS[request]
        assert {key: received.body.get(key) for key in fields} == fields


def test_token_limits_reach_the_body_of_their_request(tmp_path, stub):
    _generate(
        tmp_path,
        stub.url("/layout-parsing"),
        width=SAVED_WIDTH,
        height=SAVED_HEIGHT,
        paddle_vl_mode="combined",
        paddle_layout_max_new_tokens=6000,
        paddle_spotting_max_new_tokens=12000,
    )

    sent = [(r.body.get("promptLabel"), r.body.get("maxNewTokens")) for r in stub.received]
    assert sent == [(None, 6000), ("spotting", 12000)]


def test_markdown_ignore_labels_reach_the_layout_body_as_a_list(tmp_path, stub):
    _generate(
        tmp_path,
        stub.url("/layout-parsing"),
        width=SAVED_WIDTH,
        height=SAVED_HEIGHT,
        paddle_vl_mode="layout",
        paddle_markdown_ignore_labels="header, footer",
    )

    [received] = stub.received
    assert received.body["markdownIgnoreLabels"] == ["header", "footer"]


def test_layout_page_keeps_the_order_of_the_block_list(tmp_path, stub):
    stub.answers["layout"] = vl_answer(_LOWER_THEN_UPPER)

    hocr, sidecar = _generate(
        tmp_path, stub.url("/layout-parsing"), width=1000, height=1000, paddle_vl_mode="layout"
    )

    assert _hocr_words(hocr) == ["Lower", "block", "Upper", "block"]
    assert sidecar == "Lower block\n\nUpper block\n"


def test_combined_page_keeps_the_order_of_the_block_list(tmp_path, stub):
    stub.answers["layout"] = vl_answer(_LOWER_THEN_UPPER)
    stub.answers["spotting"] = vl_answer(
        {
            "spotting_res": {
                "rec_texts": ["Upper line", "Lower line"],
                "rec_polys": [_poly(110, 105, 590, 135), _poly(110, 505, 590, 535)],
            }
        }
    )

    hocr, sidecar = _generate(
        tmp_path, stub.url("/layout-parsing"), width=1000, height=1000, paddle_vl_mode="combined"
    )

    assert _hocr_words(hocr) == ["Lower", "line", "Upper", "line"]
    assert sidecar == "Lower block\n\nUpper block\n"


def test_markdown_sidecar_ends_with_a_blank_line(tmp_path, stub):
    body = {"block_label": "text", "block_content": "Body", "block_bbox": [100, 100, 600, 140]}
    stub.answers["layout"] = vl_answer({"parsing_res_list": [body]}, "# Title\n\nBody\n")

    _, sidecar = _generate(
        tmp_path,
        stub.url("/layout-parsing"),
        width=1000,
        height=1000,
        paddle_vl_mode="layout",
        paddle_content_format="markdown",
    )

    assert sidecar == "# Title\n\nBody\n\n"


_SPOTTING_WITH_MARKDOWN = vl_answer(
    {
        "spotting_res": {
            "rec_texts": ["first line", "second line"],
            "rec_polys": [_poly(100, 100, 600, 140), _poly(100, 200, 600, 240)],
        }
    },
    "MARKDOWN",
)
_LAYOUT_WITHOUT_MARKDOWN = vl_answer(
    {
        "parsing_res_list": [
            {"block_label": "text", "block_content": "Body", "block_bbox": [100, 100, 600, 140]}
        ]
    },
    "  \n",
)


@pytest.mark.parametrize(
    ("entry", "mode", "answers", "width", "height", "expected"),
    [
        pytest.param(
            "/v2/models/ocr/infer",
            "combined",
            {},
            SAVED_WIDTH,
            SAVED_HEIGHT,
            r"Lorem ipsum dolor sit amet, consectetur\n.*proident\.\n\n",
            id="ocr",
        ),
        pytest.param(
            "/layout-parsing",
            "spotting",
            {"spotting": _SPOTTING_WITH_MARKDOWN},
            1000,
            1000,
            r"first line\nsecond line\n\n",
            id="spotting",
        ),
        pytest.param(
            "/layout-parsing",
            "layout",
            {"layout": _LAYOUT_WITHOUT_MARKDOWN},
            1000,
            1000,
            r"Body\n\n",
            id="layout-with-blank-markdown",
        ),
    ],
)
def test_page_without_markdown_stores_its_plain_text(
    tmp_path, stub, entry, mode, answers, width, height, expected
):
    stub.answers.update(answers)

    _, sidecar = _generate(
        tmp_path,
        stub.url(entry),
        width=width,
        height=height,
        paddle_vl_mode=mode,
        paddle_content_format="markdown",
    )

    assert re.fullmatch(expected, sidecar, re.DOTALL), sidecar


def test_timeout_option_limits_the_wait_for_a_server(tmp_path, stub):
    stub.delay = 2.0

    with pytest.raises(ServerError) as failed:
        _generate(
            tmp_path,
            stub.url("/v2/models/ocr/infer"),
            width=SAVED_WIDTH,
            height=SAVED_HEIGHT,
            paddle_timeout=1,
        )

    assert "PAPERLESS_PADDLEOCR_TIMEOUT" in str(failed.value)
    assert "PAPERLESS_PADDLEOCR_SERVERS" in str(failed.value)


def test_hocr_carries_the_first_language_code(tmp_path, stub, make_stub):
    second = make_stub()
    servers = f"{stub.url('/v2/models/ocr/infer')},{second.url('/v2/models/ocr/infer')}"

    hocr, _ = _generate(
        tmp_path,
        servers,
        width=SAVED_WIDTH,
        height=SAVED_HEIGHT,
        languages=["chi_sim", "eng"],
        paddle_multi_lang_strategy="merge",
    )

    pars = html.fromstring(hocr.encode()).findall('.//{*}p[@class="ocr_par"]')
    assert {par.get("lang") for par in pars} == {"chi_sim"}


def test_page_title_holds_the_width_then_the_height_of_the_image(tmp_path, stub):
    hocr, _ = _generate(tmp_path, stub.url("/v2/models/ocr/infer"), width=300, height=200)

    [page] = html.fromstring(hocr.encode()).findall('.//{*}div[@class="ocr_page"]')
    assert page.get("title") == "bbox 0 0 300 200"


def test_languages_reports_each_requested_code():
    options = types.SimpleNamespace(languages=["deu", "chi_sim"])

    assert {"deu", "chi_sim"} <= PaddleOCREngine.languages(options)
