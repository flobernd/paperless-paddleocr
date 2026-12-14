"""The server list: the kind of each entry, and the lists that it refuses."""

from __future__ import annotations

import pytest

from paperless_paddleocr.paddle_engine.servers import Server, parse_servers


def test_prefix_kind_overrules_the_path():
    assert parse_servers("ocr=http://proxy/layout-parsing") == [
        Server("ocr", "http://proxy/layout-parsing")
    ]


def test_equals_sign_in_the_query_is_no_prefix():
    assert parse_servers("https://h/v2/models/ocr/infer?key=a") == [
        Server("ocr", "https://h/v2/models/ocr/infer?key=a")
    ]


def test_entry_without_a_kind_is_refused():
    with pytest.raises(ValueError) as refused:
        parse_servers("http://proxy/paddle")
    assert "http://proxy/paddle" in str(refused.value)
    assert "PAPERLESS_PADDLEOCR_SERVERS" in str(refused.value)
    assert parse_servers("vl=http://proxy/paddle") == [Server("vl", "http://proxy/paddle")]


def test_vl_entry_beside_another_entry_is_refused():
    with pytest.raises(ValueError):
        parse_servers("vl=http://a/x,ocr=http://b/y")
    with pytest.raises(ValueError):
        parse_servers("vl=http://a/x,vl=http://b/y")
    assert parse_servers("ocr=http://a/x, ocr=http://b/y") == [
        Server("ocr", "http://a/x"),
        Server("ocr", "http://b/y"),
    ]
