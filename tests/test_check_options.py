"""check_options of the ocrmypdf plugin on the label list, the server list and the timeout."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from paperless_paddleocr import ocrmypdf_plugin

_SERVERS = "http://h/layout-parsing"


def test_empty_or_non_string_server_list_is_refused_with_the_variable():
    with pytest.raises(ValueError, match="PAPERLESS_PADDLEOCR_SERVERS"):
        ocrmypdf_plugin.check_options(SimpleNamespace(paddle_servers=""))
    with pytest.raises(ValueError, match="PAPERLESS_PADDLEOCR_SERVERS"):
        ocrmypdf_plugin.check_options(SimpleNamespace(paddle_servers=[_SERVERS]))
    ocrmypdf_plugin.check_options(SimpleNamespace(paddle_servers=_SERVERS))


def test_timeout_below_one_is_refused_with_the_variable():
    with pytest.raises(ValueError, match="PAPERLESS_PADDLEOCR_TIMEOUT"):
        ocrmypdf_plugin.check_options(SimpleNamespace(paddle_timeout=0, paddle_servers=_SERVERS))
    with pytest.raises(ValueError, match="PAPERLESS_PADDLEOCR_TIMEOUT"):
        ocrmypdf_plugin.check_options(
            SimpleNamespace(paddle_timeout="600", paddle_servers=_SERVERS)
        )
    ocrmypdf_plugin.check_options(SimpleNamespace(paddle_timeout=1, paddle_servers=_SERVERS))


def test_label_list_that_is_no_string_is_refused_with_the_variable():
    with pytest.raises(ValueError, match="PAPERLESS_PADDLEOCR_MARKDOWN_IGNORE_LABELS"):
        ocrmypdf_plugin.check_options(
            SimpleNamespace(paddle_servers=_SERVERS, paddle_markdown_ignore_labels=["header"])
        )
    ocrmypdf_plugin.check_options(
        SimpleNamespace(paddle_servers=_SERVERS, paddle_markdown_ignore_labels="header")
    )
