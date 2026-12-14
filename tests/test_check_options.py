"""check_options of the ocrmypdf plugin on the timeout and the server list."""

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
