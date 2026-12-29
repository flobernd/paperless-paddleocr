"""check_options of the ocrmypdf plugin on the JSON values, the label list, the server list and the timeout."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from paperless_paddleocr import ocrmypdf_plugin

_SERVERS = "http://h/layout-parsing"


def _refusal(**options: object) -> str:
    """The error of check_options for these options beside a valid server list."""
    with pytest.raises(ValueError) as refused:
        ocrmypdf_plugin.check_options(SimpleNamespace(paddle_servers=_SERVERS, **options))
    return str(refused.value)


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


def test_refused_field_is_named_with_its_variable_and_the_one_that_sets_it():
    error = _refusal(paddle_layout_options='{"useDocUnwarping": true}')
    assert "PAPERLESS_PADDLEOCR_LAYOUT_OPTIONS" in error
    assert "useDocUnwarping" in error

    error = _refusal(paddle_layout_options='{"maxNewTokens": 100}')
    assert "maxNewTokens" in error
    assert "PAPERLESS_PADDLEOCR_LAYOUT_MAX_NEW_TOKENS" in error

    error = _refusal(paddle_spotting_options='{"maxNewTokens": 100}')
    assert "PAPERLESS_PADDLEOCR_SPOTTING_OPTIONS" in error
    assert "PAPERLESS_PADDLEOCR_SPOTTING_MAX_NEW_TOKENS" in error

    error = _refusal(paddle_ocr_options='{"returnWordBox": false}')
    assert "PAPERLESS_PADDLEOCR_OCR_OPTIONS" in error
    assert "returnWordBox" in error

    ocrmypdf_plugin.check_options(
        SimpleNamespace(
            paddle_servers=_SERVERS, paddle_layout_options='{"useOcrForImageBlock": true}'
        )
    )


@pytest.mark.parametrize(
    "value",
    ['{"layoutNms":', "[1]", {"layoutNms": True}],
    ids=["cut-off", "array", "dict"],
)
def test_json_option_that_is_no_object_in_a_string_is_refused_with_the_variable(value):
    assert "PAPERLESS_PADDLEOCR_LAYOUT_OPTIONS" in _refusal(paddle_layout_options=value)
