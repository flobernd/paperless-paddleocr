"""The language code in the hOCR.

The hOCR carries the language code of the page as it stands, and a hostile
token must never break out of the ``lang`` attribute.
"""

from __future__ import annotations

from lxml import html

from paperless_paddleocr.paddle_engine.hocr import Word, write_document
from paperless_paddleocr.paddle_engine.layout import reading_blocks
from paperless_paddleocr.paddle_engine.merge import _merged_page


def _write_merged(out, words, page_w, page_h, *, hocr_lang):
    blocks = reading_blocks(words, bbox_of=lambda w: w.box)
    page = _merged_page(blocks, page_w, page_h, hocr_lang=hocr_lang)
    write_document(page, out, out.with_suffix(".txt"), sidecar="")


def _pars(hocr_path):
    tree = html.parse(str(hocr_path))
    return tree.findall('.//{*}p[@class="ocr_par"]')


def test_merged_hocr_neutralises_attribute_injection(tmp_path):
    out = tmp_path / "evil.hocr"
    words = [Word("x", (0, 0, 5, 5), 50)]

    # A hostile token must not break out of lang="…": the escaping keeps it
    # inside the attribute, where it reads back as itself.
    _write_merged(
        out,
        words,
        50,
        50,
        hocr_lang='en" onload="alert(1)',
    )

    raw = out.read_text(encoding="utf-8")
    assert 'onload="alert(1)"' not in raw

    pars = _pars(out)
    assert {p.get("lang") for p in pars} == {'en" onload="alert(1)'}
