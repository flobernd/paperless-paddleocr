"""Render an hOCR document to a text-only, overlay-ready PDF.

Per ocrmypdf's ``OcrEngine.generate_pdf`` contract the page must carry the
invisible text *only* - no raster. ocrmypdf's sandwich pipeline grafts the
original scan onto it afterwards, so drawing the image here would
double-render it. The module renders through the hOCR parser and the fpdf2
renderer of ocrmypdf.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image


def render_textonly(input_file: Path, hocr_file: Path, output_pdf: Path) -> None:
    """Parse ``hocr_file`` and write an invisible-text-only ``output_pdf``.

    The page takes its size in pixels from the ``ocr_page`` box of the hOCR
    and its resolution from the page image, which ocrmypdf saves with its
    resolution before it calls the engine.
    """
    from ocrmypdf.font import MultiFontManager
    from ocrmypdf.fpdf_renderer import Fpdf2PdfRenderer
    from ocrmypdf.hocrtransform import HocrParser

    with Image.open(input_file) as img:
        # ocrmypdf 17.4.2 rounds the resolution of the page image to whole numbers, which gives
        # zero below 0.5 dpi. It scales the text page to the page that it lays it over, so the
        # text stands in its place at 300 dpi as well.
        dpi = img.info["dpi"][0] or 300
    renderer = Fpdf2PdfRenderer(
        page=HocrParser(hocr_file).parse(),
        dpi=dpi,
        multi_font_manager=MultiFontManager(),
        invisible_text=True,
    )
    renderer.render(output_pdf)
