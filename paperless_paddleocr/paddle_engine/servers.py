"""The server list of PAPERLESS_PADDLEOCR_SERVERS: the kind and the URL of each PaddleOCR server."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

from paperless_paddleocr import SERVERS

ServerKind = Literal["ocr", "vl"]

_PREFIXES: tuple[tuple[str, ServerKind], ...] = (("ocr=", "ocr"), ("vl=", "vl"))
_PATH_ENDINGS: tuple[tuple[str, ServerKind], ...] = (
    ("/v2/models/ocr/infer", "ocr"),
    ("/layout-parsing", "vl"),
)


@dataclass(frozen=True)
class Server:
    """One entry of PAPERLESS_PADDLEOCR_SERVERS: the kind of the server and its URL as written."""

    kind: ServerKind
    url: str


def parse_servers(value: str) -> list[Server]:
    """The entries of the server list in their order, or a ValueError that names the setting."""
    if not value.strip():
        raise ValueError(
            f"{SERVERS.label} names no server. Set it to the URL of a PaddleOCR server, as the "
            f'section "{SERVERS.variable}" of the README describes.'
        )
    servers = [_parse_entry(entry.strip()) for entry in value.split(",")]
    if len(servers) > 1 and any(server.kind == "vl" for server in servers):
        raise ValueError(
            f"{SERVERS.label} holds a vl entry beside another entry. The multi-language "
            "strategies compare the confidences of words, and a PaddleOCR-VL server answers "
            "without them, so a vl entry has to be the only entry of the list."
        )
    return servers


def _parse_entry(entry: str) -> Server:
    for prefix, kind in _PREFIXES:
        if entry.startswith(prefix):
            return Server(kind, entry.removeprefix(prefix).strip())
    path = urlsplit(entry).path
    for ending, kind in _PATH_ENDINGS:
        if path.endswith(ending):
            return Server(kind, entry)
    raise ValueError(
        f"{SERVERS.label} holds the entry {entry!r}, whose kind is unknown. Write the entry as "
        "ocr=URL or vl=URL, or give a URL whose path ends with /v2/models/ocr/infer (ocr) or "
        "/layout-parsing (vl)."
    )
