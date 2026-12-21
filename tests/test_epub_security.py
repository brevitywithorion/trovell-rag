"""Tests for EPUB XML entity-expansion rejection."""

from __future__ import annotations

import io
import zipfile

import pytest

from trovell.universal_parser import UniversalParser


def _build_epub(container_xml: bytes, opf_xml: bytes, chapter_html: bytes | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", opf_xml)
        if chapter_html is not None:
            zf.writestr("OEBPS/ch1.xhtml", chapter_html)
    return buf.getvalue()


VALID_CONTAINER = b"""<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"""

VALID_OPF = b"""<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0">
  <manifest>
    <item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="ch1"/>
  </spine>
</package>
"""

VALID_CHAPTER = b"""<html><body><h1>Chapter One</h1><p>Hello from a normal EPUB.</p></body></html>"""


def test_normal_epub_parses():
    parser = UniversalParser()
    epub = _build_epub(VALID_CONTAINER, VALID_OPF, VALID_CHAPTER)
    elements = parser._parse_epub(epub)
    joined = " ".join(el.text for el in elements)
    assert "Chapter One" in joined
    assert "Hello from a normal EPUB." in joined


def test_epub_rejects_doctype_entity_expansion_in_container():
    bomb_container = b"""<?xml version="1.0"?>
<!DOCTYPE lolz [
  <!ENTITY lol "lol">
  <!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">
]>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles><rootfile full-path="&lol2;"/></rootfiles>
</container>
"""
    parser = UniversalParser()
    epub = _build_epub(bomb_container, VALID_OPF, VALID_CHAPTER)
    with pytest.raises(ValueError, match="disallowed XML DOCTYPE"):
        parser._parse_epub(epub)


def test_epub_rejects_doctype_entity_expansion_in_opf():
    bomb_opf = b"""<?xml version="1.0"?>
<!DOCTYPE lolz [
  <!ENTITY lol "lol">
  <!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">
]>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0">
  <manifest><item id="ch1" href="&lol2;" media-type="application/xhtml+xml"/></manifest>
  <spine><itemref idref="ch1"/></spine>
</package>
"""
    parser = UniversalParser()
    epub = _build_epub(VALID_CONTAINER, bomb_opf, VALID_CHAPTER)
    with pytest.raises(ValueError, match="disallowed XML DOCTYPE"):
        parser._parse_epub(epub)
