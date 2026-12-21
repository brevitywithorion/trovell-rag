"""Tests for EPUB XML entity-expansion rejection."""

from __future__ import annotations

import io
import zipfile

import pytest

from trovell.universal_parser import UniversalParser

EPUB_MIME = "application/epub+zip"


def _build_epub(container_xml: bytes, opf_xml: bytes, chapter_html: bytes | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", opf_xml)
        if chapter_html is not None:
            zf.writestr("OEBPS/ch1.xhtml", chapter_html)
    return buf.getvalue()


def _parse(epub: bytes):
    """Go through the public entry point, as the other EPUB tests do."""
    return UniversalParser().parse(epub, "book.epub", EPUB_MIME)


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

# An EPUB 2 package document opens with a DOCTYPE that only names the
# external OEBPS DTD. It has no internal subset, so it cannot declare an
# entity, and it must keep parsing.
EPUB2_OPF = b"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE package PUBLIC "-//NISO//DTD OEBPS Package Document//EN"
  "http://www.idpf.org/2007/opf.dtd">
<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="bookid">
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
    epub = _build_epub(VALID_CONTAINER, VALID_OPF, VALID_CHAPTER)
    joined = " ".join(el.text for el in _parse(epub))
    assert "Chapter One" in joined
    assert "Hello from a normal EPUB." in joined


def test_epub2_external_doctype_in_opf_parses():
    epub = _build_epub(VALID_CONTAINER, EPUB2_OPF, VALID_CHAPTER)
    joined = " ".join(el.text for el in _parse(epub))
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
    epub = _build_epub(bomb_container, VALID_OPF, VALID_CHAPTER)
    with pytest.raises(ValueError, match="disallowed XML DOCTYPE"):
        _parse(epub)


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
    epub = _build_epub(VALID_CONTAINER, bomb_opf, VALID_CHAPTER)
    with pytest.raises(ValueError, match="disallowed XML DOCTYPE"):
        _parse(epub)


def test_epub_rejects_empty_internal_subset_in_opf():
    """An internal subset is refused even when it declares nothing."""
    subset_opf = EPUB2_OPF.replace(
        b'"http://www.idpf.org/2007/opf.dtd">', b'"http://www.idpf.org/2007/opf.dtd" []>'
    )
    assert b"[]" in subset_opf
    epub = _build_epub(VALID_CONTAINER, subset_opf, VALID_CHAPTER)
    with pytest.raises(ValueError, match="disallowed XML DOCTYPE"):
        _parse(epub)


def test_malformed_container_xml_is_reported_as_malformed():
    malformed_container = VALID_CONTAINER.replace(b"</rootfiles>", b"")
    epub = _build_epub(malformed_container, VALID_OPF, VALID_CHAPTER)
    with pytest.raises(ValueError, match="EPUB container.xml is malformed"):
        _parse(epub)
