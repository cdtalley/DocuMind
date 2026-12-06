"""PDF extraction through pypdf (replacement for the deprecated PyPDF2)."""

from __future__ import annotations

import pytest

from app.services.document_service import DocumentService
from app.utils.chunker import DocumentChunker


def _minimal_pdf(text: str) -> bytes:
    """Build a one-page PDF with a single Helvetica text run and a valid xref table."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def test_load_pdf_extracts_page_text() -> None:
    service = DocumentService(chunker=DocumentChunker(chunk_size=800, chunk_overlap=100))
    text = "Retrieval augmented generation grounds answers in source documents"
    pages = service.load_pdf(_minimal_pdf(text), "sample.pdf")
    assert len(pages) == 1
    assert pages[0]["page_number"] == 1
    assert pages[0]["filename"] == "sample.pdf"
    assert "Retrieval augmented generation" in pages[0]["text"]


def test_load_pdf_rejects_corrupt_bytes() -> None:
    service = DocumentService(chunker=DocumentChunker(chunk_size=800, chunk_overlap=100))
    with pytest.raises(ValueError, match="Could not read PDF"):
        service.load_pdf(b"not a pdf", "broken.pdf")
