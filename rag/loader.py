"""Extract text from PDFs, one Document per page, keeping file name and page number."""

from typing import BinaryIO

from langchain_core.documents import Document
from pypdf import PdfReader


def load_pdf_pages(file: BinaryIO, source: str) -> list[Document]:
    """Return one Document per page that has extractable text.

    Pages with no text (for example scanned images) are skipped. Page numbers
    start at 1 so they match what a PDF viewer shows.
    """
    reader = PdfReader(file)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(Document(page_content=text, metadata={"source": source, "page": number}))
    return pages
