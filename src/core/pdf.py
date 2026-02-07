from typing import List, Tuple
import fitz  # PyMuPDF

def extract_pdf_pages(file_bytes: bytes) -> List[Tuple[int, str]]:
    pages = []
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for i, page in enumerate(doc):
            pages.append((i + 1, page.get_text("text") or ""))
    return pages
