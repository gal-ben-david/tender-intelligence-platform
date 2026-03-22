from pathlib import Path
from typing import List, Dict
import fitz  # PyMuPDF


def extract_pdf(pdf_path: str) -> List[Dict]:
    """
    Extract text from each page of a PDF.

    Returns a list of dicts with:
        - page_num (int): 1-based page number
        - text (str): extracted text for the page
        - char_count (int): character count of the extracted text
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.suffix}")

    pages = []
    with fitz.open(str(path)) as doc:
        for i, page in enumerate(doc):
            text = page.get_text()
            pages.append({
                "page_num": i + 1,
                "text": text,
                "char_count": len(text),
            })

    return pages
