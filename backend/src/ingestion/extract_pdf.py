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
            blocks = page.get_text("blocks", sort=True)
            lines = []
            for block in blocks:
                if block[6] != 0:        # skip image blocks (type 1)
                    continue
                block_text = block[4].strip()
                if block_text:
                    # collapse intra-block newlines so each paragraph is one line
                    lines.append(" ".join(block_text.splitlines()))
            text = "\n".join(lines)
            pages.append({
                "page_num": i + 1,
                "text": text,
                "char_count": len(text),
            })

    return pages
