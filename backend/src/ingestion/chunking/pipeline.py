"""
Orchestration: ties section_detector, merger, and splitter together.
Contains no chunking logic of its own.
"""
import re
from typing import Dict, List

from src.config.settings import settings
from .section_detector import split_into_sections
from .merger import merge_sections, collapse_tiny_chunks
from .splitter import chunk_section


# Strip the [עמוד N] marker injected by clean_text before section parsing
_PAGE_MARKER_RE = re.compile(r"^\[עמוד \d+\]\n?")


def chunk_pages(pages: List[Dict], source_file: str) -> List[Dict]:
    """
    Convert cleaned PDF pages into semantic chunks.

    Pipeline per page:
        split_into_sections() → merge_sections() → chunk_section()

    Args:
        pages:       output of clean_text() — list of {page_num, text, char_count}
        source_file: filename stored in chunk metadata (e.g. "tender_042.pdf")

    Returns:
        List of chunk dicts with keys:
            chunk_id, page_num, source_file, section_title,
            token_count, chunk_index, text
    """
    max_tokens: int = settings.MAX_CHUNK_TOKENS
    all_chunks: List[Dict] = []

    for page in pages:
        if page["char_count"] < settings.MIN_PAGE_CHARS:
            continue

        # Remove the [עמוד N] marker injected by clean_text
        text = _PAGE_MARKER_RE.sub("", page["text"]).strip()

        sections = split_into_sections(text)
        sections = merge_sections(sections)

        for sec_idx, section in enumerate(sections):
            new_chunks = chunk_section(
                section=section,
                page_num=page["page_num"],
                source_file=source_file,
                sec_idx=sec_idx,
                max_tokens=max_tokens,
            )
            all_chunks.extend(new_chunks)

    # Post-process: merge any sub-10-token chunks (typically lone page-boundary
    # headers) into their neighbors before assigning final indices.
    all_chunks = collapse_tiny_chunks(all_chunks, min_tokens=10)

    # Assign final sequential chunk_index across the whole document
    for i, chunk in enumerate(all_chunks):
        chunk["chunk_index"] = i

    return all_chunks
