"""
src.ingestion.chunking — semantic chunker package for Hebrew tender PDFs.

Public surface (everything existing callers import):
    chunk_pages         — main entry point
    chunk_section       — chunk a single section dict
    detect_section_header
    split_into_sections
    merge_sections
    _count_tokens       — exposed for tests
"""
from .pipeline import chunk_pages
from .splitter import chunk_section, _count_tokens
from .section_detector import detect_section_header, split_into_sections
from .merger import merge_sections, collapse_tiny_chunks

__all__ = [
    "chunk_pages",
    "chunk_section",
    "detect_section_header",
    "split_into_sections",
    "merge_sections",
    "_count_tokens",
]
