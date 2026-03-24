"""
Semantic, structure-aware chunker for Hebrew tender PDFs.

Pipeline position:  extract_pdf -> clean_text -> chunk_pages  (this module)

Two-stage approach per page:
  1. split_into_sections() splits cleaned text on detected section headers.
  2. If a section exceeds MAX_CHUNK_TOKENS, _recursive_split() breaks it
     further using progressively finer separators — the same logic as
     LangChain's RecursiveCharacterTextSplitter, implemented here without
     that dependency.

Token counting uses tiktoken cl100k_base (shared base encoding of
text-embedding-3-small).
"""
import re
from typing import Dict, List, Optional

import tiktoken

from src.config.settings import settings

# ---------------------------------------------------------------------------
# Token counting (module-level encoder, loaded once)
# ---------------------------------------------------------------------------

_ENCODER = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_ENCODER.encode(text))


# ---------------------------------------------------------------------------
# 1. Section header detection
# ---------------------------------------------------------------------------

# Hebrew RTL numeric prefix:  .1 /  .2.7 /  .3.1.2  (dot comes first in RTL)
# Also handles regular LTR-stored variants: 1. / 1.2 / 1.2.3
_NUMERIC_SECTION_RE = re.compile(r"^\.?\d+(\.\d+)*\.?\s+\S")

# Explicit Hebrew structural keywords followed by a Hebrew letter (א–ת) or digit
_HEBREW_MARKER_RE = re.compile(
    r"^(נספח|פרק|סעיף|מסמך)\s+[\u05d0-\u05ea\d]"
)

_MAX_TITLE_LEN = 60

# Strip the [עמוד N] marker that clean_text.py injects at the top of each page
_PAGE_MARKER_RE = re.compile(r"^\[עמוד \d+\]\n?")


def detect_section_header(line: str) -> bool:
    """
    Return True if *line* looks like a section header in a Hebrew tender.

    Three signals (checked in priority order):
      1. Numeric section-number prefix  (.1 / 1.2 / .3.1.2)
      2. Hebrew structural keyword       (נספח / פרק / סעיף / מסמך + letter/digit)
      3. Short standalone title          (≤60 chars, Hebrew letters present,
                                          no trailing period, no comma)
    """
    stripped = line.strip()
    if not stripped:
        return False

    # Never treat the page-position marker as a section header
    if stripped.startswith("[עמוד"):
        return False

    if _NUMERIC_SECTION_RE.match(stripped):
        return True

    if _HEBREW_MARKER_RE.match(stripped):
        return True

    # Conservative short-title heuristic
    if (
        len(stripped) <= _MAX_TITLE_LEN
        and not stripped.endswith(".")
        and "," not in stripped
        and re.search(r"[\u05d0-\u05ea]", stripped)
    ):
        return True

    return False


# ---------------------------------------------------------------------------
# 2. Split page text into sections
# ---------------------------------------------------------------------------

def split_into_sections(text: str) -> List[Dict]:
    """
    Walk the lines of a cleaned page and group them into sections.

    Returns a list of dicts:
        title (str | None): the detected header line, or None for a preamble
        body  (str):        the content lines belonging to this section
    """
    lines = text.splitlines()
    sections: List[Dict] = []

    current_title: Optional[str] = None
    current_body: List[str] = []

    for line in lines:
        if detect_section_header(line):
            # Flush any accumulated body before starting the new section
            body = "\n".join(current_body).strip()
            if body or current_title is not None:
                sections.append({"title": current_title, "body": body})
            current_title = line.strip()
            current_body = []
        else:
            current_body.append(line)

    # Flush the last section
    body = "\n".join(current_body).strip()
    if body or current_title is not None:
        sections.append({"title": current_title, "body": body})

    # If nothing was detected treat the whole page as one untitled section
    if not sections:
        sections = [{"title": None, "body": text.strip()}]

    return sections


# ---------------------------------------------------------------------------
# 3. Recursive character splitter (fallback for oversized sections)
# ---------------------------------------------------------------------------

_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _recursive_split(text: str, max_tokens: int, seps: List[str]) -> List[str]:
    """
    Recursively split *text* on *seps* until every piece fits within
    *max_tokens*.  Mirrors RecursiveCharacterTextSplitter logic without the
    LangChain dependency.
    """
    if _count_tokens(text) <= max_tokens:
        return [text] if text.strip() else []

    sep, remaining_seps = (seps[0], seps[1:]) if seps else ("", [])

    if not sep:
        # Hard character-level fallback; Hebrew ≈ 2–3 chars per token
        max_chars = max_tokens * 2
        return [text[i: i + max_chars] for i in range(0, len(text), max_chars)]

    parts = text.split(sep)

    chunks: List[str] = []
    current = ""

    for part in parts:
        candidate = (current + sep + part) if current else part
        if _count_tokens(candidate) <= max_tokens:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            # Single part still too large — recurse with a finer separator
            if _count_tokens(part) > max_tokens and remaining_seps:
                chunks.extend(_recursive_split(part, max_tokens, remaining_seps))
                current = ""
            else:
                current = part

    if current.strip():
        chunks.append(current.strip())

    return [c for c in chunks if c.strip()]


# ---------------------------------------------------------------------------
# 4. Chunk a single section (with fallback splitting)
# ---------------------------------------------------------------------------

def chunk_section(
    section: Dict,
    page_num: int,
    source_file: str,
    sec_idx: int,
    max_tokens: int,
) -> List[Dict]:
    title: Optional[str] = section["title"]
    body: str = section["body"]

    # Reserve tokens for the title prefix on every sub-chunk
    title_prefix = f"{title}\n" if title else ""
    title_tokens = _count_tokens(title_prefix)
    effective_max = max_tokens - title_tokens  # budget for body text only

    body_pieces = _recursive_split(body, effective_max, _SEPARATORS)

    # If body was empty, still emit one chunk for the title itself
    if not body_pieces:
        body_pieces = [""]

    chunks = []
    for chunk_idx, piece in enumerate(body_pieces):
        text = f"{title_prefix}{piece}" if title_prefix else piece

        chunks.append({
            "chunk_id": f"{source_file}_p{page_num}_s{sec_idx}_c{chunk_idx}",
            "page_num": page_num,
            "source_file": source_file,
            "section_title": title,
            "token_count": _count_tokens(text),
            "chunk_index": -1,
            "text": text,
        })

    return chunks


# ---------------------------------------------------------------------------
# 5. Main entry point
# ---------------------------------------------------------------------------

def chunk_pages(pages: List[Dict], source_file: str) -> List[Dict]:
    """
    Convert cleaned PDF pages into semantic chunks.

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

        # Strip the [עמוד N] marker injected by clean_text before section parsing
        text = _PAGE_MARKER_RE.sub("", page["text"]).strip()

        sections = split_into_sections(text)

        for sec_idx, section in enumerate(sections):
            new_chunks = chunk_section(
                section=section,
                page_num=page["page_num"],
                source_file=source_file,
                sec_idx=sec_idx,
                max_tokens=max_tokens,
            )
            all_chunks.extend(new_chunks)

    # Assign final sequential chunk_index across the whole document
    for i, chunk in enumerate(all_chunks):
        chunk["chunk_index"] = i

    return all_chunks
