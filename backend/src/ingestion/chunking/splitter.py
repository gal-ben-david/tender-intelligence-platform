"""
Token counting, recursive character splitting, and section-to-chunk conversion.
"""
from typing import Dict, List, Optional

import tiktoken


_ENCODER = tiktoken.get_encoding("cl100k_base")
_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _count_tokens(text: str) -> int:
    return len(_ENCODER.encode(text))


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


def chunk_section(
    section: Dict,
    page_num: int,
    source_file: str,
    sec_idx: int,
    max_tokens: int,
) -> List[Dict]:
    """
    Convert one section dict into one or more chunk dicts.

    The title is prepended to every sub-chunk so retrieval never gets a
    fragment without section context.  Token budget for the body is reduced
    by the title's own token count.
    """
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
