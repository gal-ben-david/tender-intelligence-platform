"""
Section merger: collapses tiny or continuation sections into their predecessor.

Called between split_into_sections() and chunk_section() to reduce the number
of over-fragmented sections produced by the short-title heuristic in
section_detector.py.
"""
import re
from typing import Dict, List

from .splitter import _count_tokens
from .section_detector import _NUMERIC_SECTION_RE, _HEBREW_MARKER_RE
from src.config.settings import settings


# Single Hebrew prefix-conjunction letter (ו/ב/ה/כ/מ/ל/ש) followed by a space.
# These appear at the start of a block when PDF text extraction splits a
# prefixed word from its conjunction, signalling a continuation line.
_HEBREW_PREFIX_RE = re.compile(r"^[וּבהכמלש] ")

# Characters that mark a proper sentence boundary at the end of a block.
_SENTENCE_ENDINGS = frozenset((".", ":", ";", "?", "!"))

# Tokens below this threshold in the body of a heuristic-titled section
# are considered too small to be a standalone section.
_TINY_BODY_TOKENS = 30


def _is_strong_boundary(title: str) -> bool:
    """
    Return True if *title* was produced by a strong structural signal
    (numeric prefix or keyword), not just the short-title heuristic.

    Strong boundaries are genuine section starts and must never be merged
    into their predecessor.
    """
    return bool(_NUMERIC_SECTION_RE.match(title) or _HEBREW_MARKER_RE.match(title))


def _should_merge(prev: Dict, curr: Dict, max_body_tokens: int) -> bool:
    """
    Return True if *curr* should be absorbed into *prev*.

    Hard no-merge guards are checked first; merge conditions follow.
    """
    curr_title: str | None = curr["title"]
    curr_body: str = curr["body"].strip()
    prev_body: str = prev["body"].strip()

    # ── Hard guard 1 ──────────────────────────────────────────────────────────
    # curr has a structurally confirmed title (numeric or keyword) → genuine
    # section boundary; never merge regardless of body size.
    # Note: token-count thresholds are unreliable for Hebrew in cl100k_base
    # because even short Hebrew words tokenize to 4+ tokens.
    if curr_title is not None and _is_strong_boundary(curr_title):
        return False

    # ── Hard guard 2 ──────────────────────────────────────────────────────────
    # The combined body would exceed 2× MAX_CHUNK_TOKENS.
    # Leave oversized content to the fallback splitter in chunk_section().
    curr_content = curr_body
    if curr_title and curr_body:
        curr_content = f"{curr_title}\n{curr_body}"
    elif curr_title:
        curr_content = curr_title

    combined = (f"{prev_body}\n{curr_content}").strip() if prev_body else curr_content
    if _count_tokens(combined) > max_body_tokens:
        return False

    # ── Merge condition a ─────────────────────────────────────────────────────
    # No title AND body is tiny (< 30 tokens) — almost certainly a stray fragment.
    if curr_title is None and _count_tokens(curr_body) < 30:
        return True

    # ── Merge condition b ─────────────────────────────────────────────────────
    # Body opens with a punctuation continuation character or a Hebrew prefix
    # conjunction, meaning it continues the previous block mid-sentence.
    if curr_body:
        if curr_body[0] in (".", ",", ":", ";"):
            return True
        if _HEBREW_PREFIX_RE.match(curr_body):
            return True

    # ── Merge condition c ─────────────────────────────────────────────────────
    # Title was detected only by the short-title heuristic (not numeric/keyword)
    # AND the body is tiny — almost certainly a false-positive split.
    # Guard 1 already confirmed this title is NOT a strong boundary.
    if curr_title is not None and _count_tokens(curr_body) < _TINY_BODY_TOKENS:
        return True

    # ── Merge condition d ─────────────────────────────────────────────────────
    # No title AND previous body does not end with a sentence boundary →
    # previous block was cut mid-sentence; current block is its continuation.
    if curr_title is None and prev_body and prev_body[-1] not in _SENTENCE_ENDINGS:
        return True

    return False


def _merge_into_prev(prev: Dict, curr: Dict) -> None:
    """
    Mutate *prev* in-place to absorb *curr*.  Keeps prev's title unchanged.
    """
    prev_body = prev["body"].strip()
    curr_body = curr["body"].strip()
    curr_title = curr["title"]

    # Build the text content contributed by curr
    if curr_title and curr_body:
        curr_content = f"{curr_title}\n{curr_body}"
    elif curr_title:
        # curr was a title-only false positive; treat the title as body text
        curr_content = curr_title
    else:
        curr_content = curr_body

    if prev_body:
        prev["body"] = f"{prev_body}\n{curr_content}"
    else:
        # Previous section had no body yet; curr's content becomes the body
        prev["body"] = curr_content


def collapse_tiny_chunks(chunks: List[Dict], min_tokens: int = 10) -> List[Dict]:
    """
    Post-processing pass: merge any chunk below *min_tokens* into its next
    neighbor (or its previous neighbor if it is the last chunk).

    This handles the case where a tiny section header appears as the first
    block on a page and cannot be merged backward by merge_sections().

    When merging two chunks, the earlier chunk's metadata (chunk_id, page_num,
    source_file, section_title) is kept; the combined text and updated
    token_count are written in-place.  chunk_index is reassigned by
    chunk_pages() after this call.
    """
    if not chunks:
        return chunks

    result: List[Dict] = list(chunks)  # shallow copy; we'll rebuild

    i = 0
    while i < len(result):
        chunk = result[i]
        if chunk["token_count"] >= min_tokens:
            i += 1
            continue

        if i + 1 < len(result):
            # Merge forward: absorb the next chunk into this one
            nxt = result[i + 1]
            combined_text = chunk["text"].rstrip("\n") + "\n" + nxt["text"].lstrip("\n")
            chunk["text"] = combined_text
            chunk["token_count"] = chunk["token_count"] + nxt["token_count"]
            result.pop(i + 1)
            # Do not advance i — check the merged chunk's size again
        elif i > 0:
            # Last chunk and still too small — merge backward
            prev = result[i - 1]
            combined_text = prev["text"].rstrip("\n") + "\n" + chunk["text"].lstrip("\n")
            prev["text"] = combined_text
            prev["token_count"] = prev["token_count"] + chunk["token_count"]
            result.pop(i)
        else:
            # Single-chunk document — nothing to merge
            i += 1

    return result


def merge_sections(sections: List[Dict]) -> List[Dict]:
    """
    Collapse tiny or continuation sections into their predecessor.

    Args:
        sections: output of split_into_sections() — list of {title, body} dicts

    Returns:
        A new list of {title, body} dicts with fewer, more coherent sections.
        The original list is not mutated.
    """
    if not sections:
        return sections

    max_body_tokens: int = settings.MAX_CHUNK_TOKENS * 2

    # Work on shallow copies so we don't mutate the caller's data
    merged: List[Dict] = [dict(sections[0])]

    for curr in sections[1:]:
        prev = merged[-1]
        if _should_merge(prev, curr, max_body_tokens):
            _merge_into_prev(prev, curr)
        else:
            merged.append(dict(curr))

    return merged
