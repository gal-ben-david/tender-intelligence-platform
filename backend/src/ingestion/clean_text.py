import re
from typing import Dict, List, Set

# ---------------------------------------------------------------------------
# A. Explicit line-level noise patterns
# ---------------------------------------------------------------------------

_LINE_NOISE_PATTERNS = [
    re.compile(r"עמוד\s*\d+\s*מתוך\s*\d+"),
    re.compile(r"^\s*\d{1,3}\s*$"),
    re.compile(r"^\s*עמ[\'׳]?\s*\d+\s*$"),
    re.compile(r"^\s*-\s*\d+\s*-\s*$"),
    re.compile(r"^\s*[_\-]{4,}\s*$"),
    # The repeating footer/header signature line that appears on every page.
    # Matches both variants:
    #   "חתימתנו מאשר/ת בזאת כי קראנו הבנו ואנו מסכימים לכל האמור"
    #   "חתימתנו מאשרת בזאת כי קראנו הבנו ואנו מסכימים לכל האמור"
    re.compile(r"חתימתנו\s+מאשר"),
    # The "חתימה +חותמת" stamp line
    re.compile(r"^\s*חתימה\s*\+\s*חותמת\s*$"),
    re.compile(r"_{4,}"),
]

# A line is a candidate for repeated-noise removal only if it is this short.
_MAX_REPEATED_LINE_LEN = 80

# A line must appear on at least this many distinct pages to be considered noise.
_MIN_PAGES_FOR_NOISE = 3


# ---------------------------------------------------------------------------
# B. Repeated-line detection
# ---------------------------------------------------------------------------

def _find_repeated_noise_lines(pages: List[Dict]) -> Set[str]:
    """
    Return the set of stripped lines that appear on >= _MIN_PAGES_FOR_NOISE
    distinct pages and are short enough to be structural noise.

    Long lines and lines that look like section headings or numbered items
    are kept even if they repeat.
    """
    line_pages: Dict[str, set] = {}

    for page in pages:
        seen_on_this_page: Set[str] = set()
        for raw_line in page["text"].splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if len(line) > _MAX_REPEATED_LINE_LEN:
                continue
            # Skip lines that look like section numbers or dated entries
            if re.match(r"^\d[\d\.]*\s", line):
                continue
            if line not in seen_on_this_page:
                line_pages.setdefault(line, set()).add(page["page_num"])
                seen_on_this_page.add(line)

    return {
        line
        for line, page_set in line_pages.items()
        if len(page_set) >= _MIN_PAGES_FOR_NOISE
    }


# ---------------------------------------------------------------------------
# C. Per-page cleaning
# ---------------------------------------------------------------------------

def _clean_page(text: str, noise_lines: Set[str]) -> str:
    lines = text.splitlines()
    kept: List[str] = []

    for line in lines:
        stripped = line.strip()

        # Drop lines matching explicit regex patterns
        if any(p.search(line) for p in _LINE_NOISE_PATTERNS):
            continue

        # Drop very short lines (pure noise, stray digits, lone dashes)
        if len(stripped) < 3:
            continue

        # Drop lines identified as repeated structural noise
        if stripped in noise_lines:
            continue

        kept.append(line)

    result = "\n".join(kept)

    # Collapse 3+ consecutive blank lines to 2
    result = re.sub(r"\n{3,}", "\n\n", result)

    # Collapse repeated spaces/tabs within a line
    result = re.sub(r"[ \t]{2,}", " ", result)

    return result.strip()


# ---------------------------------------------------------------------------
# D. Page-number prefix injection
# ---------------------------------------------------------------------------

def _inject_page_marker(text: str, page_num: int) -> str:
    """
    Prepend a clean page marker so downstream chunking / retrieval always
    knows which page a chunk came from, even after the PDF header noise
    has been stripped.
    """
    return f"[עמוד {page_num}]\n{text}"


# ---------------------------------------------------------------------------
# E. Public API
# ---------------------------------------------------------------------------

def clean_text(pages: List[Dict]) -> List[Dict]:
    """
    Apply conservative noise removal to extracted PDF pages.

    Accepts and returns the same List[Dict] structure as extract_pdf:
        page_num (int), text (str), char_count (int)
    char_count is updated to reflect the cleaned text length.
    """
    noise_lines = _find_repeated_noise_lines(pages)

    cleaned = []
    for page in pages:
        text = _clean_page(page["text"], noise_lines)
        text = _inject_page_marker(text, page["page_num"])
        cleaned.append({
            "page_num": page["page_num"],
            "text": text,
            "char_count": len(text),
        })
    return cleaned