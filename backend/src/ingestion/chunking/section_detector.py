"""
Section header detection and page-text splitting for Hebrew tenders.
"""
import re
from typing import Dict, List, Optional


# Hebrew RTL numeric prefix:  .1 /  .2.7 /  .3.1.2  (dot comes first in RTL)
# Also handles regular LTR-stored variants: 1. / 1.2 / 1.2.3
_NUMERIC_SECTION_RE = re.compile(r"^\.?\d+(\.\d+)*\.?\s+\S")

# Explicit Hebrew structural keywords followed by a Hebrew letter (א–ת) or digit
_HEBREW_MARKER_RE = re.compile(
    r"^(נספח|פרק|סעיף|מסמך)\s+[\u05d0-\u05ea\d]"
)

_MAX_TITLE_LEN = 60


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
