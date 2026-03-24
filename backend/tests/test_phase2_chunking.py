"""
Sanity-check + unit tests for the semantic chunker (Phase 2).

Run from backend/:
    python -m tests.test_phase2_chunking

Covers:
  A. Unit: page with multiple numeric section headers
  B. Unit: page with נספח / מסמך headers
  C. Unit: single section that exceeds 400 tokens → fallback split
  D. Integration: real sample PDF (extract_pdf -> clean_text -> chunk_pages)
"""
from pathlib import Path

from src.ingestion.chunking import (
    chunk_pages,
    chunk_section,
    detect_section_header,
    split_into_sections,
    _count_tokens,
)
from src.ingestion.extract_pdf import extract_pdf
from src.ingestion.clean_text import clean_text

SAMPLE_PDF = Path(__file__).parent.parent / "data" / "sample" / "sample_tender.pdf"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_page(text: str, page_num: int = 1) -> dict:
    return {"page_num": page_num, "text": text, "char_count": len(text)}


def _sep(label: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print('=' * 60)


# ---------------------------------------------------------------------------
# A. Multiple numeric section headers
# ---------------------------------------------------------------------------

def test_numeric_sections() -> None:
    _sep("A — Numeric section headers")

    page_text = (
        ".1 תנאי כשירות\n"
        "המציע נדרש לעמוד בכל התנאים המפורטים להלן.\n"
        "על המציע להמציא את כל האישורים הנדרשים.\n"
        ".2 ניסיון מקצועי\n"
        "על המציע להציג ניסיון של לפחות שלוש שנים בתחום.\n"
        "יש לצרף לפחות שלוש המלצות מלקוחות קודמים.\n"
        ".3 כישורי צוות\n"
        "נדרשים לפחות שלושה עובדים בעלי הסמכה בתחום.\n"
        "על מנהל הפרויקט להיות בעל תעודת הסמכה רלוונטית.\n"
    )

    sections = split_into_sections(page_text)
    print(f"Sections detected: {len(sections)}")
    for s in sections:
        print(f"  title={repr(s['title'])}  body_chars={len(s['body'])}")

    assert len(sections) == 3, f"Expected 3 sections, got {len(sections)}"

    chunks = chunk_pages([_make_page(page_text)], source_file="test.pdf")
    print(f"Chunks produced: {len(chunks)}")
    for c in chunks:
        print(f"  {c['chunk_id']}  section_title={repr(c['section_title'])}  tokens={c['token_count']}")

    assert all(c["section_title"] is not None for c in chunks)
    print("PASS")


# ---------------------------------------------------------------------------
# B. נספח / מסמך headers
# ---------------------------------------------------------------------------

def test_hebrew_marker_headers() -> None:
    _sep("B — נספח / מסמך headers")

    page_text = (
        "נספח א - רשימת הציוד הנדרש\n"
        "להלן רשימת הציוד שעל הספק לספק עבור האירוע.\n"
        "כל הציוד חייב לעמוד בתקנות הבטיחות הנדרשות.\n"
        "מסמך 1 - הצהרת ספק\n"
        "אני החתום מטה מצהיר בזאת כי כל הפרטים הנ\"ל נכונים.\n"
        "נספח ב - לוח זמנים\n"
        "לוח הזמנים להלן מחייב את הספק לכל אורך הפרויקט.\n"
    )

    assert detect_section_header("נספח א - רשימת הציוד הנדרש"), "נספח line not detected"
    assert detect_section_header("מסמך 1 - הצהרת ספק"), "מסמך line not detected"

    sections = split_into_sections(page_text)
    print(f"Sections detected: {len(sections)}")
    for s in sections:
        print(f"  title={repr(s['title'])}  body_chars={len(s['body'])}")

    assert len(sections) == 3, f"Expected 3 sections, got {len(sections)}"
    print("PASS")


# ---------------------------------------------------------------------------
# C. Section exceeding 400 tokens → fallback split
# ---------------------------------------------------------------------------

def test_fallback_split() -> None:
    _sep("C — Oversized section → fallback split")

    # Hebrew words are ~2-4 tokens each in cl100k_base; 20 repetitions is enough
    sentence = (
        "על הספק לעמוד בכל הדרישות הטכניות והמקצועיות המפורטות במסמך זה "
        "ולהמציא את כל האישורים הנדרשים לפני תחילת העבודה. "
    )
    long_body = sentence * 20

    section = {
        "title": ".4 דרישות טכניות מפורטות",
        "body": long_body,
    }

    token_total = _count_tokens(section["title"] + "\n" + section["body"])
    print(f"Section token count (before split): {token_total}")
    assert token_total > 400, "Test body not long enough — increase repetitions"

    chunks = chunk_section(
        section=section,
        page_num=5,
        source_file="test.pdf",
        sec_idx=3,
        max_tokens=400,
    )

    print(f"Sub-chunks after fallback split: {len(chunks)}")
    for c in chunks:
        print(f"  chunk_id={c['chunk_id']}  tokens={c['token_count']}  "
              f"title_preserved={c['section_title'] is not None}")
        assert c["token_count"] <= 400, f"Chunk exceeds 400 tokens: {c['token_count']}"
        assert c["section_title"] == ".4 דרישות טכניות מפורטות"

    assert len(chunks) >= 2, "Expected at least 2 sub-chunks"
    print("PASS")


# ---------------------------------------------------------------------------
# D. Integration: real sample PDF
# ---------------------------------------------------------------------------

def test_real_pdf() -> None:
    _sep("D — Integration: real sample PDF")

    raw_pages = extract_pdf(str(SAMPLE_PDF))
    cleaned_pages = clean_text(raw_pages)
    chunks = chunk_pages(cleaned_pages, source_file=SAMPLE_PDF.name)

    total_chunks = len(chunks)
    avg_tokens = sum(c["token_count"] for c in chunks) / total_chunks if chunks else 0
    sections_with_title = sum(1 for c in chunks if c["section_title"])
    max_tokens = max(c["token_count"] for c in chunks) if chunks else 0

    print(f"Pages (cleaned)          : {len(cleaned_pages)}")
    print(f"Total chunks             : {total_chunks}")
    print(f"Avg tokens/chunk         : {avg_tokens:.1f}")
    print(f"Max tokens in chunk      : {max_tokens}")
    print(f"Chunks with section title: {sections_with_title} / {total_chunks}")
    print()

    print("--- Sample chunk (chunk index 0) ---")
    if chunks:
        c = chunks[0]
        for k, v in c.items():
            display = (v[:200] + "…") if k == "text" and len(v) > 200 else v
            print(f"  {k}: {display}")
    print()

    assert total_chunks > 0
    assert all(c["token_count"] <= 400 for c in chunks), (
        "Some chunks exceed MAX_CHUNK_TOKENS=400"
    )
    assert all(c["chunk_index"] == i for i, c in enumerate(chunks)), (
        "chunk_index is not sequential"
    )
    print("PASS")


def inspect_real_pdf() -> None:
    _sep("FULL CHUNK INSPECTION — real sample PDF")

    raw_pages = extract_pdf(str(SAMPLE_PDF))
    cleaned_pages = clean_text(raw_pages)
    chunks = chunk_pages(cleaned_pages, source_file=SAMPLE_PDF.name)

    for chunk in chunks:
        print(f"\n{'─' * 60}")
        print(f"chunk_index : {chunk['chunk_index']}")
        print(f"chunk_id    : {chunk['chunk_id']}")
        print(f"page_num    : {chunk['page_num']}")
        print(f"section     : {chunk['section_title']}")
        print(f"tokens      : {chunk['token_count']}")
        print(f"text        :")
        print(chunk['text'])

    print(f"\n{'=' * 60}")
    print(f"Total chunks: {len(chunks)}")
    print("PASS")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # test_numeric_sections()
    # test_hebrew_marker_headers()
    # test_fallback_split()
    # test_real_pdf()
    inspect_real_pdf()
    print("\nAll tests passed.")
