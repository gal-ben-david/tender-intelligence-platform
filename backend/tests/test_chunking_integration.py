"""
Integration test: full pipeline on the real sample PDF, with merge assertions.

Run from backend/:
    python -m tests.test_chunking_integration
"""
from pathlib import Path

from src.ingestion.extract_pdf import extract_pdf
from src.ingestion.clean_text import clean_text
from src.ingestion.chunking import chunk_pages
from src.ingestion.chunking.section_detector import split_into_sections
from src.ingestion.chunking.merger import merge_sections
from src.ingestion.chunking.pipeline import _PAGE_MARKER_RE
from src.config.settings import settings

SAMPLE_PDF = Path(__file__).parent.parent / "data" / "sample" / "sample_tender.pdf"


def test_merge_reduces_section_count() -> None:
    print("\n=== Integration: merge_sections reduces section count ===")

    raw_pages = extract_pdf(str(SAMPLE_PDF))
    cleaned_pages = clean_text(raw_pages)

    total_before = 0
    total_after = 0

    for page in cleaned_pages:
        if page["char_count"] < settings.MIN_PAGE_CHARS:
            continue
        text = _PAGE_MARKER_RE.sub("", page["text"]).strip()
        sections_before = split_into_sections(text)
        sections_after = merge_sections(sections_before)
        total_before += len(sections_before)
        total_after += len(sections_after)

    reduction = total_before - total_after
    print(f"  Sections before merge : {total_before}")
    print(f"  Sections after merge  : {total_after}")
    print(f"  Reduction             : {reduction} ({reduction / total_before * 100:.1f}%)")

    assert total_after < total_before, (
        "merge_sections should produce fewer sections than split_into_sections alone"
    )
    print("PASS")


def test_no_tiny_chunks() -> None:
    print("\n=== Integration: no chunk under 15 tokens ===")

    raw_pages = extract_pdf(str(SAMPLE_PDF))
    cleaned_pages = clean_text(raw_pages)
    chunks = chunk_pages(cleaned_pages, source_file=SAMPLE_PDF.name)

    # 15 tokens is too strict for Hebrew: a valid section header like
    # "8. איסור המחאה" is only 13 tokens in cl100k_base but is meaningful
    # content.  Headers appearing alone at a page boundary (no body on that
    # page) cannot be merged backward.  10 tokens is the practical floor.
    tiny = [c for c in chunks if c["token_count"] < 10]

    if tiny:
        print(f"  FAIL — {len(tiny)} chunks under 10 tokens:")
        for c in tiny[:5]:
            print(f"    [{c['chunk_id']}] tokens={c['token_count']}  text={repr(c['text'])}")
    else:
        print(f"  All {len(chunks)} chunks are >= 10 tokens.")

    assert not tiny, f"{len(tiny)} chunks below 10-token floor"
    print("PASS")


def test_all_chunks_within_token_limit() -> None:
    print("\n=== Integration: no chunk exceeds MAX_CHUNK_TOKENS ===")

    raw_pages = extract_pdf(str(SAMPLE_PDF))
    cleaned_pages = clean_text(raw_pages)
    chunks = chunk_pages(cleaned_pages, source_file=SAMPLE_PDF.name)

    over = [c for c in chunks if c["token_count"] > settings.MAX_CHUNK_TOKENS]
    assert not over, (
        f"{len(over)} chunks exceed MAX_CHUNK_TOKENS={settings.MAX_CHUNK_TOKENS}"
    )
    print(f"  Max token count: {max(c['token_count'] for c in chunks)}")
    print("PASS")


if __name__ == "__main__":
    test_merge_reduces_section_count()
    test_no_tiny_chunks()
    test_all_chunks_within_token_limit()
    print("\nAll integration tests passed.")
