"""
Sanity-check script for clean_text.

Run from the backend/ directory:
    python -m tests.test_clean_text
"""
from pathlib import Path
from src.ingestion.extract_pdf import extract_pdf
from src.ingestion.clean_text import clean_text, _find_repeated_noise_lines

SAMPLE_PDF = Path(__file__).parent.parent / "data" / "sample" / "sample_tender.pdf"


def main() -> None:
    raw_pages = extract_pdf(str(SAMPLE_PDF))
    noise_lines = _find_repeated_noise_lines(raw_pages)
    cleaned_pages = clean_text(raw_pages)

    print(f"Total pages processed : {len(cleaned_pages)}")
    print(f"Repeated noise lines  : {len(noise_lines)}")
    if noise_lines:
        print("  Detected noise lines:")
        for line in sorted(noise_lines):
            print(f"    {repr(line)}")
    print()

    for i in range(min(3, len(raw_pages))):
        raw = raw_pages[i]
        cleaned = cleaned_pages[i]
        reduction = raw["char_count"] - cleaned["char_count"]
        pct = (reduction / raw["char_count"] * 100) if raw["char_count"] else 0.0

        print(f"=== Page {raw['page_num']} ===")
        print(f"  Original : {raw['char_count']} chars")
        print(f"  Cleaned  : {cleaned['char_count']} chars  (-{reduction}, -{pct:.1f}%)")
        print(f"  Preview (first 300 chars):")
        print(cleaned["text"][:300])
        print()


if __name__ == "__main__":
    main()
