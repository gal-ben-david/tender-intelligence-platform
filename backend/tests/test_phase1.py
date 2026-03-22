"""
Phase 1 sanity check — run directly with:
    python -m tests.test_phase1
or:
    python tests/test_phase1.py
"""
import sys
from pathlib import Path

# Allow running from the project root without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent))


def mask_key(key: str) -> str:
    if not key:
        return "(not set)"
    return key[:6] + "..." + key[-4:] if len(key) > 10 else "***"


def test_settings() -> None:
    print("\n=== Settings ===")
    from src.config.settings import settings

    print(f"  ANTHROPIC_API_KEY : {mask_key(settings.ANTHROPIC_API_KEY)}")
    print(f"  MODEL_NAME        : {settings.MODEL_NAME}")
    print(f"  CHUNK_SIZE        : {settings.CHUNK_SIZE}")
    print(f"  CHUNK_OVERLAP     : {settings.CHUNK_OVERLAP}")
    print(f"  EMBED_MODEL       : {settings.EMBED_MODEL}")
    print("  [OK] Settings loaded")


def test_claude_client() -> None:
    print("\n=== Claude Client ===")
    from src.services.claude_client import claude_client

    try:
        response = claude_client.complete("reply with the word OK only")
        print(f"  Response: {response.strip()}")
        print("  [OK] Claude API call succeeded")
    except Exception as e:
        print(f"  [FAIL] Claude API call failed: {e}")


def test_extract_pdf() -> None:
    print("\n=== PDF Extraction ===")
    from src.ingestion.extract_pdf import extract_pdf

    placeholder = "data/sample/sample_tender.pdf"
    try:
        pages = extract_pdf(placeholder)
        print(f"  Extracted {len(pages)} pages")
        for p in pages[:3]:
            print(f"  Page {p['page_num']}: {p['char_count']} chars")
        print("  [OK] PDF extraction succeeded")
    except FileNotFoundError as e:
        print(f"  [SKIP] File not found (expected for placeholder): {e}")
    except Exception as e:
        print(f"  [FAIL] Unexpected error: {e}")


if __name__ == "__main__":
    test_settings()
    test_claude_client()
    test_extract_pdf()
    print("\nDone.")
