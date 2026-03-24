"""
Unit tests for merger.merge_sections().

Run from backend/:
    python -m tests.test_merger
"""
from src.ingestion.chunking.merger import merge_sections
from src.ingestion.chunking.splitter import _count_tokens


def _sep(label: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print("=" * 60)


def _s(title, body) -> dict:
    """Shorthand for building a section dict."""
    return {"title": title, "body": body}


# ---------------------------------------------------------------------------
# a. Hebrew prefix conjunction (".בישראל") merges into previous section
# ---------------------------------------------------------------------------

def test_merge_continuation_prefix() -> None:
    _sep("a — Hebrew prefix conjunction merges into previous")

    sections = [
        _s(".1 רקע כללי", "המכרז מתייחס לאספקת שירותי הפקת אירועים"),
        _s(None, "ו ניהול אירועים בשטח המועצה האזורית."),
    ]

    merged = merge_sections(sections)
    assert len(merged) == 1, f"Expected 1 section after merge, got {len(merged)}"
    assert "ו ניהול" in merged[0]["body"]
    assert merged[0]["title"] == ".1 רקע כללי"
    print(f"  Merged body: {repr(merged[0]['body'])}")
    print("PASS")


# ---------------------------------------------------------------------------
# b. Tiny body-only section (< 30 tokens) merges into previous
# ---------------------------------------------------------------------------

def test_merge_tiny_body() -> None:
    _sep("b — Tiny body (< 30 tokens) merges into previous")

    short_body = "בישראל."
    assert _count_tokens(short_body) < 30, "Test fragment must be < 30 tokens"

    sections = [
        _s(".2 תנאי השתתפות", "על המציע להגיש את כל המסמכים הנדרשים."),
        _s(None, short_body),
    ]

    merged = merge_sections(sections)
    assert len(merged) == 1, f"Expected 1 section, got {len(merged)}"
    assert short_body in merged[0]["body"]
    print(f"  Merged body: {repr(merged[0]['body'])}")
    print("PASS")


# ---------------------------------------------------------------------------
# c. Real 4+ token title must NOT be merged
# ---------------------------------------------------------------------------

def test_no_merge_real_title() -> None:
    _sep("c — Real section title (numeric/keyword) must NOT be merged")

    # A numeric title is a strong boundary regardless of token count
    real_title = ".3 דרישות טכניות ומקצועיות"

    sections = [
        _s(".2 תנאי השתתפות", "על המציע לעמוד בכל הדרישות המפורטות."),
        _s(real_title, "על הציוד להיות חדש ובמצב תקין לחלוטין."),
    ]

    merged = merge_sections(sections)
    assert len(merged) == 2, f"Expected 2 sections (no merge), got {len(merged)}"
    assert merged[1]["title"] == real_title
    print(f"  Section 1 title: {repr(merged[0]['title'])}")
    print(f"  Section 2 title: {repr(merged[1]['title'])}")
    print("PASS")


# ---------------------------------------------------------------------------
# d. Mid-sentence ending triggers merge of next untitled section
# ---------------------------------------------------------------------------

def test_merge_mid_sentence_ending() -> None:
    _sep("d — Prev body ends mid-sentence → merge next untitled section")

    sections = [
        # prev body ends with a digit (no sentence boundary)
        _s(".4 לוח זמנים", "הגשת הצעות עד לתאריך 15"),
        _s(None, "/04/2025 בשעה 12:00."),
    ]

    merged = merge_sections(sections)
    assert len(merged) == 1, f"Expected 1 section after merge, got {len(merged)}"
    assert "15" in merged[0]["body"] and "2025" in merged[0]["body"]
    print(f"  Merged body: {repr(merged[0]['body'])}")
    print("PASS")


# ---------------------------------------------------------------------------
# e. False-positive title (< 4 tokens) merges into previous
# ---------------------------------------------------------------------------

def test_merge_false_positive_title() -> None:
    _sep("e — Heuristic-only title with tiny body merges into previous")

    # A standalone short phrase detected by the short-title heuristic —
    # not a numeric/keyword title, so it is a candidate for merging.
    # A body under 30 tokens triggers condition c.
    false_title = "הערה"        # heuristic-detected label, not a real section
    small_body = "ראה לעיל."    # 3 words — well under 30 tokens

    assert _count_tokens(small_body) < 30

    sections = [
        _s(".5 תנאי תשלום", "התשלום יבוצע תוך 30 יום מקבלת חשבונית."),
        _s(false_title, small_body),
    ]

    merged = merge_sections(sections)
    assert len(merged) == 1, f"Expected 1 merged section, got {len(merged)}"
    assert false_title in merged[0]["body"]
    assert small_body in merged[0]["body"]
    print(f"  Merged body: {repr(merged[0]['body'])}")
    print("PASS")


# ---------------------------------------------------------------------------
# f. Merging respects 2× MAX_CHUNK_TOKENS ceiling
# ---------------------------------------------------------------------------

def test_no_merge_when_too_large() -> None:
    _sep("f — No merge when combined body would exceed 2× MAX_CHUNK_TOKENS")

    from src.config.settings import settings

    # Build a body that is already close to the limit
    long_sentence = "על הספק לעמוד בכל הדרישות הטכניות והמקצועיות המפורטות במסמך זה. "
    large_body = long_sentence * 40   # well above 400*2=800 tokens

    assert _count_tokens(large_body) > settings.MAX_CHUNK_TOKENS * 2, (
        "large_body must exceed 2× limit for this test"
    )

    sections = [
        _s(".6 דרישות נרחבות", large_body),
        _s(None, "המשך הדרישות."),   # tiny — normally mergeable
    ]

    merged = merge_sections(sections)
    # The small section should NOT be merged because combined exceeds the limit
    assert len(merged) == 2, f"Expected 2 sections (no merge), got {len(merged)}"
    print(f"  Section count after attempted merge: {len(merged)}")
    print("PASS")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_merge_continuation_prefix()
    test_merge_tiny_body()
    test_no_merge_real_title()
    test_merge_mid_sentence_ending()
    test_merge_false_positive_title()
    test_no_merge_when_too_large()
    print("\nAll merger tests passed.")
