"""
Unit tests for NoonQAEngine._filter_candidates_for_query_intent.

Targets the iPhone 16/17 Pro Max fallback bug: when Noon doesn't list the
exact variant the user asked about, the filter used to drop everything and
the engine fell back to a 0% confidence refusal. The tiered cascade now keeps
relaxed matches and, for live-search results, surfaces closest available
options with a `closest_match` flag.
"""

from core.qa_engine import NoonQAEngine


def _chunk(title: str, text: str = "") -> dict:
    return {"title": title, "text": text or title, "section": "Electronics"}


def test_tier_a_exact_match_for_iphone_15_pro_max():
    chunks = [
        _chunk("Apple iPhone 15 Pro Max 256GB Natural Titanium"),
        _chunk("Apple iPhone 15 Pro 128GB"),
        _chunk("Samsung Galaxy S24 Ultra"),
    ]
    out = NoonQAEngine._filter_candidates_for_query_intent(
        "What is the price of iPhone 15 Pro Max?", chunks
    )
    assert len(out) == 1
    assert "15 Pro Max" in out[0]["title"]
    assert not out[0].get("closest_match")


def test_tier_b_relaxed_match_when_max_variant_missing():
    # User asks for iPhone 16 Pro Max but Noon only has iPhone 16 Pro / 16 Plus.
    # Tier A finds nothing → Tier B keeps "iphone" + model "16" matches and
    # ranks the one with the most modifiers first.
    chunks = [
        _chunk("Apple iPhone 16 Plus 256GB"),
        _chunk("Apple iPhone 16 Pro 128GB"),
        _chunk("Apple iPhone 15 Pro Max"),  # different model number
        _chunk("Samsung Galaxy S24 Ultra"),
    ]
    out = NoonQAEngine._filter_candidates_for_query_intent(
        "What is the price of iPhone 16 Pro Max?", chunks
    )
    # Both iPhone 16 variants pass Tier B; the iPhone 15 doesn't (wrong model).
    assert len(out) == 2
    titles = [c["title"] for c in out]
    # iPhone 16 Pro contains "pro" (1 modifier match) — ranks above
    # iPhone 16 Plus which has 0 query-modifier matches.
    assert "Pro" in titles[0]
    # None of them are flagged as closest_match because Tier B is a real
    # relaxed match, not a "no match found" surrogate.
    assert all(not c.get("closest_match") for c in out)


def test_tier_c_closest_match_only_for_live_search():
    # No iPhone 17 anywhere — Tier A and Tier B both empty. With
    # from_live_search=True, Tier C should surface up to 5 closest phones.
    chunks = [
        _chunk("Apple iPhone 15 Pro Max"),
        _chunk("Samsung Galaxy S24 Ultra"),
        _chunk("Xiaomi Redmi Note 13 Pro"),
        _chunk("USB-C Cable for iPhone"),  # accessory — must be excluded
    ]
    out_live = NoonQAEngine._filter_candidates_for_query_intent(
        "What is the price of iPhone 17 Pro Max?", chunks, from_live_search=True
    )
    assert len(out_live) >= 1
    assert all(c.get("closest_match") for c in out_live)
    # Accessory must not appear.
    assert not any("Cable" in c["title"] for c in out_live)

    # Same chunks via local retrieval path (from_live_search=False) must NOT
    # invoke Tier C — that would surface unrelated phones for a local search.
    out_local = NoonQAEngine._filter_candidates_for_query_intent(
        "What is the price of iPhone 17 Pro Max?", chunks, from_live_search=False
    )
    assert out_local == []


def test_non_phone_query_returns_unchanged():
    chunks = [
        _chunk("Nivea Moisturiser 250ml"),
        _chunk("Dove Body Wash"),
    ]
    out = NoonQAEngine._filter_candidates_for_query_intent(
        "weather in Cairo", chunks
    )
    # Non-phone queries early-exit and bypass the filter entirely.
    assert out == chunks


def test_empty_input_returns_empty():
    out = NoonQAEngine._filter_candidates_for_query_intent(
        "What is the price of iPhone 16 Pro Max?", []
    )
    assert out == []


def test_accessory_excluded_from_tier_a():
    chunks = [
        _chunk("Apple iPhone 15 Pro Max 256GB"),
        _chunk("iPhone 15 Pro Max Silicone Case"),
        _chunk("Tempered Glass for iPhone 15 Pro Max"),
    ]
    out = NoonQAEngine._filter_candidates_for_query_intent(
        "Show me iPhone 15 Pro Max", chunks
    )
    assert len(out) == 1
    assert "256GB" in out[0]["title"]


# ─── Small-talk detector ───────────────────────────────────────────────────

def test_smalltalk_greeting_english():
    msg = NoonQAEngine._smalltalk_response("hi")
    assert msg is not None and "Hi" in msg


def test_smalltalk_greeting_with_punctuation():
    assert NoonQAEngine._smalltalk_response("hello!") is not None
    assert NoonQAEngine._smalltalk_response("HEY.") is not None


def test_smalltalk_greeting_arabic_routes_arabic_response():
    msg = NoonQAEngine._smalltalk_response("مرحبا")
    assert msg is not None
    # Must be in Arabic, not English
    import re as _re
    assert _re.search(r"[؀-ۿ]", msg)


def test_smalltalk_thanks():
    assert NoonQAEngine._smalltalk_response("thanks") is not None
    assert NoonQAEngine._smalltalk_response("شكرا") is not None


def test_smalltalk_bye():
    assert NoonQAEngine._smalltalk_response("bye") is not None


def test_real_query_is_not_smalltalk():
    # These contain greeting-like substrings but are real product queries.
    assert NoonQAEngine._smalltalk_response("show me hi-fi speakers") is None
    assert NoonQAEngine._smalltalk_response("What is the price of iPhone 15?") is None
    assert NoonQAEngine._smalltalk_response("hello kitty lunch box") is None


def test_smalltalk_too_long_returns_none():
    # Caps out at 4 words to avoid mis-routing longer questions.
    assert NoonQAEngine._smalltalk_response("hi there can you help me find phones") is None
