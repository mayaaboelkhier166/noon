import pytest
from fastapi.testclient import TestClient

from api import main as api_main
from core.language import detect_query_language
from core.qa_engine import LanguageRoutedQABackend


class FakeRetriever:
    def search(self, query, top_k=5, domain=None):
        out_of_scope = ["weather", "mars", "السياسة", "لا تستطيع", "لابتوب"]
        if any(token in query.lower() for token in out_of_scope):
            return []
        return [
            {
                "chunk_id": "samsung-phone-1",
                "text": "Samsung Galaxy phone price 14999 EGP. iPhone 15 price 42000 EGP.",
                "title": "Samsung Galaxy A Series",
                "section": "electronics",
                "source_url": "https://www.noon.com/egypt-en/example/p/",
                "combined_score": 0.85,
                "metadata": {"brand": "Samsung", "price": "14999", "domain": "electronics"},
            }
        ]


class FakeGenerativeBackend:
    last_mode = "generative"

    def answer(self, question, context):
        if detect_query_language(question) == "ar":
            return "المنتج المتاح في السياق هو هاتف Samsung بسعر 14999 جنيه.", 0.91
        return "The context includes a Samsung phone priced at 14999 EGP.", 0.91


class FakeEngine:
    def __init__(self):
        self.retriever = FakeRetriever()
        self.qa_backend = FakeGenerativeBackend()
        self.kg = None
        self.top_k = 5
        self.min_confidence = 0.1


@pytest.fixture(autouse=True)
def fake_engine(monkeypatch):
    api_main._cached_answer.cache_clear()
    monkeypatch.setenv("PRELOAD_ENGINE", "false")
    monkeypatch.setenv("ENABLE_ANSWER_CACHE", "false")
    monkeypatch.setenv("REQUIRE_API_KEY_FOR_READS", "false")
    monkeypatch.setattr(api_main, "get_engine", lambda: FakeEngine())
    yield
    api_main._cached_answer.cache_clear()


@pytest.mark.parametrize(
    ("query", "expected_lang"),
    [
        ("ما هو سعر آيفون 15؟", "ar"),
        ("أرني هواتف سامسونج تحت 15000 جنيه", "ar"),
        ("سعر iPhone 15", "ar"),
        ("Show me cheap phones", "non_ar"),
    ],
)
def test_language_detection_for_arabic_and_mixed_queries(query, expected_lang):
    assert detect_query_language(query) == expected_lang


def test_language_routed_backend_uses_generative_fallback_for_arabic():
    routed = LanguageRoutedQABackend(generative_fallback=FakeGenerativeBackend())
    answer, score = routed.answer("سعر iPhone 15", "iPhone 15 price 42000 EGP")

    assert routed.last_mode == "generative"
    assert "جنيه" in answer
    assert score > 0.5


@pytest.mark.parametrize(
    ("query", "expects_arabic", "expects_refusal"),
    [
        ("ما هو سعر آيفون 15؟", True, False),
        ("أرني هواتف سامسونج تحت 15000 جنيه", True, False),
        ("سعر iPhone 15", True, False),
        ("كم سعر اللابتوب؟", True, True),
        ("Show me cheap phones", False, False),
        ("What's the weather in Cairo?", False, True),
        ("لا تستطيع الإجابة على هذا", True, True),
    ],
)
def test_arabic_e2e_smoke_queries(query, expects_arabic, expects_refusal):
    client = TestClient(api_main.app)
    response = client.post("/ask", json={"question": query, "top_k": 5})

    assert response.status_code == 200
    payload = response.json()
    answer = payload["answer"]

    if expects_arabic:
        assert detect_query_language(answer) == "ar"
    if expects_refusal:
        assert payload["mode"] == "fallback"
        assert payload["confidence"] == 0
    else:
        assert payload["confidence"] > 0
