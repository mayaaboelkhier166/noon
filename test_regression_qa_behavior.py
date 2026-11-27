import pytest
from fastapi.testclient import TestClient

from core.qa_engine import NoonQAEngine
import api.main as api_main


class _WeakRetriever:
    def search(self, query: str, top_k: int = 5, domain=None):
        return [
            {
                "chunk_id": "toy-1",
                "title": "Toy Car",
                "section": "toys",
                "source_url": "https://www.noon.com/egypt-en/toys/",
                "text": "Product Name: Toy Car\nCategory: toys\nDescription: kids play item.",
                "metadata": {"domain": "toys", "brand": "Generic", "price": "120"},
                "score": 0.01,
                "combined_score": 0.01,
            }
        ]


class _LiveSearch:
    def search(self, query: str, top_k: int = 10):
        return [
            {
                "chunk_id": "live-phone-1",
                "title": "Samsung Galaxy A17 Dual SIM Gray 8GB 256GB 5G",
                "section": "live-noon-search",
                "source_url": "https://www.noon.com/egypt-en/samsung-galaxy-a17/p/",
                "text": (
                    "Product Name: Samsung Galaxy A17 Dual SIM Gray 8GB 256GB 5G\n"
                    "Brand: Samsung\nPrice: 13949 EGP\nRating: 4.3/5 (954 ratings)"
                ),
                "metadata": {
                    "domain": "live-noon-search",
                    "brand": "Samsung",
                    "price": "13949",
                    "rating": "4.3",
                    "rating_count": "954",
                    "source": "live_noon_search",
                },
                "score": 0.9,
                "combined_score": 0.9,
            }
        ]


def test_grounded_refusal_on_unsupported_context():
    engine = NoonQAEngine(retriever=_WeakRetriever(), qa_backend=None, top_k=3)
    answer = engine.answer("What is the battery capacity of iPhone 15 Pro Max?")
    assert answer.mode == "fallback"
    assert "grounded" in answer.answer.lower()


def test_live_search_replaces_unsupported_local_context():
    engine = NoonQAEngine(
        retriever=_WeakRetriever(),
        qa_backend=None,
        top_k=3,
        live_search=_LiveSearch(),
    )
    answer = engine.answer("Show me the best phones available")
    assert answer.mode == "live_search"
    assert answer.products[0]["title"].startswith("Samsung Galaxy")
    assert answer.products[0]["price"] == 13949


def test_phone_query_filters_accessory_candidates():
    chunks = [
        {
            "chunk_id": "accessory",
            "title": "Adjustable Phone Stand for Desk",
            "section": "electronics",
            "source_url": "https://example.test/stand",
            "text": "Product Name: Adjustable Phone Stand for Desk\nPrice: 199 EGP",
            "metadata": {"price": "199"},
            "score": 1.0,
            "combined_score": 1.0,
        },
        {
            "chunk_id": "phone",
            "title": "Samsung Galaxy A17 Dual SIM Gray 8GB 256GB 5G",
            "section": "electronics",
            "source_url": "https://example.test/phone",
            "text": "Product Name: Samsung Galaxy A17 Dual SIM Gray 8GB 256GB 5G\nPrice: 13949 EGP",
            "metadata": {"price": "13949"},
            "score": 0.8,
            "combined_score": 0.8,
        },
    ]
    filtered = NoonQAEngine._filter_candidates_for_query_intent("best phones", chunks)
    assert [c["chunk_id"] for c in filtered] == ["phone"]


def test_iphone_query_drops_compatibility_accessories():
    chunks = [
        {
            "chunk_id": "charger",
            "title": "USB C Charger Compatible with iPhone 15 Pro Max",
            "section": "electronics",
            "source_url": "https://example.test/charger",
            "text": "Product Name: USB C Charger Compatible with iPhone 15 Pro Max",
            "metadata": {"price": "344"},
            "score": 1.0,
            "combined_score": 1.0,
        },
        {
            "chunk_id": "earbuds",
            "title": "HUAWEI Wireless Earbuds Compatible with iOS",
            "section": "electronics",
            "source_url": "https://example.test/earbuds",
            "text": "Product Name: HUAWEI Wireless Earbuds Compatible with iOS",
            "metadata": {"price": "8862"},
            "score": 0.9,
            "combined_score": 0.9,
        },
        {
            "chunk_id": "protector",
            "title": "Camera Lens Protector for iPhone 15 Pro Max",
            "section": "electronics",
            "source_url": "https://example.test/protector",
            "text": "Product Name: Camera Lens Protector for iPhone 15 Pro Max",
            "metadata": {"price": "799"},
            "score": 0.8,
            "combined_score": 0.8,
        },
    ]
    filtered = NoonQAEngine._filter_candidates_for_query_intent(
        "What is the price of iPhone 15 Pro Max?",
        chunks,
    )
    assert filtered == []


def test_iphone_query_keeps_exact_model_only():
    chunks = [
        {
            "chunk_id": "iphone-17",
            "title": "Apple iPhone 17 Pro Max 256GB",
            "section": "search",
            "source_url": "https://example.test/iphone-17",
            "text": "Product Name: Apple iPhone 17 Pro Max 256GB",
            "metadata": {"price": "1000"},
            "score": 1.0,
            "combined_score": 1.0,
        },
        {
            "chunk_id": "iphone-15",
            "title": "Apple iPhone 15 Pro Max 256GB",
            "section": "search",
            "source_url": "https://example.test/iphone-15",
            "text": "Product Name: Apple iPhone 15 Pro Max 256GB",
            "metadata": {"price": "60600"},
            "score": 0.9,
            "combined_score": 0.9,
        },
    ]
    filtered = NoonQAEngine._filter_candidates_for_query_intent(
        "What is the price of iPhone 15 Pro Max?",
        chunks,
    )
    assert [c["chunk_id"] for c in filtered] == ["iphone-15"]


def test_mode_resolver_parity():
    class _DummyEngine:
        qa_backend = object()

    engine = _DummyEngine()
    assert api_main._resolve_qa_backend_for_mode(engine, "auto") is engine.qa_backend
    assert api_main._resolve_qa_backend_for_mode(engine, "retrieval_only") is None
    assert api_main._resolve_qa_backend_for_mode(engine, "extractive").__class__.__name__ == "LanguageRoutedQABackend"
    assert api_main._resolve_qa_backend_for_mode(engine, "generative").__class__.__name__ == "GenerativeQABackend"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("PRELOAD_ENGINE", "false")
    monkeypatch.setenv("ENABLE_ANSWER_CACHE", "true")

    def _fake_cached_answer(cache_key: str, domain: str, top_k: int, mode: str):
        return {
            "question": cache_key,
            "answer": "stubbed",
            "confidence": 0.99,
            "mode": mode,
            "sources": [],
            "products": [],
        }

    monkeypatch.setattr(api_main, "_cached_answer", _fake_cached_answer)
    with TestClient(api_main.app) as c:
        yield c


@pytest.mark.parametrize("mode", ["auto", "extractive", "generative", "retrieval_only"])
def test_ask_mode_parity(client: TestClient, mode: str):
    resp = client.post("/ask", json={"question": "show phones", "mode": mode, "top_k": 3})
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["mode"] == mode
