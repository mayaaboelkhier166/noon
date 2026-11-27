"""
Targeted live Noon search fallback.

This module performs a small, query-scoped Noon search and converts the product
cards into the same chunk shape used by the offline RAG pipeline. It is not a
full scrape/reindex path.
"""

import logging
import os
import re
from typing import Dict, List
from urllib.parse import quote_plus

logger = logging.getLogger(__name__)


class LiveNoonSearch:
    def __init__(
        self,
        base_url: str = "https://www.noon.com/egypt-en",
        timeout: float = 12.0,
        max_pages: int = 1,
        selenium_fallback: bool = True,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_pages = max(1, max_pages)
        self.selenium_fallback = selenium_fallback

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        search_query = self._normalize_search_query(query)
        if not search_query:
            return []

        pages = []
        for page in range(1, self.max_pages + 1):
            url = self._search_url(search_query, page)
            products = self._fetch_with_requests(url)
            if products:
                pages.extend(products)

        if not pages and self.selenium_fallback:
            pages = self._fetch_with_selenium(search_query)

        pages = self._dedupe_pages(pages)
        pages = self._filter_pages_for_query(query, pages)
        pages = self._sort_pages(query, pages)
        if top_k:
            pages = pages[: max(top_k, 1)]

        if not pages:
            return []

        from core.preprocessor import TextPreprocessor

        chunks = [
            chunk.to_dict()
            for chunk in TextPreprocessor(min_chunk_words=8).process_pages(
                [page.to_dict() if hasattr(page, "to_dict") else page for page in pages]
            )
        ]
        for chunk in chunks:
            chunk["chunk_id"] = f"live_{chunk.get('chunk_id', '')}"
            chunk["combined_score"] = max(float(chunk.get("combined_score", 0.0) or 0.0), 0.9)
            chunk["score"] = max(float(chunk.get("score", 0.0) or 0.0), 0.9)
            meta = chunk.setdefault("metadata", {})
            meta["source"] = "live_noon_search"
            meta["domain"] = chunk.get("section") or meta.get("domain") or "live-noon-search"
        return chunks

    def _search_url(self, query: str, page: int = 1) -> str:
        encoded = quote_plus(query)
        url = f"{self.base_url}/search/?q={encoded}"
        if page > 1:
            url = f"{url}&page={page}"
        return url

    def _fetch_with_requests(self, url: str) -> List:
        try:
            import requests
            from bs4 import BeautifulSoup
            from core.scraper import NoonScraper

            response = requests.get(
                url,
                timeout=self.timeout,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/124.0 Safari/537.36"
                    ),
                    "Accept-Language": "en-US,en;q=0.9,ar;q=0.8",
                },
            )
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")
            return NoonScraper(delay=0.5, timeout=int(self.timeout))._extract_products(
                soup,
                "live-noon-search",
            )
        except Exception as exc:
            logger.info("Live Noon requests search failed for %s: %s", url, exc)
            return []

    def _fetch_with_selenium(self, query: str) -> List:
        from core.scraper import NoonScraper

        scraper = NoonScraper(delay=1.0, timeout=max(int(self.timeout), 20))
        try:
            return scraper.scrape_url(self._search_url(query), max_pages=self.max_pages)
        except Exception as exc:
            logger.warning("Live Noon Selenium search failed: %s", exc)
            return []
        finally:
            scraper._quit_driver()

    @staticmethod
    def _normalize_search_query(query: str) -> str:
        text = re.sub(r"[^\w\s\u0600-\u06FF+-]", " ", query or "")
        tokens = [t for t in re.split(r"\s+", text.strip()) if t]
        stop = {
            "show", "me", "the", "best", "available", "please", "find", "give",
            "top", "rated", "good", "deal", "deals", "with", "from", "on",
            "what", "is", "of", "price", "how", "much",
            "عايز", "اريد", "أفضل", "افضل", "اعرض", "اظهر", "متاح", "المتاحه",
            "سعر", "بكام",
        }
        kept = [t for t in tokens if t.lower() not in stop]
        if not kept:
            kept = tokens
        normalized = " ".join(kept).strip()
        if normalized.lower() in {"phone", "phones", "mobile", "mobiles"}:
            return "mobile phones"
        return normalized[:120]

    @staticmethod
    def _dedupe_pages(pages: List) -> List:
        out = []
        seen = set()
        for page in pages:
            url = getattr(page, "url", None) or page.get("url", "")
            title = getattr(page, "title", None) or page.get("title", "")
            key = url or title.lower()
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(page)
        return out

    @classmethod
    def _filter_pages_for_query(cls, query: str, pages: List) -> List:
        if not cls._is_phone_query(query):
            return pages
        exact_terms = cls._exact_phone_terms(query)
        filtered = []
        for page in pages:
            title = (getattr(page, "title", None) or page.get("title", "")).lower()
            if cls._is_phone_accessory_title(title):
                continue
            if exact_terms and all(term in title for term in exact_terms):
                filtered.append(page)
                continue
            if exact_terms:
                continue
            if cls._looks_like_phone_title(title):
                filtered.append(page)
        return filtered

    @staticmethod
    def _is_phone_query(query: str) -> bool:
        return bool(
            re.search(
                r"\b(phone|phones|mobile|mobiles|smartphone|smartphones|iphone)\b",
                query.lower(),
            )
        )

    @staticmethod
    def _is_phone_accessory_title(title: str) -> bool:
        negatives = (
            "stand", "holder", "charger", "power bank", "powerbank", "gimbal",
            "case", "cover", "screen protector", "cable", "mount", "bracket",
            "adapter", "tripod", "battery pack", "earbuds", "earphones",
            "headphones", "headset", "bluetooth", "wireless ear",
            "ipad", "tablet", "protector", "lens", "tempered glass", "glass",
        )
        return any(word in title for word in negatives)

    @staticmethod
    def _looks_like_phone_title(title: str) -> bool:
        positives = (
            "iphone", "galaxy s", "galaxy a", "galaxy z", "redmi", "oppo",
            "realme", "vivo", "honor", "infinix", "tecno", "xiaomi",
            "motorola", "nokia", "nothing phone", "dual sim", "smartphone",
        )
        return any(word in title for word in positives)

    @staticmethod
    def _exact_phone_terms(query: str) -> List[str]:
        q = query.lower()
        if "iphone" in q:
            terms = ["iphone"]
            terms.extend(re.findall(r"\b\d{1,2}\b", q))
            for word in ("pro", "max", "plus", "mini"):
                if re.search(rf"\b{word}\b", q):
                    terms.append(word)
            return terms
        return []

    @staticmethod
    def _sort_pages(query: str, pages: List) -> List:
        if not re.search(r"\b(best|top|rated|popular|اعلى|أعلى|افضل|أفضل)\b", query.lower()):
            return pages

        from core.preprocessor import parse_rating_count

        def score(page):
            rating_raw = getattr(page, "rating", None) or page.get("rating", "")
            count_raw = getattr(page, "rating_count", None) or page.get("rating_count", "")
            try:
                rating = float(rating_raw or 0)
            except (TypeError, ValueError):
                rating = 0.0
            count, _ = parse_rating_count(count_raw)
            return (rating, count or 0)

        return sorted(pages, key=score, reverse=True)


def build_live_search_provider() -> LiveNoonSearch:
    return LiveNoonSearch(
        timeout=float(os.getenv("LIVE_NOON_SEARCH_TIMEOUT", "12")),
        max_pages=int(os.getenv("LIVE_NOON_SEARCH_MAX_PAGES", "1")),
        selenium_fallback=os.getenv("LIVE_NOON_SEARCH_SELENIUM", "true").lower()
        in {"1", "true", "yes", "on"},
    )
