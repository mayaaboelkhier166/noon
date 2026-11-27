"""
One-shot full pipeline: scrape -> preprocess -> dedupe -> (optional KG) -> embed -> save.
Mirrors the /scrape endpoint behavior at api/main.py:_execute_scrape_pipeline so the
output drops cleanly into data/chunks.json and data/faiss_index/.

Usage (from project root):
    python scripts/run_full_scrape.py --max-pages 50

Stdout/stderr are noisy (Selenium + transformers download logs); redirect to a file
for long runs:
    python scripts/run_full_scrape.py --max-pages 50 > scrape.log 2>&1
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("run_full_scrape")


def main() -> int:
    parser = argparse.ArgumentParser(description="Full scrape + index pipeline")
    parser.add_argument("--max-pages", type=int, default=50,
                        help="Max pages per category (default: 50)")
    parser.add_argument("--url", type=str, default=None,
                        help="If set, scrape only this URL instead of all categories")
    args = parser.parse_args()

    os.chdir(ROOT)

    from core.scraper import NoonScraper
    from core.preprocessor import TextPreprocessor
    from core.vector_store import HybridRetriever

    t0 = time.time()
    scraper = NoonScraper()
    if args.url:
        log.info("Scraping single URL: %s (max_pages=%d)", args.url, args.max_pages)
        pages = [p for p in scraper.scrape_url(args.url, max_pages=args.max_pages) if p]
    else:
        log.info("Scraping all categories (max_pages=%d per category)", args.max_pages)
        pages = scraper.scrape_all(max_pages=args.max_pages)

    if not pages:
        log.error("Scraping returned no pages.")
        return 1
    log.info("Scraped %d pages in %.1fs", len(pages), time.time() - t0)

    Path("data").mkdir(exist_ok=True)
    with open("data/scraped_pages.json", "w", encoding="utf-8") as f:
        json.dump([p.to_dict() for p in pages], f, indent=2, ensure_ascii=False)
    log.info("Saved data/scraped_pages.json")

    proc = TextPreprocessor()
    new_chunks = [c.to_dict() for c in proc.process_pages([p.to_dict() for p in pages])]

    seen = set()
    deduped = []
    for c in new_chunks:
        key = c["text"].strip().lower()[:200]
        if key not in seen:
            seen.add(key)
            deduped.append(c)
    new_chunks = deduped
    log.info("Chunks after dedup: %d", len(new_chunks))

    if os.getenv("ENABLE_EXPERIMENTAL_KG", "false").lower() in {"1", "true", "yes", "on"}:
        from core.knowledge_graph import KnowledgeGraph
        kg = KnowledgeGraph()
        kg.build(new_chunks)
        kg.save("data/kg.pkl")
        log.info("KG built and saved to data/kg.pkl")

    retriever_kwargs = {}
    if os.getenv("RERANKER_ENABLED", "true").lower() in {"1", "true", "yes", "on"}:
        retriever_kwargs["reranker_enabled"] = True
        if (m := os.getenv("RERANKER_MODEL")):
            retriever_kwargs["reranker_model"] = m

    retriever = HybridRetriever(**retriever_kwargs)
    retriever.build(new_chunks)
    retriever.save("data/faiss_index")
    log.info("FAISS index saved to data/faiss_index/")

    with open("data/chunks.json", "w", encoding="utf-8") as f:
        json.dump(new_chunks, f, indent=2, ensure_ascii=False)
    log.info("Saved data/chunks.json (%d chunks)", len(new_chunks))

    log.info("Pipeline finished in %.1f minutes", (time.time() - t0) / 60.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
