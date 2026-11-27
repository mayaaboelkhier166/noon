"""
Phase 2/3 enrichment: visit each product detail page (and /reviews/) to add
overview, specifications, seller info, AI summary, and top-helpful reviews
to the existing scraped_pages.json. Then re-runs preprocess + index.

Idempotent — products already enriched (overview non-empty) are skipped, so
this script can be safely interrupted and resumed.

Usage (from project root):
    python scripts/enrich_chunks.py [--limit N] [--no-reviews] [--top-pct 0.20]

Cost is roughly 10–30s per product (one /p/ visit, plus optional /reviews/).
For a corpus of ~9000 products that's 25–75 hours — run overnight.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("enrich_chunks")


def main() -> int:
    parser = argparse.ArgumentParser(description="Enrich scraped products with detail-page data")
    parser.add_argument("--limit", type=int, default=0,
                        help="Only enrich the first N un-enriched products (0 = all)")
    parser.add_argument("--no-reviews", action="store_true",
                        help="Skip /reviews/{id}/ fetches (overview+specs+seller only)")
    parser.add_argument("--top-pct", type=float, default=0.20,
                        help="Fraction of reviews to keep, sorted by helpful count")
    parser.add_argument("--rebuild-index", action="store_true",
                        help="After enrichment, re-run preprocess + FAISS index build")
    args = parser.parse_args()

    os.chdir(ROOT)

    pages_path = "data/scraped_pages.json"
    if not Path(pages_path).exists():
        log.error(f"{pages_path} not found. Run scripts/run_full_scrape.py first.")
        return 1

    with open(pages_path, encoding="utf-8") as f:
        pages = json.load(f)

    todo = [p for p in pages if not p.get("overview") or not p.get("specifications")]
    if args.limit > 0:
        todo = todo[: args.limit]
    log.info(f"{len(todo)}/{len(pages)} products need enrichment")

    if not todo:
        log.info("Nothing to do.")
        return 0

    from core.scraper import NoonScraper, ScrapedPage

    scraper = NoonScraper()
    enriched = 0
    t0 = time.time()
    try:
        for i, p in enumerate(todo, 1):
            page_obj = ScrapedPage(**{k: v for k, v in p.items() if k in {f.name for f in ScrapedPage.__dataclass_fields__.values()}})
            try:
                scraper.enrich_product(
                    page_obj,
                    fetch_reviews=not args.no_reviews,
                    review_top_pct=args.top_pct,
                )
            except Exception as exc:
                log.warning(f"[{i}/{len(todo)}] enrichment failed for {p.get('url')}: {exc}")
                continue

            # Update the original dict in place so we can save partials.
            updated = asdict(page_obj)
            for key in ("overview", "specifications", "review_summary",
                        "top_reviews", "seller", "sold_by_noon",
                        "seller_rating", "seller_positive_pct"):
                p[key] = updated[key]
            enriched += 1

            if i % 25 == 0:
                # Periodic checkpoint so a kill mid-run doesn't lose progress.
                with open(pages_path, "w", encoding="utf-8") as f:
                    json.dump(pages, f, indent=2, ensure_ascii=False)
                rate = enriched / (time.time() - t0)
                eta = (len(todo) - i) / rate if rate > 0 else 0
                log.info(f"[{i}/{len(todo)}] enriched={enriched} rate={rate:.2f}/s ETA={eta/3600:.1f}h")
    finally:
        try:
            scraper._quit_driver()
        except Exception:
            pass
        with open(pages_path, "w", encoding="utf-8") as f:
            json.dump(pages, f, indent=2, ensure_ascii=False)
        log.info(f"Final save: {enriched} products enriched. Took {(time.time()-t0)/60:.1f} min")

    if args.rebuild_index:
        log.info("Rebuilding chunks + FAISS index from enriched pages …")
        from core.preprocessor import TextPreprocessor
        from core.vector_store import HybridRetriever

        proc = TextPreprocessor()
        new_chunks = [c.to_dict() for c in proc.process_pages(pages)]
        seen, deduped = set(), []
        for c in new_chunks:
            key = c["text"].strip().lower()[:200]
            if key not in seen:
                seen.add(key)
                deduped.append(c)
        new_chunks = deduped

        retriever_kwargs = {}
        if os.getenv("RERANKER_ENABLED", "true").lower() in {"1", "true", "yes", "on"}:
            retriever_kwargs["reranker_enabled"] = True
        retriever = HybridRetriever(**retriever_kwargs)
        retriever.build(new_chunks)
        retriever.save("data/faiss_index")
        with open("data/chunks.json", "w", encoding="utf-8") as f:
            json.dump(new_chunks, f, indent=2, ensure_ascii=False)
        log.info(f"Index rebuilt with {len(new_chunks)} chunks.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
