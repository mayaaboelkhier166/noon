"""Quick enrichment test — verifies driver, detail pages, and extraction before running a full batch."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.scraper import NoonScraper, ScrapedPage

pages_path = ROOT / "data" / "scraped_pages.json"
with open(pages_path, encoding="utf-8") as f:
    pages = json.load(f)

# Pick first product that isn't already enriched
test_product = None
for p in pages:
    if not p.get("overview") and not p.get("specifications"):
        test_product = p
        break

if not test_product:
    print("All products already enriched!")
    sys.exit(0)

print(f"Testing enrichment on: {test_product['title'][:60]}...")
print(f"URL: {test_product['url']}")

scraper = NoonScraper()
try:
    page_obj = ScrapedPage(**{k: v for k, v in test_product.items()
                               if k in {f.name for f in ScrapedPage.__dataclass_fields__.values()}})

    print("Driver initialized, warming up...")
    scraper._warmup()
    print("Warmup complete.")

    print("Fetching detail page...")
    scraper.enrich_product(page_obj, fetch_reviews=False)

    print(f"\n=== RESULT ===")
    print(f"overview items: {len(page_obj.overview)}")
    print(f"specifications keys: {list(page_obj.specifications.keys())[:5]}")
    print(f"seller: {page_obj.seller}")
    print(f"sold_by_noon: {page_obj.sold_by_noon}")
    print(f"review_summary items: {len(page_obj.review_summary)}")

    if page_obj.overview or page_obj.specifications:
        print("\n✓ Enrichment WORKS — safe to run full batch")
    else:
        print("\n✗ Enrichment returned empty — check selectors / Akamai")

except Exception as exc:
    print(f"\n✗ Enrichment FAILED: {exc.__class__.__name__}: {exc}")
finally:
    scraper._quit_driver()
