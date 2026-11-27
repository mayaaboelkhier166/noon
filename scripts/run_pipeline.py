"""
Chained pipeline: Phase 1 (listing scrape) -> Phase 2/3 (detail-page enrichment).

Phase 2 is skipped automatically if Phase 1 produces no data.
Phase 2 finishes by rebuilding chunks.json and the FAISS index, so the API
picks up the enriched corpus on next request without further intervention.

Usage (from project root):
    python scripts/run_pipeline.py [--max-pages 30] [--top-pct 0.20] [--no-reviews]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / "venv" / "Scripts" / "python.exe")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-pages", type=int, default=30)
    parser.add_argument("--top-pct", type=float, default=0.20)
    parser.add_argument("--no-reviews", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    print(f"=== PHASE 1: listing scrape (max_pages={args.max_pages}) ===", flush=True)
    r1 = subprocess.run(
        [PY, str(ROOT / "scripts" / "run_full_scrape.py"), "--max-pages", str(args.max_pages)],
        cwd=str(ROOT),
    )
    elapsed = (time.time() - t0) / 60.0
    print(f"=== PHASE 1 exit={r1.returncode} elapsed={elapsed:.1f}min ===", flush=True)

    # undetected-chromedriver's __del__ can raise OSError [WinError 6] during
    # interpreter shutdown on Windows, which surfaces as exit code 1 even
    # though the scrape itself succeeded. Trust the produced file as the real
    # signal: if scraped_pages.json exists with non-trivial size, Phase 1 won.
    pages_file = ROOT / "data" / "scraped_pages.json"
    if not pages_file.exists() or pages_file.stat().st_size < 1024:
        print(f"Phase 1 did not produce a usable scraped_pages.json "
              f"(exists={pages_file.exists()}); skipping Phase 2/3.", flush=True)
        return r1.returncode if r1.returncode != 0 else 1
    if r1.returncode != 0:
        print(f"Note: Phase 1 exited {r1.returncode} but scraped_pages.json "
              f"({pages_file.stat().st_size} bytes) is present — proceeding.", flush=True)

    print(f"=== PHASE 2/3: enrichment (top_pct={args.top_pct}, reviews={'no' if args.no_reviews else 'yes'}) ===", flush=True)
    cmd = [PY, str(ROOT / "scripts" / "enrich_chunks.py"),
           "--top-pct", str(args.top_pct), "--rebuild-index"]
    if args.no_reviews:
        cmd.append("--no-reviews")
    r2 = subprocess.run(cmd, cwd=str(ROOT))

    total = (time.time() - t0) / 60.0
    print(f"=== PIPELINE DONE phase2_exit={r2.returncode} total={total:.1f}min ===", flush=True)
    return r2.returncode


if __name__ == "__main__":
    raise SystemExit(main())
