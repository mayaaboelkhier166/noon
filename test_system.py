"""End-to-end system test: API startup, retrieval, and frontend readiness."""
import json
import sys
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

print("=" * 60)
print("SYSTEM TEST: Noon QA Engine")
print("=" * 60)

# --- 1. Check data files ---
print("\n[1] Checking data files...")
data_files = {
    "scraped_pages.json": ROOT / "data" / "scraped_pages.json",
    "chunks.json": ROOT / "data" / "chunks.json",
    "faiss_index": ROOT / "data" / "faiss_index",
}
for name, path in data_files.items():
    exists = path.exists() if not name.endswith("_index") else path.is_dir()
    size = path.stat().st_size if path.exists() and path.is_file() else ""
    print(f"  {'✓' if exists else '✗'} {name} {'('+str(size)+' bytes)' if size else ''}")

# --- 2. Check vector store loading ---
print("\n[2] Testing retriever load...")
try:
    from core.vector_store import HybridRetriever
    retriever = HybridRetriever.load("data/faiss_index")
    chunk_count = len(retriever.faiss._chunks) if retriever.faiss else 0
    print(f"  ✓ Retriever loaded (chunks={chunk_count})")
except Exception as exc:
    print(f"  ✗ Retriever failed: {exc}")
    retriever = None

# --- 3. Test a query ---
print("\n[3] Testing retrieval...")
if retriever:
    try:
        results = retriever.search("smart watch", top_k=3)
        print(f"  ✓ Search returned {len(results)} results")
        for i, r in enumerate(results[:3], 1):
            title = r.get("title", "")[:50]
            print(f"    {i}. {title}...")
    except Exception as exc:
        print(f"  ✗ Search failed: {exc}")
else:
    print("  ⊘ Skipped (retriever not loaded)")

# --- 4. Check QA engine ---
print("\n[4] Testing QA engine (no LLM call)...")
try:
    from core.qa_engine import NoonQAEngine
    if retriever:
        qa = NoonQAEngine(retriever)
        print(f"  ✓ QA engine loaded")
    else:
        print(f"  ⊘ Skipped (no retriever)")
except Exception as exc:
    print(f"  ✗ QA engine failed: {exc}")

# --- 5. Check API can import ---
print("\n[5] Testing API imports...")
try:
    from api.main import app
    print("  ✓ FastAPI app imports successfully")
except Exception as exc:
    print(f"  ✗ API import failed: {exc}")

# --- 6. Check frontend files ---
print("\n[6] Checking frontend...")
frontend_dir = ROOT / "frontend"
for fname in ["index.html", "app.js", "styles.css"]:
    fpath = frontend_dir / fname
    print(f"  {'✓' if fpath.exists() else '✗'} {fname}")

print("\n" + "=" * 60)
print("TEST COMPLETE")
print("=" * 60)
