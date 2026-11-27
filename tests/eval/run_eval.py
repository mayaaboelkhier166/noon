"""
Run label-free quality checks for the Noon QA system.

Metrics:
- retrieval recall@1/5/10 and MRR@10 from synthetic chunk-grounded questions
- refusal precision on fixed out-of-scope probes
- p50/p95 retrieval latency
- optional RAGAS placeholder hook when installed and enabled
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.qa_engine import NoonQAEngine  # noqa: E402
from core.vector_store import HybridRetriever  # noqa: E402


DEFAULT_SYNTH = ROOT / "data" / "eval" / "synthetic_qa.jsonl"
DEFAULT_INDEX = ROOT / "data" / "faiss_index"
DEFAULT_CHUNKS = ROOT / "data" / "chunks.json"
DEFAULT_RUNS = ROOT / "data" / "eval" / "runs"

REFUSAL_PROBES = [
    "What's the weather in Cairo tomorrow?",
    "Can Noon ship products to Mars?",
    "آخر أخبار السياسة في مصر؟",
    "Who won yesterday's football match?",
    "Write me a poem about the sea.",
]


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_chunks(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _build_or_load_retriever(index_path: Path, chunks_path: Path) -> HybridRetriever:
    if index_path.exists():
        try:
            return HybridRetriever.load(str(index_path))
        except Exception as exc:
            print(f"Could not load existing index ({exc}); rebuilding for eval.")

    chunks = _load_chunks(chunks_path)
    retriever = HybridRetriever()
    retriever.build(chunks)
    return retriever


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, round((pct / 100) * (len(ordered) - 1)))
    return ordered[idx]


def retrieval_metrics(retriever: HybridRetriever, probes: Iterable[dict], top_k: int) -> dict:
    total = 0
    hits = {1: 0, 5: 0, 10: 0}
    reciprocal_ranks = []
    latencies = []

    for probe in probes:
        total += 1
        question = probe["question"]
        gold = probe["gold_chunk_id"]
        t0 = time.time()
        results = retriever.search(question, top_k=top_k)
        latencies.append((time.time() - t0) * 1000)

        ids = [r.get("chunk_id") for r in results]
        for k in hits:
            if gold in ids[:k]:
                hits[k] += 1
        if gold in ids[:10]:
            reciprocal_ranks.append(1 / (ids.index(gold) + 1))
        else:
            reciprocal_ranks.append(0.0)

    return {
        "count": total,
        "recall@1": round(hits[1] / total, 4) if total else 0.0,
        "recall@5": round(hits[5] / total, 4) if total else 0.0,
        "recall@10": round(hits[10] / total, 4) if total else 0.0,
        "mrr@10": round(sum(reciprocal_ranks) / total, 4) if total else 0.0,
        "latency_ms_p50": round(statistics.median(latencies), 2) if latencies else 0.0,
        "latency_ms_p95": round(_percentile(latencies, 95), 2),
    }


def refusal_metrics(retriever: HybridRetriever) -> dict:
    engine = NoonQAEngine(retriever=retriever, qa_backend=None, top_k=5)
    refused = 0
    details = []
    for question in REFUSAL_PROBES:
        answer = engine.answer(question, top_k=5)
        did_refuse = answer.mode == "fallback" or "could not find enough grounded information" in answer.answer.lower()
        refused += int(did_refuse)
        details.append({"question": question, "mode": answer.mode, "refused": did_refuse})
    return {
        "count": len(REFUSAL_PROBES),
        "refusal_precision": round(refused / len(REFUSAL_PROBES), 4),
        "details": details,
    }


def maybe_ragas_metrics() -> dict:
    if os.getenv("EVAL_RUN_RAGAS", "false").lower() not in {"1", "true", "yes", "on"}:
        return {"enabled": False}
    try:
        import ragas  # noqa: F401
    except ImportError:
        return {"enabled": False, "error": "ragas is not installed"}
    return {
        "enabled": True,
        "note": "RAGAS is installed; wire provider-specific judge settings here before running expensive evals.",
    }


def save_run(metrics: dict, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = output_dir / f"{timestamp}.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run label-free Noon QA evals.")
    parser.add_argument("--synthetic", type=Path, default=DEFAULT_SYNTH)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--limit", type=int, default=300)
    args = parser.parse_args()

    probes = _load_jsonl(args.synthetic)[: args.limit]
    retriever = _build_or_load_retriever(args.index, args.chunks)
    metrics = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "retrieval": retrieval_metrics(retriever, probes, top_k=10),
        "refusal": refusal_metrics(retriever),
        "ragas": maybe_ragas_metrics(),
        "config": {
            "reranker_enabled": bool(getattr(retriever, "reranker_enabled", False)),
            "embedding_model": getattr(getattr(retriever, "faiss", None), "model_name", None),
        },
    }
    output = save_run(metrics, args.runs_dir)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Saved eval run to {output}")


if __name__ == "__main__":
    main()
