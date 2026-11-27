"""
Generate label-free synthetic retrieval questions from scraped chunks.

The chunk itself is the gold document, so recall/MRR can be measured without a
human-labeled answer set.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHUNKS = ROOT / "data" / "chunks.json"
DEFAULT_OUTPUT = ROOT / "data" / "eval" / "synthetic_qa.jsonl"


def _clean(value: object) -> str:
    return str(value or "").strip()


def _questions_for_chunk(chunk: dict, max_questions: int) -> Iterable[dict]:
    chunk_id = _clean(chunk.get("chunk_id"))
    title = _clean(chunk.get("title")) or _clean(chunk.get("text"))[:80]
    section = _clean(chunk.get("section")) or _clean(chunk.get("metadata", {}).get("domain"))
    meta = chunk.get("metadata", {}) or {}
    brand = _clean(meta.get("brand"))
    price = _clean(meta.get("price"))

    templates = []
    if title:
        templates.append(f"What is the price of {title}?")
        templates.append(f"Tell me the key details for {title}.")
        templates.append(f"ما سعر {title}؟")
    if brand and section:
        templates.append(f"Show me {brand} products in {section}.")
    if price and title:
        templates.append(f"Which product costs {price} EGP?")

    seen = set()
    emitted = 0
    for question in templates:
        normalized = question.lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        yield {
            "question": question,
            "gold_chunk_id": chunk_id,
            "source_url": chunk.get("source_url", ""),
            "title": title,
            "section": section,
        }
        emitted += 1
        if emitted >= max_questions:
            break


def generate(chunks_path: Path, output_path: Path, limit: int, questions_per_chunk: int) -> int:
    with chunks_path.open(encoding="utf-8") as f:
        chunks = json.load(f)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as out:
        for chunk in chunks[:limit]:
            if not chunk.get("chunk_id") or not chunk.get("text"):
                continue
            for item in _questions_for_chunk(chunk, questions_per_chunk):
                out.write(json.dumps(item, ensure_ascii=False) + "\n")
                count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic chunk-grounded QA probes.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=int(os.getenv("EVAL_SYNTH_CHUNK_LIMIT", "500")))
    parser.add_argument("--questions-per-chunk", type=int, default=2)
    args = parser.parse_args()

    count = generate(args.chunks, args.output, args.limit, args.questions_per_chunk)
    print(f"Wrote {count} synthetic questions to {args.output}")


if __name__ == "__main__":
    main()
