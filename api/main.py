"""
Noon Product QA API - FastAPI Application
========================================
Provides RESTful endpoints for the Noon Product Question Answering system.

Base URL: http://localhost:8000
Docs:     http://localhost:8000/docs   (Swagger UI)
Redoc:    http://localhost:8000/redoc
"""

import os
import sys
import time
import asyncio
import logging
import json
import hmac
import re
from uuid import uuid4
from datetime import datetime, timezone
from threading import RLock
from typing import List, Optional, Literal, Dict, Any
from contextlib import asynccontextmanager
from functools import lru_cache

# â”€â”€ Path fix so core modules resolve correctly â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

try:
    from slowapi import Limiter
    from slowapi.errors import RateLimitExceeded
    from slowapi.middleware import SlowAPIMiddleware
    from slowapi.util import get_remote_address
    from slowapi import _rate_limit_exceeded_handler
except ImportError:  # pragma: no cover - dependency is installed in production images.
    Limiter = None
    RateLimitExceeded = None
    SlowAPIMiddleware = None
    get_remote_address = None
    _rate_limit_exceeded_handler = None

try:
    from prometheus_fastapi_instrumentator import Instrumentator
except ImportError:  # pragma: no cover - dependency is installed in production images.
    Instrumentator = None

def _configure_logging() -> None:
    log_level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    log_level = getattr(logging, log_level_name, logging.INFO)
    log_format = "%(asctime)s [%(levelname)s] %(message)s"
    log_to_file = os.getenv("LOG_TO_FILE", "true").lower() in {"1", "true", "yes", "on"}
    log_file = os.getenv("LOG_FILE", "server_logs.txt")
    log_file_path = os.path.abspath(log_file)

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    if not root_logger.handlers:
        handlers = [logging.StreamHandler(sys.stdout)]
        if log_to_file:
            handlers.append(logging.FileHandler(log_file_path, encoding="utf-8"))
        logging.basicConfig(level=log_level, format=log_format, handlers=handlers)
        return

    formatter = logging.Formatter(log_format)
    for handler in root_logger.handlers:
        handler.setFormatter(formatter)

    if log_to_file:
        existing_files = {getattr(h, "baseFilename", None) for h in root_logger.handlers}
        if log_file_path not in existing_files:
            file_handler = logging.FileHandler(log_file_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)


_configure_logging()
logger = logging.getLogger(__name__)
logger.info("Logging configured (level=%s, to_file=%s, file=%s)",
            os.getenv("LOG_LEVEL", "INFO").upper(),
            os.getenv("LOG_TO_FILE", "true").lower() in {"1", "true", "yes", "on"},
            os.path.abspath(os.getenv("LOG_FILE", "server_logs.txt")))

# â”€â”€ Load .env file so API keys (GROQ_API_KEY etc.) are available â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
try:
    from dotenv import load_dotenv
    load_dotenv()
    logger.info("Loaded .env file")
except ImportError:
    logger.warning("python-dotenv not installed â€” .env file will not be loaded")

# â”€â”€ Engine state â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def _env_flag(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).lower() in {"1", "true", "yes", "on"}


def _split_csv_env(name: str, default: str = "") -> List[str]:
    raw_value = os.getenv(name, default)
    return [item.strip() for item in raw_value.split(",") if item.strip()]


def _cors_origins() -> List[str]:
    default_origins = (
        "http://localhost:3000,"
        "http://localhost:8000,"
        "http://localhost:8080,"
        "http://localhost:9000,"
        "http://127.0.0.1:3000,"
        "http://127.0.0.1:8000,"
        "http://127.0.0.1:8080,"
        "http://127.0.0.1:9000"
    )
    origins = _split_csv_env("CORS_ORIGINS", default_origins)
    if "*" in origins and not _env_flag("ALLOW_WILDCARD_CORS"):
        logger.warning("Ignoring wildcard CORS origin because ALLOW_WILDCARD_CORS is not enabled.")
        origins = [origin for origin in origins if origin != "*"]
    return origins


class _NoopLimiter:
    def limit(self, *_args, **_kwargs):
        def decorator(func):
            return func

        return decorator


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
limiter = Limiter(key_func=get_remote_address) if Limiter and get_remote_address else _NoopLimiter()


def _require_api_key(api_key: Optional[str]) -> None:
    configured_keys = _split_csv_env("API_KEYS")
    if not configured_keys:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API key authentication is not configured.",
        )
    if not api_key or not any(hmac.compare_digest(api_key, valid_key) for valid_key in configured_keys):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )


async def require_admin_api_key(api_key: Optional[str] = Depends(api_key_header)) -> None:
    _require_api_key(api_key)


async def require_read_api_key(api_key: Optional[str] = Depends(api_key_header)) -> None:
    if _env_flag("REQUIRE_API_KEY_FOR_READS"):
        _require_api_key(api_key)


def _normalize_question_cache_key(question: str) -> str:
    normalized = question.strip().lower()
    normalized = re.sub(r"[^\w\s\u0600-\u06FF]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


_engine = None
_chunks: List[dict] = []
_engine_lock = RLock()
_mode_backend_cache: Dict[str, Any] = {}
_scrape_jobs: Dict[str, Dict[str, Any]] = {}
_scrape_queue: Optional[asyncio.Queue] = None
_scrape_worker_task: Optional[asyncio.Task] = None


def _reranker_runtime_config():
    reranker_default = "false" if os.getenv("ENV", "").lower() == "fast" else "true"
    return {
        "reranker_enabled": os.getenv("RERANKER_ENABLED", reranker_default).lower() in {"1", "true", "yes", "on"},
        "reranker_model": os.getenv("RERANKER_MODEL", "amberoad/bert-multilingual-passage-reranking-msmarco"),
        "reranker_candidate_pool": int(os.getenv("RERANKER_CANDIDATE_POOL", "30")),
        "reranker_fusion_alpha_ar": float(os.getenv("RERANKER_FUSION_ALPHA_AR", "0.80")),
        "reranker_fusion_alpha_non_ar": float(os.getenv("RERANKER_FUSION_ALPHA_NON_AR", "0.75")),
        "reranker_min_final_score_ar": float(os.getenv("RERANKER_MIN_FINAL_SCORE_AR", "0.20")),
        "reranker_min_final_score_non_ar": float(os.getenv("RERANKER_MIN_FINAL_SCORE_NON_AR", "0.15")),
        "arabic_stemming_mode": os.getenv("ARABIC_STEMMING_MODE", "isri"),
    }


def get_engine():
    global _engine, _chunks
    with _engine_lock:
        if _engine is not None:
            return _engine

        from core.scraper import NoonScraper
        from core.preprocessor import TextPreprocessor
        from core.qa_engine import NoonQAEngine, LanguageRoutedQABackend
        from core.vector_store import HybridRetriever as _Hybrid
        from core.live_search import build_live_search_provider

        logger.info("Initialising QA engine â€¦")
        t0 = time.time()

        # 1. Scrape / load data
        index_path = "data/faiss_index"
        chunks_path = "data/chunks.json"
        kg_path = "data/kg.pkl"
        enable_experimental_kg = os.getenv("ENABLE_EXPERIMENTAL_KG", "false").lower() in {"1", "true", "yes", "on"}
        kg = None
        if enable_experimental_kg:
            from core.knowledge_graph import KnowledgeGraph

            kg = KnowledgeGraph()
            if os.path.exists(kg_path):
                kg.load(kg_path)

        if os.path.exists(chunks_path):
            with open(chunks_path, encoding="utf-8") as f:
                _chunks = json.load(f)
            logger.info("Loaded %d cached chunks", len(_chunks))
        else:
            scraper = NoonScraper()
            pages = scraper.scrape_all(max_pages=50)
            proc = TextPreprocessor()
            _chunks = [c.to_dict() if hasattr(c, "to_dict") else c for c in proc.process_pages([p.to_dict() for p in pages])]
            if not _chunks:
                logger.warning("Scraping returned 0 meaningful chunks â€” check scraper logs.")

            os.makedirs("data", exist_ok=True)
            with open(chunks_path, "w", encoding="utf-8") as f:
                json.dump(_chunks, f, indent=2, ensure_ascii=False)

        # Deduplicate chunks by text sketch
        seen_texts = set()
        deduped = []
        for c in _chunks:
            text_key = c["text"].strip().lower()[:200]
            if text_key not in seen_texts:
                seen_texts.add(text_key)
                deduped.append(c)
        if len(deduped) < len(_chunks):
            logger.info("Dedup: %d -> %d unique chunks", len(_chunks), len(deduped))
            _chunks = deduped

        if enable_experimental_kg and kg is not None and not os.path.exists(kg_path):
            try:
                kg.build(_chunks)
                os.makedirs("data", exist_ok=True)
                kg.save(kg_path)
                logger.info("Built knowledge graph and saved to %s", kg_path)
            except Exception as exc:
                logger.warning("Failed to build knowledge graph: %s", exc)

        # 2. Build or load retriever
        rerank_cfg = _reranker_runtime_config()
        retriever = None
        if os.path.exists(index_path):
            try:
                retriever = _Hybrid.load(index_path)
                retriever.reranker_enabled = rerank_cfg["reranker_enabled"]
                retriever.reranker_model = rerank_cfg["reranker_model"]
                retriever.reranker_candidate_pool = rerank_cfg["reranker_candidate_pool"]
                retriever.reranker_fusion_alpha_ar = rerank_cfg["reranker_fusion_alpha_ar"]
                retriever.reranker_fusion_alpha_non_ar = rerank_cfg["reranker_fusion_alpha_non_ar"]
                retriever.reranker_min_final_score_ar = rerank_cfg["reranker_min_final_score_ar"]
                retriever.reranker_min_final_score_non_ar = rerank_cfg["reranker_min_final_score_non_ar"]
                retriever.arabic_stemming_mode = rerank_cfg["arabic_stemming_mode"]
                if getattr(retriever, "bm25", None) is not None:
                    retriever.bm25.arabic_stemming_mode = rerank_cfg["arabic_stemming_mode"]
                    if hasattr(retriever.bm25, "_init_arabic_stemmer"):
                        retriever.bm25._init_arabic_stemmer()
                logger.info("Loaded existing vector index from %s", index_path)
            except Exception as exc:
                logger.warning("Failed to load existing index (%s); rebuilding.", exc)

        if retriever is None:
            retriever = _Hybrid(**rerank_cfg)
            retriever.build(_chunks)
            try:
                retriever.save(index_path)
            except Exception as exc:
                logger.warning("Failed to persist vector index: %s", exc)

        # 3. Build QA backend (extractive by default; env vars override)
        backend_type = os.getenv("QA_BACKEND", "generative")
        if backend_type == "generative":
            from core.qa_engine import GenerativeQABackend

            backend = GenerativeQABackend(
                provider=os.getenv("LLM_PROVIDER", "groq"),
                model=os.getenv("LLM_MODEL", "llama-3.1-8b-instant"),
            )
        elif backend_type == "extractive":
            backend = LanguageRoutedQABackend(generative_fallback=_build_generative_backend())
        else:
            backend = None  # retrieval_only

        _engine = NoonQAEngine(
            retriever=retriever,
            qa_backend=backend,
            kg=kg,
            top_k=int(os.getenv("RETRIEVER_TOP_K", "20")),
            live_search=(
                build_live_search_provider()
                if _env_flag("ENABLE_LIVE_NOON_SEARCH", "true")
                else None
            ),
        )
        _mode_backend_cache.clear()
        logger.info("Engine ready in %.2fs", time.time() - t0)
        return _engine


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Pydantic schemas
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500, example="What is the price of iPhone 15 Pro Max?")
    top_k: Optional[int] = Field(default=5, ge=1, le=20, description="Number of context chunks to retrieve")
    mode: Literal["auto", "extractive", "generative", "retrieval_only"] = Field(
        default="auto",
        description="'auto' | 'extractive' | 'generative' | 'retrieval_only'",
    )
    domain: Optional[str] = Field(default=None, description="Optional category to pre-filter (e.g. 'electronics', 'fashion')")


class SourceRef(BaseModel):
    title: str
    url: str
    section: str


class ProductSummary(BaseModel):
    id: str
    title: str
    brand: str = ""
    price: Optional[float] = None
    price_raw: Optional[str] = None
    rating: Optional[float] = None
    rating_count: Optional[int] = None
    rating_count_raw: Optional[str] = None
    rating_count_approx: bool = False
    seller: Optional[str] = None
    sold_by_noon: bool = False
    category: Optional[str] = None
    url: str
    text: Optional[str] = None
    image_url: Optional[str] = None


class AnswerResponse(BaseModel):
    question: str
    answer: str
    confidence: float
    mode: str
    sources: List[SourceRef]
    response_time_ms: float
    products: List[ProductSummary] = Field(default_factory=list)
    faithfulness_score: Optional[float] = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=300)
    top_k: Optional[int] = Field(default=5, ge=1, le=20)
    domain: Optional[str] = Field(default=None)


class ChunkResult(BaseModel):
    chunk_id: str
    text: str
    section: str
    title: str
    source_url: str
    score: float


class SearchResponse(BaseModel):
    query: str
    results: List[ChunkResult]
    total_found: int


class ProductSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=300)
    category: Optional[str] = Field(
        default=None,
        description="Optional category/domain filter (e.g. 'electronics', 'fashion')",
    )
    brand: Optional[str] = Field(
        default=None,
        description="Optional brand filter (e.g. 'Apple', 'Samsung')",
    )
    min_price: Optional[float] = Field(default=None, ge=0, description="Minimum price in EGP")
    max_price: Optional[float] = Field(default=None, ge=0, description="Maximum price in EGP")
    top_k: Optional[int] = Field(default=20, ge=1, le=50)


class ProductSearchResponse(BaseModel):
    query: str
    products: List[ProductSummary]
    total_found: int


class ScrapeRequest(BaseModel):
    url: Optional[str] = Field(default=None, description="Specific URL to scrape; omit to re-scrape all targets")
    force_refresh: bool = Field(default=False)
    max_pages: int = Field(default=5, ge=1, le=50, description="Max pages to scrape per category")
    async_job: bool = Field(
        default=False,
        description="If true, enqueue scrape/reindex as a background job and return a job_id immediately.",
    )


class HealthResponse(BaseModel):
    status: str
    version: str
    chunks_loaded: int
    backend: str
    uptime_seconds: float


class ScrapeJobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    request: Dict[str, Any]
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _trim_scrape_jobs(max_jobs: int = 200) -> None:
    if len(_scrape_jobs) <= max_jobs:
        return
    # Remove oldest completed/failed jobs first.
    removable = sorted(
        [j for j in _scrape_jobs.values() if j["status"] in {"completed", "failed"}],
        key=lambda x: x["created_at"],
    )
    while len(_scrape_jobs) > max_jobs and removable:
        victim = removable.pop(0)
        _scrape_jobs.pop(victim["job_id"], None)


def _build_generative_backend():
    from core.qa_engine import GenerativeQABackend

    return GenerativeQABackend(
        provider=os.getenv("LLM_PROVIDER", "groq"),
        model=os.getenv("LLM_MODEL", "llama-3.1-8b-instant"),
    )


def _build_backend_from_env():
    backend_type = os.getenv("QA_BACKEND", "generative")
    if backend_type == "generative":
        return _build_generative_backend()
    if backend_type == "extractive":
        from core.qa_engine import LanguageRoutedQABackend

        return LanguageRoutedQABackend(generative_fallback=_build_generative_backend())
    return None  # retrieval_only


def _execute_scrape_pipeline(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Blocking scrape + preprocess + optional reindex/rebuild pipeline.
    Intended to be called in a worker thread.
    """
    from core.scraper import NoonScraper
    from core.preprocessor import TextPreprocessor
    from core.vector_store import HybridRetriever
    from core.qa_engine import NoonQAEngine

    global _chunks, _engine
    body = ScrapeRequest(**payload)
    scraper = NoonScraper()
    if body.url:
        pages = [p for p in scraper.scrape_url(body.url, max_pages=body.max_pages) if p]
    else:
        pages = scraper.scrape_all(max_pages=body.max_pages)

    if not pages:
        raise RuntimeError("Scraping returned no data.")

    proc = TextPreprocessor()
    new_chunks = [c.to_dict() for c in proc.process_pages([p.to_dict() for p in pages])]

    # Deduplicate chunks by text sketch.
    seen_texts = set()
    deduped = []
    for c in new_chunks:
        text_key = c["text"].strip().lower()[:200]
        if text_key not in seen_texts:
            seen_texts.add(text_key)
            deduped.append(c)
    new_chunks = deduped
    logger.info("After dedup: %d unique chunks", len(new_chunks))

    updated_global_index = body.force_refresh or not body.url
    if updated_global_index:
        enable_experimental_kg = os.getenv("ENABLE_EXPERIMENTAL_KG", "false").lower() in {"1", "true", "yes", "on"}
        kg = None
        if enable_experimental_kg:
            from core.knowledge_graph import KnowledgeGraph

            kg = KnowledgeGraph()
            kg.build(new_chunks)
            os.makedirs("data", exist_ok=True)
            kg.save("data/kg.pkl")

        retriever = HybridRetriever(**_reranker_runtime_config())
        retriever.build(new_chunks)
        index_path = "data/faiss_index"
        try:
            retriever.save(index_path)
        except Exception as exc:
            logger.warning("Failed to persist vector index after scrape: %s", exc)

        backend = _build_backend_from_env()
        rebuilt_engine = NoonQAEngine(
            retriever=retriever,
            qa_backend=backend,
            kg=kg,
            top_k=int(os.getenv("RETRIEVER_TOP_K", "20")),
        )

        with _engine_lock:
            _chunks = new_chunks
            _engine = rebuilt_engine
            _mode_backend_cache.clear()
            os.makedirs("data", exist_ok=True)
            with open("data/chunks.json", "w", encoding="utf-8") as f:
                json.dump(_chunks, f, indent=2, ensure_ascii=False)
            _cached_answer.cache_clear()
        logger.info("Engine rebuilt in-place after scrape")

    return {
        "status": "ok",
        "chunks_created": len(new_chunks),
        "total_chunks": len(_chunks),
        "index_rebuilt": bool(updated_global_index),
    }


async def _scrape_worker_loop() -> None:
    while True:
        assert _scrape_queue is not None
        job_id, payload = await _scrape_queue.get()
        job = _scrape_jobs.get(job_id)
        if job is None:
            _scrape_queue.task_done()
            continue

        job["status"] = "running"
        job["started_at"] = _utc_now_iso()
        try:
            result = await asyncio.to_thread(_execute_scrape_pipeline, payload)
            job["status"] = "completed"
            job["result"] = result
            job["completed_at"] = _utc_now_iso()
        except Exception as exc:
            job["status"] = "failed"
            job["error"] = str(exc)
            job["completed_at"] = _utc_now_iso()
            logger.exception("Scrape job %s failed: %s", job_id, exc)
        finally:
            _scrape_queue.task_done()
            _trim_scrape_jobs()


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# App setup
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

_start_time = time.time()
API_VERSION = "1.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _scrape_queue, _scrape_worker_task
    logger.info(
        "Runtime config: QA_BACKEND=%s LLM_PROVIDER=%s LLM_MODEL=%s",
        os.getenv("QA_BACKEND", "generative"),
        os.getenv("LLM_PROVIDER", "groq"),
        os.getenv("LLM_MODEL", "llama-3.1-8b-instant"),
    )
    logger.info(
        "Runtime flags: PRELOAD_ENGINE=%s ENABLE_EXPERIMENTAL_KG=%s RERANKER_ENABLED=%s "
        "WARMUP_RERANKER=%s WARMUP_EXTRACTIVE=%s ENABLE_ANSWER_CACHE=%s KG_ALLOW_HEURISTIC_FALLBACK=%s",
        os.getenv("PRELOAD_ENGINE", "true"),
        os.getenv("ENABLE_EXPERIMENTAL_KG", "false"),
        os.getenv("RERANKER_ENABLED", "true"),
        os.getenv("WARMUP_RERANKER", "true"),
        os.getenv("WARMUP_EXTRACTIVE", "true"),
        os.getenv("ENABLE_ANSWER_CACHE", "true"),
        os.getenv("KG_ALLOW_HEURISTIC_FALLBACK", "false"),
    )
    preload = os.getenv("PRELOAD_ENGINE", "true").lower() in {"1", "true", "yes", "on"}
    _scrape_queue = asyncio.Queue()
    _scrape_worker_task = asyncio.create_task(_scrape_worker_loop())
    logger.info("Starting up ...")
    if preload:
        try:
            t0 = time.time()
            engine = get_engine()
            _warmup_engine(engine)
            logger.info(f"Engine preloaded in {time.time() - t0:.2f}s")
        except Exception as exc:
            logger.exception(f"Engine preload failed: {exc}")
            raise
    else:
        logger.info("PRELOAD_ENGINE disabled; engine will initialize on first request.")
    yield
    if _scrape_worker_task:
        _scrape_worker_task.cancel()
        try:
            await _scrape_worker_task
        except asyncio.CancelledError:
            pass
    logger.info("Shutting down.")


def _resolve_qa_backend_for_mode(engine, mode: str):
    """
    Map request mode to an explicit QA backend.
    mode='auto' preserves the preconfigured backend from environment.
    """
    if mode == "auto":
        return engine.qa_backend
    if mode == "retrieval_only":
        return None
    if mode == "extractive":
        from core.qa_engine import LanguageRoutedQABackend

        key = (
            "extractive::"
            f"{os.getenv('EXTRACTIVE_EN_MODEL', 'distilbert-base-uncased-distilled-squad')}::"
            f"{os.getenv('EXTRACTIVE_AR_MODEL', '')}"
        )
        if key not in _mode_backend_cache:
            _mode_backend_cache[key] = LanguageRoutedQABackend(
                generative_fallback=_build_generative_backend()
            )
        return _mode_backend_cache[key]
    if mode == "generative":
        from core.qa_engine import GenerativeQABackend
        provider = os.getenv("LLM_PROVIDER", "groq")
        model = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")
        key = f"generative::{provider}::{model}"
        if key not in _mode_backend_cache:
            _mode_backend_cache[key] = GenerativeQABackend(provider=provider, model=model)
        return _mode_backend_cache[key]
    raise ValueError(f"Unsupported mode '{mode}'")


def _warmup_engine(engine) -> None:
    """
    Warm up expensive model components to avoid first-request latency spikes.
    """
    warmup_reranker = os.getenv("WARMUP_RERANKER", "true").lower() in {"1", "true", "yes", "on"}
    warmup_extractive = os.getenv("WARMUP_EXTRACTIVE", "true").lower() in {"1", "true", "yes", "on"}

    if warmup_reranker and hasattr(engine.retriever, "warmup"):
        try:
            engine.retriever.warmup()
        except Exception as exc:
            logger.warning("Retriever warmup failed: %s", exc)

    if warmup_extractive:
        try:
            backend = _resolve_qa_backend_for_mode(engine, "extractive")
            if backend is not None and hasattr(backend, "_load"):
                backend._load()
            logger.info("Extractive QA warmup completed")
        except Exception as exc:
            logger.warning("Extractive backend warmup failed: %s", exc)


@lru_cache(maxsize=512)
def _cached_answer(cache_key: str, domain: str, top_k: int, mode: str):
    from core.qa_engine import NoonQAEngine

    base_engine = get_engine()
    qa_backend = _resolve_qa_backend_for_mode(base_engine, mode)
    request_engine = NoonQAEngine(
        retriever=base_engine.retriever,
        qa_backend=qa_backend,
        kg=base_engine.kg,
        top_k=base_engine.top_k,
        min_confidence=base_engine.min_confidence,
        live_search=getattr(base_engine, "live_search", None),
    )
    result = request_engine.answer(cache_key, domain=domain or None, top_k=top_k)
    return result.to_dict()

app = FastAPI(
    title="Noon Product QA API",
    description=(
        "A Retrieval-Augmented Generation (RAG) system that answers questions "
        "about products on Noon.com Egypt by scraping and indexing live product data."
    ),
    version=API_VERSION,
    contact={"name": "AI Team", "email": "ai-team@noon-qa.dev"},
    license_info={"name": "MIT"},
    lifespan=lifespan,
)

if RateLimitExceeded and SlowAPIMiddleware and _rate_limit_exceeded_handler:
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.add_middleware(SlowAPIMiddleware)
else:
    logger.warning("slowapi is not installed; API rate limiting is disabled.")

cors_origins = _cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials="*" not in cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

if Instrumentator:
    Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)
else:
    logger.warning("prometheus-fastapi-instrumentator is not installed; /metrics is unavailable.")


# â”€â”€ Request timing middleware â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    t0 = time.time()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = str(round((time.time() - t0) * 1000, 2))
    return response


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Endpoints
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

@app.get("/", tags=["Root"])
async def root():
    return {
        "message": "Noon Product QA API",
        "version": API_VERSION,
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health(_auth: None = Depends(require_read_api_key)):
    """System health check. Returns engine status and uptime."""
    engine = get_engine()
    backend_name = type(engine.qa_backend).__name__ if engine.qa_backend else "retrieval_only"
    return HealthResponse(
        status="ok",
        version=API_VERSION,
        chunks_loaded=len(_chunks),
        backend=backend_name,
        uptime_seconds=round(time.time() - _start_time, 1),
    )


@app.post("/ask", response_model=AnswerResponse, tags=["QA"])
@limiter.limit("30/minute")
async def ask_question(
    request: Request,
    body: QuestionRequest = Body(...),
    _auth: None = Depends(require_read_api_key),
):
    """
    **Main QA endpoint.**

    Submit a natural-language question about Noon.com products and receive an answer
    grounded in real scraped product data.

    - `question` â€“ The user's question (e.g. "What is the cheapest Samsung phone?")
    - `top_k` â€“ How many product chunks to retrieve (default 5)
    - `mode` â€“ `auto` uses default backend; can override with `extractive`, `generative`, or `retrieval_only`
    - `domain` â€“ Focus on a specific category (e.g. `electronics`, `fashion`)
    """
    t0 = time.time()
    try:
        normalized_question = body.question.strip()
        normalized_domain = (body.domain or "").strip().lower()
        normalized_top_k = int(body.top_k or 5)
        preview = normalized_question[:120] + ("..." if len(normalized_question) > 120 else "")
        logger.info(
            "Ask request: mode=%s top_k=%s domain=%s question='%s'",
            body.mode,
            normalized_top_k,
            normalized_domain or "-",
            preview,
        )
        use_cache = os.getenv("ENABLE_ANSWER_CACHE", "true").lower() in {"1", "true", "yes", "on"}
        if use_cache:
            result = _cached_answer(
                cache_key=_normalize_question_cache_key(normalized_question),
                domain=normalized_domain,
                top_k=normalized_top_k,
                mode=body.mode,
            )
        else:
            from core.qa_engine import NoonQAEngine
            base_engine = get_engine()
            qa_backend = _resolve_qa_backend_for_mode(base_engine, body.mode)
            request_engine = NoonQAEngine(
                retriever=base_engine.retriever,
                qa_backend=qa_backend,
                kg=base_engine.kg,
                top_k=base_engine.top_k,
                min_confidence=base_engine.min_confidence,
                live_search=getattr(base_engine, "live_search", None),
            )
            result = request_engine.answer(
                normalized_question,
                domain=normalized_domain or None,
                top_k=normalized_top_k,
            ).to_dict()
    except Exception as exc:
        logger.exception(f"Engine error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))

    elapsed = round((time.time() - t0) * 1000, 2)
    result["question"] = normalized_question
    logger.info(
        "Ask response: mode=%s confidence=%.3f response_time_ms=%s",
        result.get("mode", "unknown"),
        float(result.get("confidence", 0.0) or 0.0),
        elapsed,
    )
    products = [ProductSummary(**p) for p in result.get("products", []) or []]
    return AnswerResponse(
        question=result["question"],
        answer=result["answer"],
        confidence=result["confidence"],
        mode=result["mode"],
        sources=[SourceRef(**s) for s in result.get("sources", [])],
        response_time_ms=elapsed,
        products=products,
        faithfulness_score=result.get("faithfulness_score"),
    )


@app.post("/search", response_model=SearchResponse, tags=["Retrieval"])
@limiter.limit("60/minute")
async def semantic_search(
    request: Request,
    body: SearchRequest = Body(...),
    _auth: None = Depends(require_read_api_key),
):
    """
    **Semantic product search.**

    Returns the most relevant product chunks from the Noon.com knowledge base
    for the given query, without generating an answer. Useful for debugging
    retrieval quality or building custom front-ends.
    """
    engine = get_engine()
    try:
        results = engine.retriever.search(body.query, top_k=body.top_k or 5, domain=body.domain)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    chunk_results = [
        ChunkResult(
            chunk_id=r["chunk_id"],
            text=r["text"],
            section=r.get("section", ""),
            title=r.get("title", ""),
            source_url=r.get("source_url", ""),
            score=round(r.get("combined_score", r.get("score", 0.0)), 4),
        )
        for r in results
    ]
    return SearchResponse(query=body.query, results=chunk_results, total_found=len(chunk_results))


@app.post("/scrape", tags=["Data"], dependencies=[Depends(require_admin_api_key)])
@limiter.limit("5/minute")
async def trigger_scrape(request: Request, body: ScrapeRequest = Body(...)):
    """
    Trigger scrape/reindex.

    - `async_job=false` (default): run synchronously in-request.
    - `async_job=true`: queue background job and return `job_id`.
    """
    if body.async_job:
        if _scrape_queue is None:
            raise HTTPException(status_code=503, detail="Scrape queue is not ready.")
        job_id = uuid4().hex
        request_payload = body.model_dump()
        job_record = {
            "job_id": job_id,
            "status": "queued",
            "created_at": _utc_now_iso(),
            "started_at": None,
            "completed_at": None,
            "request": request_payload,
            "result": None,
            "error": None,
        }
        _scrape_jobs[job_id] = job_record
        _scrape_queue.put_nowait((job_id, request_payload))
        _trim_scrape_jobs()
        return {"status": "queued", "job_id": job_id}

    try:
        result = await asyncio.to_thread(_execute_scrape_pipeline, body.model_dump())
        return result
    except Exception as exc:
        logger.exception("Synchronous scrape failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get(
    "/scrape/jobs/{job_id}",
    response_model=ScrapeJobStatus,
    tags=["Data"],
    dependencies=[Depends(require_admin_api_key)],
)
async def scrape_job_status(job_id: str):
    job = _scrape_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return ScrapeJobStatus(**job)


@app.get("/scrape/jobs", tags=["Data"], dependencies=[Depends(require_admin_api_key)])
async def list_scrape_jobs(limit: int = Query(default=20, ge=1, le=200)):
    jobs = sorted(_scrape_jobs.values(), key=lambda j: j["created_at"], reverse=True)[:limit]
    return {"jobs": jobs, "count": len(jobs)}


@app.get("/chunks", tags=["Data"], dependencies=[Depends(require_admin_api_key)])
async def list_chunks(
    section: Optional[str] = Query(default=None, description="Filter by section name"),
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    """
    **Browse indexed product chunks.**

    Lists the text chunks currently stored in the knowledge base.
    Optionally filter by category (e.g. `electronics`, `fashion`).
    """
    filtered = _chunks
    if section:
        filtered = [c for c in _chunks if c.get("section", "").lower() == section.lower()]

    total = len(filtered)
    page = filtered[offset: offset + limit]
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "data": page,
    }


@app.get("/sections", tags=["Data"])
async def list_sections(_auth: None = Depends(require_read_api_key)):
    """Returns all unique product categories in the knowledge base."""
    sections = sorted({c.get("section", "Unknown") for c in _chunks})
    return {"sections": sections, "count": len(sections)}


@app.get("/categories", tags=["Products"])
async def list_categories(_auth: None = Depends(require_read_api_key)):
    """Returns all unique product categories with product counts."""
    from collections import Counter
    cats = Counter(c.get("metadata", {}).get("domain", c.get("section", "Unknown")) for c in _chunks)
    return {
        "categories": [{"name": k, "count": v} for k, v in sorted(cats.items())],
        "total_categories": len(cats),
    }


@app.post("/products/search", response_model=ProductSearchResponse, tags=["Products"])
@limiter.limit("60/minute")
async def semantic_product_search(
    request: Request,
    body: ProductSearchRequest = Body(...),
    _auth: None = Depends(require_read_api_key),
):
    """
    **Semantic product search over scraped Noon.com products.**

    Uses the same HybridRetriever (FAISS + BM25) that powers /ask to find the most
    relevant product pages, then applies optional brand and price filters.
    """
    engine = get_engine()
    try:
        raw_results = engine.retriever.search(
            body.query,
            top_k=body.top_k or 20,
            domain=body.category,
        )
    except Exception as exc:
        logger.exception(f"Product search error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))

    products: List[ProductSummary] = []
    seen_ids = set()

    for c in raw_results:
        meta = c.get("metadata", {}) or {}
        raw_price = meta.get("price")
        price_val: Optional[float] = None
        if raw_price is not None:
            try:
                price_val = float(str(raw_price).replace(",", ""))
            except (ValueError, TypeError):
                price_val = None

        # Brand filter
        if body.brand:
            brand_blob = (meta.get("brand") or c.get("title", "")).lower()
            if body.brand.lower() not in brand_blob:
                continue

        # Price filters
        if body.min_price is not None or body.max_price is not None:
            if price_val is None:
                continue
            if body.min_price is not None and price_val < body.min_price:
                continue
            if body.max_price is not None and price_val > body.max_price:
                continue

        pid = c.get("chunk_id") or c.get("source_url")
        if not pid or pid in seen_ids:
            continue
        seen_ids.add(pid)

        products.append(
            ProductSummary(
                id=pid,
                title=c.get("title", ""),
                brand=meta.get("brand", ""),
                price=price_val,
                price_raw=str(raw_price) if raw_price is not None else None,
                category=c.get("section", "") or meta.get("domain", ""),
                url=c.get("source_url", ""),
                text=c.get("text", "")[:400],
                image_url=meta.get("image_url") or meta.get("image") or c.get("image_url"),
            )
        )

        if len(products) >= (body.top_k or 20):
            break

    return ProductSearchResponse(
        query=body.query,
        products=products,
        total_found=len(products),
    )


@app.get("/products", tags=["Products"])
async def list_products(
    category: Optional[str] = Query(default=None, description="Filter by category (e.g. 'electronics', 'fashion')"),
    brand: Optional[str] = Query(default=None, description="Filter by brand (e.g. 'Apple', 'Samsung')"),
    min_price: Optional[float] = Query(default=None, ge=0, description="Minimum price in EGP"),
    max_price: Optional[float] = Query(default=None, ge=0, description="Maximum price in EGP"),
    q: Optional[str] = Query(default=None, description="Search query to filter product names"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    _auth: None = Depends(require_read_api_key),
):
    """
    **Browse scraped products** with optional filters.

    Supports filtering by category, brand, price range, and keyword search.
    """
    filtered = _chunks

    if category:
        filtered = [c for c in filtered if category.lower() in c.get("section", "").lower()
                     or category.lower() in c.get("metadata", {}).get("domain", "").lower()]

    if brand:
        filtered = [c for c in filtered if brand.lower() in c.get("metadata", {}).get("brand", "").lower()
                     or brand.lower() in c.get("text", "").lower()]

    if min_price is not None or max_price is not None:
        price_filtered = []
        for c in filtered:
            try:
                p = float(c.get("metadata", {}).get("price", "0").replace(",", ""))
                if min_price is not None and p < min_price:
                    continue
                if max_price is not None and p > max_price:
                    continue
                price_filtered.append(c)
            except (ValueError, TypeError):
                continue
        filtered = price_filtered

    if q:
        filtered = [c for c in filtered if q.lower() in c.get("text", "").lower()
                     or q.lower() in c.get("title", "").lower()]

    total = len(filtered)
    page = filtered[offset: offset + limit]

    # Extract clean product info for each result
    products = []
    for c in page:
        meta = c.get("metadata", {})
        products.append({
            "id": c.get("chunk_id", ""),
            "title": c.get("title", ""),
            "brand": meta.get("brand", ""),
            "price": meta.get("price", ""),
            "category": c.get("section", ""),
            "url": c.get("source_url", ""),
            "text": c.get("text", "")[:300],
            "image_url": meta.get("image_url") or meta.get("image") or c.get("image_url"),
        })

    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "products": products,
    }


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# CLI runner
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("ENV", "prod").lower() in {"dev", "development", "local"},
    )
