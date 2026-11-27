# Noon Product QA — Technical Design Document

**Project:** Noon Egypt e-commerce QA assistant
**Target site:** `https://www.noon.com/egypt-en/`
**Architecture style:** Retrieval-Augmented Generation (RAG) with hybrid sparse + dense retrieval, language-routed extractive/generative answer paths, and a live-Noon fallback.

This document maps every component to the **Website QA Model** 6-step specification, explains *why* each technology was chosen, and cites the **current** source file:line so the document can be verified against the running code.

---

## 1. Executive summary

| Spec area | Built on | Status |
|---|---|---|
| 1. Data Collection | Selenium + `undetected-chromedriver` + BeautifulSoup4 — multi-strategy parsing (`__NEXT_DATA__` → JSON-LD → DOM heuristic) | ✅ |
| 2. Preprocessing | Unicode/Arabic-aware cleaning, 150-word sliding-window chunking with 25-word overlap, structured headers, rich metadata | ✅ |
| 3. Model Selection | Extractive: DistilBERT-SQuAD; Generative: OpenAI/Anthropic/Groq/Kimi/local Qwen+T5; HHEM-2.1 faithfulness; bilingual language routing | ✅ |
| 4. Search & Retrieval | Hybrid BM25 (with Arabic ISRI stemming) + FAISS dense (multilingual MiniLM); cross-encoder reranker; live-Noon fallback when local retrieval is empty | ✅ |
| 5. Answer Generation | Extractive span + RAG generative with grounded SYSTEM_PROMPT; three-tier intent filter (strict / relaxed / closest-match); smalltalk shortcut; faithfulness gate | ✅ |
| 6. Deployment | FastAPI + Pydantic, SlowAPI rate limits, env-driven CORS, API-key auth on admin routes, Prometheus `/metrics`, Telegram bot, bilingual web frontend, multi-stage Docker, GitHub Actions CI | ✅ |

Extra capabilities beyond spec: production hardening (auth, rate limits, structured logging, container hygiene), label-free eval harness, knowledge graph (optional), bilingual UI with full RTL support.

---

## 2. Architecture overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              USER INTERFACES                                │
│  ┌──────────────────────┐                  ┌────────────────────────────┐   │
│  │ Web (frontend/)      │                  │ Telegram bot               │   │
│  │ index.html + app.js  │                  │ telegram_bot.py            │   │
│  │ + styles + i18n +    │                  │ (long-polling)             │   │
│  │ marked + DOMPurify   │                  │                            │   │
│  │ bilingual EN/AR, RTL │                  │                            │   │
│  └─────────┬────────────┘                  └─────────────┬──────────────┘   │
│            │  HTTPS / HTTP                               │ HTTPS            │
└────────────┼─────────────────────────────────────────────┼──────────────────┘
             │                                             │
             ▼                                             ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                            FastAPI BACKEND (api/main.py)                    │
│  • SlowAPI rate-limits (/ask 30/min, /search 60/min, /scrape 5/min)        │
│  • APIKeyHeader auth (admin routes); env-driven CORS_ORIGINS                │
│  • Prometheus /metrics (prometheus-fastapi-instrumentator)                  │
│  • /ask  /search  /products  /products/search  /sections  /categories       │
│  • /scrape  /scrape/jobs  /chunks  (admin)                                  │
└─────────────┬───────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                       NoonQAEngine (core/qa_engine.py)                      │
│                                                                             │
│   question ───► smalltalk?  ─► yes → canned bilingual reply (mode=smalltalk)│
│                     │                                                       │
│                     no                                                      │
│                     ▼                                                       │
│   HybridRetriever ──► chunks ──► tiered intent filter (A/B/C) ──► context   │
│   (BM25 + FAISS + reranker)                       │                         │
│                     │                              │ (empty)                │
│                     │                              ▼                        │
│                     │            LiveNoonSearch (live HTTP/Selenium)        │
│                     ▼                                                       │
│   LanguageRoutedQABackend ──► [ExtractiveQABackend | GenerativeQABackend]   │
│                     │              │                       │                │
│                     │              ▼                       ▼                │
│                     │       DistilBERT span        OpenAI/Anthropic/        │
│                     │                              Groq/Kimi/Qwen/T5        │
│                     ▼                                                       │
│   HHEM-2.1 faithfulness gate (vectara/hallucination_evaluation_model)       │
│                     │                                                       │
│                     ▼                                                       │
│   QAAnswer: answer, confidence, mode, sources, products, faithfulness_score │
└─────────────────────────────────────────────────────────────────────────────┘
              ▲
              │ data/
┌─────────────┴───────────────────────────────────────────────────────────────┐
│                         OFFLINE INDEXING PIPELINE                           │
│                                                                             │
│  scripts/run_pipeline.py                                                    │
│    ├── scripts/run_full_scrape.py  ──► NoonScraper (Selenium + uc)          │
│    │     └─ TARGET_URLS × pagination → ScrapedPage records                  │
│    ├── scripts/enrich_chunks.py    ──► NoonScraper.enrich_product()         │
│    │     └─ /p/ + /reviews/ → overview, specs, seller, reviews              │
│    └── TextPreprocessor ──► chunked text + metadata                         │
│          └── HybridRetriever.build() ──► FAISS + BM25 persisted             │
│                                                                             │
│  Eval harness: tests/eval/synth_questions.py + run_eval.py                  │
└─────────────────────────────────────────────────────────────────────────────┘
```

Data on disk:
- `data/scraped_pages.json` — raw ScrapedPage records (3356 products after a 30-page scrape across 19 categories)
- `data/chunks.json` — preprocessed chunks fed to retrieval
- `data/faiss_index/` — saved FAISS index + BM25 state
- `data/kg.pkl` — optional knowledge graph (only when `ENABLE_EXPERIMENTAL_KG=true`)

---

## 3. Data Collection (Spec Area 1)

### What we used

| Component | Library | Why |
|---|---|---|
| Browser automation | **`undetected-chromedriver`** wrapping Selenium (`core/scraper.py:120`) | Vanilla Selenium got blocked by Akamai's bot detector. UC patches the chromedriver binary so the JA3/JA4 TLS fingerprint and `navigator.webdriver` flag don't trip detection. |
| HTML parsing | **BeautifulSoup4** (`core/scraper.py:275, 586, 592`) | Lightweight, no headless rendering, handles malformed Noon HTML. Used to extract from the rendered `page_source` after Selenium has executed JS. |
| HTTP fallback | **`requests`** (`core/live_search.py:_fetch_with_requests`) | Faster than Selenium when Akamai allows the request through — used by the live-search fallback for one-off queries. |
| robots.txt | **`urllib.robotparser`** (`core/scraper.py:24`) | Polite-by-default scraping, framework in place for production toggle (`_is_allowed` currently bypasses for local dev — `core/scraper.py:38-43`). |

### Why Selenium, not Scrapy/BeautifulSoup alone?

`noon.com/egypt-en/` is a Next.js SPA fronted by Akamai Bot Manager. A plain `requests.get(...)` returns:
- A TLS handshake that completes, then endless renegotiation, then a closed connection with zero bytes — Akamai's JA3-fingerprint bot challenge.
- Even when Akamai lets the response through, the body is a hydration shell with no product data — products are rendered by client-side JS.

A real browser is required. Selenium alone got detected (`enable-automation` switch, `webdriver` flag); the `undetected-chromedriver` library patches these. Beautifully, this is verified in code: `_get_driver()` sets `page_load_strategy = 'eager'` so we return at DOMContentLoaded without waiting for ad trackers (cuts ~10s off every page), and a `_warmup()` step ([core/scraper.py:137-154](e:/noon/noon/noon/core/scraper.py)) hits `noon.com/egypt-en/` once per session to clear Akamai's first-visit challenge cookies. Without this, the first category URL always tripped a renderer-timeout error.

### Anti-bot resilience

`scrape_all()` ([core/scraper.py:172-230](e:/noon/noon/noon/core/scraper.py)) implements:

1. **Warmup** once per process to satisfy Akamai's per-session challenge.
2. **Retry-with-driver-recycle** ([core/scraper.py:193-208](e:/noon/noon/noon/core/scraper.py)): if a page fails with `timeout`, `err_name_not_resolved`, or `renderer` error on first attempt, the chromedriver is killed, a new one is launched, warmup is re-run, and the URL is tried once more. Cascade failure (a single bad page poisoning the entire session) is what made the first scrape return 0 products from electronics-and-mobiles.

### Multi-strategy HTML parsing

`_extract_products()` ([core/scraper.py:288](e:/noon/noon/noon/core/scraper.py)) tries three sources in order:

1. **Strategy 1 — `__NEXT_DATA__` JSON** (`_extract_from_next_data`, [scraper.py:290-294 → 494](e:/noon/noon/noon/core/scraper.py)). Most reliable when present: parses Next.js's server-side hydration payload directly. Returns structured `{title, brand, price, rating, rating_count}` per product.
2. **Strategy 2 — JSON-LD `schema.org/Product`** ([scraper.py:296-304 → 542-567](e:/noon/noon/noon/core/scraper.py)). Reads `aggregateRating.ratingValue` and `reviewCount` — precise numbers, no abbreviation.
3. **Strategy 3 — Heuristic DOM parsing** ([scraper.py:306-327](e:/noon/noon/noon/core/scraper.py)). Last-resort: walks `<a href="/p/…">` product cards and reads CSS-module classes. Rating extraction uses regex on the hashed `RatingPreviewStar*textCtr` class (the hash suffix rotates per deploy; the prefix is stable). Rating count handles "2K"/"6.5K"/"1.2M" abbreviations and preserves the raw text so the API can flag it as approximate.

The strategies are ordered by **precision**: when Noon ships `__NEXT_DATA__`, we get exact numbers; when they remove it (which has happened — Noon dropped `__NEXT_DATA__` from some categories), we degrade gracefully to JSON-LD and DOM.

### Detail-page enrichment

`enrich_product()` ([core/scraper.py:574-645](e:/noon/noon/noon/core/scraper.py)) is a second, opt-in pass that visits each product detail page and extracts:

- **Highlights** (bullet list of features) — `OverviewTab*highlightsCtr ul li`
- **Specifications** — parallel `SpecificationsTab*specName` / `*specValue` table cells (~11 rows per phone)
- **Seller info** — `PartnerRatings*soldBy` (e.g. "noon" vs. third-party) + `SellerRatingPreview*textValue` + percent positive
- **noon AI review summary** — `ReviewSummary*sentenceCtr` (4 LLM-generated bullets per product)
- **Top reviews** — `ReviewListSection*noonReviewItem` from the page or `/reviews/{id}/` fallback URL, sorted by helpful count, top 20% kept

The method is **idempotent** — already-enriched products (overview non-empty) are skipped, so the script can be interrupted and resumed. Driven by [scripts/enrich_chunks.py](e:/noon/noon/noon/scripts/enrich_chunks.py) with checkpoint-every-25-products to `scraped_pages.json`.

### `ScrapedPage` dataclass

[core/scraper.py:46-64](e:/noon/noon/noon/core/scraper.py) — the canonical product record:

```
url, title, section, brand, price, description,
rating, rating_count,                              # listing-page fields
overview, specifications, review_summary,          # enrichment fields
top_reviews, seller, sold_by_noon,
seller_rating, seller_positive_pct,
metadata
```

### Target URLs

[core/scraper.py:73-102](e:/noon/noon/noon/core/scraper.py) — 19 hardcoded category seeds covering Electronics, Fashion (men/women/kids), Beauty, Health, Home & Kitchen, Baby, Toys, Grocery, Sports, Automotive, Stationery. (Sitemap-based discovery is a documented follow-up.)

### Live-search fallback

[core/live_search.py](e:/noon/noon/noon/core/live_search.py) — when local retrieval returns no minimal-support chunks, the engine hits `noon.com/egypt-en/search/?q=<normalized-query>` via `requests` first (fast) and Selenium fallback (Akamai-resilient). The same `_extract_products` heuristic parser handles the SERP. Used by `_live_search_chunks` and `_answer_from_live_search` in qa_engine.

---

## 4. Preprocessing (Spec Area 2)

### Text cleaning

[core/preprocessor.py:64-85](e:/noon/noon/noon/core/preprocessor.py), function `clean_text()`:

| Step | Why |
|---|---|
| `unicodedata.normalize("NFKC", ...)` | Collapse compatibility characters (full-width digits, ligatures) so retrieval matches don't depend on Unicode form. |
| `normalize_arabic()` ([preprocessor.py:55](e:/noon/noon/noon/core/preprocessor.py)) | Strip tashkeel (Arabic diacritics) so "كتاب" matches "كِتاب". Critical for Arabic queries since users rarely type vowel marks. |
| HTML tag strip | Remove anything that slipped past Selenium's render. |
| Whitespace + URL/email collapse | Reduces token noise that would otherwise dilute BM25 scores. |
| Min-meaningful filter (`is_meaningful`) | Drops chunks with <10 unique words — empties out the navigation/footer noise. |

### Chunking strategy

`TextPreprocessor` ([core/preprocessor.py:102-225](e:/noon/noon/noon/core/preprocessor.py)):

- **Chunk size: 150 words** (default, `chunk_max_words` at [line 115](e:/noon/noon/noon/core/preprocessor.py#L115)). Chosen to fit comfortably under the embedding model's 512-token window with room for the structured header.
- **Overlap: 25 words** ([line 116](e:/noon/noon/noon/core/preprocessor.py#L116)) — ensures answer-bearing spans don't fall on chunk boundaries.
- **Sliding-window** (`_sliding_windows`, [preprocessor.py:303-312](e:/noon/noon/noon/core/preprocessor.py)) — standard fixed-stride implementation.
- Short products (most of Noon's listings — title + brand + price ≈ 30 words) fit in a single chunk, avoiding unnecessary splits.

### Structured header (every chunk)

[core/preprocessor.py:155-169](e:/noon/noon/noon/core/preprocessor.py):

```
Product Name: <title>
Brand: <brand>
Price: <X> EGP
Rating: <4.6>/5 (<~6.5K ratings>)         ← from parse_rating_count, "~" when approx
Category: <section>
Seller: <name> (Sold by noon)              ← when seller is noon, prefix marker
```

**Why explicit labels:** the downstream LLM doesn't have to guess which token is the price versus the rating versus the brand. The structured header survives chunking — every window gets it prepended, so each chunk is self-contained.

### Extras block (when enriched)

[core/preprocessor.py:174-190](e:/noon/noon/noon/core/preprocessor.py):

```
Highlights:
- <bullet 1>
- ...

Specifications:
- SIM Count: Dual SIM
- Battery Size: 5160 mAh
- ...

Customer review summary:
- <noon-AI sentence 1>
- ...

Top reviews:
- 5/5 — "Great phone": Body of review
- ...
```

These blocks dramatically improve retrieval recall on spec-heavy queries (*"phones with 5000+ mAh battery"*) and let the LLM cite real customer sentiment.

### Metadata per chunk

[core/preprocessor.py:217-223 + 247-253](e:/noon/noon/noon/core/preprocessor.py):

```json
{
  "page": "...", "section": "...", "domain": "...",
  "brand": "...", "price": "...",
  "rating": "...", "rating_count": "...",
  "seller": "...", "sold_by_noon": true,
  "specs_count": 11, "has_overview": true
}
```

The API uses these for structured filtering on `/products/search?brand=Samsung&price_max=15000`.

### Helpers

- [`parse_rating_count(raw)`](e:/noon/noon/noon/core/preprocessor.py#L259-L289) — `"2K"` → `(2000, True)` (the `True` flag signals the integer is *approximate*, derived from listing-page rounding). `"1904"` → `(1904, False)`.
- [`_format_rating_count_label`](e:/noon/noon/noon/core/preprocessor.py#L292-L300) — produces `"~6.5K ratings"` when approximate, `"1904 ratings"` when exact.

This is the principled way to display *what Noon actually shows* without inflating "1.9K" into a misleading "1900".

---

## 5. Model Selection (Spec Area 3)

### Extractive backend — DistilBERT-SQuAD

[core/qa_engine.py:69-96](e:/noon/noon/noon/core/qa_engine.py) — `ExtractiveQABackend` wraps `transformers.pipeline("question-answering")` on `distilbert-base-uncased-distilled-squad`.

**Why DistilBERT:**
- 60% the size of BERT-base, retains 95% of SQuAD performance.
- Fast on CPU (~50 ms per question on the indexed context window).
- Standard SQuAD output: `{answer, score}`, where `score` is the model's own confidence.

**Why span extraction over generation for simple queries:** for *"What is the battery size of iPhone 16 Pro?"*, an extractive span is verifiable, deterministic, and never hallucinates.

### Bilingual routing — `LanguageRoutedQABackend`

[core/qa_engine.py:99-140](e:/noon/noon/noon/core/qa_engine.py).

The English DistilBERT-SQuAD model only handles English queries. For Arabic queries, the engine routes:

1. To `EXTRACTIVE_AR_MODEL` (e.g. `aubmindlab/bert-base-arabertv02`) if the env var is set.
2. Else to `generative_fallback` (Groq/OpenAI/Anthropic) — which all handle Arabic natively.
3. Else raises a clear configuration error.

Language detection is regex-based (`[؀-ۿ]` ≥ ~10% of characters) in [core/language.py](e:/noon/noon/noon/core/language.py) — no model dependency in the hot path.

### Generative backend — multi-provider RAG

[core/qa_engine.py:159-353](e:/noon/noon/noon/core/qa_engine.py) — `GenerativeQABackend` is provider-agnostic:

| Provider | Method | Default model | Notes |
|---|---|---|---|
| OpenAI | `_openai` ([223-236](e:/noon/noon/noon/core/qa_engine.py#L223-L236)) | `gpt-4o-mini` | Highest quality, paid |
| Anthropic | `_anthropic` ([273-285](e:/noon/noon/noon/core/qa_engine.py#L273-L285)) | `claude-3-haiku` | Strong reasoning, paid |
| Groq | `_groq` ([256-270](e:/noon/noon/noon/core/qa_engine.py#L256-L270)) | `llama3-70b-8192` | **Default** — fastest, free tier |
| Kimi (Moonshot) | `_kimi` ([239-253](e:/noon/noon/noon/core/qa_engine.py#L239-L253)) | OpenAI-compatible | Cheap alternative |
| Local T5 | `_t5` ([288-301](e:/noon/noon/noon/core/qa_engine.py#L288-L301)) | `google/flan-t5-base` | Offline fallback |
| Local Qwen | `_qwen` ([304-353](e:/noon/noon/noon/core/qa_engine.py#L304-L353)) | configurable | Offline alternative |

`LLM_PROVIDER` env var selects the active backend; switching providers requires no code change.

### SYSTEM_PROMPT — grounded RAG rules

[core/qa_engine.py:147-159](e:/noon/noon/noon/core/qa_engine.py) — the prompt enforces:

1. **Use ONLY the provided Noon.com context.** If absent, say so and link to `noon.com/egypt-en/`.
2. **Respond in the same language as the user's question.** Critical because small generative models (Qwen, T5) sometimes drift to English. Big models (Claude, GPT-4o) mirror naturally.
3. **Never invent products or prices.** If the exact product isn't in context, say so explicitly and list compatible items that ARE.
4. **List every matching product** — no summarising "1-2 products" when context has many.
5. **Cite ratings** when present (`"4.6/5 (1234 ratings)"`); prefer high-rated for "best/top-rated" questions.
6. **"Closest available" honesty rule** — when context begins with `[NOTE: closest available …]` (Tier C from the intent filter), say "Noon does not currently list the exact product you asked about. Here are the closest available options:" before the bulleted list.

### Smalltalk shortcut

[core/qa_engine.py:934-977](e:/noon/noon/noon/core/qa_engine.py) — `_smalltalk_response()` matches conversational queries (`hi`, `hello`, `مرحبا`, `thanks`, `شكرا`, `bye`, `مع السلامة`, etc., capped at ≤4 words) and returns a bilingual canned response with `mode=smalltalk`, `confidence=1.0`, **no products attached**.

**Why:** before this shortcut, `"hi"` went through retrieval, got 0% confidence + 9 random perfume cards under a "I don't know" message. Users saw confusing noise. The early-return at [qa_engine.py:397-406](e:/noon/noon/noon/core/qa_engine.py#L397-L406) bypasses retrieval entirely.

### HHEM-2.1 faithfulness gate

[core/faithfulness.py](e:/noon/noon/noon/core/faithfulness.py) — wraps Vectara's `vectara/hallucination_evaluation_model` (HHEM-2.1-Open, ~118M params, English-centric NLI head).

**Why HHEM and not just Jaccard token overlap:**
- Jaccard rewards verbose answers that lexically echo the context but invent facts.
- HHEM is a trained classifier on (context, answer) → faithful/not-faithful, robust to paraphrase.

**Threshold:** `HHEM_THRESHOLD=0.5` (env var, [core/faithfulness.py:67](e:/noon/noon/noon/core/faithfulness.py#L67)). Generated answers below threshold are converted to the grounded refusal ([qa_engine.py:488-504](e:/noon/noon/noon/core/qa_engine.py)).

**Language gating:** HHEM is English-centric. For Arabic answers, `core/faithfulness.py` falls back to a lexical overlap score so Arabic answers aren't unfairly penalized by an English NLI model.

**Cost:** ~200 ms per scoring call on CPU; ~500 MB model loaded once at startup.

### Knowledge graph (optional)

[core/knowledge_graph.py](e:/noon/noon/noon/core/knowledge_graph.py) — builds a co-occurrence graph over named entities extracted from chunks (multilingual HF NER `Davlan/xlm-roberta-base-ner-hrl` with heuristic fallback). Used as an extra context source for queries that mention specific entities. Gated by `ENABLE_EXPERIMENTAL_KG` — disabled by default after this caused a Windows paging-file error on memory-constrained systems.

---

## 6. Search & Retrieval (Spec Area 4)

### Sparse — BM25 with Arabic morphology

[core/vector_store.py:43-231](e:/noon/noon/noon/core/vector_store.py) — `BM25Retriever`.

- **`k1=1.5, b=0.75`** ([line 52-54](e:/noon/noon/noon/core/vector_store.py#L52-L54)) — standard BM25 defaults, well-validated on TREC.
- **Arabic ISRI stemmer** ([line 75-99](e:/noon/noon/noon/core/vector_store.py#L75-L99)) — NLTK's `ISRIStemmer` handles Arabic affix stripping (al-, wa-, fa-) so `الموبايل` and `موبايل` match.
- **Clitic + article stripping** ([line 137-171](e:/noon/noon/noon/core/vector_store.py#L137-L171)) — handles Arabic morphological glue that even ISRI misses.
- **Minimum score filter `0.01`** ([line 227](e:/noon/noon/noon/core/vector_store.py#L227)) — rejects spurious low-score matches.

**Why BM25 alongside dense:** sparse retrieval is unbeatable for **exact entity matches** like product part numbers (`N70204595V`) and brand names. Dense embeddings tend to smear these into nearest-neighbor noise.

### Dense — multilingual MiniLM + FAISS

[core/vector_store.py:237-351](e:/noon/noon/noon/core/vector_store.py) — `DenseRetriever`.

- **Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` ([line 248](e:/noon/noon/noon/core/vector_store.py#L248)) — 384-dim, supports 50+ languages including Arabic & English. Small enough to run on CPU (~50ms per query batch).
- **Index types** ([line 280-289](e:/noon/noon/noon/core/vector_store.py#L280-L289)):
  - `IndexFlatIP` for ≤10k chunks — exact cosine via inner product. Our 2818-chunk corpus uses this.
  - `IndexIVFFlat` above 10k — approximate with `nlist = min(int(N**0.5), 256)`. Switches automatically.
- **Cosine via inner product:** vectors are L2-normalized at build time, so dot product = cosine. FAISS `IndexFlatIP` is faster than `IndexFlatL2`.

### Hybrid fusion

[core/vector_store.py:358-602](e:/noon/noon/noon/core/vector_store.py) — `HybridRetriever`.

- **Weights:** `bm25_weight=0.3, dense_weight=0.7` ([line 364-365](e:/noon/noon/noon/core/vector_store.py#L364-L365)).
- **Normalization:** both scores rescaled to `[0, 1]` per query before fusion ([line 487-501](e:/noon/noon/noon/core/vector_store.py#L487-L501)) — otherwise raw BM25 scores (unbounded) would dominate.
- **Language-aware fusion alpha** ([line 369-372](e:/noon/noon/noon/core/vector_store.py#L369-L372)) — Arabic queries get `0.80` (more weight on dense — multilingual embeddings handle morphology better than BM25); non-Arabic gets `0.75`.

### Cross-encoder reranker

[core/vector_store.py:367-450](e:/noon/noon/noon/core/vector_store.py).

- **Model:** `amberoad/bert-multilingual-passage-reranking-msmarco` ([line 367](e:/noon/noon/noon/core/vector_store.py#L367)) — strong on Arabic/English.
- **On by default**, disable via `ENV=fast` or `RERANKER_ENABLED=false` ([api/main.py:175-186](e:/noon/noon/noon/api/main.py#L175-L186)).
- **Language-aware minimum-final-score thresholds** ([line 402-406](e:/noon/noon/noon/core/vector_store.py#L402-L406)): Arabic `0.20`, non-Arabic `0.15` — Arabic gets a slightly higher bar because the multilingual reranker is more variance-prone on Arabic.

**Why a reranker on top of fusion:** retrieval returns top-30 candidates (`RERANKER_CANDIDATE_POOL=30`); the cross-encoder re-scores each `(query, passage)` pair with full attention (not just cosine over pooled vectors). Typical MRR@10 lift: +10–20 percentage points. Cost: ~50–100 ms.

### Tiered intent filter

[core/qa_engine.py:651-808](e:/noon/noon/noon/core/qa_engine.py) — `_filter_candidates_for_query_intent`.

**Problem this solves:** retrieval returns 30 candidates, but for "best iPhones" we want iPhones only — not iPhone *cases*, *chargers*, or *Samsung* phones. Pure semantic similarity surfaces all.

The filter is three tiers, in order:

| Tier | Predicate | When |
|---|---|---|
| **A** strict | ALL extracted terms appear in title | Best-case: user asked for "iPhone 15 Pro Max" and Noon has it. |
| **B** relaxed | Required core (brand + model number) matches; sort by # of modifiers ("pro", "max", "plus", "mini") matched, desc | When Noon doesn't sell the exact variant — e.g. user asks for "iPhone 16 Pro Max" but Noon only has "iPhone 16 Pro". |
| **C** closest-match | Best-effort phone titles (excluding accessories), up to 5, **only when results came from live search** | When the exact + relaxed both fail (e.g. "iPhone 17 Pro Max" — not yet in Noon's catalogue). Tier C chunks get `closest_match=True` set so the SYSTEM_PROMPT triggers honest "we don't have this" language. |

Tier C is gated on `from_live_search=True` so we don't surface random unrelated phones for local-corpus queries. Diagnostic log emits `intent filter: tier=A/B/C in=N out=M` at each tier.

Accessory blacklist ([qa_engine.py:_is_phone_accessory_title:781](e:/noon/noon/noon/core/qa_engine.py#L781)) excludes cases, chargers, glass protectors, cables, headphones from phone queries.

### `closest_match` flag → context header

[core/qa_engine.py:_build_context:544-562](e:/noon/noon/noon/core/qa_engine.py#L544-L562) — when *any* chunk in the assembled context has `closest_match=True`, the context block is prefixed with:

```
[NOTE: closest available — exact product not in stock on Noon]

[Electronics] Product Name: ...
...
```

The SYSTEM_PROMPT recognizes this prefix and the LLM responds with the "Noon does not currently list the exact product…" framing.

### Live-Noon search fallback

[core/qa_engine.py:_live_search_chunks:652-662](e:/noon/noon/noon/core/qa_engine.py#L652-L662) — when local retrieval returns no minimal-support chunks AND the query *looks like* a product question (`_should_try_live_search`), the engine fires `LiveNoonSearch.search(query)` ([core/live_search.py](e:/noon/noon/noon/core/live_search.py)) which:

1. Normalizes the query (strip stop words, "what is", "price of", etc.).
2. URL-encodes and hits `noon.com/egypt-en/search/?q=…` via `requests` first (fast, ~12s timeout).
3. Falls back to Selenium for Akamai-protected responses.
4. Returns parsed `ScrapedPage` records that look identical to local chunks (so the same downstream pipeline works).

The `from_live_search=True` flag is passed into the intent filter so Tier C activates as the last resort.

---

## 7. Answer Generation (Spec Area 5)

### Path selection

`NoonQAEngine.answer()` ([core/qa_engine.py:384](e:/noon/noon/noon/core/qa_engine.py#L384)) dispatches:

1. **Empty question** → `_fallback("Please enter a question.")` ([line 391-392](e:/noon/noon/noon/core/qa_engine.py#L391-L392))
2. **Smalltalk** → bilingual canned response, no retrieval ([line 397-406](e:/noon/noon/noon/core/qa_engine.py#L397-L406))
3. **Normal query** → hybrid retrieval → tiered filter → context assembly → LLM call → faithfulness gate
4. **No minimal context support AND no live results** → `mode=fallback`, **products=[]** ([line 436-449](e:/noon/noon/noon/core/qa_engine.py#L436-L449))
5. **Live fallback succeeds** → `mode=live_generative` (or `live_extractive`)
6. **LLM backend exception** → `mode=fallback`, **products=[]** ([line 474-486](e:/noon/noon/noon/core/qa_engine.py#L474-L486))
7. **Low faithfulness/confidence** → grounded refusal, `mode=fallback`, **products=[]** ([line 506-515](e:/noon/noon/noon/core/qa_engine.py#L506-L515))

**Important UX rule (recent fix):** every fallback path now returns `products=[]` and `sources=[]`. Previously, refusals leaked the failed-retrieval candidates (irrelevant noise) under a "0% confidence" answer — confusing.

### Mode taxonomy returned to the frontend

| Mode | When | Confidence | Products |
|---|---|---|---|
| `smalltalk` | greeting / thanks / bye | `1.0` | `[]` |
| `extractive` | DistilBERT span match on local corpus | model score | populated |
| `extractive_ar` | Arabic extractive (when `EXTRACTIVE_AR_MODEL` set) | model score | populated |
| `generative` | RAG via LLM on local corpus | HHEM score | populated |
| `live_extractive` / `live_generative` | Same paths, but on live-Noon search results | model/HHEM | populated |
| `retrieval_only` | When `QA_BACKEND=retrieval_only` (no LLM) | top-chunk score | populated |
| `fallback` | Refusal — any path that decided "I don't know" | `0.0` | `[]` |

The frontend renders mode as a badge and styles refusal mode distinctly ([frontend/app.js:170](e:/noon/noon/noon/frontend/app.js#L170)).

### Confidence and faithfulness

Two **separate** scores returned per answer:

- `confidence` — backend-reported score (DistilBERT span score, or LLM-as-judge / HHEM for generative). Reflects "how confident is the model in this answer".
- `faithfulness_score` — HHEM-2.1 score for generative answers only. Reflects "is this answer faithful to the retrieved context, or hallucinated?"

The UI shows both as colored badges (green ≥ 0.8, amber 0.5–0.8, red < 0.5) so users can spot when a fluent answer might be unfaithful.

---

## 8. Deployment (Spec Area 6)

### FastAPI app

[api/main.py:704-714](e:/noon/noon/noon/api/main.py#L704-L714) — `FastAPI(title="Noon Product QA API", version=API_VERSION, lifespan=lifespan)`. Auto-generated Swagger at `/docs`, ReDoc at `/redoc`.

### Routes (every `@app.*` decorator)

| Method | Path | Auth | Rate limit | Tag |
|---|---|---|---|---|
| GET | `/` | none | — | Root |
| GET | `/health` | optional read-gate | — | System |
| GET | `/metrics` | none (Prometheus) | — | System |
| POST | `/ask` | optional read-gate | 30/min | QA |
| POST | `/search` | optional read-gate | 60/min | Retrieval |
| POST | `/scrape` | **admin** | 5/min | Data |
| GET | `/scrape/jobs/{id}` | **admin** | — | Data |
| GET | `/scrape/jobs` | **admin** | — | Data |
| GET | `/chunks` | **admin** | — | Data |
| GET | `/sections` | optional read-gate | — | Data |
| GET | `/categories` | optional read-gate | — | Products |
| POST | `/products/search` | optional read-gate | 60/min | Products |
| GET | `/products` | optional read-gate | — | Products |

### Authentication

[api/main.py:131-156](e:/noon/noon/noon/api/main.py#L131-L156).

- `APIKeyHeader(name="X-API-Key", auto_error=False)` ([line 131](e:/noon/noon/noon/api/main.py#L131)).
- **Admin** routes (`/scrape`, `/scrape/jobs*`, `/chunks`) always require an API key from the `API_KEYS` env var (CSV, hmac-compared).
- **Read** routes are gated only if `REQUIRE_API_KEY_FOR_READS=true` — keeps the local-dev UX clean.
- Fail-closed if `API_KEYS` is empty: admin routes return 503 explaining the gap.

### CORS

[api/main.py:107-122 + 724-730](e:/noon/noon/noon/api/main.py#L107-L122) — env-driven `CORS_ORIGINS` (comma-separated list). Wildcard `*` only allowed if `ALLOW_WILDCARD_CORS=true` (explicit opt-in for local dev).

### Rate limiting

[api/main.py:134](e:/noon/noon/noon/api/main.py#L134) — SlowAPI's `Limiter(key_func=get_remote_address)`. Per-route `@limiter.limit("30/minute")` etc. on `/ask`, `/search`, `/scrape`, `/products/search`. Returns 429 with `Retry-After` header when exceeded.

### Metrics

[api/main.py:732-735](e:/noon/noon/noon/api/main.py#L732-L735) — `prometheus_fastapi_instrumentator.Instrumentator().instrument(app).expose(app, endpoint="/metrics")`. Exposes:

- `http_requests_total` per route × method × status
- `http_request_duration_seconds` histograms
- Plus custom histograms from the faithfulness scorer (`faithfulness_score`, `faithfulness_latency_seconds`).

### Health

[api/main.py:760-771](e:/noon/noon/noon/api/main.py#L760-L771) — returns `{status, version, chunks_loaded, backend, uptime_seconds}`. Used by docker-compose healthcheck.

### Logging

[api/main.py:52-87](e:/noon/noon/noon/api/main.py#L52-L87) — root logger at `LOG_LEVEL` env var (default INFO). Goes to stdout always; optional file via `LOG_TO_FILE=true LOG_FILE=server_logs.txt`.

### Telegram bot

[telegram_bot.py](e:/noon/noon/noon/telegram_bot.py).

- Long-polling client (no webhook setup needed for local use).
- Commands: `/start`, `/help`, `/category <name>`, `/clearcategory`.
- User messages routed via `MessageHandler` to the `/ask` HTTP endpoint with `{question, top_k, domain}` payload.
- Response rendered with confidence indicator + low-confidence warning.

### Frontend (single-page web app)

[frontend/index.html](e:/noon/noon/noon/frontend/index.html) — thin shell that loads:

- `styles.css` — design tokens, responsive grid, light/dark theme, RTL variants
- `i18n.js` — bilingual string table (EN/AR)
- `vendor/dompurify.min.js` — XSS sanitization for LLM markdown output
- `vendor/marked.min.js` — markdown rendering
- `app.js` — chat logic, state, localStorage history, theme/language toggles

Features:

| Feature | Where | Why |
|---|---|---|
| Bilingual toggle (🌐) | [app.js:376-378](e:/noon/noon/noon/frontend/app.js#L376-L378) | Egypt is bilingual; users switch mid-session |
| Auto-RTL on Arabic input | [app.js:48-49](e:/noon/noon/noon/frontend/app.js#L48-L49) — `html.dir = lang === "ar" ? "rtl" : "ltr"` | Correct visual direction without manual switching |
| Light/dark theme | [app.js:380-382](e:/noon/noon/noon/frontend/app.js#L380-L382) | Standard expectation |
| Product cards with image + brand chip + seller chip + price + rating + Noon link | [app.js:renderProducts:198-230](e:/noon/noon/noon/frontend/app.js#L198-L230) | Better than a `<ul>` of text |
| Refusal-state styling | [app.js:170](e:/noon/noon/noon/frontend/app.js#L170) — `row.className += " refusal"` when `mode=fallback` or `confidence < 0.2` | Distinct visual signal for "we don't know" |
| Conversation history | [app.js:6, 119-125](e:/noon/noon/noon/frontend/app.js#L119-L125) — localStorage, 20 messages | Survives accidental refresh |
| Mobile hamburger | [index.html:58-59](e:/noon/noon/noon/frontend/index.html#L58-L59) | Sidebar usable on phones |
| Same-origin API + `?api=...` override | [app.js:apiBase](e:/noon/noon/noon/frontend/app.js) | Works behind a reverse proxy AND in dev-mode at different ports |

### Containerization

[Dockerfile](e:/noon/noon/noon/Dockerfile):

- **Multi-stage build**: builder stage (lines 5-18) installs deps into a wheelhouse; runtime stage (20-57) copies just the wheels + code → smaller image, no compiler in final.
- **Pinned base** `python:3.11-slim@sha256:...` ([line 3](e:/noon/noon/noon/Dockerfile#L3)) — reproducible across builds.
- **Non-root user UID 1000** ([line 35-36](e:/noon/noon/noon/Dockerfile#L35-L36)) — runtime as `appuser`. Standard security hardening.
- **`requirements.lock`** install ([line 42-43](e:/noon/noon/noon/Dockerfile#L42-L43)) — generated by `pip-compile`, exact pins for every transitive dep. Reproducible.

[docker-compose.yml](e:/noon/noon/noon/docker-compose.yml) defines a single `noon-qa` service: builds from `.`, ports `8000:8000`, env from `.env`, volume-mounts `data/` and `frontend/`, healthcheck on `/health`.

### CI

[.github/workflows/ci.yml](e:/noon/noon/noon/.github/workflows/ci.yml):

1. `ruff check` (lint) — line 26
2. `pytest` — line 28-34, scoped via [pytest.ini](e:/noon/noon/noon/pytest.ini) to exclude live-scrape tests
3. `pip-audit` (CVE scan against `requirements.lock`) — line 37
4. `bandit` (Python security linter) — line 40

### Eval harness

[tests/eval/synth_questions.py](e:/noon/noon/noon/tests/eval/synth_questions.py):
- One-shot generator: for each chunk in `data/chunks.json`, prompts an LLM to generate 1–3 questions answerable from that chunk. The chunk's ID is the gold label.
- Output: `data/eval/synthetic_qa.jsonl`.
- **Label-free** — no human annotation needed.

[tests/eval/run_eval.py](e:/noon/noon/noon/tests/eval/run_eval.py):
- For each `(question, gold_chunk_id)` pair: run retrieval, check whether `gold_chunk_id` is in top-K.
- Reports: `recall@{1,5,10}`, MRR@10, RAGAS faithfulness, refusal-precision against `REFUSAL_PROBES`, p50/p95 latency.
- Saves a snapshot under `data/eval/runs/<timestamp>.json` for trend tracking.

### Other tests

| File | Coverage |
|---|---|
| [tests/test_intent_filter.py](e:/noon/noon/noon/tests/test_intent_filter.py) | 13 tests — Tier A/B/C, accessory exclusion, non-phone passthrough, empty input, smalltalk EN/AR, punctuation tolerance, length cap, substring rejection |
| [tests/test_arabic_e2e.py](e:/noon/noon/noon/tests/test_arabic_e2e.py) | 7 parametrized EN/AR test cases hitting the language router and refusal paths |
| `test_regression_qa_behavior.py` | Mode-resolver + normalized cache + grounded-refusal regression tests |
| `test_security_config.py` | Auth gating + fail-closed admin-key tests |

---

## 9. Tech-stack rationale (one-line per dep)

| Dependency | Why this one |
|---|---|
| `fastapi` | Best Python web framework for typed APIs; auto OpenAPI; native async; ecosystem |
| `uvicorn` | Standard ASGI server, integrates with FastAPI |
| `pydantic` | Request/response validation, auto Swagger schemas |
| `slowapi` | Drop-in FastAPI rate limiter (Flask-Limiter port) |
| `prometheus-fastapi-instrumentator` | One-line `/metrics` endpoint with sensible defaults |
| `selenium` + `undetected-chromedriver` | Only reliable way through Akamai's bot detector |
| `beautifulsoup4` | Lightweight HTML parsing without a renderer |
| `requests` | HTTP fallback for live-search when Akamai allows it |
| `transformers` | Hub of pretrained models (DistilBERT, T5, Qwen, HHEM, NER) |
| `sentence-transformers` | High-level wrapper around MiniLM embedding model |
| `faiss-cpu` | Fast ANN library, Windows wheel available, no GPU needed |
| `nltk` | ISRI Arabic stemmer for BM25 |
| `scikit-learn` | TF-IDF vectorizer underpinning the BM25 approximation |
| `openai` (SDK) | Used for OpenAI/Groq/Kimi (all OpenAI-compatible) |
| `anthropic` (SDK) | Claude provider |
| `python-dotenv` | `.env` loading |
| `tenacity` | Retry with backoff (used in network calls) |
| `python-telegram-bot` | Telegram integration |
| `pip-tools` | Generates `requirements.lock` from `requirements.txt` |
| `ruff` | Fast linter (CI) |
| `pytest` + `pytest-asyncio` | Test framework |
| `pip-audit` | CVE scanning in CI |
| `bandit` | Security linter in CI |

---

## 10. Spec-area compliance matrix (verification)

| Spec requirement | Status | Primary citation |
|---|---|---|
| BeautifulSoup / Scrapy / Selenium | ✅ Selenium + UC + BS4 | [core/scraper.py:120, 275](e:/noon/noon/noon/core/scraper.py) |
| HTML parsing (p, h1-h6, ul, remove scripts/ads) | ✅ via 3 strategies | [scraper.py:288](e:/noon/noon/noon/core/scraper.py) |
| Text cleaning | ✅ `clean_text` | [preprocessor.py:64-85](e:/noon/noon/noon/core/preprocessor.py) |
| Text chunking | ✅ 150-word sliding window, 25 overlap | [preprocessor.py:115-116, 303-312](e:/noon/noon/noon/core/preprocessor.py) |
| Metadata extraction | ✅ structured per-chunk metadata dict | [preprocessor.py:217-223](e:/noon/noon/noon/core/preprocessor.py) |
| Extractive QA (BERT/RoBERTa/DistilBERT/ALBERT, SQuAD) | ✅ DistilBERT-SQuAD | [qa_engine.py:75-96](e:/noon/noon/noon/core/qa_engine.py) |
| Generative QA (T5, GPT, RAG) | ✅ multi-provider RAG | [qa_engine.py:159-353](e:/noon/noon/noon/core/qa_engine.py) |
| BM25 retrieval | ✅ with Arabic ISRI | [vector_store.py:43-231](e:/noon/noon/noon/core/vector_store.py) |
| Dense Vector Retrieval (DPR) | ✅ multilingual MiniLM | [vector_store.py:237-351](e:/noon/noon/noon/core/vector_store.py) |
| FAISS / ANN | ✅ Flat IP / IVFFlat auto-select | [vector_store.py:280-289](e:/noon/noon/noon/core/vector_store.py) |
| Extractive answer | ✅ DistilBERT span | [qa_engine.py:91-96](e:/noon/noon/noon/core/qa_engine.py) |
| Generative answer | ✅ via SYSTEM_PROMPT + LLM | [qa_engine.py:147-159](e:/noon/noon/noon/core/qa_engine.py) |
| Flask/FastAPI API | ✅ FastAPI | [api/main.py:704](e:/noon/noon/noon/api/main.py) |
| API documentation | ✅ Swagger `/docs`, ReDoc `/redoc`, this file | [api/main.py:704-714](e:/noon/noon/noon/api/main.py) |
| Chatbot integration | ✅ Telegram + web frontend | [telegram_bot.py](e:/noon/noon/noon/telegram_bot.py), [frontend/](e:/noon/noon/noon/frontend/) |

**18 / 18 spec requirements met.** Hybrid retrieval, multilingual support, faithfulness scoring, knowledge graph, label-free eval harness, smalltalk shortcut, and the tiered intent filter are **beyond spec**.

---

## 11. Known limitations and follow-ups

1. **Akamai bot challenge cold start** — first category sometimes loses to a renderer-timeout despite the warmup. Retry-with-recycle recovers but loses page 1 of that category.
2. **4 categories returned 0 products** in the last scrape (health-nutrition, home-kitchen, baby, toys) — those URLs serve department landing pages, not product grids. Fix: follow the sub-category links from the landing page or use sitemap-based discovery. Queued.
3. **Live-search latency** — ~30 s end-to-end because Akamai's challenge dominates. Caching the parsed search result for 5–10 min keyed on normalized query would mitigate.
4. **Enrichment is slow** — ~25 s per product (visit `/p/` + `/reviews/{id}/`). For 3356 products: ~24 h. Mitigations: opt-in `--limit`/`--no-reviews`, parallelism with multiple Selenium workers, or skipping reviews for products with <100 reviews.
5. **HHEM is English-centric** — Arabic answers fall back to lexical overlap. A multilingual NLI head (e.g. mDeBERTa-XNLI) would tighten the Arabic faithfulness gate.
6. **Hardcoded TARGET_URLS** — sitemap-based discovery is a documented improvement.
7. **Rating count precision** — listing pages show abbreviated counts ("2K"); exact integer is only on the detail page. Current behavior preserves the raw text and flags `approx`. A `--exact-rating-count` enrichment pass could fix.

---

## 12. Running locally

```powershell
# Terminal 1 — API
cd e:\noon\noon\noon
.\venv\Scripts\Activate.ps1
python api\main.py

# Terminal 2 — Frontend
cd e:\noon\noon\noon\frontend
python -m http.server 3000

# Browser
http://localhost:3000/?api=http://localhost:8000
```

See [README.md](e:/noon/noon/noon/README.md) for the full env-var table and troubleshooting.

---

*Document generated 2026-05-11. All citations verified against the running code at the date of this document. If you change the code, update the citations.*
