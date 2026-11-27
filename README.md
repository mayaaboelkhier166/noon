# Noon Product QA System

A bilingual Retrieval-Augmented Generation (RAG) shopping assistant for
[Noon.com Egypt](https://www.noon.com/egypt-en/). It scrapes product pages,
cleans and chunks the text, retrieves with BM25 + FAISS, reranks with a
multilingual cross-encoder, and answers through extractive, generative, or
retrieval-only QA.

## Quick Start

First-time setup on Windows:

```powershell
# From e:\noon\noon\noon
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.lock
Copy-Item .env.example .env
```

Run locally with two terminals:

```powershell
# Terminal 1 - API
.\venv\Scripts\Activate.ps1
python api\main.py
```

```powershell
# Terminal 2 - Frontend
cd frontend
python -m http.server 3000
```

Open:

```text
http://localhost:3000/?api=http://localhost:8000
```

API docs are also available at `http://localhost:8000/docs` and
`http://localhost:8000/redoc`.

## Architecture

```text
User question
  |
  v
HybridRetriever (BM25 sparse + FAISS dense + optional cross-encoder reranker)
  |
  v
Top-K grounded Noon.com context passages
  |
  v
QA backend
  - Language-routed extractive QA
  - Generative QA (Groq / OpenAI / Claude / Kimi / local T5/Qwen)
  - Retrieval-only fallback
  |
  v
JSON response with answer, confidence, faithfulness_score, sources, products
```

## Project Structure

```text
noon_qa/
|-- api/main.py
|-- core/
|   |-- scraper.py
|   |-- preprocessor.py
|   |-- vector_store.py
|   |-- qa_engine.py
|   |-- faithfulness.py
|   |-- language.py
|   `-- knowledge_graph.py
|-- frontend/
|   |-- index.html
|   |-- styles.css
|   |-- app.js
|   |-- i18n.js
|   `-- vendor/
|-- tests/eval/
|-- docs/
|-- data/
|-- requirements.txt
`-- requirements.lock
```

## Endpoints

Admin routes always require `X-API-Key`. Read routes are open by default and can
be gated with `REQUIRE_API_KEY_FOR_READS=true`.

| Method | Path | Auth | Notes |
|---|---|---|---|
| `GET` | `/` | none | API banner and docs links |
| `GET` | `/health` | optional read-gate | Uptime, backend, chunk count |
| `GET` | `/metrics` | none | Prometheus metrics |
| `POST` | `/ask` | optional read-gate | RAG QA in English or Arabic |
| `POST` | `/search` | optional read-gate | Retrieval-only chunk search |
| `POST` | `/products/search` | optional read-gate | Semantic product search with brand/price/category filters |
| `GET` | `/products` | optional read-gate | Browse indexed products |
| `GET` | `/sections` | optional read-gate | Unique scraped sections |
| `GET` | `/categories` | optional read-gate | Category counts |
| `POST` | `/scrape` | admin | Run or queue scrape/reindex |
| `GET` | `/scrape/jobs` | admin | List scrape jobs |
| `GET` | `/scrape/jobs/{job_id}` | admin | Scrape job status |
| `GET` | `/chunks` | admin | Raw indexed chunk dump |

### `/ask` Response Shape

```json
{
  "question": "Samsung phones?",
  "answer": "Grounded answer text",
  "confidence": 0.87,
  "mode": "generative",
  "faithfulness_score": 0.91,
  "response_time_ms": 734.2,
  "sources": [
    { "title": "Samsung Galaxy", "url": "https://www.noon.com/egypt-en/...", "section": "electronics" }
  ],
  "products": [
    {
      "id": "chunk-id",
      "title": "Samsung Galaxy A Series",
      "brand": "Samsung",
      "price": 14999.0,
      "price_raw": "14999",
      "category": "electronics",
      "url": "https://www.noon.com/egypt-en/...",
      "text": "Short context preview",
      "image_url": null
    }
  ]
}
```

`mode` can be `extractive`, `extractive_ar`, `generative`, `retrieval_only`, or
`fallback`.

## Authentication

Admin routes (`/scrape`, `/scrape/jobs*`, `/chunks`) require:

```http
X-API-Key: your-admin-key
```

Valid keys come from the comma-separated `API_KEYS` environment variable. Read
routes are open for local use unless `REQUIRE_API_KEY_FOR_READS=true`, in which
case the same `X-API-Key` header is required for read endpoints too.

## Rate Limits

SlowAPI limits are per client IP:

| Endpoint | Limit |
|---|---:|
| `/ask` | 30 requests/minute |
| `/search` | 60 requests/minute |
| `/products/search` | 60 requests/minute |
| `/scrape` | 5 requests/minute |

## Bilingual Arabic Support

Arabic detection is regex-based in `core/language.py`: one or more Arabic words,
at least two Arabic characters, and at least 10% Arabic character ratio routes a
query as Arabic. This handles mixed queries such as `سعر iPhone 15`.

`LanguageRoutedQABackend` routes English/non-Arabic questions to DistilBERT
extractive QA. Arabic questions use `EXTRACTIVE_AR_MODEL` when configured;
otherwise they route to the generative backend. The system prompt instructs the
LLM to answer in the same language as the question, and fallback/refusal copy is
available in Arabic.

The frontend includes a language toggle, auto-RTL input and message bubbles,
Tajawal for Arabic text, and Arabic suggestion/category cards.

## Faithfulness Gate

Generated answers are scored by `core/faithfulness.py`. By default it loads
Vectara's HHEM hallucination evaluator (`vectara/hallucination_evaluation_model`)
and rejects generated answers below `HHEM_THRESHOLD=0.5` with a grounded refusal.

Arabic answers use a lexical fallback because HHEM is English-centric. If HHEM
cannot load and `HHEM_REQUIRED=false`, the system also falls back to lexical
scoring for local development.

First HHEM load can download a large model and may stall the first `/ask`.
Pre-cache it with:

```powershell
.\venv\Scripts\python.exe -c "from core.faithfulness import get_faithfulness_scorer; get_faithfulness_scorer()._load()"
```

Prometheus histograms are exposed as `faithfulness_score` and
`faithfulness_latency_seconds` at `/metrics`.

## Reranker

The cross-encoder reranker
`amberoad/bert-multilingual-passage-reranking-msmarco` is enabled by default.
It reranks fused BM25 + FAISS candidates and usually improves retrieval MRR at
the cost of local CPU latency. Disable it with either:

```powershell
$env:ENV = "fast"
# or
$env:RERANKER_ENABLED = "false"
```

## Eval Harness

The eval harness is label-free and local. It generates synthetic questions from
chunks, checks whether retrieval recovers the source chunk, runs refusal probes,
and writes trendable JSON snapshots.

```powershell
python tests\eval\synth_questions.py --limit 500 --questions-per-chunk 2
python tests\eval\run_eval.py --limit 300
```

Outputs are saved under `data/eval/runs/<timestamp>.json`.

## Frontend

The frontend is plain HTML/CSS/JS:

```text
frontend/index.html
frontend/styles.css
frontend/app.js
frontend/i18n.js
frontend/vendor/marked.min.js
frontend/vendor/dompurify.min.js
```

Serve it from an origin allowed by `CORS_ORIGINS`. The default `.env.example`
allows `http://localhost:3000` and `http://localhost:8000`. Do not use `file://`;
browser CORS rules will block API calls.

API base resolution order:

1. `?api=http://localhost:8000`
2. `<meta name="api-base" content="...">`
3. same-origin

## Environment Variables

| Group | Variable | Default | Required | Purpose |
|---|---|---|---|---|
| Runtime | `ENV` | `prod` | no | `dev` enables reload; `fast` disables reranker by default |
| Runtime | `PORT` | `8000` | no | `python api/main.py` port |
| Runtime | `LOG_LEVEL` | `INFO` | no | Python log level |
| Runtime | `LOG_TO_FILE` | `true` in code, `false` in `.env.example` | no | File logging toggle |
| Runtime | `LOG_FILE` | `server_logs.txt` | no | File log path |
| Security | `API_KEYS` | empty | admin routes | Comma-separated admin/read keys |
| Security | `REQUIRE_API_KEY_FOR_READS` | `false` | no | Gate read routes with `X-API-Key` |
| CORS | `CORS_ORIGINS` | local origins | no | Comma-separated allowed browser origins |
| CORS | `ALLOW_WILDCARD_CORS` | `false` | no | Allows `*` for local experiments |
| QA | `QA_BACKEND` | `generative` | no | `extractive`, `generative`, `retrieval_only` |
| QA | `RETRIEVER_TOP_K` | `20` | no | Default engine retrieval depth |
| QA | `ENABLE_ANSWER_CACHE` | `true` | no | In-process `/ask` cache |
| QA | `PRELOAD_ENGINE` | `true` | no | Load engine at startup |
| Provider | `LLM_PROVIDER` | `groq` | generative | `groq`, `openai`, `anthropic`, `kimi`, `t5`, `qwen` |
| Provider | `LLM_MODEL` | `llama-3.1-8b-instant` | generative | Provider model name |
| Provider | `GROQ_API_KEY` | empty | Groq | Groq key |
| Provider | `OPENAI_API_KEY` | empty | OpenAI | OpenAI key |
| Provider | `ANTHROPIC_API_KEY` | empty | Claude | Anthropic key |
| Provider | `KIMI_API_KEY` | empty | Kimi | Moonshot/Kimi key |
| Provider | `HF_TOKEN` | empty | no | Hugging Face token for model downloads |
| Quality | `RERANKER_ENABLED` | `true` | no | Cross-encoder reranker |
| Quality | `RERANKER_MODEL` | `amberoad/bert-multilingual-passage-reranking-msmarco` | no | Reranker model |
| Quality | `RERANKER_CANDIDATE_POOL` | `30` | no | Candidate pool for reranking |
| Quality | `RERANKER_FUSION_ALPHA_AR` | `0.80` | no | Arabic rerank/fusion weight |
| Quality | `RERANKER_FUSION_ALPHA_NON_AR` | `0.75` | no | Non-Arabic rerank/fusion weight |
| Quality | `RERANKER_MIN_FINAL_SCORE_AR` | `0.20` | no | Arabic rerank threshold |
| Quality | `RERANKER_MIN_FINAL_SCORE_NON_AR` | `0.15` | no | Non-Arabic rerank threshold |
| Quality | `ARABIC_STEMMING_MODE` | `isri` | no | `isri`, `light`, `none` |
| Quality | `ENABLE_HHEM_FAITHFULNESS` | `true` | no | HHEM faithfulness gate |
| Quality | `HHEM_MODEL` | `vectara/hallucination_evaluation_model` | no | Faithfulness model |
| Quality | `HHEM_THRESHOLD` | `0.5` | no | HHEM refusal threshold |
| Quality | `HHEM_REQUIRED` | `false` | no | Fail if HHEM cannot load |
| Quality | `LEXICAL_FAITHFULNESS_THRESHOLD` | `0.1` | no | Lexical fallback threshold |
| Quality | `EXTRACTIVE_EN_MODEL` | DistilBERT SQuAD | no | English extractive model |
| Quality | `EXTRACTIVE_AR_MODEL` | empty | no | Optional Arabic extractive model |
| Warmup | `WARMUP_RERANKER` | `true` | no | Warm reranker at startup |
| Warmup | `WARMUP_EXTRACTIVE` | `true` | no | Warm extractive QA model |
| KG | `ENABLE_EXPERIMENTAL_KG` | `false` | no | Enable heuristic KG |
| KG | `KG_ENTITY_BACKEND` | `hf_multilingual` | no | `auto`, `hf_multilingual`, `spacy`, `heuristic` |
| KG | `KG_HF_NER_MODEL` | `Davlan/xlm-roberta-base-ner-hrl` | no | HF NER model |
| KG | `KG_SPACY_MODEL` | `xx_ent_wiki_sm` | no | spaCy model |
| KG | `KG_ALLOW_HEURISTIC_FALLBACK` | `false` | no | Allow heuristic NER fallback |
| KG | `KG_NER_MIN_SCORE` | `0.55` | no | NER confidence threshold |
| Integrations | `QA_API_URL` | `http://localhost:8000/ask` | Telegram | Telegram bot API URL |
| Integrations | `TELEGRAM_BOT_TOKEN` | empty | Telegram | Telegram bot token |

## Troubleshooting

### Broken venv or `Python 3.14 access denied`

Rebuild the venv with Python 3.11:

```powershell
if (Test-Path venv) { Remove-Item -Recurse -Force venv }
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.lock
```

If `py -3.11` is not available, install Python 3.11 and rerun the commands.

### Frontend says `Failed to fetch`

Serve the frontend, do not open it with `file://`:

```powershell
cd frontend
python -m http.server 3000
```

Open `http://localhost:3000/?api=http://localhost:8000` and make sure
`CORS_ORIGINS` includes `http://localhost:3000`.

### Arabic requests return 500

Use `QA_BACKEND=generative`, or keep `QA_BACKEND=extractive` with either
`EXTRACTIVE_AR_MODEL` set or a working generative fallback (`LLM_PROVIDER`,
`LLM_MODEL`, and provider key if needed).

### Selenium or ChromeDriver fails

Install Chrome/Chromium and a matching driver. The Dockerfile installs
`chromium` and `chromium-driver`; native Windows runs need equivalent local
browser/driver availability.

### HHEM first `/ask` is slow

The HHEM model can download on first use. Pre-cache it with the command in the
Faithfulness section, or set `ENABLE_HHEM_FAITHFULNESS=false` for fast local
experiments.

## Verification

```powershell
ruff check api core tests telegram_bot.py test_security_config.py test_regression_qa_behavior.py
python -m pytest -q
curl http://localhost:8000/health
curl http://localhost:8000/metrics
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d "{\"question\":\"Samsung phones?\",\"top_k\":5}"
python tests\eval\run_eval.py --limit 50
```

The browser UI should show confidence and faithfulness badges, sources, product
cards, saved chat history, and Arabic RTL behavior through the language toggle
or Arabic input auto-detection.
