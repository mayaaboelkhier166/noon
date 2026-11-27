# Noon QA — Runbook (How to Get Everything Running)

Practical step-by-step guide for getting the backend, frontend, and (optionally) Telegram bot up and running on a local machine. Targets Windows 11 + PowerShell; Linux/macOS equivalents are noted where they differ.

For *what* the system is and *why* the architecture looks the way it does, see [TECHNICAL_DESIGN.md](TECHNICAL_DESIGN.md).

---

## 1. What you'll end up with

After ~15 minutes (after deps are installed):

```
┌──────────────────────┐  ┌──────────────────────┐
│  Terminal 1: API     │  │  Terminal 2: Frontend│
│  python api\main.py  │  │  python -m http.server 3000
│  → :8000             │  │  → :3000             │
└──────────────────────┘  └──────────────────────┘
              │                       │
              └───────────┬───────────┘
                          ▼
              Browser: http://localhost:3000/?api=http://localhost:8000
```

Plus optionally:
- Terminal 3 — Telegram bot (`python telegram_bot.py`)
- Terminal 4 — scrape/enrichment pipeline (`python scripts/run_pipeline.py`)

---

## 2. Prerequisites

| Requirement | Version | How to check |
|---|---|---|
| **Python** | 3.11.x (the project is pinned to 3.11 in the Dockerfile and in `requirements.lock`) | `py -3.11 --version` |
| **Google Chrome** | Recent stable | Installed at `C:\Program Files\Google\Chrome\Application\chrome.exe` |
| **Git** (optional) | Any | `git --version` |
| **Docker** (optional alternative) | 24+ | `docker --version` |
| **Disk space** | ~6 GB free | `Get-PSDrive C` — for venv (~1 GB) + HF model cache (~2 GB) + scraped data (~50 MB) + headroom |
| **RAM** | 8 GB minimum, 16 GB recommended | If less, set `ENABLE_EXPERIMENTAL_KG=false` (see §7) |

**Note on Chrome:** Selenium uses Chrome via `undetected-chromedriver`, which auto-resolves a matching chromedriver. No manual chromedriver install needed. Just keep Chrome reasonably up to date.

---

## 3. First-time setup

### 3.1 Build (or rebuild) the virtual environment

From the project root (`e:\noon\noon\noon`):

```powershell
# Remove any broken/old venv
if (Test-Path venv) { Remove-Item -Recurse -Force venv }

# Create fresh Python 3.11 venv
py -3.11 -m venv venv

# Activate
.\venv\Scripts\Activate.ps1

# Upgrade pip
python -m pip install --upgrade pip

# Install pinned deps (use the lockfile, not requirements.txt)
pip install -r requirements.lock
```

**Time:** ~5–10 minutes. Heaviest downloads are `torch` (~200 MB) and `transformers` (~50 MB). Hugging Face model weights (~2 GB total: embeddings, reranker, HHEM faithfulness, DistilBERT) are downloaded **later**, on the first `/ask` request — not during pip install.

Linux/macOS equivalent:
```bash
rm -rf venv && python3.11 -m venv venv && source venv/bin/activate
pip install --upgrade pip && pip install -r requirements.lock
```

### 3.2 Configure `.env`

```powershell
Copy-Item .env.example .env
```

For a **first-run sanity check** with no LLM key and minimal memory, set the .env to:

```env
ENV=dev
PORT=8000
CORS_ORIGINS=http://localhost:3000,http://localhost:8000

# Skip LLM entirely — returns ranked context, no generation
QA_BACKEND=retrieval_only

# Cheap startup: skip heavy optional models
PRELOAD_ENGINE=false
RERANKER_ENABLED=false
ENABLE_HHEM_FAITHFULNESS=false
ENABLE_EXPERIMENTAL_KG=false
```

For **full quality** with the Groq generative path:

```env
ENV=dev
PORT=8000
CORS_ORIGINS=http://localhost:3000,http://localhost:8000

QA_BACKEND=generative
LLM_PROVIDER=groq
LLM_MODEL=llama-3.1-8b-instant
GROQ_API_KEY=your_groq_key_here
HF_TOKEN=your_huggingface_token_here

PRELOAD_ENGINE=true
RERANKER_ENABLED=true
ENABLE_HHEM_FAITHFULNESS=true
ENABLE_EXPERIMENTAL_KG=false      # set true only if you have 16 GB+ RAM
```

See [.env.example](../.env.example) for every variable with comments. The Groq free tier is enough for evaluation; sign up at https://console.groq.com/.

### 3.3 Verify or seed `data/`

The API needs `data/chunks.json` and `data/faiss_index/` at startup. Two paths:

**Option A — use existing pre-scraped data** (fastest):

```powershell
Get-ChildItem data
# Should show: chunks.json, faiss_index/, scraped_pages.json
```

If those exist, skip to §4.

**Option B — fresh scrape** (~25 minutes for ~3000 products at `max_pages=5`):

```powershell
python scripts\run_full_scrape.py --max-pages 5
```

This produces `data/scraped_pages.json`, `data/chunks.json`, `data/faiss_index/`. See §6 for the full pipeline (scrape + enrichment).

---

## 4. Start the backend (Terminal 1)

```powershell
cd e:\noon\noon\noon
.\venv\Scripts\Activate.ps1
python api\main.py
```

**Wait for:**

```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

- With `PRELOAD_ENGINE=true`: ~2–3 minutes on first run (downloads HF models), ~30 s on subsequent restarts (models cached on disk).
- With `PRELOAD_ENGINE=false`: ~5 s startup; models load on first request instead.

If you see `Address already in use`, see Troubleshooting §9.

---

## 5. Start the frontend (Terminal 2)

```powershell
cd e:\noon\noon\noon\frontend
python -m http.server 3000
```

Output:

```
Serving HTTP on :: port 3000 (http://[::]:3000/) ...
```

Then **open in the browser:**

```
http://localhost:3000/?api=http://localhost:8000
```

**Important — these three details all matter:**

| Detail | Why |
|---|---|
| `localhost`, not `127.0.0.1` | The default `CORS_ORIGINS` allowlist is `localhost:3000,localhost:8000`. Browsers send the origin literally, and `127.0.0.1` is not in the list — fetches would be CORS-blocked. Either use `localhost` everywhere, or extend `CORS_ORIGINS` in `.env`. |
| `?api=http://localhost:8000` | The frontend's default API base is *same-origin*. Without this query param, fetches would target `:3000` (the static server) and 404. The query-string override is parsed at [frontend/app.js — apiBase()](../frontend/app.js). |
| Port 3000 | Has to be a port that's in `CORS_ORIGINS`. If you serve on a different port, update `.env` to include it. |

### 5.1 Smoke check

Click the "Samsung phones under 20,000 EGP" suggestion. Expect:

- Typing dots → bot bubble within a few seconds
- Answer text, source chips, **product cards** with image + brand chip + price + rating
- A meta row with `confidence: NN%`, `mode: live_generative` (or `extractive`/`retrieval_only` depending on backend), latency in ms

Click the 🌐 toggle to switch to Arabic — the UI flips RTL, sidebar/suggestions translate, and typing an Arabic question gets an Arabic answer.

### 5.2 Direct API checks (skip the UI)

In a third terminal:

```powershell
curl http://localhost:8000/health
# → {"status":"ok","version":"...","chunks_loaded":N,"backend":"generative","uptime_seconds":NN}

curl http://localhost:8000/metrics | Select-String http_requests_total
# → prometheus counters

curl -X POST http://localhost:8000/ask `
  -H "Content-Type: application/json" `
  -d '{\"question\":\"What is the price of iPhone 15 Pro Max?\"}'
# → JSON with answer/sources/products/confidence/faithfulness_score

curl -X POST http://localhost:8000/ask `
  -H "Content-Type: application/json" `
  -d '{\"question\":\"hi\"}'
# → mode: "smalltalk", confidence: 1.0, products: []
```

---

## 6. Optional — refresh / extend the corpus

Three pipeline scripts, ordered by what they do:

### 6.1 Scrape only (Phase 1)

```powershell
python scripts\run_full_scrape.py --max-pages 5
```

- ~10 s per category page; **~25 minutes** for the 19 categories at `--max-pages 5` (~3000 products)
- Writes `data/scraped_pages.json`, `data/chunks.json`, `data/faiss_index/`
- Reload the API to pick up the new data

### 6.2 Enrichment only (Phase 2/3)

Once `scraped_pages.json` exists from a prior scrape:

```powershell
python scripts\enrich_chunks.py --limit 500 --top-pct 0.20 --rebuild-index
```

- Visits each product's detail page (`/p/`) and reviews page (`/reviews/{id}/`)
- Adds: highlights, specifications, seller info ("Sold by noon"), noon AI review summary, top 20% of reviews
- Idempotent: re-running skips already-enriched products. Safe to interrupt and resume.
- `--limit N`: only enrich first N un-enriched products
- `--no-reviews`: skip the second URL per product (saves ~50% time)
- `--rebuild-index`: rebuild `chunks.json` + FAISS at the end so the API picks up the enriched data
- **Cost:** ~25 seconds per product. Plan for ~4 hours per 500 products with reviews, or ~2 hours without.

### 6.3 Chained — scrape then enrich (Phase 1 → 2/3)

```powershell
python scripts\run_pipeline.py --max-pages 5 --top-pct 0.20
```

- Runs Phase 1, then Phase 2/3 with `--rebuild-index` automatically
- Safe to background — produces `logs/pipeline.log`
- Tail with: `Get-Content logs\pipeline.log -Wait -Tail 10`

After any pipeline run, **restart the API** (Ctrl+C, then `python api\main.py` again) so its in-process answer cache picks up the new corpus.

---

## 7. Optional — Telegram bot (Terminal 3)

```powershell
$env:TELEGRAM_BOT_TOKEN = "your_bot_token_from_botfather"
python telegram_bot.py
```

Talk to your bot in Telegram. Commands:
- `/start`, `/help`
- `/category <name>` — filter answers to a category
- `/clearcategory` — remove the filter

The bot hits `http://localhost:8000/ask` under the hood; the API must be running.

---

## 8. Optional — Docker path

The Dockerfile is multi-stage, non-root, pinned-base. To use:

```powershell
docker compose up --build
```

- Builds the image (~5 min first time)
- Starts the API on port 8000 with `data/` and `frontend/` volume-mounted from the host
- Health check on `/health`

Limitations of the Docker path:
- The frontend isn't served by the container; either serve it separately as in §5, or add a static-file step.
- Selenium scraping from inside the container isn't supported (the image is non-root and headless without Chrome). Run scraping on the host.

---

## 9. Troubleshooting

### `Address already in use` on port 8000

Another process is bound there. Find and kill:

```powershell
Get-NetTCPConnection -LocalPort 8000 -State Listen
# Note the OwningProcess (PID), then:
Stop-Process -Id <PID> -Force
```

### Browser shows "Failed to fetch" or CORS error

Likely causes:
1. You opened `frontend/index.html` directly via `file://` — must serve over HTTP. Use `python -m http.server 3000`.
2. You used `127.0.0.1` instead of `localhost` — switch, or add `http://127.0.0.1:3000` to `CORS_ORIGINS` in `.env`.
3. You missed the `?api=http://localhost:8000` query param — without it, fetches go to `:3000`.

### `OSError: The paging file is too small` (Windows error 1455)

You're running out of virtual memory. Easiest fix:

```env
ENABLE_EXPERIMENTAL_KG=false
```

The XLM-RoBERTa NER model (~1 GB) is the heavy one; turning off KG skips it. The KG already has a heuristic fallback. Other options: stop the enrichment pipeline if running, increase Windows pagefile (admin).

### `Arabic extractive QA is not configured` (500 from `/ask`)

You have `QA_BACKEND=extractive` but the Arabic query needs either:
- `EXTRACTIVE_AR_MODEL=aubmindlab/bert-base-arabertv02-squad` set in `.env`, OR
- `QA_BACKEND=generative` with an LLM provider configured (Groq is easiest), OR
- `QA_BACKEND=retrieval_only` (no answer generation, just ranked context)

### `faithfulness_score=null` always

Either `ENABLE_HHEM_FAITHFULNESS=false`, or the HHEM model hasn't downloaded yet. Pre-cache it:

```powershell
python -c "from core.faithfulness import get_faithfulness_scorer; get_faithfulness_scorer().score(context='test', answer='test')"
```

First call downloads ~500 MB.

### `Selenium failed: timeout: Timed out receiving message from renderer`

Akamai's bot challenge took longer than the page-load timeout. The scraper now retries with a fresh driver session on this error (see [core/scraper.py:193-208](../core/scraper.py)). If it fails repeatedly:
1. Check basic connectivity: `curl -I https://www.noon.com/egypt-en/`
2. If `curl` also hangs/closes, your IP may be blocked. Try a VPN.

### `pytest` fails with "Access Denied" on Python

Your venv's Python interpreter is corrupted (we saw this with a Python 3.14 binary at `AppData\Local\Python\pythoncore-3.14-64\python.exe`). Rebuild the venv per §3.1.

### `chromedriver` errors during scrape

Selenium 4.27 has Selenium Manager built in and auto-downloads a matching chromedriver. If it still fails:
1. Make sure Chrome is up to date.
2. Clear the cached driver: `Remove-Item -Recurse -Force $env:USERPROFILE\appdata\roaming\undetected_chromedriver`
3. Re-run.

### `/ask` returns 401 (Unauthorized)

You have `REQUIRE_API_KEY_FOR_READS=true` in `.env` but didn't pass `X-API-Key`. Either:
- Set `REQUIRE_API_KEY_FOR_READS=false` for local-only use, OR
- Pass `-H "X-API-Key: <key from API_KEYS>"` on every request.

### Stale answer for `"hi"` or any other question

The API has an in-process `lru_cache(maxsize=512)` on answers. Stale cached entries don't survive process restart. **Ctrl+C → `python api\main.py`** clears it.

The frontend also caches conversation history in `localStorage`. Click "New chat" in the topbar (or clear browser data) to wipe.

### Where are the logs?

- API: stdout in Terminal 1. If `LOG_TO_FILE=true` in `.env`, also appended to `LOG_FILE` (default `server_logs.txt`).
- Frontend static server: stdout in Terminal 2.
- Pipeline runs: `logs/pipeline.log` (created by `scripts/run_pipeline.py`).
- Eval runs: `data/eval/runs/<timestamp>.json`.

---

## 10. Verifying it all works (10-step checklist)

After §3 and §4 are done, walk through these in order. Stop and debug if any step fails.

1. `Get-ChildItem data\chunks.json, data\faiss_index, data\scraped_pages.json` → all three exist
2. `python api\main.py` → `Uvicorn running on http://0.0.0.0:8000`
3. `curl http://localhost:8000/health` → 200 with `status: ok`
4. `curl http://localhost:8000/metrics | Select-String http_requests_total` → at least one line
5. `curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{\"question\":\"hi\"}'` → `mode: smalltalk`, `products: []`
6. `curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{\"question\":\"Samsung phones under 15000 EGP\"}'` → JSON with products + answer
7. Same with Arabic body `'{\"question\":\"ما هو سعر آيفون 15؟\"}'` → answer in Arabic
8. `pytest tests/test_intent_filter.py -v` → 13 pass
9. New terminal: `cd frontend && python -m http.server 3000` → "Serving HTTP …"
10. Open `http://localhost:3000/?api=http://localhost:8000` → page loads, click a suggestion → bot bubble appears with product cards

If all 10 pass, you have a fully working end-to-end system. 🎉

---

## 11. Stopping cleanly

| Process | How |
|---|---|
| API (Terminal 1) | `Ctrl+C` |
| Frontend server (Terminal 2) | `Ctrl+C` |
| Telegram bot (Terminal 3) | `Ctrl+C` |
| Pipeline (background) | If the parent is gone but you suspect leftover chromedriver: `Get-Process chromedriver, undetected_chromedriver -ErrorAction SilentlyContinue | Stop-Process -Force` |
| Docker | `docker compose down` |

---

## 12. Daily workflow (after first-time setup is done)

```powershell
# Terminal 1
cd e:\noon\noon\noon
.\venv\Scripts\Activate.ps1
python api\main.py

# Terminal 2
cd e:\noon\noon\noon\frontend
python -m http.server 3000

# Browser
http://localhost:3000/?api=http://localhost:8000
```

Three windows, ~30 s to be productive.

---

*For architecture, design rationale, and code references see [TECHNICAL_DESIGN.md](TECHNICAL_DESIGN.md). For API endpoint details see the auto-generated Swagger UI at http://localhost:8000/docs (or ReDoc at /redoc) while the API is running.*
