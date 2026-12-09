# voiceio.dev SEO / AEO / CWV Register

Living operational log for `https://voiceio.dev`, applying the 2026–2027 SEO/AEO/CWV playbook (measured demand first, zero crawl leaks, unified entity graph, citable open datasets, and CI ratchets).

## Shipped (2026-12-09)

- **Comparison & site refresh (`v1.24.2`):** Dynamic `VOICEIO_VERSION` in `scripts/site/common.py` + `scripts/site/vs.py`; updated all `/vs/*` and intent pages for first-class Linux & macOS (Apple Silicon), Cohere Transcribe 2.0 Nano (default with `[cohere]`, unbounded trie hotwords), Parakeet-TDT, and CPU/MPS/CUDA/Colab LoRA.
- **New guide + CC BY 4.0 open benchmark dataset:** Published `/fine-tune-cohere/` with semantic HTML benchmark `<table>`, `Dataset` JSON-LD (`https://creativecommons.org/licenses/by/4.0/`), and downloadable `/fine-tune-cohere/benchmarks.csv` (84 held-out clips, 12,582 words, Ryzen 9 7940HS CPU).
- **Canonical Entity Graph (`@graph` + `@id`):** Unified `https://voiceio.dev/#person`, `#organization`, `#website`, and `#software` across `/`, `/fine-tune-cohere/`, and all generated `/vs/*` + intent pages (no duplicate raw org objects).
- **Crawl hygiene:** Blocked internal OG helper `site/vs/_og/*` via `robots.txt` (`Disallow: /vs/_og/`) and `site/_headers` (`X-Robots-Tag: noindex, nofollow`); tightened homepage `<title>` (51 chars) and `<meta name="description">` (153 chars); updated `sitemap.xml` `<lastmod>` only on pages actually modified (`2026-12-09`), leaving untouched guides on `2026-12-01`.
- **CI drift & SEO ratchet (`tests/test_site_drift.py`):** Blocks stale versions/claims, missing sitemap/llms.txt entries, broken canonicals/titles/descriptions/H1s, invalid JSON-LD, or unblocked `/vs/_og/` templates on every PR.

## Open Backlog (Prioritized)

1. **Cloudflare `www` → apex 301 redirect:** Currently `https://www.voiceio.dev/` serves `HTTP/2 200` (canonical points to apex, which prevents index splitting, but a 301 Redirect Rule in Cloudflare Dashboard for `www.voiceio.dev/*` → `https://voiceio.dev/$1` consolidates link equity cleanly).
2. **Search Console + Bing Webmaster Tools telemetry:** Connect/verify `voiceio.dev` in GSC and Bing Webmaster Tools (especially **Bing AI Performance** for Copilot/LLM grounding citations) and record 28-day baseline clicks, impressions, and CrUX Mobile LCP/INP.
3. **Verified MSV before new landing pages:** Pull Google Ads Keyword Planner MSV (verified country chips) for candidate intents before writing new pages (e.g., `macos offline dictation`, `local speech to text mac`, `wispr flow open source alternative`, `cohere transcribe local`, `free browser speech to text`).
4. **Legacy guide title polish:** Tighten `/fine-tune-qwen3-tts/` title (currently 77 chars) and unify `@graph` `@id`s on `/fine-tune-parakeet/` and `/fine-tune-qwen3-tts/` next time those guides are updated.
5. **Digital PR / linkable asset pitch:** Pitch `/fine-tune-cohere/` + `benchmarks.csv` (real CPU `bf16` + trie hotwords + Colab LoRA numbers) to local-AI / Linux / macOS developer newsletters and open-source ASR roundups.

## Weekly Cadence

- Check GSC + Bing AI Performance deltas and top internal-linked pages (`GSC Links -> Top Linked Pages`).
- Run `pytest tests/test_site_drift.py` on every site or release bump.
- Log every shipped change and 28-day measured lift in this file.
