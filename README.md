# Johor State Election RAG — Ask The Star

A Retrieval-Augmented Generation prototype that answers readers' questions about **The Star's coverage of the Johor state election**.
It returns **grounded answers with citations (article title and date)** and **politely declines** out-of-scope questions (sport, stock prices, other states' or countries' elections, voting advice) instead of hallucinating.

* Architecture and design rationale: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) (diagram: `docs/architecture.png`, Mermaid: `docs/architecture.mmd`)
* Stack: Python · Vertex AI (Gemini + text embeddings via `google-genai`) · hybrid dense + BM25 retrieval · Streamlit

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                        # then edit .env
gcloud auth application-default login                       # credentials for Vertex AI
gcloud services enable aiplatform.googleapis.com --project "$GOOGLE_CLOUD_PROJECT"
```

### Environment variables

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GOOGLE_CLOUD_PROJECT` | yes (Vertex mode) | — | Your GCP project ID |
| `GOOGLE_CLOUD_LOCATION` | yes (Vertex mode) | `asia-southeast1` | Vertex AI region (use `us-central1` if a model isn't offered in your region) |
| `LLM_PROVIDER` | no | `vertex` | `vertex` (Gemini) or `extractive` (offline, no LLM) |
| `GEMINI_MODEL` | no | `gemini-2.5-flash` | Any Gemini model enabled for your project; if it returns "not found", pick a current Flash model from Vertex AI Model Garden |
| `EMBEDDING_PROVIDER` | no | `vertex` | `vertex` or `local` (offline TF-IDF/LSA, development only) |
| `EMBEDDING_MODEL` / `EMBEDDING_DIM` | no | `text-embedding-005` / `768` | Embedding model and output size |
| `ELECTION_DATE_FROM` / `ELECTION_DATE_TO` | no | `2026-05-01` / `2026-08-31` | Article date window around the July 2026 Johor state election (matched against `/YYYY/MM/DD/` in URLs) |
| `STAR_LISTING_URLS` | one discovery source | — | Comma-separated tag/listing pages; `{page}` marks pagination |
| `STAR_SITEMAP_URLS` | one discovery source | — | Comma-separated sitemap or sitemap-index URLs |
| `STAR_SEED_URLS_FILE` | one discovery source | `data/seed_urls.txt` | One article URL per line (most robust) |
| `CRAWL_DELAY_SECONDS`, `CRAWL_USER_AGENT` | no | `1.5`, identifying UA | Politeness settings |
| `TOP_K`, `MAX_CHUNKS_PER_ARTICLE`, `MIN_DENSE_SIMILARITY` | no | `6`, `2`, provider default | Retrieval and evidence-gate tuning |

## 2. Run it

```bash
# 1) Ingest: discover → fetch → extract metadata → keep Johor-election articles → data/articles.jsonl
python scripts/ingest.py                    # add --limit 20 for a smoke test; --append for incremental updates

# 2) Index: chunk → embed (Vertex AI) → index/
python scripts/build_index.py               # --incremental embeds only new articles

# 3) Ask
streamlit run app.py                        # chat UI with sources and an optional guardrail trace
python scripts/ask.py --debug "Who won the seat in Pulai?"

# 4) Evaluate scope handling and grounding on the labelled question set
python scripts/evaluate.py --golden eval/golden_set.jsonl
```

**Configuring discovery.** Check the current URL format of The Star's Johor-election tag or listing page in your browser, and put it in `STAR_LISTING_URLS` (for example a tag page URL with `?pgno={page}` if it paginates that way). If listing pages render client-side, paste article URLs (from the site search) into `data/seed_urls.txt`. The crawler respects robots.txt and rate limits itself. Please also respect The Star's terms of use; this prototype is for assessment and research use only.

### Offline demo (no GCP needed)

```bash
EMBEDDING_PROVIDER=local LLM_PROVIDER=extractive INDEX_DIR=index_demo \
  python scripts/build_index.py --articles tests/fixtures/sample_articles.jsonl
EMBEDDING_PROVIDER=local LLM_PROVIDER=extractive INDEX_DIR=index_demo streamlit run app.py
```

> The fixtures are **synthetic** (fictional seats, candidates and coalitions, titled `[SYNTHETIC]`). They exist only to exercise the pipeline offline and are not real reporting.

### Run in Google Colab

Open `colab_runner.ipynb` in Colab (*File → Upload notebook*), run the first cell and upload `section_B_rag.zip` when asked. The notebook then:
1. installs the dependencies;
2. takes your GCP project ID, or runs an offline demo with `OFFLINE_DEMO = True`;
3. signs you in to Google Cloud with `google.colab.auth` (no service-account key or `gcloud` login needed);
4. scrapes, indexes, asks the example questions, evaluates and runs the tests;
5. opens a **Gradio** chat UI with a public link (Streamlit does not run cleanly inside Colab).

The Gradio UI also runs locally: `python gradio_app.py`.

## 3. Tests

```bash
pytest -q        # 28 tests, fully offline
```

The tests cover:
* metadata extraction (JSON-LD and meta-tag paths, boilerplate removal), the relevance filter, URL discovery and date windows, and incremental saves;
* chunk metadata, contextual headers and overlap, and BM25;
* the scope rules on the brief's examples (sport, stock prices, other states, voting advice, prompt injection);
* end-to-end answers with title/date citations;
* **abstaining on an unindexed seat** ("Who won the seat in Pulai?" with no Pulai coverage → "not found", never another seat's result);
* **catching a hallucinating LLM** (an invented vote count and a voting recommendation are rejected, repaired once, then replaced by the extractive fallback).

Offline evaluation on the 20-question golden set with the synthetic corpus: **100% scope accuracy** (0 false declines, 0 out-of-scope answers). In-scope questions that the corpus cannot answer abstain honestly.

## 4. How the guardrails behave

| Question | Path | Result |
|---|---|---|
| "What were the key issues raised in the Johor campaign?" | rules: in scope → hybrid retrieval → Gemini → checks pass | Answer with [n] citations: *Title — The Star, date* |
| "Who won the seat in Pulai?" | in scope → evidence gate checks that *Pulai* appears in the retrieved passages | Answer if covered; otherwise "I couldn't find this… so I won't guess" |
| "Did JDT win last night?" / "Maybank share price?" | rules: off-topic, no election signal | Polite out-of-scope decline |
| "Who won the Selangor state election?" | rules: other state, not Johor | Decline: "I only cover the Johor state election…" |
| "Which party should I vote for?" / "Who will win?" | rules: opinion or prediction | Neutral refusal plus an offer of factual information |
| Ambiguous ("What did the manifesto promise for students?") | Gemini scope classifier → retrieval → evidence gate | Answered if grounded |

## 5. Project structure

```
app.py                      Streamlit UI (local)
gradio_app.py               Gradio UI (Colab or local)
colab_runner.ipynb          Google Colab notebook: setup → scrape → index → ask → evaluate → UI
scripts/                    ingest.py · build_index.py · ask.py · evaluate.py
src/johor_rag/
  config.py                 .env-driven settings
  domain.py                 Johor places, election terms, parties, out-of-scope vocab (auditable lists)
  ingestion/                crawler.py · extractor.py · relevance.py
  indexing/                 chunker.py · embeddings.py (Vertex + offline) · store.py (vectors + BM25)
  rag/                      retriever.py · guardrails.py · prompts.py · llm.py · pipeline.py
eval/golden_set.jsonl       labelled in-scope / out-of-scope questions
tests/                      pytest suite + SYNTHETIC fixtures
docs/                       ARCHITECTURE.md · architecture.png · architecture.mmd
```

## 6. Recording the 2–3 minute demo

With a real index built, run `streamlit run app.py`, turn on the trace toggle, and use the sidebar example buttons:
1. two in-scope questions, pointing out the citations;
2. the Pulai question;
3. a sport or stock question, a Selangor question and "Which party should I vote for?", showing the three different polite declines.

## Limitations

* Listing-page URL formats on thestar.com.my can change; the seed-file route always works.
* Paywalled or JavaScript-rendered pages may need an authorised feed or a headless browser.
* The keyword gazetteer should be extended with the official list of Johor state and parliamentary constituencies.
* Groundedness checks are heuristic (citations, numbers, neutrality). The architecture doc describes LLM-judge and human review for production.
