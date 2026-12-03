# Johor State Election RAG — Ask The Star

A Retrieval-Augmented Generation prototype that answers readers' questions about **The Star's coverage of the Johor state election**.
It returns **grounded answers with citations (article title and date)** and **politely declines** out-of-scope questions (sport, stock prices, other states' or countries' elections, voting advice) instead of hallucinating.

* Architecture and design rationale: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) (diagram: `docs/architecture.png`, Mermaid: `docs/architecture.mmd`)
* Stack: Python · pluggable models (Gemini via Vertex AI or a free AI Studio key; open-source `bge-small` embeddings; optional open LLM) · hybrid dense + BM25 retrieval · Streamlit / Gradio

## 0. Choose a model mode

The scraper, chunking, keyword search, guardrails and citations are identical in every mode; only the embedding model and the answer model change. **Three modes are free and need no billing or credit card.**

| Mode | `LLM_PROVIDER` | `EMBEDDING_PROVIDER` | Needs | Answers |
|---|---|---|---|---|
| **Free: Gemini API key** (used for this prototype) | `gemini_api` | `sentence_transformers` | Free key from [Google AI Studio](https://aistudio.google.com) | Gemini writes cited answers |
| **Free: open-source model** | `hf_local` | `sentence_transformers` | A GPU (Colab's free T4 works) | Qwen 2.5 3B writes cited answers |
| **Free: offline** | `extractive` | `local` | Nothing | Copies the best sentences, no LLM |
| Paid: Vertex AI (production target) | `vertex` | `vertex` | GCP project with billing | Gemini on Vertex AI |

The production design is Vertex AI (same Gemini family, enterprise controls, data residency in `asia-southeast1`). The prototype runs on free tiers because no billing account was available; switching is a configuration change, not a code change. On the Gemini API free tier Google may use prompts to improve its products, which is acceptable for public news and demo questions but not for personal data.

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                        # then edit .env: choose a mode (section 0)

# Free Gemini API key mode: paste your AI Studio key into .env as GEMINI_API_KEY=...
# Paid Vertex AI mode only:
gcloud auth application-default login
gcloud services enable aiplatform.googleapis.com --project "$GOOGLE_CLOUD_PROJECT"
```

### Environment variables

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `LLM_PROVIDER` | no | `vertex` | `gemini_api` · `hf_local` · `extractive` · `vertex` (see section 0) |
| `EMBEDDING_PROVIDER` | no | `vertex` | `sentence_transformers` · `gemini_api` · `local` · `vertex` |
| `GEMINI_MODEL` | no | `gemini-2.5-flash` | Gemini model for `gemini_api` or `vertex`. If it reports "not found", use `gemini-flash-latest` or a current model name |
| `GEMINI_API_KEY` | yes (`gemini_api`) | — | Free key from Google AI Studio. Keep it in `.env` or a Colab Secret, never in code |
| `GEMINI_API_EMBEDDING_MODEL` | no | `gemini-embedding-001` | Only if `EMBEDDING_PROVIDER=gemini_api` |
| `ST_MODEL` / `ST_QUERY_PREFIX` | no | `BAAI/bge-small-en-v1.5` / bge's query instruction | Open-source embedding model (`sentence_transformers`) |
| `HF_MODEL` / `HF_MAX_NEW_TOKENS` | no | `Qwen/Qwen2.5-3B-Instruct` / `400` | Open-source answer model (`hf_local`) |
| `GOOGLE_CLOUD_PROJECT` | yes (`vertex`) | — | Your GCP project ID |
| `GOOGLE_CLOUD_LOCATION` | yes (`vertex`) | `asia-southeast1` | Vertex AI region (use `us-central1` if a model isn't offered in your region) |
| `EMBEDDING_MODEL` / `EMBEDDING_DIM` | no | `text-embedding-005` / `768` | Vertex embedding model and output size (dim also used by `gemini_api`) |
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

# 2) Index: chunk → embed (configured embedding model) → index/
python scripts/build_index.py               # --incremental embeds only new articles

# 3) Ask
streamlit run app.py                        # chat UI with sources and an optional guardrail trace
python scripts/ask.py --debug "Who won the seat in Pulai?"

# 4) Evaluate scope handling and grounding on the labelled question set
python scripts/evaluate.py --golden eval/golden_set.jsonl
```

**Configuring discovery.** Check the current URL format of The Star's Johor-election tag or listing page in your browser, and put it in `STAR_LISTING_URLS` (for example a tag page URL with `?pgno={page}` if it paginates that way). If listing pages render client-side, paste article URLs (from the site search) into `data/seed_urls.txt`. The crawler respects robots.txt and rate limits itself. Please also respect The Star's terms of use; this prototype is for assessment and research use only.

### Free modes from the command line

```bash
# Free Gemini API key mode (recommended)
export LLM_PROVIDER=gemini_api EMBEDDING_PROVIDER=sentence_transformers GEMINI_API_KEY=<your AI Studio key>
# or: open-source model (use a GPU machine)
export LLM_PROVIDER=hf_local EMBEDDING_PROVIDER=sentence_transformers
# or: fully offline, no downloads
export LLM_PROVIDER=extractive EMBEDDING_PROVIDER=local

python scripts/ingest.py && python scripts/build_index.py && streamlit run app.py
```

Each embedding model needs its own index: if you switch `EMBEDDING_PROVIDER`, rebuild the index (or set a different `INDEX_DIR`). The app refuses to mix vectors from different models and tells you to rebuild.

To try the pipeline without scraping, index the synthetic samples instead: `python scripts/build_index.py --articles tests/fixtures/sample_articles.jsonl`.

> The fixtures are **synthetic** (fictional seats, candidates and coalitions, titled `[SYNTHETIC]`). They exist only to exercise the pipeline offline and are not real reporting.

### Run in Google Colab

Open `colab_runner.ipynb` in Colab (from GitHub via *File → Open notebook → GitHub*, or *File → Upload notebook*). The notebook:
1. clones your repo (or takes `section_B_rag.zip`) and installs the dependencies;
2. lets you pick a mode from a dropdown (section 0) and the election date window;
3. connects the model: reads the free Gemini key from a Colab Secret named `GEMINI_API_KEY` and checks it works (automatically trying `gemini-flash-latest` if the configured model is retired), checks for a GPU in the open-model mode, or signs in to Google Cloud in the Vertex mode;
4. scrapes The Star (in every mode), indexes, asks the example questions, evaluates and runs the tests;
5. opens a **Gradio** chat UI with a public link (Streamlit does not run cleanly inside Colab).

The Gradio UI also runs locally: `python gradio_app.py`.

## 3. Tests

```bash
pytest -q        # 41 tests, fully offline (no API calls, no model downloads)
```

The tests cover:
* metadata extraction (JSON-LD and meta-tag paths, boilerplate removal), the relevance filter, URL discovery and date windows, and incremental saves;
* chunk metadata, contextual headers and overlap, and BM25;
* the scope rules on the brief's examples (sport, stock prices, other states, voting advice, prompt injection);
* end-to-end answers with title/date citations;
* **abstaining on an unindexed seat** ("Who won the seat in Pulai?" with no Pulai coverage → "not found", never another seat's result);
* **catching a hallucinating LLM** (an invented vote count and a voting recommendation are rejected, repaired once, then replaced by the extractive fallback);
* **the free model modes:** the Gemini API key mode against a mocked client (rate-limit retries, a model that rejects the JSON schema, badly formatted output), and the open-source embedding and answer models through the real `sentence-transformers` and `transformers` libraries, using tiny models built on the fly so nothing is downloaded.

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
  indexing/                 chunker.py · embeddings.py (Vertex · Gemini API · sentence-transformers · offline) · store.py
  rag/                      retriever.py · guardrails.py · prompts.py · llm.py (Gemini · open model · extractive) · pipeline.py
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
* The Gemini API free tier has per-minute and daily request limits; the client waits and retries on the per-minute limit, and answers fall back to copied sentences if the API is unavailable.
* Evidence-gate similarity thresholds are set per embedding model (`MIN_DENSE_SIMILARITY` overrides them) and should be re-checked on the real corpus with `ask.py --debug`.
* Groundedness checks are heuristic (citations, numbers, neutrality). The architecture doc describes LLM-judge and human review for production.
