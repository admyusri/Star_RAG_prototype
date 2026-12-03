# Johor State Election RAG — Architecture & System Design

![Architecture](architecture.png)

<details><summary>Mermaid source (also in <code>docs/architecture.mmd</code>)</summary>

```mermaid
flowchart LR
  subgraph ETL["① Ingestion (ETL)"]
    A[Discovery<br/>listing pages · sitemaps · seed URLs] --> B[Polite crawler<br/>robots.txt · rate limit · cache]
    B --> C[Metadata extraction<br/>JSON-LD → meta → selectors]
    C --> D[Relevance filter<br/>Johor + election terms · dedup]
    D --> E[(articles.jsonl / GCS + BigQuery)]
  end
  subgraph IDX["② Vector index creation"]
    F[Chunker ~220 words<br/>sentence overlap · contextual header] --> G[Embeddings<br/>bge-small · prod: Vertex AI]
    G --> H[(Dense index / Vertex AI Vector Search)]
    F --> I[(BM25 lexical index)]
  end
  subgraph Q["③ Real-time query orchestration"]
    U[Reader] --> GI{Input guardrails}
    GI -->|in scope| R[Hybrid retrieval: dense + BM25 → RRF]
    R --> EG{Evidence gate}
    EG -->|ok| L[Gemini: free API / Vertex AI<br/>grounded JSON, cite n]
    L --> GO{Output guardrails}
    GO --> ANS[Answer + citations: Title & Date]
    GI -->|decline| DEC[Polite decline]
    EG -->|no evidence| DEC
  end
  E --> F
  H -.-> R
  I -.-> R
  ANS -.-> M[④ Monitoring & evaluation]
  DEC -.-> M
```
</details>

## Component choices and why

| Component | Choice | Why |
|---|---|---|
| **Ingestion** | `requests` + BeautifulSoup crawler; three discovery sources (listing/tag pages with `{page}`, sitemaps, seed URLs); robots.txt check, 1.5 s delay, on-disk HTML cache | Simple and auditable. Filtering on the `/YYYY/MM/DD/` date in The Star's URLs happens *before* fetching, which saves requests. The cache makes re-runs free and reproducible |
| **Metadata extraction** | schema.org JSON-LD first, then OpenGraph/meta tags, then several body selectors, then `trafilatura` | JSON-LD (`headline`, `datePublished`, `author`, `articleSection`) is maintained for search engines and rarely breaks. Layered fallbacks survive redesigns |
| **Relevance filter** | Keyword scoring needing a Johor place **and** a strong election term | Tag pages surface loosely related stories (Johor crime, other states' politics). Rules are transparent and tunable |
| **Chunking** | Paragraph-aware, ~220 words, sentence-level overlap, **contextual header** (title, date, section) prepended before embedding | News paragraphs are natural semantic units. A line such as "He won by 1,200 votes" is unanswerable without its headline. Metadata travels with every chunk for citations |
| **Embeddings** | **Prototype:** open-source `BAAI/bge-small-en-v1.5` (384-d, sentence-transformers) with its query instruction. **Production:** Vertex AI `text-embedding-005` (768-d), asymmetric `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` | bge-small is free, ~130 MB, runs on CPU or Colab's GPU and ranks well on retrieval benchmarks for its size. Vertex adds managed scaling and a single GCP stack with the LLM; `gemini-embedding-001` suits heavier Malay content. One config switch (`EMBEDDING_PROVIDER`); each model gets its own index, and the app refuses to mix them |
| **Vector store** | In-memory NumPy (exact cosine) + persisted files | Hundreds of articles mean a few thousand vectors: exact search takes ~1 ms, needs no infrastructure and is reproducible. The interface (`add`/`search`) maps directly onto Vertex AI Vector Search |
| **Retrieval** | **Hybrid** dense + BM25 fused with Reciprocal Rank Fusion; ≤ 2 chunks per article | Election questions hinge on exact names (seats such as Pulai, candidates, parties) where BM25 excels; dense search handles paraphrase ("key issues" ≈ "cost of living"). RRF needs no score calibration |
| **LLM** | **Prototype:** Gemini Flash via a free Google AI Studio API key (fallback: open-source Qwen 2.5 3B on Colab's free GPU). **Production:** the same Gemini Flash on Vertex AI. Temperature 0.1, **JSON-schema output** `{answerable, answer, cited_passages}` | Fast and cheap for short grounded answers. Structured output makes the abstain decision and the citations machine-checkable. The free tier was used because no billing account was available; moving to Vertex is a config change. Small open models format JSON less reliably, so output is parsed leniently, repaired once, then replaced by the extractive fallback |
| **Guardrails** | 7 layers: sanitise → scope rules → LLM scope classifier (unclear only) → **evidence gate** → citation check → **numeric grounding** → neutrality; one repair attempt, then an extractive fallback | Cheap deterministic checks first, the LLM only where needed. The evidence gate stops the most dangerous failure, answering "Who won Pulai?" with *another* seat's result. Every decision is logged |
| **UI** | Streamlit chat + CLI | Fast to demo. Sources show as *[n] Title — The Star, date* with links; an optional trace shows retrieval and guardrail decisions |

## Production & scale considerations

**1. Scaling to 100,000 articles across all topics.**
* Make ingestion **event-driven**: a CMS publish/update webhook → Pub/Sub → Cloud Run workers (extract, chunk, embed). This replaces crawling the public site; raw HTML goes to GCS and article metadata to BigQuery.
* Back-fills use Vertex AI **batch** embeddings.
* Volume: 100k articles × ~6 chunks ≈ 600k vectors × 768-d float32 ≈ 1.8 GB. Move to **Vertex AI Vector Search** (ANN) with **metadata restricts** (section, topic tags, election tag, date range) and keep BM25 via a managed hybrid index or a search engine.
* A topic router (the scope classifier, generalised) adds a metadata filter so an election question never competes with sport or business chunks.
* Add a **re-ranker** (Vertex AI ranking API) over the top 50 hybrid candidates. Cache popular question embeddings and answers.
* Autoscale the stateless query service on Cloud Run. Use Flash-class models and context caching to keep cost per answer low.

**2. Real-time breaking news on election night.**
* The publish webhook drives **streaming upserts** into the vector index within about a minute. Updates and corrections **replace** an article's chunks by article ID, so superseded tallies disappear.
* Retrieval adds a **recency boost** (publish or modified time) for result-type questions. Answers state "as of <article time>" and label figures *unofficial* until the Election Commission confirms them.
* Seat tallies and winners should come from a **structured results table** fed by the newsroom/EC feed. The LLM queries it via function calling and cites it with a timestamp: numbers from a table are safer than numbers parsed from prose.
* Short cache TTLs (~60 s) for result questions; pre-warmed instances and rate limits for traffic spikes; a degraded mode that shows the latest results page if the LLM is slow.

**3. Evaluating and monitoring hallucination and political bias.**
* **Offline gate before every release:** a golden set (in-scope Q&A with reference articles, out-of-scope, adversarial and prompt-injection items; see `eval/`). Metrics:
  * groundedness / faithfulness (claim-level LLM-as-judge or NLI, e.g. the Vertex AI Gen AI evaluation service);
  * citation precision and recall;
  * numeric-grounding pass rate;
  * retrieval hit@k;
  * refusal accuracy (false declines vs false answers).
* **Online:** log every question, retrieved passages, answer, guardrail decisions and model version. Dashboard the rates of repair, fallback, "no context" and declines, and alert on spikes. Sample 1–2% of answers (more on election night) for **editorial review**, and add thumbs-up/down feedback with an escalation path.
* **Political bias:**
  * *Mirrored question sets* per party/coalition and candidate ("What did <X> promise on housing?"), comparing refusal rate, answer length, sentiment and citation count across parties.
  * *Counterfactual swaps* (exchange party names; answers should change only where facts differ).
  * *Retrieval exposure parity* (each coalition's share of cited sources vs its share of the corpus).
  * The neutrality instruction and check (no endorsements or predictions; attribute claims to speakers).
  * Periodic red-teaming and a documented editorial policy.
