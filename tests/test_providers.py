"""Free/alternative model providers: Gemini API key mode (mocked client), open-source embeddings and open-source LLM.

The open-source tests build *tiny, randomly initialised* models on disk, so they exercise the real sentence-transformers
and transformers code paths without downloading anything (they are skipped if torch is not installed).
"""
import re
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import FIX
from johor_rag.config import Settings
from johor_rag.rag import llm as L


# ----------------------------------------------------------------------------- JSON parsing (small-model robustness)
def test_parse_answer_tolerates_fences_chatter_and_string_types():
    raw = 'Sure! Here it is:\n```json\n{"answerable": "true", "answer": "A won [1].", "cited_passages": ["1", "[2]"]}\n```'
    assert L.parse_answer(raw) == {"answerable": True, "answer": "A won [1].", "cited_passages": [1, 2]}


def test_parse_answer_rejects_non_json_and_wrong_shape():
    with pytest.raises(ValueError):
        L.parse_answer("Candidate A won the seat.")
    with pytest.raises(ValueError):
        L.parse_answer('{"foo": 1}')


def test_parse_scope_only_accepts_known_labels():
    assert L.parse_scope('{"label": "off_topic", "reason": "sport"}')["label"] == "off_topic"
    assert L.parse_scope('{"label": "maybe"}') is None
    assert L.parse_scope("no json here") is None


# ----------------------------------------------------------------------------- Gemini API key mode (mocked)
class FakeModels:
    def __init__(self, script):
        self.script, self.configs, self.embed_calls = list(script), [], []

    def generate_content(self, model, contents, config):
        self.configs.append(config)
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return SimpleNamespace(text=step)

    def embed_content(self, model, contents, config):
        self.embed_calls.append(list(contents))
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0] + [0.0] * 6) for _ in contents])


@pytest.fixture()
def fake_genai(monkeypatch):
    holder = {}

    class FakeClient:
        def __init__(self, **kwargs):
            holder["kwargs"] = kwargs
            self.models = holder["models"]

    import google.genai
    monkeypatch.setattr(google.genai, "Client", FakeClient)
    monkeypatch.setattr(L.time, "sleep", lambda s: holder.setdefault("sleeps", []).append(s))
    return holder


def test_gemini_api_mode_requires_a_key():
    with pytest.raises(RuntimeError, match="aistudio"):
        L.GeminiLLM(Settings(gemini_api_key=""), "api")


def test_gemini_api_uses_key_retries_rate_limits_and_parses(fake_genai):
    fake_genai["models"] = FakeModels([Exception("429 RESOURCE_EXHAUSTED: quota"),
                                       '```json\n{"answerable": true, "answer": "A won [1].", "cited_passages": [1]}\n```'])
    llm = L.GeminiLLM(Settings(gemini_api_key="test-key", gemini_model="gemini-x"), "api")
    out = llm.answer("Who won?", [{"ref": 1, "title": "T", "date": "d", "section": "s", "text": "A won."}])
    assert fake_genai["kwargs"] == {"api_key": "test-key"} and llm.name == "gemini-api:gemini-x"
    assert out["answer"] == "A won [1]." and fake_genai["sleeps"] == [8]


def test_gemini_drops_json_schema_if_the_model_rejects_it(fake_genai):
    fake_genai["models"] = FakeModels([Exception("400 INVALID_ARGUMENT: response_json_schema is not supported"),
                                       '{"answerable": false, "answer": "", "cited_passages": []}'])
    llm = L.GeminiLLM(Settings(gemini_api_key="k"), "api")
    assert llm.answer("q", [{"ref": 1, "title": "T", "date": "d", "section": "s", "text": "x"}])["answerable"] is False
    first, second = fake_genai["models"].configs
    assert first.response_json_schema is not None and second.response_json_schema is None and not llm.use_schema


def test_gemini_api_embedder_batches_and_normalises(fake_genai):
    from johor_rag.indexing.embeddings import make_embedder
    fake_genai["models"] = FakeModels([])
    emb = make_embedder(Settings(embedding_provider="gemini_api", gemini_api_key="k", embedding_batch_size=2, embedding_dim=8))
    vecs = emb.embed_documents([f"t{i}" for i in range(5)])
    assert vecs.shape == (5, 8) and np.allclose(np.linalg.norm(vecs, axis=1), 1)
    assert [len(c) for c in fake_genai["models"].embed_calls] == [2, 2, 1] and emb.name.startswith("gemini-api:")


# ----------------------------------------------------------------------------- provider wiring and safety checks
def test_unknown_providers_raise_clear_errors():
    from johor_rag.indexing.embeddings import make_embedder
    with pytest.raises(ValueError, match="EMBEDDING_PROVIDER"):
        make_embedder(Settings(embedding_provider="nope"))
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        L.make_llm(Settings(llm_provider="nope"))


def test_index_built_with_a_different_embedder_is_refused(built_pipeline):
    from johor_rag.rag.pipeline import RAGPipeline
    built_pipeline.store.manifest["embedder"] = "st:some-other-model"
    with pytest.raises(RuntimeError, match="rebuild"):
        RAGPipeline(built_pipeline.s, store=built_pipeline.store, embedder=built_pipeline.embedder)


def test_badly_formatted_output_is_repaired_before_falling_back(built_pipeline):
    class FlakyLLM:
        generative, name, calls = True, "stub", 0
        def classify_scope(self, q): return None
        def answer(self, q, passages, feedback=""):
            FlakyLLM.calls += 1
            if FlakyLLM.calls == 1:
                raise ValueError("model output contained no JSON object")
            assert "not valid JSON" in feedback
            return {"answerable": True, "answer": "Candidate A won Bukit Contoh by 4,210 votes [1].", "cited_passages": [1]}
    built_pipeline.llm = FlakyLLM()
    a = built_pipeline.ask("Who won the seat in Bukit Contoh in the Johor election?")
    assert FlakyLLM.calls == 2 and a.status == "answered" and "4,210" in a.text
    assert not any("fell back" in line for line in a.guardrail_log)


# ----------------------------------------------------------------------------- real open-source libraries, tiny models
def _fixture_words():
    from johor_rag.ingestion.crawler import load_articles
    text = " ".join(a.title + " " + " ".join(a.body) for a in load_articles(FIX / "sample_articles.jsonl"))
    return sorted(set(re.findall(r"\w+", text.lower())))


@pytest.fixture(scope="module")
def tiny_bert_dir(tmp_path_factory):
    pytest.importorskip("sentence_transformers")
    import torch
    from transformers import BertConfig, BertModel, BertTokenizerFast
    torch.manual_seed(0)
    d = tmp_path_factory.mktemp("tiny_bert")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + _fixture_words() + ["query"]
    (d / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizerFast(vocab_file=str(d / "vocab.txt")).save_pretrained(d)
    BertModel(BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=64, max_position_embeddings=512)).save_pretrained(d)
    return d


def test_sentence_transformer_embedder_normalises_and_prefixes_queries(tiny_bert_dir):
    from johor_rag.indexing.embeddings import SentenceTransformerEmbedder
    emb = SentenceTransformerEmbedder(Settings(st_model=str(tiny_bert_dir), st_query_prefix="query:"))
    docs = emb.embed_documents(["candidate won the seat", "voter turnout"])
    assert docs.shape == (2, 32) and docs.dtype == np.float32 and np.allclose(np.linalg.norm(docs, axis=1), 1, atol=1e-5)
    assert np.allclose(emb.embed_query("turnout"), emb.embed_documents(["query: turnout"])[0], atol=1e-5)


def test_pipeline_end_to_end_with_sentence_transformers(offline_env, monkeypatch, tiny_bert_dir):
    from johor_rag.config import get_settings
    from johor_rag.indexing.chunker import chunk_article
    from johor_rag.indexing.embeddings import make_embedder
    from johor_rag.indexing.store import VectorStore
    from johor_rag.ingestion.crawler import load_articles
    from johor_rag.rag.pipeline import RAGPipeline
    monkeypatch.setenv("EMBEDDING_PROVIDER", "sentence_transformers")
    monkeypatch.setenv("ST_MODEL", str(tiny_bert_dir))
    s = get_settings()
    chunks = [c for a in load_articles(FIX / "sample_articles.jsonl") for c in chunk_article(a, 60, 15)]
    emb = make_embedder(s)
    VectorStore(chunks, emb.embed_documents([c.embed_text for c in chunks]), {"embedder": emb.name}).save(s.index_dir)
    rag = RAGPipeline(s)
    a = rag.ask("Who won the seat in Bukit Contoh in the Johor election?")
    assert a.status == "answered" and "4,210" in a.text and a.mode.startswith("st:")
    assert rag.ask("Who won the seat in Pulai?").status == "no_context"
    assert rag.ask("Who won the Selangor state election?").status == "out_of_scope"


@pytest.fixture(scope="module")
def tiny_llm_dir(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    torch.manual_seed(0)
    d = tmp_path_factory.mktemp("tiny_llm")
    vocab = {t: i for i, t in enumerate(["<unk>", "<pad>", "</s>", "<s>"] + _fixture_words())}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="</s>", bos_token="<s>")
    tok.chat_template = ("{% for m in messages %}<s> {{ m['content'] }} </s>{% endfor %}"
                         "{% if add_generation_prompt %} <s>{% endif %}")
    tok.save_pretrained(d)
    LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                 num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=8192,
                                 pad_token_id=1, eos_token_id=2, bos_token_id=3)).save_pretrained(d)
    return d


def test_open_model_refuses_cpu_loading_unless_allowed(tiny_llm_dir, monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    L._HF_CACHE.clear()
    with pytest.raises(RuntimeError, match="No GPU"):
        L.HFLocalLLM(Settings(hf_model=str(tiny_llm_dir), hf_allow_cpu=False))


def test_open_model_generates_is_cached_and_gibberish_falls_back_safely(built_pipeline, tiny_llm_dir):
    s = Settings(hf_model=str(tiny_llm_dir), hf_max_new_tokens=6, hf_allow_cpu=True)
    llm = L.HFLocalLLM(s)
    assert isinstance(llm._generate("system", "prompt words", 4), str)
    import torch
    assert next(llm.model.parameters()).dtype == torch.bfloat16      # CPU loads in half precision
    assert L.HFLocalLLM(s).model is llm.model                       # loaded once per process
    built_pipeline.llm = llm                                        # random weights → never valid JSON
    a = built_pipeline.ask("Who won the seat in Bukit Contoh in the Johor election?")
    assert a.status == "answered" and "4,210" in a.text             # repaired once, then the extractive fallback
    assert any("not valid JSON" in line for line in a.guardrail_log) and any("fell back" in line for line in a.guardrail_log)
