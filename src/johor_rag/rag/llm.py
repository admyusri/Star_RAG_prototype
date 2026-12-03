"""Generation backends. All return the same JSON shape: {answerable, answer, cited_passages}.

* `GeminiLLM`: Gemini with JSON-schema-constrained output, either on Vertex AI (production; needs billing) or through a free
  Google AI Studio API key (prototype). Retries on free-tier rate limits.
* `HFLocalLLM`: an open-source instruction model (default Qwen2.5-3B-Instruct) run with Hugging Face transformers on Colab's
  free GPU. Small models format JSON less reliably, so output is parsed leniently and the pipeline repairs or falls back.
* `ExtractiveLLM`: no-model fallback that answers by selecting the most relevant sentences from retrieved passages and
  citing them. It cannot hallucinate (every sentence is copied from a source), which makes it ideal for tests and
  offline demos, and a safe fallback when a generated answer fails a guardrail.
"""
from __future__ import annotations

import json
import logging
import re
import time

from ..config import Settings
from ..indexing.store import tokenize
from .prompts import ANSWER_SCHEMA, ANSWER_SYSTEM, ANSWER_USER, SCOPE_SCHEMA, SCOPE_SYSTEM

log = logging.getLogger(__name__)
SCOPE_LABELS = set(SCOPE_SCHEMA["properties"]["label"]["enum"])
JSON_REMINDER = ('\n\nRespond with ONLY a JSON object and no other text, e.g. '
                 '{"answerable": true, "answer": "... [1]", "cited_passages": [1]}')


def format_passages(passages: list[dict]) -> str:
    return "\n\n".join(f"[{p['ref']}] {p['title']} (The Star, {p['date']}, {p['section']})\n{p['text']}" for p in passages)


def extract_json(text: str) -> dict:
    """First JSON object in `text`, tolerating code fences and chatter around it. Raises ValueError if none."""
    text = re.sub(r"```(?:json)?", "", text or "")
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError("model output contained no JSON object")


def parse_answer(text: str) -> dict:
    """Validate and normalise an answer JSON (string booleans, string passage numbers...)."""
    obj = extract_json(text)
    if "answer" not in obj and "answerable" not in obj:
        raise ValueError("JSON lacks the 'answer' and 'answerable' keys")
    answerable = obj.get("answerable", True)
    if isinstance(answerable, str):
        answerable = answerable.strip().lower() in ("true", "yes", "1")
    cited = []
    for x in obj.get("cited_passages") or []:
        try:
            cited.append(int(str(x).strip("[] ")))
        except ValueError:
            continue
    return {"answerable": bool(answerable), "answer": str(obj.get("answer") or ""), "cited_passages": cited}


def parse_scope(text: str) -> dict | None:
    try:
        obj = extract_json(text)
    except ValueError:
        return None
    label = str(obj.get("label", "")).strip().lower()
    return {"label": label, "reason": str(obj.get("reason", ""))} if label in SCOPE_LABELS else None


def _answer_prompt(question: str, passages: list[dict], feedback: str) -> str:
    prompt = ANSWER_USER.format(question=question, passages=format_passages(passages))
    if feedback:
        prompt += f"\n\nYour previous answer failed validation: {feedback}\nFix it, following every rule."
    return prompt


class GeminiLLM:
    generative = True
    RETRYABLE = ("429", "RESOURCE_EXHAUSTED", "500", "503", "UNAVAILABLE", "DEADLINE_EXCEEDED")

    def __init__(self, settings: Settings, backend: str = "vertex"):
        from google import genai
        from google.genai import types
        self.types = types
        self.model = settings.gemini_model
        if backend == "vertex":
            settings.require_gcp()
            self.client = genai.Client(vertexai=True, project=settings.gcp_project, location=settings.gcp_location)
            self.name = f"vertex:{self.model}"
        else:
            self.client = genai.Client(api_key=settings.require_gemini_key())
            self.name = f"gemini-api:{self.model}"
        self.use_schema = True
        self.max_attempts = 4

    def _json_text(self, system: str, prompt: str, schema: dict, temperature: float) -> str:
        for attempt in range(self.max_attempts):
            cfg = dict(system_instruction=system, temperature=temperature, response_mime_type="application/json",
                       max_output_tokens=4096)       # headroom: on "thinking" models, reasoning tokens count against this
            if self.use_schema:
                cfg["response_json_schema"] = schema
            try:
                resp = self.client.models.generate_content(model=self.model, contents=prompt,
                                                           config=self.types.GenerateContentConfig(**cfg))
                return resp.text or ""
            except Exception as exc:
                msg = str(exc)
                if self.use_schema and "schema" in msg.lower() and ("400" in msg or "INVALID_ARGUMENT" in msg):
                    log.warning("Model rejected the JSON schema; retrying with JSON mode only")
                    self.use_schema = False                  # the prompt itself still specifies the keys
                    continue
                if any(code in msg for code in self.RETRYABLE) and attempt < self.max_attempts - 1:
                    wait = min(60, 8 * 2 ** attempt)        # free-tier rate limits reset within a minute
                    log.warning("Gemini busy or rate-limited; retrying in %ds", wait)
                    time.sleep(wait)
                    continue
                raise
        raise RuntimeError("Gemini call failed after retries")

    def classify_scope(self, question: str) -> dict | None:
        return parse_scope(self._json_text(SCOPE_SYSTEM, f"Question: {question}", SCOPE_SCHEMA, 0.0))

    def answer(self, question: str, passages: list[dict], feedback: str = "") -> dict:
        prompt = _answer_prompt(question, passages, feedback)
        if not self.use_schema:
            prompt += JSON_REMINDER
        return parse_answer(self._json_text(ANSWER_SYSTEM, prompt, ANSWER_SCHEMA, 0.1))


_HF_CACHE: dict = {}


class HFLocalLLM:
    """Open-source chat model run locally with transformers (free on Colab's T4 GPU).

    Default Qwen/Qwen2.5-3B-Instruct: Apache-2.0, no Hugging Face login needed, ~6 GB in float16, follows JSON instructions
    reasonably well. Other text chat models can be set via HF_MODEL; gated ones need `huggingface-cli login` and an
    accepted licence. A 7B model in float16 does not fit a free T4 GPU.
    """
    generative = True

    def __init__(self, settings: Settings):
        self.model_name = settings.hf_model
        self.max_new_tokens = settings.hf_max_new_tokens
        self.name = f"hf:{self.model_name}"
        if self.model_name not in _HF_CACHE:               # load once per process; re-running a cell doesn't reload
            _HF_CACHE[self.model_name] = self._load(self.model_name, settings.hf_allow_cpu)
        self.tok, self.model = _HF_CACHE[self.model_name]

    @staticmethod
    def _load(name: str, allow_cpu: bool = False):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        cuda = torch.cuda.is_available()
        if not cuda and not allow_cpu:
            raise RuntimeError(
                "No GPU found. Loading an open model on the CPU needs far more memory than a free Colab session has "
                "(a 3B model ≈ 12 GB), which crashes the runtime. In Colab use Runtime → Change runtime type → T4 GPU and "
                "re-run from Step 1, or choose the Gemini API key mode. (Set HF_ALLOW_CPU=true to force CPU loading.)")
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        dtype_kw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"     # renamed in transformers 4.56
        kwargs = {dtype_kw: torch.float16 if cuda else torch.bfloat16}         # half precision: half the memory
        tok = AutoTokenizer.from_pretrained(name)
        if cuda:
            try:      # stream weights straight onto the GPU, so system RAM never holds the whole model
                model = AutoModelForCausalLM.from_pretrained(name, device_map="cuda", **kwargs)
            except (ImportError, ValueError) as exc:        # `accelerate` missing: load, then move
                log.warning("device_map unavailable (%s); loading via CPU first", exc)
                model = AutoModelForCausalLM.from_pretrained(name, **kwargs).to("cuda")
        else:
            log.warning("Running %s on CPU in bfloat16: expect minutes per answer.", name)
            model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
        return tok, model.eval()

    def _generate(self, system: str, prompt: str, max_new_tokens: int) -> str:
        import torch
        # System text goes into the user turn: some chat templates (e.g. Gemma) have no system role.
        messages = [{"role": "user", "content": f"{system}\n\n{prompt}"}]
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def classify_scope(self, question: str) -> dict | None:
        prompt = (f"Question: {question}\n\nRespond with ONLY a JSON object: "
                  '{"label": "johor_election | other_election | opinion_seeking | off_topic", "reason": "..."}')
        return parse_scope(self._generate(SCOPE_SYSTEM, prompt, 80))    # None (unparseable) → evidence gate decides

    def answer(self, question: str, passages: list[dict], feedback: str = "") -> dict:
        prompt = _answer_prompt(question, passages, feedback) + JSON_REMINDER
        return parse_answer(self._generate(ANSWER_SYSTEM, prompt, self.max_new_tokens))


class ExtractiveLLM:
    generative = False
    name = "extractive"

    def classify_scope(self, question: str) -> None:
        return None  # no classifier offline; rules + retrieval gate decide

    @staticmethod
    def _stem(t: str) -> str:
        for suf in ("ing", "ed", "es", "s"):
            if t.endswith(suf) and len(t) - len(suf) >= 4:
                t = t[: -len(suf)]
                break
        return t[:-1] if t.endswith("e") and len(t) > 4 else t

    def answer(self, question: str, passages: list[dict], feedback: str = "", max_sentences: int = 3) -> dict:
        from .guardrails import GENERIC_TERMS
        stem = self._stem
        q_all = {stem(t) for t in tokenize(question)}
        q_spec = {stem(t) for t in tokenize(question) if t not in GENERIC_TERMS} or q_all
        need = max(1, round(0.6 * len(q_spec)))            # a sentence must cover most of the *specific* terms
        sents = [(p["ref"], pos, s.strip()) for p in passages for pos, s in enumerate(re.split(r"(?<=[.!?])\s+", p["text"]))]
        df = {}
        for _, _, s in sents:
            for t in {stem(x) for x in tokenize(s)}:
                df[t] = df.get(t, 0) + 1
        scored = []
        for ref, pos, s in sents:
            toks = {stem(x) for x in tokenize(s)}
            if len(s.split()) < 6 or len(q_spec & toks) < need:
                continue
            idf = sum(1.0 / df[t] for t in q_all & toks)          # rare shared terms count more than "johor"/"election"
            scored.append((idf, -ref, -pos, s, ref))
        scored.sort(reverse=True)
        picked = []
        for _, _, _, s, ref in scored[:max_sentences]:
            if s not in {x for x, _ in picked}:
                picked.append((s, ref))
        if not picked:
            return {"answerable": False, "answer": "", "cited_passages": []}
        text = " ".join(f"{s.rstrip()} [{r}]" for s, r in picked)
        return {"answerable": True, "answer": "From The Star's coverage: " + text, "cited_passages": sorted({r for _, r in picked})}


def make_llm(settings: Settings):
    p = settings.llm_provider
    if p == "vertex":
        return GeminiLLM(settings, "vertex")
    if p == "gemini_api":
        return GeminiLLM(settings, "api")
    if p == "hf_local":
        return HFLocalLLM(settings)
    if p == "extractive":
        return ExtractiveLLM()
    raise ValueError(f"Unknown LLM_PROVIDER {p!r}. Use vertex | gemini_api | hf_local | extractive.")
