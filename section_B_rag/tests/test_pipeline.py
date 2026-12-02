"""End-to-end, fully offline (local embeddings + extractive answers) on SYNTHETIC fixtures."""


def test_answers_in_scope_with_title_and_date_citations(built_pipeline):
    a = built_pipeline.ask("What were the key issues raised in the Johor campaign?")
    assert a.status == "answered" and a.citations
    assert "[1]" in a.text
    assert any("Cost of living" in c.title and c.published_date == "05 Mar 2022" for c in a.citations)


def test_answers_seat_result_with_exact_figures(built_pipeline):
    a = built_pipeline.ask("Who won the seat in Bukit Contoh in the Johor election?")
    assert a.status == "answered" and "Candidate A" in a.text and "4,210" in a.text
    assert a.citations[0].title.startswith("[SYNTHETIC] Candidate A wins")


def test_does_not_hallucinate_unindexed_seat(built_pipeline):
    a = built_pipeline.ask("Who won the seat in Pulai?")          # in scope, but no indexed article covers it
    assert a.status == "no_context" and not a.citations


def test_declines_out_of_scope(built_pipeline):
    for q in ["Did JDT win the match last night?", "What is the share price of Maybank?", "Who won the Sabah state election?"]:
        assert built_pipeline.ask(q).status == "out_of_scope"
    assert built_pipeline.ask("Which party should I vote for?").status == "refused"


def test_hallucinating_llm_is_caught_and_replaced(built_pipeline):
    class LyingLLM:
        generative, name = True, "stub"
        calls = 0
        def classify_scope(self, q): return None
        def answer(self, q, passages, feedback=""):
            LyingLLM.calls += 1
            return {"answerable": True, "answer": "Candidate A won by 9,999 votes [1]. You should vote for Alpha [1].", "cited_passages": [1]}
    built_pipeline.llm = LyingLLM()
    a = built_pipeline.ask("Who won the seat in Bukit Contoh in the Johor election?")
    assert LyingLLM.calls == 2                                     # one repair attempt
    assert a.status == "answered" and "9,999" not in a.text and "vote for" not in a.text
    assert any("fell back" in line for line in a.guardrail_log)


def test_unclear_question_uses_llm_classifier(built_pipeline):
    class Classifier:
        generative, name = False, "stub"
        def classify_scope(self, q): return {"label": "off_topic", "reason": "general knowledge"}
        def answer(self, q, p, feedback=""): raise AssertionError("should not be called")
    built_pipeline.llm = Classifier()
    assert built_pipeline.ask("What is the capital of France?").status == "out_of_scope"
