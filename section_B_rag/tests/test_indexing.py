from conftest import FIX
from johor_rag.indexing.chunker import chunk_article
from johor_rag.indexing.store import BM25
from johor_rag.ingestion.crawler import load_articles


def test_chunks_keep_metadata_header_and_overlap():
    art = load_articles(FIX / "sample_articles.jsonl")[0]
    chunks = chunk_article(art, target_words=60, overlap_words=15)
    assert len(chunks) >= 2
    for c in chunks:
        assert c.title == art.title and c.published_date == "05 Mar 2022" and c.url == art.url and c.author
        assert c.embed_text.startswith(f"Title: {art.title}\nPublished: 05 Mar 2022")
        assert len(c.text.split()) <= 60 + 40
    assert [c.position for c in chunks] == list(range(len(chunks)))
    # overlap: the last sentence of each chunk is carried into the start of the next one
    for i in range(len(chunks) - 1):
        last_sentence = chunks[i].text.replace("\n", " ").split(". ")[-1]
        assert chunks[i + 1].text.startswith(last_sentence[:40])
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_bm25_prefers_exact_names():
    bm = BM25(["Candidate A won Bukit Contoh", "turnout was 55 per cent", "manifesto promises buses"])
    assert bm.scores("Who won Bukit Contoh?").argmax() == 0
