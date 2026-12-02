from datetime import date

from conftest import FIX
from johor_rag.config import Settings
from johor_rag.ingestion.crawler import StarCrawler, load_articles, save_articles, url_date
from johor_rag.ingestion.extractor import extract_article
from johor_rag.ingestion.relevance import is_relevant


def test_jsonld_extraction_preserves_metadata_and_strips_boilerplate():
    a = extract_article((FIX / "article_jsonld.html").read_text(), "https://www.thestar.com.my/news/nation/2022/03/13/x")
    assert a.title == "[SYNTHETIC] Candidate A wins Bukit Contoh seat in Johor polls"   # JSON-LD headline, suffix-free
    assert a.published_at.startswith("2022-03-13") and a.published_date == "13 Mar 2022"
    assert a.author == "Test Reporter" and a.section == "Nation"
    assert len(a.body) == 2 and not any("Follow us" in p or p == "Related stories" for p in a.body)
    assert is_relevant(a)


def test_meta_fallback_and_relevance_filter_rejects_sport():
    a = extract_article((FIX / "article_meta_only.html").read_text(), "https://www.thestar.com.my/sport/football/2022/03/10/y")
    assert a.title.startswith("[SYNTHETIC] Johor football") and a.section == "Sport" and a.author == "Sports Desk"
    assert not is_relevant(a)            # mentions Johor, but no election signal


def test_listing_discovery_and_date_window(tmp_path):
    s = Settings(date_from="2022-01-01", date_to="2022-04-30", data_dir=tmp_path)
    c = StarCrawler(s)
    links = c.links_from_listing((FIX / "listing.html").read_text(), "https://www.thestar.com.my/tag/johor+polls")
    assert len(links) == 3                                   # tag page and other domain excluded, trailing slash normalised
    assert sorted(u for u in links if c.in_range(u)) == [
        "https://www.thestar.com.my/news/nation/2022/03/12/johor-polls-headline-one",
        "https://www.thestar.com.my/news/nation/2022/03/13/johor-polls-headline-two"]
    assert url_date("https://www.thestar.com.my/news/nation/2022/03/12/abc") == date(2022, 3, 12)


def test_incremental_save_only_appends_new(tmp_path):
    arts = load_articles(FIX / "sample_articles.jsonl")
    p = tmp_path / "a.jsonl"
    assert save_articles(arts[:3], p) == 3
    assert save_articles(arts, p, append=True) == 2
    assert len(load_articles(p)) == 5
