"""Reference checker sources, matching, client and CLI, all offline.

Every HTTP answer comes from ``httpx.MockTransport`` (answers in tests/fixtures/refcheck/, shortened copies of what
each service returned in November 2026); a fake clock replaces sleeping.
"""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from scorereceipt import refcheck
from scorereceipt.cli import main
from scorereceipt.refcheck import (
    BibEntry,
    NetworkDisabled,
    RefClient,
    SourceUnavailable,
    acl_id_of,
    arxiv_id_of,
    check_bibtex,
    check_entry,
    clean_doi,
    parse_bibtex,
    url_of,
)

FIX = Path(__file__).parent / "fixtures" / "refcheck"
ATOM = "application/atom+xml; charset=utf-8"

BERT = r"""@inproceedings{devlin2019bert,
  title = {{BERT}: Pre-training of Deep Bidirectional Transformers for Language Understanding},
  author = {Devlin, Jacob and Chang, Ming-Wei and Lee, Kenton and Toutanova, Kristina},
  booktitle = {Proceedings of NAACL-HLT},
  year = {2019},
  doi = {10.18653/v1/N19-1423}
}"""
ATTENTION = r"""@inproceedings{vaswani2017attention,
  title = {Attention Is All You Need},
  author = {Vaswani, Ashish and Shazeer, Noam and others},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2017}
}"""
FAKE = r"""@article{nobody2025folding,
  title = {Recursive Gradient Folding for Self-Verifying Language Agents},
  author = {Nobody, Ann},
  journal = {Journal of Imaginary Results},
  year = {2025}
}"""


def fixture(name: str) -> str:
    return (FIX / name).read_text()


def answer(status: int = 200, body: str = "{}", content_type: str = "application/json",
           headers: dict | None = None) -> tuple:
    return status, body, {"content-type": content_type, **(headers or {})}


class Web:
    """A fake internet: (host, path) -> an answer, or a list served in turn (the last one repeats). Unknown
    routes answer 404. Every request is recorded."""

    def __init__(self, routes: dict[tuple[str, str], tuple | list[tuple]]):
        self.routes = {k: list(v) if isinstance(v, list) else [v] for k, v in routes.items()}
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answers = self.routes.get((request.url.host, request.url.path))
        if not answers:
            return httpx.Response(404, json={"message": "not found"})
        status, body, headers = answers.pop(0) if len(answers) > 1 else answers[0]
        return httpx.Response(status, text=body, headers=headers)

    def hosts(self) -> list[str]:
        return [r.url.host for r in self.requests]


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000_000.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def client_for(web: Web, tmp_path: Path, env: dict | None = None) -> tuple[RefClient, FakeClock]:
    clock = FakeClock()
    client = RefClient(cache_dir=tmp_path / "cache", transport=httpx.MockTransport(web), env=env or {},
                       sleep=clock.sleep, clock=clock.time)
    return client, clock


def entry(bib: str) -> BibEntry:
    return parse_bibtex(bib)[0]


NOTHING = {  # every source answers, and none knows the work
    ("api.crossref.org", "/works"): answer(body='{"status": "ok", "message": {"items": []}}'),
    ("api.openalex.org", "/autocomplete/works"): answer(body='{"meta": {}, "results": []}'),
    ("dblp.org", "/search/publ/api"): answer(body='{"result": {"hits": {"@total": "0"}}}'),
    ("export.arxiv.org", "/api/query"): answer(body=fixture("arxiv_empty.xml"), content_type=ATOM),
    ("api.semanticscholar.org", "/graph/v1/paper/search/match"): answer(404, '{"error": "Title match not found"}'),
}
CROSSREF_BERT = {("api.crossref.org", "/works/10.18653/v1/N19-1423"): answer(body=fixture("crossref_work_bert.json"))}


# ---- identifiers
def test_identifiers():
    def e(**fields):
        return BibEntry(key="k", kind="misc", fields=fields)

    assert clean_doi("https://doi.org/10.18653/v1/N19-1423.") == "10.18653/v1/N19-1423"
    assert clean_doi("doi:10.1145/3442188.3445922") == "10.1145/3442188.3445922" and clean_doi("n/a") is None
    assert arxiv_id_of(e(eprint="1706.03762v5", archiveprefix="arXiv")) == "1706.03762"
    assert arxiv_id_of(e(journal="arXiv preprint arXiv:2307.09288")) == "2307.09288"
    assert arxiv_id_of(e(journal="CoRR", volume="abs/1810.04805")) == "1810.04805"
    assert arxiv_id_of(e(url="https://arxiv.org/abs/hep-th/9901001v2")) == "hep-th/9901001"
    assert arxiv_id_of(e(doi="10.48550/arXiv.2307.09288")) == "2307.09288"
    assert arxiv_id_of(e(doi="10.1145/3442188.3445922")) is None
    assert acl_id_of(e(url="https://aclanthology.org/2023.acl-long.1/")) == "2023.acl-long.1"
    assert acl_id_of(e(doi="10.18653/v1/n19-1423")) == "N19-1423"
    assert acl_id_of(e(url="https://www.aclweb.org/anthology/P18-1001.pdf")) == "P18-1001"
    assert url_of(e(url="https://docs.example.com/a_b")) == "https://docs.example.com/a_b"
    assert url_of(e(howpublished=r"\url{https://github.com/Halluminate/WebBench}")) == "https://github.com/Halluminate/WebBench"
    assert url_of(e(note=r"Read at \href{https://x.org/a\_b}{the docs}.")) == "https://x.org/a_b"
    assert url_of(e(note="Tool list at https://github.com/github/github-mcp-server.")) == "https://github.com/github/github-mcp-server"
    assert url_of(e(howpublished="PR Newswire press release, 24 September 2026")) is None


# ---- one hit per source
def test_crossref_doi_hit(tmp_path):
    web = Web(CROSSREF_BERT)
    client, _ = client_for(web, tmp_path)
    r = check_entry(entry(BERT), [client.bind("crossref"), client.bind("s2")])
    assert (r.status, r.source, r.matched_by, r.differs) == ("verified", "crossref", "doi", [])
    assert r.candidate.year == "2019" and r.candidate.authors[0] == "Jacob Devlin"
    assert web.hosts() == ["api.crossref.org"]  # verified, so Semantic Scholar is never asked
    ua = web.requests[0].headers["user-agent"]
    assert ua == "scorereceipt-refcheck/0.1" and "@" not in ua and "mailto" not in str(web.requests[0].url)


@pytest.mark.parametrize("name, routes", [
    ("dblp", {("dblp.org", "/search/publ/api"): answer(body=fixture("dblp_search_attention.json"))}),
    ("arxiv", {("export.arxiv.org", "/api/query"): answer(body=fixture("arxiv_attention.xml"), content_type=ATOM)}),
    ("openalex", {("api.openalex.org", "/autocomplete/works"):
                  answer(body=fixture("openalex_autocomplete_attention.json")),
                  ("api.openalex.org", "/works/W2626778328"): answer(body=fixture("openalex_work_W2626778328.json"))}),
    ("s2", {("api.semanticscholar.org", "/graph/v1/paper/search/match"):
            answer(body=fixture("s2_match_attention.json"))}),
])
def test_title_search_hit(tmp_path, name, routes):
    web = Web(routes)
    client, _ = client_for(web, tmp_path)
    r = check_entry(entry(ATTENTION), [client.bind(name)])
    assert (r.status, r.source, r.matched_by) == ("verified", name, "title")
    assert r.matched_title.lower().startswith("attention is all you need") and r.similarity == 1.0
    if name == "openalex":  # one free autocomplete call, then only the record whose first author is Vaswani
        assert [q.url.path for q in web.requests] == ["/autocomplete/works", "/works/W2626778328"]
    if name == "arxiv":
        assert web.requests[0].url.params["search_query"] == 'ti:"attention is all you need"'


def test_acl_anthology_id_hit(tmp_path):
    web = Web({("aclanthology.org", "/N19-1423.bib"): answer(body=fixture("acl_N19-1423.bib"), content_type="text/plain")})
    client, _ = client_for(web, tmp_path)
    bib = BERT.replace("doi = {10.18653/v1/N19-1423}", "url = {https://aclanthology.org/N19-1423/}")
    r = check_entry(entry(bib), [client.bind("acl")])
    assert (r.status, r.source, r.matched_by) == ("verified", "acl", "acl id")
    assert r.candidate.authors[0] == "Devlin, Jacob" and "North American" in r.candidate.venue


def test_lookups_by_identifier(tmp_path):
    arxiv_entry = entry(r"@misc{v, title={Attention Is All You Need}, author={Ashish Vaswani}, year={2017},"
                        r" eprint={1706.03762}, archivePrefix={arXiv}}")
    web = Web({("export.arxiv.org", "/api/query"): answer(body=fixture("arxiv_attention.xml"), content_type=ATOM),
               ("api.semanticscholar.org", "/graph/v1/paper/DOI:10.18653/v1/N19-1423"):
               answer(body=fixture("s2_paper_bert.json"))})
    client, _ = client_for(web, tmp_path)
    r = check_entry(arxiv_entry, [client.bind("arxiv")])
    assert (r.status, r.matched_by) == ("verified", "arxiv id")
    assert web.requests[0].url.params["id_list"] == "1706.03762"
    r = check_entry(entry(BERT), [client.bind("s2")])
    assert (r.status, r.source, r.matched_by) == ("verified", "s2", "doi")


# ---- verdicts
def test_year_mismatch(tmp_path):
    client, _ = client_for(Web(CROSSREF_BERT), tmp_path)
    r = check_entry(entry(BERT.replace("2019", "2018")), [client.bind("crossref")])
    assert (r.status, r.differs) == ("mismatch", ["year"]) and "year: bib 2018, record 2019" in r.note


def test_fields_that_differ(tmp_path):
    client, _ = client_for(Web({("dblp.org", "/search/publ/api"):
                                answer(body=fixture("dblp_search_attention.json"))}), tmp_path)

    def check(bib: str):
        return check_entry(entry(bib), [client.bind("dblp")])

    r = check(ATTENTION.replace("Vaswani, Ashish", "Smith, John"))
    assert (r.status, r.differs) == ("mismatch", ["authors"]) and "bib Smith, record Ashish Vaswani" in r.note
    r = check(ATTENTION.replace("Advances in Neural Information Processing Systems", "Proceedings of ICML"))
    assert (r.status, r.differs) == ("mismatch", ["venue"])
    # dblp has the NeurIPS record (2017) and the CoRR record: the cited version decides, so 2018 is wrong ...
    assert check(ATTENTION.replace("2017", "2018")).differs == ["year"]


@pytest.mark.parametrize("booktitle, differs", [
    ("Proceedings of NAACL-HLT", []),
    ((r"Proceedings of the 2019 Conference of the North {A}merican Chapter of the {A}ssociation for "
      r"{C}omputational {L}inguistics"), []),  # BibTeX case protection, as in the live run that found the bug
    ("Proc. of the 2019 Conference of the North American Chapter of the ACL", []),
    ("Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics", ["venue"]),
])
def test_venue_names(tmp_path, booktitle, differs):
    client, _ = client_for(Web(CROSSREF_BERT), tmp_path)
    r = check_entry(entry(BERT.replace("Proceedings of NAACL-HLT", booktitle)), [client.bind("crossref")])
    assert r.differs == differs


def test_arxiv_version_may_be_a_year_off(tmp_path):
    # ... but when only the arXiv version is found, a venue year one later is accepted
    client, _ = client_for(Web({("export.arxiv.org", "/api/query"):
                                answer(body=fixture("arxiv_attention.xml"), content_type=ATOM)}), tmp_path)
    assert check_entry(entry(ATTENTION.replace("2017", "2018")), [client.bind("arxiv")]).status == "verified"
    assert check_entry(entry(ATTENTION.replace("2017", "2019")), [client.bind("arxiv")]).differs == ["year"]


def test_doi_of_another_work(tmp_path):
    web = Web({**CROSSREF_BERT,
               ("export.arxiv.org", "/api/query"): answer(body=fixture("arxiv_attention.xml"), content_type=ATOM)})
    client, _ = client_for(web, tmp_path)
    wrong = entry(ATTENTION.replace("year = {2017}", "year = {2017}, doi = {10.18653/v1/N19-1423}"))
    r = check_entry(wrong, [client.bind("crossref"), client.bind("arxiv")])
    assert (r.status, r.differs, r.source) == ("mismatch", ["doi"], "arxiv")
    assert "doi leads to «BERT: Pre-training" in r.note


def test_same_title_by_others_does_not_stop_the_search(tmp_path):
    # Crossref only has later reprints titled the same; OpenAlex has the paper itself
    web = Web({("api.crossref.org", "/works"): answer(body=fixture("crossref_query_attention.json")),
               ("api.openalex.org", "/autocomplete/works"): answer(body=fixture("openalex_autocomplete_attention.json")),
               ("api.openalex.org", "/works/W2626778328"): answer(body=fixture("openalex_work_W2626778328.json"))})
    client, _ = client_for(web, tmp_path)
    r = check_entry(entry(ATTENTION), [client.bind(n) for n in ("crossref", "openalex", "s2")])
    assert (r.status, r.source, r.tried) == ("verified", "openalex", ["crossref", "openalex"])
    assert "api.semanticscholar.org" not in web.hosts()


def test_not_found(tmp_path):
    web = Web(NOTHING)
    client, _ = client_for(web, tmp_path)
    r = check_entry(entry(FAKE), [client.bind(n) for n in refcheck.DEFAULT_SOURCES])
    assert r.status == "not_found" and r.candidate is None
    assert r.tried == list(refcheck.DEFAULT_SOURCES) and r.note.startswith("not found by crossref, openalex")
    assert r.note.endswith("the entry gives no DOI, arXiv id or URL, so only title searches were possible")
    assert len(web.requests) == 5  # acl, without an anthology id, reuses dblp's and crossref's answers


def test_acl_without_id_falls_back_to_dblp_and_crossref(tmp_path):
    web = Web({("dblp.org", "/search/publ/api"): answer(202, fixture("dblp_botcheck.html"), "text/html"),
               ("api.crossref.org", "/works"): answer(body=fixture("crossref_query_attention.json"))})
    client, _ = client_for(web, tmp_path)
    r = check_entry(entry(ATTENTION), [client.bind("acl")])
    assert r.tried == ["acl"] and r.source == "crossref" and r.differs == ["year"]  # the reprints, from 2025


# ---- the client: retries, skipping, pacing, cache
def test_retries_503_and_429_then_succeeds(tmp_path):
    web = Web({("api.crossref.org", "/works/10.18653/v1/N19-1423"): [
        answer(503, '{"message": "unavailable"}'),
        answer(429, '{"message": "slow down"}', headers={"retry-after": "7"}),
        answer(body=fixture("crossref_work_bert.json"))]})
    client, clock = client_for(web, tmp_path)
    assert check_entry(entry(BERT), [client.bind("crossref")]).status == "verified"
    assert client.requests == 3 and clock.sleeps == [2.0, 7.0]  # backoff, then the server's Retry-After


def test_rate_limited_host_is_skipped_after_retries(tmp_path):
    web = Web({("api.semanticscholar.org", "/graph/v1/paper/search/match"): answer(429, '{"message": "Too Many"}')})
    client, _ = client_for(web, tmp_path)
    r = check_entry(entry(ATTENTION), [client.bind("s2")])
    assert r.status == "error" and "HTTP 429" in r.note and len(web.requests) == 1 + client.retries
    r = check_entry(entry(BERT), [client.bind("s2")])
    assert "skipped for this run" in r.note and len(web.requests) == 1 + client.retries  # no new request


def test_bot_check_is_skipped_not_solved(tmp_path):
    web = Web({("dblp.org", "/search/publ/api"): answer(202, fixture("dblp_botcheck.html"), "text/html; charset=utf-8")})
    client, _ = client_for(web, tmp_path)
    with pytest.raises(SourceUnavailable, match="bot check"):
        client.bind("dblp")(entry(ATTENTION))
    r = check_entry(entry(BERT), [client.bind("dblp")])
    assert r.status == "error" and "bot check" in r.note
    assert len(web.requests) == 1 and client.skipped == {"dblp.org": "bot check or web page instead of data (HTTP 202)"}
    assert not list((tmp_path / "cache").glob("dblp.org/*.json"))  # the challenge page is not cached


def test_s2_key_pacing_and_no_key_on_disk(tmp_path):
    web = Web({("api.semanticscholar.org", "/graph/v1/paper/search/match"): answer(body=fixture("s2_match_attention.json")),
               ("api.semanticscholar.org", "/graph/v1/paper/DOI:10.18653/v1/N19-1423"):
               answer(body=fixture("s2_paper_bert.json"))})
    client, clock = client_for(web, tmp_path, env={"S2_API_KEY": "test-key-not-real-0000"})
    assert check_entry(entry(ATTENTION), [client.bind("s2")]).status == "verified"
    assert check_entry(entry(BERT), [client.bind("s2")]).status == "verified"
    assert [q.headers.get("x-api-key") for q in web.requests] == ["test-key-not-real-0000"] * 2
    assert clock.sleeps == [10.0]  # the second request waited out Semantic Scholar's 10 s
    on_disk = "".join(p.read_text() for p in (tmp_path / "cache").rglob("*.json"))
    assert "test-key-not-real-0000" not in on_disk and "1706.03762" in on_disk
    # the pause holds across runs: a new client waits for the last request of the old one
    again, clock2 = client_for(web, tmp_path)
    again.get("https://api.semanticscholar.org/graph/v1/paper/ARXIV:1810.04805")
    assert clock2.sleeps == [10.0]


def test_second_run_is_served_from_the_cache(tmp_path):
    bib = tmp_path / "refs.bib"
    bib.write_text(BERT + "\n" + ATTENTION + "\n" + FAKE)
    web = Web({**NOTHING, **CROSSREF_BERT,
               ("export.arxiv.org", "/api/query"): answer(body=fixture("arxiv_attention.xml"), content_type=ATOM)})
    first, _ = client_for(web, tmp_path)
    before = check_bibtex(bib, sources=["crossref", "arxiv"], client=first)
    sent = len(web.requests)
    assert [r.status for r in before] == ["verified", "verified", "not_found"] and sent > 0
    second, _ = client_for(web, tmp_path)
    after = check_bibtex(bib, sources=["crossref", "arxiv"], client=second)
    assert len(web.requests) == sent and second.requests == 0 and second.cache_hits == first.requests
    assert [r.model_dump() for r in after] == [r.model_dump() for r in before]


def test_network_is_opt_in(tmp_path):
    bib = tmp_path / "a.bib"
    bib.write_text(BERT)
    with pytest.raises(NetworkDisabled):
        check_bibtex(bib)
    with pytest.raises(NotImplementedError):  # what the pre-H6 stubs raised
        refcheck.crossref(entry(BERT))


# ---- command line
def test_cli_table_and_report(tmp_path, monkeypatch, capsys):
    bib = tmp_path / "paper.bib"
    bib.write_text(BERT + "\n" + FAKE)
    web = Web({**NOTHING, **CROSSREF_BERT})
    real = refcheck.RefClient
    monkeypatch.setattr(refcheck, "RefClient", lambda: real(cache_dir=tmp_path / "cache", env={},
                                                            transport=httpx.MockTransport(web), sleep=lambda s: None))
    assert main(["refcheck", str(bib)]) == 1  # one entry is not found
    out = capsys.readouterr().out
    assert "devlin2019bert" in out and "not_found" in out and "nobody2025folding" in out
    report = json.loads((tmp_path / "paper.refcheck.json").read_text())
    assert report["counts"] == {"verified": 1, "not_found": 1} and report["requests"] == len(web.requests)
    assert [r["status"] for r in report["results"]] == ["verified", "not_found"]
    assert main(["refcheck", str(bib), "-o", str(tmp_path / "again.json")]) == 1
    assert json.loads((tmp_path / "again.json").read_text())["requests"] == 0  # all from the cache
    assert main(["refcheck", str(tmp_path / "missing.bib")]) == 2


DOCS = r"""@misc{vendor2026refusals,
  author = {{Example Vendor}},
  title = {Refusals and Fallback: How Refusals Are Billed},
  year = {2026},
  url = {https://docs.example.com/refusals}
}"""
DOCS_PAGE = ("<html><head><title>Refusals and fallback - Example Docs</title><script>var x = 1;</script></head>"
             "<body><h1>Refusals and fallback</h1><h2>How refusals are billed</h2></body></html>")


def test_web_source_resolves_a_page_that_carries_the_cited_title(tmp_path):
    web = Web({("docs.example.com", "/refusals"): answer(body=DOCS_PAGE, content_type="text/html; charset=utf-8")})
    client, _ = client_for(web, tmp_path)
    result = check_entry(entry(DOCS), [client.bind("web")])
    assert result.status == "resolved" and result.source == "web" and result.url == "https://docs.example.com/refusals"
    assert "docs.example.com" not in client.skipped  # an HTML page is not a bot check for this source


def test_a_page_without_the_cited_title_is_reachable_and_a_missing_page_is_not_found(tmp_path):
    other = "<html><head><title>Pricing</title></head><body>Nothing about it</body></html>"
    web = Web({("docs.example.com", "/refusals"): answer(body=other, content_type="text/html")})
    client, _ = client_for(web, tmp_path)
    r = check_entry(entry(DOCS), [client.bind("web")])
    assert (r.status, r.source, r.matched_title, r.url) == ("reachable", "web", "Pricing", "https://docs.example.com/refusals")
    assert "page title «Pricing»" in r.note and r.candidate.page
    gone, _ = client_for(Web({}), tmp_path / "gone")
    assert check_entry(entry(DOCS), [gone.bind("web")]).status == "not_found"


def test_a_database_record_outranks_a_page_that_loads_without_the_title(tmp_path):
    def page(e):
        return [refcheck.Candidate(source="web", title="Pricing", url="https://docs.example.com/refusals", page=True)]

    def record(e):
        return [refcheck.Candidate(source="db", title=e.title, year="2026")]

    assert check_entry(entry(DOCS), [page, record]).status == "resolved"  # the record lists no authors


def test_web_source_leaves_entries_with_identifiers_to_the_databases(tmp_path):
    client, _ = client_for(Web({}), tmp_path)
    assert refcheck.web(entry(BERT + "\n").model_copy(update={"fields": {**entry(BERT).fields, "url": "https://x.org"}}),
                        client) == []
    assert client.requests == 0


PYPI_BIB = r"""@misc{receipts2026,
  author = {{someone}},
  title = {inspect-receipts: Emit verifiable receipts from evals},
  year = {2026},
  url = {https://pypi.org/project/inspect-receipts/}
}"""
ONE_WORD = r"""@misc{litellm2026,
  author = {{BerriAI}},
  title = {{LiteLLM}},
  year = {2026},
  url = {https://github.com/BerriAI/litellm}
}"""


def test_web_source_uses_pypis_json_api_and_accepts_a_distinctive_one_word_name(tmp_path):
    info = {"info": {"name": "inspect-receipts", "summary": "Emit verifiable receipts from evals"}}
    web = Web({("pypi.org", "/pypi/inspect-receipts/json"): answer(body=json.dumps(info)),
               ("github.com", "/BerriAI/litellm"): answer(body="<title>BerriAI/litellm</title><h1>LiteLLM</h1>",
                                                          content_type="text/html")})
    client, _ = client_for(web, tmp_path)
    assert check_entry(entry(PYPI_BIB), [client.bind("web")]).status == "resolved"
    assert check_entry(entry(ONE_WORD), [client.bind("web")]).status == "resolved"
    assert [r.url.path for r in web.requests] == ["/pypi/inspect-receipts/json", "/BerriAI/litellm"]


WEBBENCH = r"""@misc{webbench,
  title = {{WebBench}: A Real-World Benchmark for Browser Agents},
  author = {Halluminate},
  year = {2025},
  howpublished = {\url{https://github.com/Halluminate/WebBench}},
  note = {MIT licence; accessed November 2026}
}"""


def test_web_source_follows_a_link_given_in_howpublished(tmp_path):
    web = Web({("github.com", "/Halluminate/WebBench"): answer(body="<title>Halluminate/WebBench</title><h1>WebBench</h1>",
                                                               content_type="text/html")})
    client, _ = client_for(web, tmp_path)
    r = check_entry(entry(WEBBENCH), [client.bind("web")])
    assert (r.status, r.url) == ("resolved", "https://github.com/Halluminate/WebBench")
    assert r.matched_title == "WebBench: A Real-World Benchmark for Browser Agents"  # without BibTeX's braces


NEW_ARXIV = r"""@misc{vaswani2017attention,
  title = {Attention Is All You Need},
  author = {Vaswani, Ashish and Shazeer, Noam},
  year = {2017},
  howpublished = {arXiv preprint arXiv:1706.03762},
  url = {https://arxiv.org/abs/1706.03762}
}"""


def test_datacite_confirms_an_arxiv_id_while_arxivs_api_throttles(tmp_path):
    web = Web({("export.arxiv.org", "/api/query"): answer(429, "Rate exceeded."),
               ("api.datacite.org", "/dois/10.48550/arXiv.1706.03762"): answer(body=fixture("datacite_doi_attention.json"))})
    client, _ = client_for(web, tmp_path)
    r = check_entry(entry(NEW_ARXIV), [client.bind("arxiv"), client.bind("datacite")])
    assert (r.status, r.source, r.matched_by, r.doi) == ("verified", "datacite", "arxiv id", "10.48550/arxiv.1706.03762")
    assert r.candidate.authors[:2] == ["Ashish Vaswani", "Noam Shazeer"] and "export.arxiv.org" in client.skipped
    assert refcheck.datacite(entry(FAKE), client) == []  # no DOI or arXiv id: no request
    assert web.hosts().count("api.datacite.org") == 1


def test_control_entries_are_not_references():
    bib = r"""@IEEEtranBSTCTL{IEEEexample:BSTcontrol,
  CTLuse_forced_etal = "yes",
  CTLmax_names_forced_etal = "6"
}
""" + FAKE
    assert [e.key for e in parse_bibtex(bib)] == ["nobody2025folding"]
