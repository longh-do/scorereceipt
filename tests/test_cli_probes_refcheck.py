from __future__ import annotations

import asyncio
from pathlib import Path

import litellm
import pandas as pd
import pytest

from scorereceipt.budget import BudgetExceeded
from scorereceipt.cli import main
from scorereceipt.probes.base import EndpointClient, ProbeResult, write_results
from scorereceipt.refcheck import (
    BUILTIN_SOURCES,
    Candidate,
    check_bibtex,
    normalise_title,
    parse_bibtex,
    title_similarity,
)

FIX = Path(__file__).parent / "fixtures" / "harbor"
ENV = {"ANTHROPIC_API_KEY": "test-key-not-real-0000", "ANTHROPIC_WORKSPACE_ID": "workspace-test-0000"}


# ---- CLI
def test_cli_collect_and_stats(tmp_path, capsys):
    out = tmp_path / "t.parquet"
    assert main(["collect", str(FIX), "-o", str(out)]) == 0
    assert len(pd.read_parquet(out)) == 9
    assert main(["stats", str(out), "--by", "model", "--n-boot", "200"]) == 0
    assert "claude-haiku-5-5" in capsys.readouterr().out


def test_cli_endpoints_never_prints_values(monkeypatch, capsys):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    assert main(["endpoints"]) == 0
    text = capsys.readouterr().out
    assert "key set" in text and ENV["ANTHROPIC_API_KEY"] not in text and ENV["ANTHROPIC_WORKSPACE_ID"] not in text


# ---- probes
class FakeCompletion:
    def __init__(self, raise_exc=None):
        self.requests = []
        self.raise_exc = raise_exc

    async def __call__(self, **req):
        self.requests.append(req)
        if self.raise_exc:
            raise self.raise_exc
        return litellm.ModelResponse(model="claude-haiku-5-5", choices=[{
            "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
            usage={"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100})


def test_endpoint_client_sends_registry_settings(monkeypatch, fixture_registry):
    fake = FakeCompletion()
    monkeypatch.setattr(litellm, "acompletion", fake)
    ep = fixture_registry["anthropic/claude-haiku-5-5"]
    client = EndpointClient(ep, env=ENV, cap_usd=1.0)
    r = asyncio.run(client.chat([{"role": "user", "content": "ping"}], max_tokens=50))
    req = fake.requests[0]
    assert req["model"] == "anthropic/claude-haiku-5-5" and req["api_base"] == "https://api.anthropic.com"
    assert req["extra_headers"] == {"anthropic-workspace-id": "workspace-test-0000"}
    assert req["reasoning_effort"] == "medium" and "temperature" not in req and req["max_tokens"] == 50
    assert r.text == "pong" and r.input_tokens == 1000 and r.output_tokens == 100 and r.cost_usd > 0
    assert client.spent_usd == pytest.approx(r.cost_usd)


def test_endpoint_client_cap_and_errors(monkeypatch, fixture_registry):
    ep = fixture_registry["anthropic/claude-haiku-5-5"]
    monkeypatch.setattr(litellm, "acompletion", FakeCompletion(raise_exc=RuntimeError("boom")))
    r = asyncio.run(EndpointClient(ep, env=ENV).chat([{"role": "user", "content": "x"}]))
    assert r.error.startswith("RuntimeError") and r.text == ""
    client = EndpointClient(ep, env=ENV, cap_usd=0.0)
    with pytest.raises(BudgetExceeded):
        asyncio.run(client.chat([{"role": "user", "content": "x"}]))


def test_write_results(tmp_path):
    p = write_results([ProbeResult(probe="p", endpoint_id="e", item_id="1", ok=True, detail={"a": 1})], tmp_path / "r.parquet")
    df = pd.read_parquet(p)
    assert df.loc[0, "detail"] == '{"a": 1}' and bool(df.loc[0, "ok"])


# ---- refcheck
BIB = r"""
@comment{ignored}
@inproceedings{merrill2026tb,
  title = {Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in {Command Line} Interfaces},
  author = "Merrill, Mike and others",
  year = 2026,
  doi = {https://doi.org/10.1/abc},
}
@article{nowhere, title = "A Paper That " # "Does Not Exist", year = {2025}}
"""


def test_parse_bibtex():
    entries = parse_bibtex(BIB)
    assert [e.key for e in entries] == ["merrill2026tb", "nowhere"]
    assert entries[0].title.startswith("Terminal-Bench: Benchmarking") and "Command Line" in entries[0].title
    assert entries[0].doi == "10.1/abc" and entries[0].year == "2026"
    assert entries[1].title == "A Paper That Does Not Exist"


def test_titles_and_check(tmp_path):
    assert normalise_title(r"{\em Héllo}, World!") == "hello world"
    assert title_similarity("Terminal-Bench", "terminal bench") == 1.0
    bib = tmp_path / "x.bib"
    bib.write_text(BIB)

    def fake(entry):
        if entry.key == "merrill2026tb":
            return [Candidate(source="fake", title="Terminal-Bench: benchmarking agents on hard, realistic tasks in command line interfaces")]
        return []

    res = {r.key: r for r in check_bibtex(bib, sources=[fake])}
    assert res["merrill2026tb"].status == "resolved" and res["nowhere"].status == "not_found"
    with pytest.raises(NotImplementedError):
        check_bibtex(bib, sources=["crossref"])
    assert set(BUILTIN_SOURCES) == {"crossref", "openalex", "dblp", "acl", "s2"}


def test_run_refuses_to_start_when_the_estimate_is_above_the_cap(tmp_path, capsys, monkeypatch):
    from pathlib import Path

    from scorereceipt.collect import collect, write_parquet

    fixtures = Path(__file__).parent / "fixtures"
    profile = write_parquet(collect(fixtures / "harbor"), tmp_path / "profile.parquet")
    matrix = tmp_path / "m.yaml"
    matrix.write_text((Path(__file__).parents[1] / "matrices" / "example.yaml").read_text().replace(
        "cap_usd: 2", "cap_usd: 0.000001"))
    monkeypatch.setenv("SCORERECEIPT_WORKSPACE", str(tmp_path))
    assert main(["run", str(matrix), "--profile-from", str(profile)]) == 1
    out = capsys.readouterr().out
    assert "estimate $" in out and "refused: estimate" in out and "above the cap" in out
    assert not (tmp_path / "results").exists()  # refused before any folder or job was created
