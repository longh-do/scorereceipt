"""Command line: ``scorereceipt <command>``.

    scorereceipt collect ROOT [-o trials.parquet] [--no-running]   Harbor job folders -> trial table
    scorereceipt status ROOT                                       per job: pass, fail, refused, infra, running, cost
    scorereceipt endpoints [--check]                               registry entries; whether each key variable is set
    scorereceipt plan MATRIX.yaml [--profile-from TRIALS.parquet]  cells, trials, and a cost estimate
    scorereceipt run MATRIX.yaml [--dry-run] [--profile-from T.parquet]  run the matrix (estimate, cap, breaker)
    scorereceipt stats TRIALS.parquet [--by COL ...]               pass rates with task-bootstrap intervals
    scorereceipt receipt TRIALS.parquet --where COL=VALUE ...      itemised receipt for one arm (Markdown and JSON)
    scorereceipt report TRIALS.parquet --by COL ... -o DIR         tables (CSV, LaTeX) and a figure for a paper
    scorereceipt demo                                              receipts from bundled sample results (offline)
    scorereceipt scrub SRC DST [--deny WORD ...]                   copy a results tree with secrets removed
    scorereceipt refcheck FILE.bib [-o REPORT.json]                 check each entry against Crossref, arXiv, ...

Probe modules add their own sub-commands with ``register(name, add_arguments, handler)``. Nothing here prints a
key or header value.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

_EXTRA: dict[str, tuple[Callable[[argparse.ArgumentParser], None], Callable[[argparse.Namespace], int]]] = {}


def register(name: str, add_arguments: Callable[[argparse.ArgumentParser], None],
             handler: Callable[[argparse.Namespace], int]) -> None:
    """Add a sub-command (used by probe modules)."""
    _EXTRA[name] = (add_arguments, handler)


def _collect(a: argparse.Namespace) -> int:
    from scorereceipt.collect import collect, write_parquet
    from scorereceipt.endpoints import load_endpoints

    df = collect(a.root, registry=load_endpoints(), include_running=not a.no_running)
    out = Path(a.output) if a.output else Path(a.root) / "trials.parquet"
    write_parquet(df, out)
    print(f"{len(df)} trials -> {out}")
    return 0


def _status(a: argparse.Namespace) -> int:
    from scorereceipt.collect import collect

    df = collect(a.root)
    if df.empty:
        print("no trials found")
        return 0
    df["refused"] = df["failure_cause"].eq("agent_refused_task")
    g = df.groupby("job_name").agg(trials=("trial_id", "size"), passed=("outcome", lambda s: (s == "pass").sum()),
                                   failed=("outcome", lambda s: (s == "fail").sum()), refused=("refused", "sum"),
                                   infra=("outcome", lambda s: (s == "infra").sum()),
                                   running=("outcome", lambda s: (s == "running").sum()),
                                   cost_usd=("cost_usd", "sum"))
    scored = df[df["scored"]]
    g["pass_rate"] = scored.groupby("job_name")["success"].mean()
    print(g.round(3).to_string())
    print(f"total reported model cost ${df['cost_usd'].sum():.2f}")
    return 0


def _endpoints(a: argparse.Namespace) -> int:
    from scorereceipt.endpoints import check_environment, load_endpoints

    reg = load_endpoints()
    for ep_id, ep in reg.items():
        p = ep.prices
        price = f"${p.input:g}/${p.output:g} per M" if p else "no prices"
        key = "key set" if ep.key_present() else f"{ep.key_env} not set"
        print(f"{ep_id:44s} effort={ep.effort or '-':7s} {price:22s} {key:28s} verified={ep.verified or '-'}")
    if a.check:
        problems = check_environment()
        print("environment:", "ok" if not problems else "; ".join(problems))
        return 1 if problems else 0
    return 0


def _plan(a: argparse.Namespace) -> int:
    from scorereceipt.budget import estimate, measured_profiles
    from scorereceipt.endpoints import load_endpoints
    from scorereceipt.matrix import expand, load_benchmarks, load_matrix

    m = load_matrix(a.matrix)
    reg = load_endpoints()
    cells = expand(m, load_benchmarks(), reg)
    for c in cells:
        print(f"{c.job_name:64s} {len(c.tasks):3d} tasks, {c.n_concurrent} at a time")
    print(f"{len(cells)} jobs, {sum(len(c.tasks) for c in cells)} trials")
    if a.profile_from:
        import pandas as pd

        prof = measured_profiles(pd.read_parquet(a.profile_from))
        est = estimate(cells, reg, prof)
        print(f"estimate ${est.cost_usd:.2f}" + (f" (no profile or price for {est.missing_prices})" if est.missing_prices else ""))
        if m.cap_usd is not None and est.cost_usd > m.cap_usd:
            print(f"above the cap ${m.cap_usd:.2f}")
            return 1
    return 0


def _run(a: argparse.Namespace) -> int:
    from scorereceipt.run import run_matrix

    profile = None
    if a.profile_from:
        import pandas as pd

        from scorereceipt.budget import measured_profiles

        profile = measured_profiles(pd.read_parquet(a.profile_from))
    s = run_matrix(a.matrix, experiment=a.experiment, dry_run=a.dry_run, profile=profile)
    if s.estimate_usd is not None:
        print(f"estimate ${s.estimate_usd:.2f}")
    for o in s.outcomes:
        print(f"[{o.lane}] {o.job}: {o.outcome}")
    if s.refused:
        print("refused:", s.refused)
        return 1
    return 0


def _report(a: argparse.Namespace) -> int:
    import pandas as pd

    from scorereceipt.report import write_report

    df = pd.read_parquet(a.trials)
    for kv in a.where or []:
        col, val = kv.split("=", 1)
        df = df[df[col].astype("string") == val]
    missing = [c for c in a.by if c not in df.columns]
    if missing:
        print(f"unknown column(s): {', '.join(missing)}")
        return 2
    for path in write_report(df, a.by, a.output, n_boot=a.n_boot, title=a.title).values():
        print(path)
    return 0


def _stats(a: argparse.Namespace) -> int:
    import pandas as pd

    from scorereceipt import stats

    df = pd.read_parquet(a.trials)
    by = a.by or ["model", "effort"]
    for col in by:
        if col not in df.columns:
            print(f"unknown column {col}")
            return 2
    scored = df[df["scored"]]
    pr = stats.pass_rate(scored, by)
    ci = stats.bootstrap_ci(scored, by, n_boot=a.n_boot, seed=0)
    print(pr.merge(ci, on=by, how="left").round(3).to_string(index=False))
    return 0


def _scrub(a: argparse.Namespace) -> int:
    from scorereceipt.scrub import find_leaks, scrub_tree

    report = scrub_tree(a.src, a.dst, deny_words=a.deny or ())
    leaks = find_leaks(a.dst, deny_words=a.deny or ())
    print(report)
    print(f"leaks left: {len(leaks)}")
    return 1 if leaks else 0


def _refcheck(a: argparse.Namespace) -> int:
    """One row per entry as it is checked, then a JSON report next to the .bib (or at -o).

    Exit status 1 when an entry is a mismatch, not found or an error, so scripts can stop on it. A ``reachable``
    entry (its URL loads, but the page does not carry the cited title) is listed with the page's own title for a
    person to check, and does not fail the run.
    """
    import json
    from collections import Counter
    from datetime import UTC, datetime

    from scorereceipt import refcheck

    bib = Path(a.bib)
    if not bib.is_file():
        print(f"no such file: {bib}")
        return 2
    out = Path(a.output) if getattr(a, "output", None) else bib.with_name(f"{bib.stem}.refcheck.json")
    sources = refcheck.DEFAULT_SOURCES

    def cut(text: str, width: int) -> str:
        return text if len(text) <= width else text[:width - 1] + "…"

    def show(r: refcheck.RefResult) -> None:
        c = r.candidate
        found = f"{c.title} ({c.year or 'no year'}, {c.authors[0] if c.authors else 'no authors'})" if c else "-"
        print(f"{r.status:10s} {cut(r.key, 30):30s} {r.source or '-':9s} {cut(found, 90)}")
        if r.status != "verified" and r.note:
            print(f"{'':10s} {r.note}")

    with refcheck.RefClient() as client:
        print(f"{bib}: sources {', '.join(sources)}; Semantic Scholar key {'set' if client.s2_key else 'not set'}; "
              f"cache {client.cache_dir}")
        print(f"{'status':10s} {'key':30s} {'source':9s} record found")
        results = refcheck.check_bibtex(bib, sources=sources, client=client, on_result=show)
        counts = Counter(r.status for r in results)
        report = {"bib": str(bib.resolve()), "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
                  "sources": list(sources), "counts": dict(counts), "requests": client.requests,
                  "cache_hits": client.cache_hits, "skipped_hosts": client.skipped,
                  "results": [r.model_dump(mode="json") for r in results]}
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    summary = ", ".join(f"{n} {status}" for status, n in counts.most_common())
    print(f"{len(results)} entries: {summary or 'none'}. Requests sent: {report['requests']}; "
          f"answers from the cache: {report['cache_hits']}. Report: {out}")
    return 1 if any(r.status in ("mismatch", "not_found", "error") for r in results) else 0


def _receipt(a: argparse.Namespace) -> int:
    import pandas as pd

    from scorereceipt.endpoints import load_endpoints
    from scorereceipt.matrix import load_benchmarks
    from scorereceipt.receipt import build_receipt, render_markdown

    where = dict(kv.split("=", 1) for kv in (a.where or []))
    trials = pd.read_parquet(a.trials)
    r = build_receipt(trials, where=where, registry=load_endpoints(), benchmarks=load_benchmarks(), oracle=trials,
                      n_boot=a.n_boot)
    text = render_markdown(r)
    if a.output:
        Path(a.output).write_text(text)
        Path(a.output).with_suffix(".json").write_text(r.model_dump_json(indent=1))
        print(f"receipt {r.receipt_id} -> {a.output}")
    else:
        print(text)
    return 0


def _demo(a: argparse.Namespace) -> int:
    """Replay the bundled sample results into receipts: no API key, no sandbox, about a second."""
    from importlib import resources

    import pandas as pd

    from scorereceipt.endpoints import load_endpoints
    from scorereceipt.matrix import load_benchmarks
    from scorereceipt.receipt import build_receipt, render_markdown

    with resources.as_file(resources.files("scorereceipt.sample") / "sample_trials.parquet") as path:
        df = pd.read_parquet(path)
    reg = load_endpoints()
    benchmarks = load_benchmarks()
    arms = df.groupby(["model", "effort"], dropna=False).size().reset_index(name="trials")
    print(f"Bundled sample: {len(df)} scrubbed trials of Terminus-2 on Terminal-Bench 2.1 (November 2026).\n")
    print(arms.to_string(index=False))
    for _, arm in arms.iterrows():
        where = {"model": arm["model"]}
        sub = df[df["effort"].isna()] if pd.isna(arm["effort"]) else df[df["effort"] == arm["effort"]]
        print()
        print(render_markdown(build_receipt(sub, where=where, registry=reg, benchmarks=benchmarks, oracle=df,
                                            n_boot=a.n_boot)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="scorereceipt", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("collect", help="Harbor job folders -> trial table")
    s.add_argument("root")
    s.add_argument("-o", "--output")
    s.add_argument("--no-running", action="store_true")
    s.set_defaults(func=_collect)
    s = sub.add_parser("status", help="per-job counts and cost")
    s.add_argument("root")
    s.set_defaults(func=_status)
    s = sub.add_parser("endpoints", help="list registry entries")
    s.add_argument("--check", action="store_true")
    s.set_defaults(func=_endpoints)
    s = sub.add_parser("plan", help="expand a matrix and estimate its cost")
    s.add_argument("matrix")
    s.add_argument("--profile-from")
    s.set_defaults(func=_plan)
    s = sub.add_parser("run", help="run a matrix")
    s.add_argument("matrix")
    s.add_argument("--experiment")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--profile-from", help="trial table with measured token use: refuse to start above the cap")
    s.set_defaults(func=_run)
    s = sub.add_parser("stats", help="pass rates with intervals")
    s.add_argument("trials")
    s.add_argument("--by", nargs="+")
    s.add_argument("--n-boot", type=int, default=10_000)
    s.set_defaults(func=_stats)
    s = sub.add_parser("receipt", help="itemised receipt for one arm of a trial table")
    s.add_argument("trials")
    s.add_argument("--where", nargs="*", help="column=value filters, e.g. model=claude-sonnet-5-5")
    s.add_argument("-o", "--output")
    s.add_argument("--n-boot", type=int, default=10_000)
    s.set_defaults(func=_receipt)
    s = sub.add_parser("report", help="tables (CSV, LaTeX) and a figure for a paper")
    s.add_argument("trials")
    s.add_argument("--by", nargs="+", default=["model", "effort"])
    s.add_argument("--where", nargs="*", help="column=value filters")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--n-boot", type=int, default=10_000)
    s.add_argument("--title")
    s.set_defaults(func=_report)
    s = sub.add_parser("demo", help="receipts from the bundled sample results (offline)")
    s.add_argument("--n-boot", type=int, default=2_000)
    s.set_defaults(func=_demo)
    s = sub.add_parser("scrub", help="copy a tree with secrets removed")
    s.add_argument("src")
    s.add_argument("dst")
    s.add_argument("--deny", nargs="*")
    s.set_defaults(func=_scrub)
    s = sub.add_parser("refcheck", help="check a BibTeX file")
    s.add_argument("bib")
    s.add_argument("-o", "--output", help="JSON report (default: FILE.refcheck.json next to the .bib)")
    s.set_defaults(func=_refcheck)
    for name, (add_arguments, handler) in _EXTRA.items():
        s = sub.add_parser(name)
        add_arguments(s)
        s.set_defaults(func=handler)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
