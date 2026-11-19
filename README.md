# ScoreReceipt

An itemised receipt for every agent benchmark score: which host served the model, at what quantization and price,
through which harness and version, on which dataset digest, over how many seeds, what it cost, and which trials failed
for reasons that say nothing about the model. Built on [Harbor](https://harborframework.com) 0.25.0, which runs the
sandboxes and agents; ScoreReceipt adds what an audit needs on top.

```
registry  ->  matrix  ->  Harbor jobs  ->  collect  ->  trial table  ->  stats / receipt
(hosts,       (one job     (lanes per       (Harbor job  (one row per     (intervals over tasks,
 prices)       per cell)    sandbox; cap;    folders)     attempt)         both scoring conventions)
                            circuit breaker)
```

## Install

```bash
uv sync                     # Python 3.12; pins harbor[daytona,e2b,blaxel]==0.25.0 and litellm==1.109.0
.venv/bin/scorereceipt demo # receipts from a bundled sample of real runs: no API key, no sandbox
```

## Commands

| Command | What it does |
|---|---|
| `scorereceipt endpoints [--check]` | List the registry: route, effort sent, prices, whether the key variable is set (never its value) |
| `scorereceipt plan MATRIX.yaml [--profile-from trials.parquet]` | Expand a matrix into Harbor jobs and estimate its cost from measured token profiles |
| `scorereceipt run MATRIX.yaml [--dry-run]` | Run it: one lane per sandbox provider, resume of partial jobs, a hard spend cap, a reply-loop watchdog and a provider circuit breaker |
| `scorereceipt collect ROOT -o trials.parquet` | Turn any Harbor job folders into the trial table |
| `scorereceipt status ROOT` | Per job: passed, failed, refused, infrastructure failures, running, cost |
| `scorereceipt stats trials.parquet --by model effort` | Pass rates with 95% intervals from a bootstrap over tasks and seeds |
| `scorereceipt receipt trials.parquet --where model=... -o receipt.md` | The itemised receipt for one arm, with a content hash |
| `scorereceipt scrub SRC DST` | Copy results with keys, workspace ids, e-mail addresses and home paths removed |

## Files

- `registry/endpoints.yaml`: one entry per (model, host): route, key variable name, prices per million tokens,
  disclosed quantization, effort to send, release date, last verified call.
- `registry/benchmarks.yaml`: dataset name, pinned digest and the task table (time limits, CPU, memory).
- `matrices/example.yaml`: an experiment to copy (Claude Haiku 5.5 on five Terminal-Bench tasks, two seeds).
- `docs/guide.md`: how to use it: endpoints, matrices, runs and their stops, the trial table, the two scores,
  receipts, reports and scrubbing.
- `examples/demo.ipynb`: the same tour as `scorereceipt demo`, in a notebook (no key, no sandbox).
- `docs/comparison.md`: what ScoreReceipt adds to Harbor and to other evaluation tools, each claim sourced.
- `docs/statistics.md`: how the intervals and tests were checked on simulated benchmarks (`scripts/validate_stats.py`).
- `docs/screencast.mp4`: a two-minute narrated tour (subtitles in `docs/screencast.srt`).

## Things that went wrong once, and what the package now does about them

- **A model that declines a task.** Claude 5.x can refuse a request with an empty reply. Harbor's stock terminus-2
  treats that as a format error and asks again until the time limit. One trial made 622 requests in 15 minutes.
  `scorereceipt.agents.guarded:GuardedTerminus2` stops after 3 empty replies in a row and records a refusal.
- **A provider that refuses the account.** Harbor retries failed trials, and its model wrapper retries each call. The
  runner stops every lane on the first organization-disabled, authentication or permission error, and job configs
  no longer retry such errors.
- **Cost figures.** Harbor's cost field is LiteLLM's price per call. That price counts refusals some providers do not
  bill, and it is zero for hosts LiteLLM cannot price. Registry entries on OpenAI-compatible routes carry their
  prices and limits into Harbor, so its cost field and the caps work on any host.

## Status

The registry, matrix, runner, collector, statistics, receipt, scrubber and probe client are built and tested
(`pytest`, all offline). Released under the Apache-2.0 licence; see `CITATION.cff` to cite it.
