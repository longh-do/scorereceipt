# ScoreReceipt guide

ScoreReceipt sits on top of [Harbor](https://harborframework.com) 0.25.0. Harbor runs the sandboxes, the agents and
the verifiers; ScoreReceipt decides what runs, stops runs that should stop, and turns Harbor's job folders into a
trial table, statistics and receipts. Every stage reads and writes plain files, so you can use any stage alone, for
example only `collect` and `receipt` on jobs you ran with Harbor yourself.

## 1. Words used here

| Word | Meaning |
|---|---|
| endpoint | one (model, host) pair in `registry/endpoints.yaml` |
| matrix | a YAML file: benchmark, tasks, agents, endpoints, seeds, sandboxes, a dollar cap |
| cell | one Harbor job: one agent × endpoint × seed × sandbox provider (× resource group) |
| lane | the cells that share a sandbox provider; lanes run in parallel, cells in a lane one after another |
| trial | one attempt of one task; one row of the trial table |
| scored trial | a trial that ended with a reward, or for a reason on the model's side (time, context, refusal) |
| receipt | everything behind one arm's score, with a SHA-256 over its trial rows |

## 2. Endpoints

```yaml
fireworks/my-model:
  model: accounts/fireworks/models/my-model     # the id the host expects
  provider: fireworks
  maker: examplelab                            # who made the weights
  litellm_model: openai/accounts/fireworks/models/my-model
  api_format: openai_chat_completions          # or anthropic_messages, litellm, openai_responses
  base_url: https://api.fireworks.ai/inference/v1
  key_env: FIREWORKS_API_KEY                   # the variable's name; the key itself never goes here
  prices: {input: 0.30, output: 1.20, cache_read: 0.03}   # USD per million tokens, as listed
  quantization: null                           # what the host discloses; null = not disclosed
  context_tokens: 262144
  effort: high                                 # reasoning effort to send; null = send nothing
  sampling: {}                                 # sampling parameters to send; {} = none
  verified: 2026-11-18                         # last successful test call
```

On OpenAI-compatible routes the registry's prices and limits are handed to Harbor, so Harbor's own cost field (and
the cap) work even for hosts LiteLLM cannot price. `extra_headers` and `extra_body` are sent with every request
(values may be `${VAR}` templates resolved at launch). `scorereceipt endpoints --check` lists every entry and says
whether its key variable is set, without printing it.

## 3. Matrices, plans and runs

See `matrices/example.yaml`. `tasks` is `all` or a list; `exclude_tasks_by_endpoint` removes tasks for one endpoint
(for instance tasks a model's safeguards decline); `seeds` may differ per endpoint; `sandbox` names the default
provider, concurrency per provider and, optionally, a task map that sends each task to a provider. Results go to
`results/<name>/` (or `results/<thread>/<name>/` when the matrix names a `thread`).

```bash
scorereceipt plan matrices/example.yaml --profile-from earlier_trials.parquet   # jobs and a cost estimate
scorereceipt run matrices/example.yaml --dry-run
scorereceipt run matrices/example.yaml --profile-from earlier_trials.parquet
```

With `--profile-from earlier_trials.parquet`, `run` estimates the cost first and refuses to start when the
estimate exceeds `cap_usd`; without a profile the cap still stops the run as spending reaches it. While jobs
run it checks, every few seconds:

1. **circuit breaker**: any trial showing an account-level error (organization disabled, authentication, permission,
   exhausted credit or quota), three trials in a row ending on a provider error a retry cannot fix, or five trials
   ended by the refusal guard. It interrupts the job and writes `results/<name>/queue/STOP`, which stops every lane;
2. **spend cap**: the spend meter at or above `cap_usd` stops the run;
3. **reply loop**: a running trial with 40 unparseable replies in a row is stopped;
4. **stop files**: `queue/KILL` interrupts now; `queue/STOP` or `queue/<lane>.STOP` ends the lane after the current
   job.

A partial job is resumed with Harbor's own `harbor job resume`, so finished trials are kept. Job configs hold resolved
header values and are written with private file permissions.

### The guarded agent

`scorereceipt.agents.guarded:GuardedTerminus2` is Harbor's Terminus-2 with two additions. It ends a trial after three
consecutive empty replies (a model declining the task returns empty replies; stock Terminus-2 asks again until its
time limit), recording a refusal. And when `SCORERECEIPT_TRIAL_COST_CEILING_USD` is set, it ends a trial whose model
cost passes that ceiling; the trial table counts that as a scored failure, like a time-out. Use it through
`agent_import_paths` in a matrix.

## 4. The trial table

```bash
scorereceipt collect results/example -o trials.parquet
scorereceipt status results/example
```

`collect` reads any Harbor job folders (yours, or the runner's) and writes one row per trial: task and dataset
digest, agent and harness versions, model, host, endpoint, quantization, sampling and effort, seed, sandbox, timings,
tokens (cached separately), cost and where it came from, turns, parse errors, empty replies, reward, and how the
trial ended (`outcome`, `failure_cause`, `scored`). Study metadata that Harbor does not record (endpoint id, seed,
paper, task variant) comes from an optional `scorereceipt.json` placed in the job folder or any parent folder.

`failure_cause` follows Harbor's own error table: model-side (`agent_exhausted_budget`, `agent_refused_task`),
`verifier_failed`, and infrastructure (`sandbox_failed`, `model_provider_failed`, `harbor_failed`, `cancelled`,
`unclassified`). Infrastructure failures stay in the table with `scored == False`.

## 5. Two scores

Harbor's job mean counts every trial that ended without a reward as 0, whatever ended it: a sandbox that never
started lowers the model's score like a wrong answer. ScoreReceipt reports that number (**all attempts**) next to
the **valid-only** score, which leaves out trials that ended for reasons that say nothing about the model. Scores are
task-macro pass rates (each task weighs the same however many repeats it got) with a two-stage task bootstrap
interval. Paired comparisons use a paired bootstrap and an exact McNemar test; `report` Holm-adjusts them.

## 6. Receipts and reports

```bash
scorereceipt receipt trials.parquet --where model=claude-haiku-5-5 -o receipt.md   # also writes receipt.json
scorereceipt report trials.parquet --by model effort -o generated/
```

A receipt covers one arm and lists host, quantization and price in force; harness, agent and dataset versions;
trial counts; both scores; failures that were not the model's; model-side failures; seed disagreement; cost per
trial and per solved task; token use; known task problems (from `registry/benchmarks.yaml` and from reference-solution
runs on the same sandbox); and the time span. Its id is a SHA-256 over the canonical JSON of the trial rows: anyone
with the same table can rebuild the receipt and compare ids. It is a fingerprint, not a signature.

`report` writes `scores.csv`/`.tex`, `failures.csv`/`.tex`, `variance.csv`, `paired.csv` and a figure.

## 7. Sharing results

```bash
scorereceipt scrub results/example release/example --deny my-org-name
```

copies a results tree with API keys, bearer tokens, account identifiers, e-mail addresses and home paths removed, and
reports anything it could not clean.

## 8. Limits

ScoreReceipt reads Harbor 0.25.0's file formats and has been used on Terminal-Bench. Quantization is only what a host
discloses. Costs are list prices times token counts unless you attach a provider's usage export; refusals and
cached tokens can make the bill differ.
