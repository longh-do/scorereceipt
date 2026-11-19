# What ScoreReceipt adds, tool by tool

Checked 2026-11-18. Every cell has a footnote with the page or `file:line` behind it. Nothing was run to fill this table; it comes from each tool's source and documentation.

**Legend.**

- **✓**: a documented feature does it.
- **partial**: a documented feature covers part of it; the footnote says which part.
- **✗**: the tool's documentation or source covers this area and the feature is absent, or the tool's scope rules it out (marked "scope").
- **unknown**: the documentation is silent.
- **=**: unchanged from Harbor 0.25.0.
- **inh.**: inherited from Inspect AI.

**Versions checked.**

| Tool | Version or commit |
|---|---|
| Harbor | 0.25.0 (the installed package), 2026-10-25, Zenodo DOI 10.5281/zenodo.23649785. Also tag v0.26.0, released 2026-11-13 |
| Inspect AI | 0.3.291, 2026-11-17 |
| inspect_harbor | v1.0.0, 2026-09-23, plus main |
| NVIDIA NeMo Evaluator | main `ea35ba3`, 2026-10-19; last release v0.3.0, 2026-06-03 |
| HAL | arXiv 2510.11977v1 (ICLR 2026) and `princeton-pli/hal-harness` `16bb03e` (archived 2026-07-01) |
| AgentCompass | v1.1.1, 2026-11-18, `04a3dcc` |
| Kimi Vendor Verifier (KVV) | `7b938c3`, 2026-11-07 |
| Terminal-Bench leaderboard | `harbor-framework/terminal-bench-2-1` `12b7565`, with `leaderboard/SUBMIT.md` at `7131e43` and `metrics.py` at `67f1daf`; the TB 2.0 Hugging Face submission page |
| OpenRouter | docs as of 2026-11-18 |
| Exgentic | `ae8d10f`, PyPI 0.3.5 |

**How the cells were checked.** Harbor's source (0.25.0 and v0.26.0) and the TB 2.1 leaderboard files were read in full. For the other tools, every ✓ cell and every cell that could overlap a ScoreReceipt contribution was re-checked at its source (footnotes say "re-opened"); the remaining cells come from a first reading of the documentation (footnotes say "first reading").

**The two extra columns, and why they are here.**

- **OpenRouter** is a router, not an evaluation tool. It is here because it is where hosts disclose quantization and price, it enforces per-key dollar limits, and it benchmarks every host endpoint.
- **Exgentic** (arXiv 2602.22953) is a general agent-evaluation framework that reports cost per session.

## Table

Numbers (1)–(7) refer to ScoreReceipt's contributions as listed in the README. C0 is a baseline row, not a claim.

| # | Capability | Harbor 0.25.0 | Harbor 0.26.0 | Inspect AI | inspect_harbor | NeMo Evaluator | HAL | AgentCompass | KVV | TB leaderboard | OpenRouter | Exgentic | ScoreReceipt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 | Cost reported per trial / run | ✓ [H0] | = | ✓ [I0] | ✓ inh. [iH0] | partial [N0] | ✓ [L0] | partial [A0] | ✗ [K0] | ✓ [TB0] | ✓ [O0] | ✓ [E0] | ✓ [S0] |
| C1 | (1) Serving host recorded per trial | partial [H1] | = | partial [I1] | partial inh. | partial [N1] | partial [L1] | partial [A1] | partial [K1] | partial [TB1] | ✓ [O1] | partial [E1] | ✓ [S1] |
| C2 | (1) Host-disclosed quantization recorded | ✗ [H2] | = | ✗ [I2] | ✗ inh. | ✗ [N2] | ✗ [L2] | ✗ [A2] | ✗ [K2] | ✗ [TB2] | partial [O2] | ✗ [E2] | ✓ [S1] |
| C3 | (1) Price in force at run time, dated, per host | partial [H3] | = | ✗ [I3] | ✗ inh. | ✗ [N3] | partial [L3] | partial [A3] | ✗ [K3] | ✗ [TB3] | partial [O3] | ✗ [E3] | ✓ [S1] |
| C4 | (2) Pre-run cost estimate | ✗ [H4] | = [H4'] | ✗ [I4] | ✗ inh. | ✗ [N4] | unknown [L4] | ✗ [A4] | ✗ [K4] | ✗ scope | ✗ [O4] | ✗ [E4] | ✓ [S4] |
| C5 | (2) Hard dollar cap per run that stops it | partial [H5] | = | partial [I5] | partial inh. [iH5] | partial [N5] | partial [L5] | partial [A5] | ✗ [K5] | ✗ scope [TB5] | ✓ per API key [O5] | partial [E5] | ✓ [S5] |
| C6 | (3) Circuit breaker: account-level error stops all parallel work | ✗ [H6] | ✗ [H6'] | partial [I6] | partial, weaker [iH6] | partial [N6] | ✗ [L6] | ✗ [A6] | ✗ [K6] | ✗ scope | ✗ scope [O6] | partial [E6] | ✓ [S6] |
| C7 | (3) Refusal-loop guard (stop after N empty / declined replies) | partial [H7] | = | partial [I7] | partial inh. [iH7] | partial [N7] | partial [L7] | partial [A7] | ✗ scope | partial [TB7] | ✗ scope [O7] | unknown | ✓ [S7] |
| C8 | (4) Per-trial taxonomy: infrastructure vs model failure, refusal, time-out | partial [H8] | ✓ [H8'] | partial [I8] | partial [iH8] | ✓ [N8] | partial [L8] | ✓ [A8] | ✗ [K8] | partial [TB8] | partial [O8] | partial [E8] | ✓ [S8] |
| C9 | (4) Score under both conventions, side by side | ✗ all attempts only [H9] | ✗ valid only [H9'] | partial [I9] | partial [iH9] | partial [N9] | partial [L9] | partial [A9] | partial [K9] | ✗ errors = 0 [TB9] | ✗ scope | partial [E9] | ✓ [S9] |
| C10 | (5) Task-bootstrap CI, paired tests, variance decomposition | partial [H10] | = | partial [I10] | partial [iH10] | ✓ [N10] | partial [L10] | partial [A10] | partial [K10] | partial [TB10] | ✗ scope | partial [E10] | ✓ [S10] |
| C11 | (6) Register of known task defects applied to scores | partial [H11] | = | partial [I11] | partial [iH11] | partial [N11] | unknown | partial [A11] | ✗ [K11] | partial [TB11] | ✗ scope | unknown | ✓ [S11] |
| C12 | (6) Reference-solution (oracle) check per sandbox | ✓ [H12] | = | ✗ [I12] | ✓ [iH12] | ✓ [N12] | unknown | ✗ [A12] | ✗ scope | partial [TB12] | ✗ scope | unknown | ✓ [S12] |
| C13 | (7) Host conformance: same weights on different hosts | ✗ [H13] | = | ✗ [I13] | ✗ scope | partial [N13] | ✗ [L13] | unknown | ✓ [K13] | unknown | ✓ [O13] | unknown | ✓ [S13] |
| C14 | (7) Content hash binding a score to its inputs | partial [H14] | = | ✗ core; a plugin exists [I14] | partial [iH14] | partial [N14] | partial [L14] | partial [A14] | ✗ [K14] | partial [TB14] | ✗ scope | partial [E14] | ✓ [S14] |

## What Harbor 0.25.0 already does

Paths below are relative to the installed `harbor/` package.

**Cost.** Harbor records a cost per trial. Each model call is priced by LiteLLM: Harbor takes LiteLLM's `response_cost`, else calls `completion_cost`, else records 0.0 (`llms/lite_llm.py:564-585`). Those prices come from LiteLLM's bundled table, unless the user registers custom per-token prices through terminus-2 `model_info` (`agents/terminus_2/terminus_2.py:140-143`, `llms/lite_llm.py:119-129`). The job total covers final attempts only: a retried attempt's spend is subtracted (`models/job/result.py:205-213`) and its folder deleted (`trial/queue.py:222`).

**Host and quantization.** The provider it records is the configured label, not the upstream host (`models/trial/result.py:44-56`, `agents/base.py:634-651`). There is no quantization field anywhere in the package.

**Errors.** It stores each trial's exception type and keeps per-type counts (`models/job/result.py:15-25, 152-157`). It also ships a cause table (sandbox, model provider, Harbor, agent budget, refusal, verifier, cancelled) and a `reward_valid` property (`models/trial/error_policy.py:14-130`, `models/trial/result.py:117-128`). In 0.25.0 nothing uses either: they are not written to `result.json`, and neither retries nor scoring read them.

**The job mean.**

- It counts every final trial, and a trial without a verifier result counts as 0 (`job.py:1014-1018` live, `job.py:1181-1186` and `1194-1199` final, `metrics/base.py:23-28`).
- Only agent time-outs and non-zero agent exits are graded after an error (`trial/single_step.py:83-84`). Sandbox, provider and runner failures skip the verifier, and verifier failures leave no reward (`trial/trial.py:617-621`). Either way they lower the mean like wrong answers.
- pass@k also counts missing rewards as 0 (`utils/pass_at_k.py:36-43`). No confidence-interval code exists.

**Retries and stopping.**

- Model calls are retried 3 times, except LiteLLM `AuthenticationError` and context- or output-length errors (`llms/lite_llm.py:275-291`).
- With `max_retries > 0`, the default trial-retry exclusions include `ApiUsageLimitError` and the CLI agents' `AgentAuthenticationError`. They do not include LiteLLM's `AuthenticationError`, `PermissionDeniedError` or `BadRequestError`, so those trials are retried (`models/job/config.py:300-315`, `trial/queue.py:200-232`).
- All trials go into one TaskGroup, and a failed trial is just a result, so nothing stops the other lanes (`job.py:1309-1314`).
- Before launch, Harbor checks only that credentials are present; it "does not validate tokens" (`agents/base.py:332-347`).
- `--dry-run` reports a trial count, not a cost (`cli/jobs.py:2185-2228`).
- There is no job-level dollar cap. Only two installed agents pass through their own per-trial limits: mini-swe-agent (`agents/installed/mini_swe_agent.py:488-490`) and SWE-agent (`agents/installed/swe_agent.py:227-240`).

**Refusals.** For installed CLI agents, Harbor turns provider safety hard-stops into `AgentSafetyRefusalError` and does not retry it (`agents/installed/base.py:132-142, 590-614`). terminus-2 is different: an empty or unparseable reply gets a "fix these issues" re-prompt with no limit (`agents/terminus_2/terminus_2.py:1569-1574`), and `max_turns` defaults to 1,000,000 (`terminus_2.py:529-530`).

**What Harbor already has that touches our contributions.**

- An `oracle` agent that runs each task's reference solution (`agents/oracle.py:20-27`).
- An LLM rubric (`harbor analyze`) that flags reward hacking and under-specified tasks, one trial at a time (`analyze/prompts/analyze-rubric.toml`).
- SHA-256 digests of tasks and inputs in `lock.json` (`models/job/lock.py:266-274, 589-653`). No digest binds a score to them.

## Harbor after 0.25.0: v0.26.0 and open pull requests

v0.26.0 was released 2026-11-13; its error-policy PRs (#4141–#4152) were merged 2026-11-07. Paths are at tag v0.26.0.

**v0.26.0 changes the score convention.**

- PR #4147: the job mean now leaves out every trial whose reward is not valid (`src/harbor/job.py:374-379, 1026-1031, 1192-1198`). pass@k does the same (`src/harbor/utils/pass_at_k.py:34-36`).
- PR #4142: each error's policy and the trial's `reward_valid` are now written to `result.json` (`src/harbor/models/trial/result.py:54-57, 140-146`).
- The cause enum gave way to three flags: `should_retry`, `should_grade` and `has_valid_reward` (`error_policy.py:15-110`, PR #4141).
- Invalid: sandbox, provider, verifier, authentication and cancelled errors. Valid: time-outs, non-zero exits, context limits, refusals and any exception type the table does not list.
- Users can override the policy per job with `override_error_policy` (PR #4151).
- Harbor's own docs now describe valid-only scoring (https://docs.harborframework.com/jobs/error-classification).

So the same job folder gives a different Harbor mean under 0.25.0 (every attempt) and 0.26.0 (valid trials only).

**Retries now follow the policy table** (PR #4145; `models/job/config.py:296-326`).

- Authentication, permission and bad-request errors are no longer retried.
- `ApiUsageLimitError` is now retried, and Anthropic's low-credit error maps to it (PR #4068).
- There is still no job-wide stop, no dollar cap, no confidence intervals and no quantization field.

**On main since 0.26.0** (37 PRs merged from 2026-11-13 to 2026-11-18): nothing on cost caps, confidence intervals or provider metadata. PR #4381 (merged 2026-11-19 UTC) makes a failed oracle solution raise `NonZeroAgentExitCodeError`.

**Open or recently closed PRs.**

| PR | What it does | State |
|---|---|---|
| #2361 | `harbor job compare` with bootstrap confidence intervals | Closed unmerged 2026-11-18 in a sweep of stale PRs; the closing note says it is "not a judgment on the value", and the author may resubmit |
| #517 | `harbor stats`: hierarchical bootstrap intervals and a paired permutation test | Closed unmerged 2026-11-18, same sweep |
| #2071 | Provider metadata on trial hooks | Closed unmerged 2026-11-18, same sweep |
| #4348 | Make job cost count every attempt; today a local job can read $2 while the server reads $7 | Open, 2026-11-17 |
| #4345, #4351, #3570, #3515 | Cost-accounting fixes | Open |
| #3643 | A shared 600-second deadline per terminus-2 model interaction | Open |

## How the Terminal-Bench leaderboard scores errored trials

**They count as 0.**

- TB 2.1's submission guide says errored trials "count as `reward 0`" and are not excluded from the metric (`leaderboard/SUBMIT.md:42-45`, commit `7131e43`).
- The code agrees. A trial succeeds only if its reward is above 0, and accuracy is successes over all trials (`leaderboard/src/leaderboard/core/metrics.py:23-37`). Its docstring says this matches "the Harbor importer".
- Disqualified trials also count 0 (`SUBMIT.md:166-172`, `metrics.py:76-89`).

**Re-runs.**

- CI re-derives every trial from the hub. `/check` picks up trials "relaunched since the last run" (`SUBMIT.md:131-137`), so a submitter can re-run errored trials before review. Whatever is still errored counts 0.
- Harbor itself can delete chosen error types and re-run them: `harbor job resume -f <ErrorType>`, which by default deletes only `CancelledError` trials (`cli/jobs.py:2443-2452, 2562-2605`).

**Status.**

- TB 2.1 community submissions are closed (`SUBMIT.md:3-4`).
- The TB 2.0 Hugging Face submission page requires at least 5 trials per task and default time-outs. It does not say how errors are scored, and its PR route is closed pending a new process.
- So under Harbor 0.25.0, Harbor's mean and the leaderboard agree (errors count 0). Under 0.26.0 they differ.

## Key risks: tools that already do part of a claimed contribution

1. **Contribution 4 (failure table and two scores).**
   - Harbor v0.26.0 now writes a per-trial validity flag and scores valid trials only.
   - AgentCompass (EMNLP 2026 demos) separates infrastructure failures (FATAL) from agent failures (ERROR). When a FATAL remains, it withholds the official score and reports a valid-only `reference_value` [A8, A9].
   - NeMo Evaluator classifies failures per step [N8].
   - **What remains ours:** both conventions side by side; named causes (sandbox, provider, refusal, time-out) rather than a validity flag plus a raw exception type; the same numbers recomputed from any Harbor job folder whatever its version.
2. **Contribution 7a (host conformance).**
   - KVV compares third-party vendors with Moonshot's API on accuracy and API-contract tests [K13].
   - OpenRouter's Auto Exacto benchmarks every host endpoint and deprioritizes those more than 2σ below the median [O13].
   - **What remains ours:** a conformance result stored in the same receipt as the agent score, for any model.
3. **Contribution 2 (estimate, cap, breaker).**
   - Dollar caps exist elsewhere, at other scopes: Inspect per sample [I5]; OpenRouter per API key, enforced server-side [O5]; some AgentCompass harnesses per task [A5].
   - Generic fail-fast stops exist: Inspect aborts on the first error by default [I6]; NeMo aborts after retries fail [N6]; Exgentic fails at once on permanent authentication or budget errors, per session [E6].
   - **What remains ours:** a run-level cap that works on any host; an estimate from measured token profiles before launch; a stop on account-level errors only, across lanes.
4. **Contributions 5–6.**
   - NeMo Evaluator already has bootstrap and clustered-SE intervals, McNemar, and a Harbor oracle solver [N10, N12].
   - Harbor and inspect_harbor have oracle agents [H12, iH12].
   - TB 2.1 itself is a defect-repair release [TB11].
   - These rows support "reuse, not novelty".
5. **Contribution 3b (refusal guard).**
   - Inspect's ReAct agent stops after `retry_refusals=N` content-filter refusals [I7].
   - Harbor classifies provider hard-stop refusals for CLI agents [H7].
   - **The gap ScoreReceipt fills:** empty replies in terminus-2, which neither tool caps.
6. **"Receipt" as a concept is not new.**
   - EvalSeal seals the requested and served model and endpoint, and runs McNemar and a cluster bootstrap.
   - `inspect-receipts` adds hash commitments to Inspect.
   - ClaimReceipt, Rollout Cards and IBIB are papers.
   - See `related_work.md`.

## Open uncertainties

1. **Which Harbor version the paper pins.**
   - 0.25.0's mean counts errors as 0. 0.26.0's counts valid trials only.
   - The paper should state the version, and say that 0.26.0 flipped the convention.
   - Also decide whether to rebase the harness on 0.26.0 before Dec 4.
2. **The three closed PRs** (#517, #2361, #2071: confidence intervals, statistics, provider metadata) could be reopened. #4348 would change what Harbor's job cost means. Re-check Harbor's releases and PRs the week of Dec 1.
3. **First-reading cells.** Cells marked "first reading" rest on one reading of the documentation; only ✓ cells and possible overlaps were re-opened at the source. Two of those findings carry extra caveats:
   - NeMo's features were read on main/nightly and may not be in the v0.3.0 release.
   - HAL's main site was unreachable, so the HAL column comes from the paper, the archived harness and one leaderboard page.
4. **How OpenRouter appears.** It enforces provider-side key limits, and first-party consoles may have spend limits too; those were not checked. A footnote, not a column, may be fairer in the paper.
5. **Inspect logs.** Inspect may log OpenRouter's upstream provider when `--log-model-api` is on. Not checked.
6. **The TB 2.0 importer.** Its code was not available, only TB 2.1's statement that it matches "the Harbor importer".
7. **The KVV announcement has no date on the page.** The repository was created 2026-01-02; a first reading read the blog index as dating the post 2026-01-22, but the post text links it to the K2.6 release.
8. **Two BibTeX caveats.**
   - OpenReview's entry for the agentic-benchmark checklist gives NeurIPS 2025 D&B with `year={2026}`.
   - The ICLR 2026 Terminal-Bench author list differs slightly from arXiv's: OpenReview omits Jesse Hu.
9. **A relevant ICLR 2027 submission** (anonymous, under review) applies variance decomposition to HAL and Harbor Index leaderboards: https://openreview.net/forum?id=Iq48uUovGg. Cite only if it is accepted.

## Footnotes

### Harbor 0.25.0

Source is the installed package. Paths are relative to `.../site-packages/harbor/`.

- **[H0]** Cost per call: `llms/lite_llm.py:564-585`. Per trial: `agents/terminus_2/terminus_2.py:1567`. Job total: `models/job/result.py:161-169`. The total drops retried attempts (`models/job/result.py:205-213`, `trial/queue.py:222`); open PR #4348.
- **[H1]** `ModelInfo(name, provider)` holds the configured provider: `models/trial/result.py:44-56`, `agents/base.py:634-651`. The base URL is only in the trial config.
- **[H2]** No match for "quantiz" anywhere in the package.
- **[H3]** LiteLLM price table at call time. Custom prices via terminus-2 `model_info`: `terminus_2.py:140-143`, `llms/lite_llm.py:119-129`. No record of the price used or its date.
- **[H4]** The dry run validates and prints the trial count: `cli/jobs.py:2185-2228`.
- **[H5]** No cap among the job fields (`models/job/config.py:402-458`). Agent-native per-trial limits only: `agents/installed/mini_swe_agent.py:488-490`, `agents/installed/swe_agent.py:227-240`.
- **[H6]** No job-wide stop: `job.py:1309-1314`, `trial/trial.py:617-621`. Call retries: `llms/lite_llm.py:275-291`. Trial retries: `models/job/config.py:300-315`, `trial/queue.py:83-103, 200-232`. Static credential check: `agents/base.py:332-347`, `agents/factory.py:166-198`.
- **[H7]** CLI-agent refusals: `agents/installed/base.py:132-142, 590-614`; not retried, `models/job/config.py:308`. terminus-2 re-prompts without a cap: `terminus_2.py:1569-1574`. `max_turns` default: `terminus_2.py:96-100, 529-530`. The wrapper checks only `finish_reason == "length"`: `llms/lite_llm.py:449-456`.
- **[H8]** Exception type per trial and per-type lists: `models/trial/result.py:22-37`, `models/job/result.py:15-25, 152-157`. The unused cause table: `models/trial/error_policy.py:14-130`, `models/trial/result.py:117-128`.
- **[H9]** Mean: `job.py:1014-1018, 1167-1199`, `metrics/base.py:23-28`, `metrics/mean.py:8-12`, default metric `job.py:842-844`. Grading after errors: `trial/single_step.py:74-87`. pass@k: `utils/pass_at_k.py:36-43`. On 39 finished job folders, the `result.json` mean equals the all-attempts rate in 39 of 39.
- **[H10]** pass@k only: `utils/pass_at_k.py:8-77`. PRs #2361 and #517 were closed unmerged on 2026-11-18.
- **[H11]** `analyze/prompts/analyze-rubric.toml` (criteria `reward_hacking`, `task_specification`); `analyze/models.py:14-25`.
- **[H12]** `agents/oracle.py:20-27, 58-75`.
- **[H13]** Nothing in the package.
- **[H14]** `models/job/lock.py:266-274, 589-653`; `models/trial/result.py:82` (`task_checksum`).

### Harbor v0.26.0

Source at tag v0.26.0 in `github.com/harbor-framework/harbor`.

- **[H4']** Server dry runs return the trial count: PRs #4237, #4267.
- **[H6']** `src/harbor/models/job/config.py:296-326`; `src/harbor/models/trial/error_policy.py:52-98`; PRs #4145 and #4068.
- **[H8']** `src/harbor/models/trial/result.py:54-57, 140-146`; `error_policy.py:15-110`; PRs #4141, #4142, #4151. Docs: https://docs.harborframework.com/jobs/error-classification. Release notes: https://github.com/harbor-framework/harbor/releases/tag/v0.26.0
- **[H9']** `src/harbor/job.py:374-379, 778-792, 1026-1031, 1192-1198`; `src/harbor/utils/pass_at_k.py:34-36`; PR #4147.

### Inspect AI

Docs at https://inspect.aisi.org.uk/. Source refs `[S]` mean `UKGovernmentBEIS/inspect_ai@0.3.291:src/inspect_ai/`.

- **[I0]** setting-limits.html, "Model Cost": per-sample cost from user-supplied prices. Re-opened.
- **[I1]** [S] `log/_log.py:1200`; `model/_providers/openrouter.py:191-200`. Records model and base URL, but not the upstream host behind a router. First reading.
- **[I2]** providers.html: quantization appears only as an OpenRouter routing filter. First reading.
- **[I3]** setting-limits.html; [S] `log/_log.py:191`. No price table in the log. First reading.
- **[I4]** setting-limits.html describes enforcement during the run only. Re-opened.
- **[I5]** setting-limits.html, "Cost Limit" and "Agent Limits": dollar limits per sample, per scoped block or per agent; none per eval. Re-opened.
- **[I6]** handling-errors.html: the eval fails on the first sample error of any kind; `fail_on_error` sets a tolerance and `retry_on_error` retries samples. Re-opened. [S] `model/_providers/openai.py:730-737`: 401–403 and quota errors are not retried. First reading.
- **[I7]** react-agent.html, "Refusals" and "Continuation": `retry_refusals=N`, then the agent stops; an empty or tool-less turn gets a "please proceed" message with no documented cap. Re-opened.
- **[I8]** scoring-policy.html; [S] `log/_log.py:271`: limit types and reason codes exist, but errors are untyped. First reading.
- **[I9]** handling-errors.html: failed samples are "not scored"; `score_on_error` changes that. One convention at a time. Re-opened.
- **[I10]** metrics.html: stderr, bootstrap and clustered intervals; no paired test or variance decomposition. First reading.
- **[I11]** eval-logs.html: samples can be excluded from a log with a reason. First reading.
- **[I12]** sandboxing.html: no reference-solution runner. First reading.
- **[I13]** providers.html: no cross-host comparison. First reading.
- **[I14]** reference/inspect_ai.log.html: git commit and versions only. First reading. Third-party plugin `inspect-receipts` 0.2.0 (2026-06-05) writes SHA-256 hash-commitment receipts: https://pypi.org/project/inspect-receipts/. Re-opened.

### inspect_harbor

Docs at https://meridianlabs-ai.github.io/inspect_harbor/. Source refs `[HS]` mean `src/inspect_harbor/_harbor/`.

- **[iH0]** advanced.html, "Harbor Interface Parameters": Harbor tasks run under `inspect eval`, whose own flags apply; cost comes from Inspect's model-cost config [I0]. Re-opened.
- **[iH5]** tasks.html: the Harbor agent `timeout_sec` is ignored. Re-opened.
- **[iH6]** tasks.html, "Verifier Errors": for parity with Harbor it recommends `--no-fail-on-error` or a threshold. Re-opened.
- **[iH7]** agents.html: the default agent is ReAct, with no refusal setting documented. Re-opened. [HS] `task.py:105-111`. First reading.
- **[iH8]** tasks.html: a missing reward raises `RewardFileNotFoundError` rather than scoring 0. Re-opened. [HS] `scorer.py:32-45`.
- **[iH9]** tasks.html: errored samples are left out of accuracy. Re-opened.
- **[iH10]** [HS] `scorer.py:48`: accuracy and stderr. First reading.
- **[iH11]** datasets.html, "Known Issues". First reading.
- **[iH12]** agents.html: `oracle()` runs `solution/solve.sh`. Re-opened.
- **[iH14]** datasets.html, "Pinning": SHA-256 dataset pins. First reading.

### NeMo Evaluator

Paths are in `github.com/NVIDIA-NeMo/Evaluator` at `ea35ba3`, under `src/nemo_evaluator/`. [SC] is https://docs.nvidia.com/nemo/evaluator/latest/evaluation/scoring.

- **[N0]** `solvers/harbor.py:2548`: the agent's own `total_cost_usd`. First reading.
- **[N1]** `engine/model_traffic_log.py:85-92`. First reading.
- **[N2]** `docs/result-format.mdx:47-63`. First reading.
- **[N3]** `observability/types.py:129-143`: price fields exist but are never filled. First reading.
- **[N4]** `cli/eval.py:83`. First reading.
- **[N5]** `adapters/interceptors/turn_counter.py:143,188`. First reading.
- **[N6]** `engine/eval_loop.py:824-846, 914-915`: after retries, any failed step stops new submissions and the run aborts. Re-opened.
- **[N7]** [SC], "Failure Analysis". First reading.
- **[N8]** [SC]; `observability/failure_classification.py:9-19`. Re-opened.
- **[N9]** `errors.py:34-42`: infrastructure errors that survive retries score 0.0. First reading.
- **[N10]** `metrics/confidence.py:15-60, 152-176`. Re-opened. `engine/comparison.py` (McNemar); https://docs.nvidia.com/nemo/evaluator/latest/tutorials/compare.
- **[N11]** `harbor_datasets/task_overlays/README.md:12-22`. First reading.
- **[N12]** `solvers/oracle.py:42-49`. Re-opened.
- **[N13]** `docs/tutorials/quality-gate.mdx:266-268`: the paired comparison is documented for NVFP4 versus BF16 checkpoints, not hosts. First reading.
- **[N14]** `engine/artifacts.py:29-59`: `config_hash` and per-step hashes, unsigned. First reading.

The NeMo platform's separate Harbor runner (https://docs.nvidia.com/nemo-platform/latest/documentation/evaluate-models/agent-eval/harbor-runner.md) has no cost tracking or intervals. First reading.

### HAL

[P] is arXiv 2510.11977v1 (https://arxiv.org/html/2510.11977v1). The harness is `princeton-pli/hal-harness` at `16bb03e`, archived.

- **[L0]** [P] §2: token usage and costs are tracked. Re-opened. `hal/benchmarks/base_benchmark.py:178,244-255`. First reading.
- **[L1]** `hal/utils/weave_utils.py`: route prefix only. First reading.
- **[L2]** [P] App. A3 item 4: OpenRouter may switch between FP4 and FP8; nothing is recorded. Re-opened.
- **[L3]** [P] §3 and Table A11: prices "as of September 24, 2025", not stored per run. Re-opened.
- **[L4]** `hal/cli.py` has no estimate option. First reading.
- **[L5]** `hal/cli.py:145-149`: timeout only. First reading.
- **[L6]** `hal/utils/local_runner.py:95-170` and `reliability_eval/input_fix_audit/redo_quota_damaged_runs.sh`. First reading.
- **[L7]** `reliability_eval/metrics/abstention.py`. First reading.
- **[L8]** [P] §4.2 and App. A7.1. First reading.
- **[L9]** [P] App. A3 item 5: rate-limit failures can be scored as incorrect. Re-opened.
- **[L10]** https://hal.cs.princeton.edu/corebench_hard: min–max bars. First reading. [P] reports point estimates. Re-opened.
- **[L13]** [P] App. A3 items 2 and 4: weight swaps and quantization are named as hazards, with no check. Re-opened.
- **[L14]** `hal/benchmarks/base_benchmark.py:227,256-257`; `hal/utils/upload.py:16,132`: commit, agent-folder hash, encrypted upload. First reading.

### AgentCompass

Docs at https://agent-compass.mintlify.app/en/. [EH] is `.../user_guide/using_agentcompass/error_handling`.

- **[A0]** `docs/en/user_guide/modules/harnesses/core_agent.mdx:64`. First reading.
- **[A1]** `.../other_features/results/run_records`: per run, not per trial. First reading.
- **[A2]** Run records have no precision field. First reading.
- **[A3]** `core_agent.mdx:53-64`: optional `token_prices`. First reading.
- **[A4]** `docs/en/developer_guide/contributing/testing.mdx:72-75`. First reading.
- **[A5]** `harnesses/claude_code.mdx:33`; `mini_swe_agent.mdx:114`: per-task caps, default $3. First reading.
- **[A6]** [EH]: 401/402/403/429 are FATAL and retried within the retry budget (default 0); other tasks keep running. Re-opened.
- **[A7]** [EH]: "no valid model output" is an ERROR. Re-opened.
- **[A8]** [EH]: FATAL, ERROR and WARNING severities. Re-opened.
- **[A9]** [EH]: FATAL tasks are invalidated; the official value is null and a `reference_value` is given; a missing result is never filled with 0. Re-opened. See also `.../results/metrics_aggregation`.
- **[A10]** metrics_aggregation: avg@k and pass@k, no intervals. First reading.
- **[A11]** `benchmarks/swebench_pro_verified.mdx:5-7`: 102 fixed tasks. First reading.
- **[A12]** `benchmarks/harbor.mdx:215`: the oracle is "Not supported". First reading.
- **[A14]** `run_records.mdx:202`: artifact checksums. First reading.

### KVV

`github.com/MoonshotAI/Kimi-Vendor-Verifier` at `7b938c3`. Blog: https://www.kimi.com/blog/kimi-vendor-verifier.html

- **[K0]** README: no cost. First reading.
- **[K1]** `README.md:417-432`. First reading.
- **[K2]** Blog: AIME2025 is meant to catch quantization degradation; nothing is recorded. Re-opened.
- **[K3]** README: no prices. First reading.
- **[K4]** Blog: a static compute note (two 8-GPU H20 servers, about 15 h). Re-opened.
- **[K5]** `README.md:380`. First reading.
- **[K6]** `README.md:461-471`; `eval.py:125-134`. First reading.
- **[K8]** `README.md:461-471`. First reading.
- **[K9]** `eval.py:132-134`. First reading.
- **[K10]** `ocr_bench.py:64`. First reading.
- **[K11]** README: no defect list. First reading.
- **[K13]** `README.md:5-45`: per-vendor scores against Moonshot's API and the vLLM/SGLang reference builds. `README.md:47-60`: pytest pre-flight suites. Re-opened.
- **[K14]** README: no hash or signature. First reading.

### Terminal-Bench leaderboard

[SUB] is `harbor-framework/terminal-bench-2-1:leaderboard/SUBMIT.md` and [MET] is `.../leaderboard/src/leaderboard/core/metrics.py`. Both re-opened.

- **[TB0]** [MET]:127-153. The https://www.tbench.ai/leaderboard/terminal-bench/2.0 page shows Cost and Tokens columns and 95% interval whiskers.
- **[TB1]** [SUB]:68-71: the full provider/model id. The TB 2.0 page (https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard) asks for a provider per model.
- **[TB2]** Neither schema has a precision field.
- **[TB3]** [MET]:127-153.
- **[TB5]** [SUB]:37-41: default time-outs and resources.
- **[TB7]** [SUB]:159-162: refusals are "informational".
- **[TB8]** [SUB]:129-131: an error breakdown.
- **[TB9]** [SUB]:42-45; [MET]:23-37, 76-89.
- **[TB10]** [MET]:28-73.
- **[TB11]** arXiv 2611.08417; [SUB]:164-172.
- **[TB12]** arXiv 2611.08417 (abstract): automated oracle checks.
- **[TB14]** [SUB]:119-128, 139-146.

### OpenRouter

Docs at https://openrouter.ai/docs/.

- **[O0], [O1]** `api/api-reference/generations/get-request-&-usage-metadata-for-a-generation`: `total_cost`, `provider_name`, `provider_responses`. Re-opened.
- **[O2], [O3]** `api/api-reference/endpoints/list-all-endpoints-for-a-model`: `quantization` and `pricing` in the live catalog. First reading. The generation record has neither. Re-opened.
- **[O4]** `api_reference/limits`. First reading.
- **[O5]** `guides/best-practices/capping-shared-agent-keys`: a dollar limit per key, then 403. Re-opened.
- **[O6]–[O8]** `api_reference/errors-and-debugging`: typed errors; the client decides. First reading.
- **[O13]** `guides/routing/auto-exacto`: GPQA Diamond, τ²-Bench Airline and the tool-call error rate per endpoint; deprioritized below the median minus 2σ. Re-opened.

### Exgentic

`github.com/Exgentic/exgentic` at `ae8d10f`. [OF] is `docs/output-format.md`.

- **[E0]** [OF]:62-66, 183-211: agent, benchmark and run costs in USD. Re-opened.
- **[E1]** `docs/custom-models.md:15`. First reading.
- **[E2]** [OF]: no precision field. First reading.
- **[E3]** [OF]:280. First reading.
- **[E4]** `docs/cli-reference.md:179-189`. First reading.
- **[E5]** `docs/cli-reference.md:130-131`. First reading.
- **[E6]** `src/exgentic/integrations/litellm/health.py:53-82`: authentication, permission and budget errors "fail immediately". Re-opened.
- **[E8]** [OF]:213-223. First reading.
- **[E9]** [OF]:154-163. First reading.
- **[E10]** `docs/cli-reference.md:205-217`. First reading.
- **[E14]** [OF]:30-37. First reading.

### ScoreReceipt

Paths are in `harness/scorereceipt/`.

- **[S0]** `budget.py:118` (`CostMeter`).
- **[S1]** `endpoints.py`: prices at 115, quantization as disclosed at 150, last-verified date at 160.
- **[S4]** `budget.py:71, 92`.
- **[S5]** `budget.py:39, 181`.
- **[S6]** `run.py:16-20, 54-61`.
- **[S7]** `agents/guarded.py:15-16, 37`.
- **[S8]** `collect.py:74, 106`.
- **[S9]** `receipt.py:133, 183-185, 253-258`.
- **[S10]** `stats.py:226, 257, 288, 315, 358`.
- **[S11]** `receipt.py:92`; `registry/benchmarks.yaml`.
- **[S12]** `receipt.py:112`.
- **[S13]** `probes/conformance.py`.
- **[S14]** `receipt.py:78-83`.
