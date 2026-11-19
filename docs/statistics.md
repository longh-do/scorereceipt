# How ScoreReceipt's statistics were checked

`scorereceipt.stats` reports task-macro pass rates (every task weighs the same however many repeats it got) with a
95% interval, compares two arms with a paired test, splits the variance into a between-task and a seed part, and
Holm-adjusts families of comparisons. This page says how those choices were tested and what the test found.
`scripts/validate_stats.py` reproduces every number here (about four minutes on a laptop with three worker
processes; master seed 20261118).

## Method

Simulated benchmarks whose truth is known: each draws T tasks (T = 20, 40, 60, 89) with solve probabilities from a
U-shaped Beta(0.4, 0.4), a moderate Beta(2, 2) or a low Beta(0.3, 0.9) distribution, and runs every task n times
(n = 1, 2, 3 "seeds"). The tables have the layout of the real trial table and every statistic comes from the
module's public functions. Coverage uses 2,000 simulated benchmarks per setting; false-positive rates 1,000 pairs
of equal systems; power 500 pairs in which one system's per-task logit is shifted to add 5 or 10 points. The
target of the interval is the population pass rate (tasks are a sample from a larger population of tasks).

## What the first design got wrong, and the fix

The first version used a two-stage bootstrap: draw tasks with replacement, then redraw each drawn task's trials.

- **Seed noise counted twice.** A task's observed rate already carries its seed noise; redrawing its trials adds
  it again. With 2-3 seeds the interval was up to 16% too wide (coverage up to 97.9%), and the paired test was
  over-cautious (0.5-1.8% false positives) and lost power: a 10-point gain on 89 tasks with three seeds was
  detected in 50-81% of comparisons, against 72-93% for a paired t-test on per-task differences.
- **One seed, few tasks.** A percentile bootstrap of a 0/1 mean covered only about 92% at 20 tasks, and gave a
  zero-width interval when every outcome agreed (20 of 20 passing gave [1, 1]).
- **Few discordant tasks.** With one seed, four of four disagreeing tasks gave a bootstrap p-value of 0.02 where
  the exact test gives 0.125.

The released version therefore:

1. resamples tasks only and averages their observed rates (the cluster bootstrap), stretched around the estimate
   by sqrt(T/(T-1)) (the finite-sample correction);
2. uses Wilson's score interval when every task has one trial, or when every task has the same rate;
3. takes the paired p-value from the exact sign-flip (randomization) test on per-task differences, which with one
   trial per task is the exact McNemar test; the interval of the difference comes from the same task resampling.

## Results after the fix

| Check | Result |
|---|---|
| Coverage of the 95% interval, U-shaped and moderate distributions, 20-89 tasks, 1-3 seeds | 94.0-96.1% |
| Coverage at a low pass rate (Beta(0.3, 0.9)), 20 tasks | 92.6-94.0% (40-89 tasks: 93.9-96.0%) |
| Interval width / oracle width | 0.90-0.99 |
| False positives of the paired test at alpha = 0.05 | 0.5-4.5% in every setting |
| Power, +10 points, 89 tasks, 3 seeds | 91.6% (U-shaped), 68.8% (moderate); paired t-test: 93.0%, 72.4% |
| Power grows with seeds (20 tasks, moderate, +10 points) | 4.6% -> 11.0% -> 12.8% (before the fix it fell 10.2% -> 6.6%) |
| Variance decomposition, 89 tasks | within 1.3% of the simulated between-task and seed variances |
| Variance decomposition, 20 tasks x 2 seeds, moderate | between-task share about 10% too high (negative estimates are reported as 0) |
| Holm adjustment | identical to statsmodels on 1,000 random families; family-wise error 4.7-4.8% |

With one seed the paired test is conservative on small task sets (like the exact McNemar test it reduces to), and
small differences stay hard to detect at Terminal-Bench's size: a 5-point gain on 89 tasks is found in at most a
third of comparisons even with three seeds. Report the interval of the difference, not only the p-value.
