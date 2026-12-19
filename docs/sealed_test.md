# Sealed test windows

The Dec 17 05:00–12:35 UTC test fold has been scored by five studies: the
mode-scale study, Baseline v1, the retrieval hybrid, mode as input and
same-mode retrieval. Each was designed around the previous one's results, so
the fold now works as a second validation set. Large effects measured on it,
such as +1.5 from tuning and +2.5 from retrieval, are probably real. Small ones
are not confirmed.

A sealed window is a block of battles that nobody scores until a candidate and
a decision rule are written down here. It is then scored once.

## `dec17_late`

- **Window:** Dec 17 12:35:06 to Dec 18 00:00 UTC, Ranked and Trophy Road
  battles from `crawl_20261218.json.gz` as published on Dec 18.
- **Size:** 1,426,695 battles: 1,143,700 Ranked and 282,995 Trophy Road.
  6,194 battles that were already in an older training projection were
  dropped.
- **Frozen:** Dec 19 by `python -m experiments.seal freeze`. The manifest,
  with the ID hash and the source file hashes, is
  `experiments/sealed/dec17_late.json`. The ID list is in the git-ignored
  `experiments/local/sealed/` because the IDs contain player tags. Run
  `python -m experiments.seal verify` before using it.
- **Use:** it confirms models trained on data from before Dec 17 12:35, which
  covers everything built so far. Battles in the window never go into
  training, validation, tuning or a retrieval pool, including any the running
  crawl collects later. A model trained on the newer crawl needs a later
  window, sealed the same way.

### Decision rule

To be agreed before the first look. Proposed:

| Comparison | Candidate | Reference | Earlier test gain |
|---|---|---|---:|
| Mode as input | Baseline v1 with the summed 128-dimensional mode embedding | Baseline v1 | +0.36 |
| Same-mode retrieval | Same-mode-first retrieval, then the model | Pooled retrieval first, then the model | +0.86 |

- **Metric:** Mean Recall@H over reveal counts 1–7, uniform random reveals,
  the same contexts for both arms.
- **Models:** the existing checkpoints and pools, unchanged. No refitting,
  retuning or route changes after the look.
- **Confirmed** when the lower bound of the 97.5% paired interval, clustered
  by player (Bonferroni over two comparisons), is above zero. The point
  estimate is reported either way.
- One window cannot measure the variation between windows. A confirmed gain
  under about 0.5 points still needs replication on another window before it
  decides anything major.

### Look log

Every score computed on the window goes here, including failed or partial
runs.

| Date | Who | What was scored | Result |
|---|---|---|---|
| | | | |
