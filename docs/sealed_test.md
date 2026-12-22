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

Agreed on 22 December 2026, before the first look.

| Comparison | Candidate | Reference | Earlier gain |
|---|---|---|---:|
| Mode as input | Baseline v1 with the summed 128-dimensional mode embedding | Baseline v1 | +0.36, test |
| Same-mode retrieval | Same-mode retrieval, then any deck, then the model | Pooled retrieval first, then the model | +0.88, test |
| Backoff chain | [Chain](backoff_chain.md) with k = 1 | The route mode retrieval chose on validation | +0.49, validation |

The model in the last two comparisons is the mode-aware one. Both arms of
each comparison average the same three seeds.

- **Sample:** 25,000 battles per mode, those with the lowest keyed hash of
  their ID. Battles with cards the models do not know are left out and
  counted, and more than 0.1% of them stops the run.
- **Metric:** Mean Recall@H over reveal counts 1–7, uniform random reveals,
  the same contexts for both arms, both modes weighted equally.
- **Models:** the existing checkpoints and the 10 to 16 December pool,
  unchanged. Their hashes are in `experiments/sealed/dec17_late_plan.json`.
  No refitting, retuning or route changes after the look.
- **Confirmed** when the lower bound of the 98.33% paired interval, clustered
  by player (Bonferroni over three comparisons), is above zero. The point
  estimate is reported either way. Splits by mode and reveal count are
  descriptive.
- **Once:** `python -m experiments.confirm_dec17 score` needs a clean tree and
  the frozen plan, and refuses to run after a result exists.
- One window cannot measure the variation between windows. A confirmed gain
  under about 0.5 points still needs replication on another window before it
  decides anything major.

### Look log

Every score computed on the window goes here, including failed or partial
runs.

| Date | Who | What was scored | Result |
|---|---|---|---|
| 22 December 2026 | Nathan | The three comparisons above, 50,000 battles from 48,300 players, none left out | All three confirmed |

| Mean Recall@H % | Reference | Candidate | Change | 98.33% interval |
|---|---:|---:|---:|---:|
| Mode as input | 38.423 | 38.936 | +0.513 | [+0.483, +0.544] |
| Same-mode retrieval | 42.844 | 43.487 | +0.643 | [+0.605, +0.680] |
| Backoff chain | 43.778 | 44.233 | +0.454 | [+0.425, +0.484] |

By mode, descriptive only:

| Change, points | Ranked | Trophy Road |
|---|---:|---:|
| Mode as input | +0.497 | +0.530 |
| Same-mode retrieval | +0.296 | +0.989 |
| Backoff chain | +0.568 | +0.341 |

The intervals cover the choice of players, not other time windows or new
training runs. The full output is `experiments/sealed/dec17_late_result.json`.
The window has now been seen, so anything designed after this look needs a
newer one.

## `leagues_dec21`

- **Window:** Dec 21 00:00 UTC onwards, every Ranked battle in
  `leagues_L1.json.gz` to `leagues_L7.json.gz` as published on Dec 21.
- **Size:** 766,212 battles: L1 59,824, L2 69,658, L3 84,364, L4 98,728,
  L5 120,079, L6 154,684, L7 178,875. None were in an older projection.
- **Frozen:** Dec 21 by `python -m experiments.seal freeze leagues_dec21`,
  before any model was trained or scored on the league files. Earlier reads
  of those files counted rows by time, owner and deck, and compared card
  shares between 6-hour blocks before Dec 21; nothing was scored.
  Manifest: `experiments/sealed/leagues_dec21.json`.
- **Use:** it confirms findings of the per-league study
  (`experiments/league_study.py`, trained on battles before Dec 20 18:00) and
  models trained on `crawl_20261218`. The league crawls may keep running;
  battles they collect after Dec 21 00:00 stay out of training, validation,
  tuning and retrieval pools as well.

### Decision rule

To be written after the per-league study, before the first look.

### Look log

| Date | Who | What was scored | Result |
|---|---|---|---|
| | | | |
