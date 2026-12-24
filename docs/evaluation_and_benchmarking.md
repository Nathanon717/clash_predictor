# Evaluation and benchmarking

## What counts as better?

The live question is which cards are still hidden in this opponent's deck.
**Use mean Recall@H as the primary endpoint** for general deck completion.
With R distinct revealed cards, H = 8 − R. Give the predictor H guesses.
With four hidden and three correct guesses the score is 0.75. Average over
masks within each battle, then equally over the seven reveal counts and
equally over scored battles. This gives early and late play equal weight
even though there are 70 ways to show four cards and only eight ways to
show seven. The primary metric rewards recovered cards. Predicting a
jointly playable complete build is a different objective.

We have no observed distribution of play order, match length or decision
value. The benchmark assumes uniformly revealed subsets, a known tower
and the projected variant of every reveal. It measures deck completion
under those assumptions. It cannot establish next-play or minute-by-minute
accuracy. The [live interface](../README.md#predict-from-a-partial-deck)
accepts one through seven reveals. With eight, no label remains. If the
actual use case is a single suggestion or the last card, designate
precision@1 or last-card top-1 **before** the experiment. The built-in
paired test is for mean recall only.

### What the audit found

- [Notebook experiments 9 and 10](research.md) showed why retrieval matters.
  Accuracy conditional on finding a match omits the hard cases. Always
  score the entire eligible population, show match coverage, and evaluate
  both fallback and standalone model on the same retrieval misses.
- Experiments 11–14 and 17 changed the task, training data or mask mix.
  A softmax head can rank many candidates. A sigmoid head can predict one.
  Neither guarantees a crossover at a particular H. A small calibration
  error pooled over mostly absent labels need not make the first suggestion
  reliable. Evaluate the same event at the same reveal count.
- Historical sample filtering, overlapping files and early stopping on
  sibling masks invalidate several clean-comparison claims. See the
  [dataset audit](dataset_engineering.md). The previous runner could also
  rank LOO and multilabel runs on different objectives, round away small
  differences, discard sweep checkpoints, and mix different populations
  in a results list. New records retain full metric precision. Use
  `list` for discovery and `benchmark` for comparisons.

## Reproduce a comparison

The two checked-in manifests pin the ordered source rows, partition
membership, split and weighting settings, vocabulary, task version and mask
protocol. Keep the corresponding local gzips. They contain player data and
are excluded from Git. A renamed or recompressed identical dataset works.
If neither dataset is available, freeze a prepared corpus as shown below.

| Manifest | Local dataset | Train / validation / test | Question |
| --- | --- | --- | --- |
| [December broad](../benchmarks/broad_20261216_levels.json) | `broad_20261216_levels.json.gz` | 6,612 / 944 / 1,889 | Future Ladder and Ranked battles, numeric levels, all 254 masks |
| [March Ranked](../benchmarks/ranked_200k_evo.json) | `historical/200k_evo.json.gz` | 123,622 / 17,659 / 35,320 | Same-day recurrence on recorded `pathOfLegend` battles, pinned tokens, sampled masks |

Both are time splits. The earlier capture has limited variant provenance
and was used in historical research. Use it for replication and scale.
Treat the December file as a short-window benchmark from a particular
crawl. Neither represents all players. Retain a fresh time window for
confirmatory research after extensive tuning.

Run the reference methods without fitting a network.

```sh
python exp.py benchmark --dataset broad_20261216_levels.json.gz --manifest benchmarks/broad_20261216_levels.json --compare retrieval popular --out broad-validation.json
python exp.py benchmark --dataset historical/200k_evo.json.gz --manifest benchmarks/ranked_200k_evo.json --compare retrieval popular --out ranked-validation.json
```

For another prepared file, create a manifest once and reuse it. This example
tests a retrieval-first hybrid against its own neural fallback. Use trusted
checkpoint files. Replace the illustrative seeds with a prespecified set.

```sh
python exp.py split --dataset replay.json.gz --vocab dataset --split time --benchmark-out fixed.json --exhaustive
python exp.py sweep --dataset replay.json.gz --vocab dataset --split time --task multilabel --seed 11,22,33 --save "partial-{seed}.pt"
python exp.py benchmark --dataset replay.json.gz --manifest fixed.json --model net models/partial-11.pt --model net models/partial-22.pt --model net models/partial-33.pt --compare hybrid/net net --out validation.json
```

- `benchmark`, `run` and `sweep` default to validation. Standalone `eval` still
  defaults to test. Use `eval --partition validation` during development. Lock the candidate,
  reference, seeds and minimum worthwhile gain before the final
  `benchmark --partition test`. Record the code revision and environment.
  Manifests and output files use new paths. Without `--out`, stdout carries
  the full JSON. With it, stdout omits the detailed per-run `results`.
- Repeat `--model NAME PATH` for each method and seed. Each name groups one
  configuration with distinct initialization seeds. Pair learned methods
  by seed, holding `--mask-seed` and `--split-seed` fixed. Sweep filenames
  can also use `{index}` for a one-based combination number. Check recorded
  training work and stopping settings. A LOO epoch uses eight times the
  examples of a multilabel epoch. Earlier checkpoints may lack budget fields.
- Train with the manifest's split options, vocabulary and target semantics.
  For March add `--battle-type pathOfLegend` and use the pinned vocabulary.
  The runner rebuilds all folds, checks the manifest and checkpoint metadata,
  and builds references from the same usable training rows. `both` and
  `default` share exact labels. A base-only `ignore` experiment needs its
  own manifest. A checkpoint without a verifiable partition can still use
  exploratory `eval`. No metadata check can detect undisclosed pretraining.
- Omit `--exhaustive` on large datasets to use the standard training report's
  three uniform draws per deck at each R from 1 to 6, with replacement across
  draws. Both protocols score all eight last-card masks. See the
  [encoding contract](task_formulation_and_encoding.md) for seed streams.
  Compare manifest hash, fold, coverage and the seven `contexts_sha256`
  fingerprints. Each hashes ordered rows of primary reveals, tower and
  hidden IDs as little-endian uint32, before adding any extra base features.

## Read the report

All methods receive the same observations. Unsupported decks are excluded
once for all masks. Check selected and scored counts, unsupported names
and unseen target slots. Vocabulary-known labels absent from training
remain in the denominator. Model scores follow live candidate exclusions.
Rank positive scores only, breaking ties by token name. Missing slots count
as misses, including every slot on a retrieval abstention.

| Method | Score |
| --- | --- |
| `popular` | Training fraction containing the token, suppressing revealed families |
| `tower` | Same fraction within the observed tower, backing off to global popularity for an unseen tower |
| `retrieval` | Fraction among training decks containing every revealed token, pooling towers as in live prediction. Abstain on a miss |
| `retrieval_tower` | Require the same tower as well as every revealed token. Abstain on a miss |
| `NAME` | The checkpoint's own legal scores on every context |
| `hybrid/NAME` | Retrieval on any match, otherwise the checkpoint. No filling short retrieval lists |

The retrieval index uses posting lists, packed membership bits and bounded
caches. It preserves one vote per selected training observation. A batch
shares pooled retrieval and one inference pass per checkpoint across
all routes. Probability buffers are batch-sized. For paired analysis, each
method and seed retains seven recall values per scored observation.

Each run's `by_reveal` keys count **visible** cards. Secondary metrics
describe where the primary gain comes from.

| Field | Definition |
| --- | --- |
| `recall_at_hidden` | Hits in H guesses divided by H. With one hidden card this is top-1 |
| `top1/3/5` | Probability of at least one hit in K guesses |
| `recall1/3/5` | Hits in K guesses divided by H. With seven hidden, recall@5 cannot exceed 5/7 |
| `precision1/3/5` | Hits divided by K, including empty slots |
| `coverage`, `answered`, `contexts` | Fraction answered, number answered and full denominator |
| `match`, `miss` | Context counts and recall@H by pooled match status. Only `retrieval_tower` uses its own exact tower status |
| `candidate_recall` | Hidden fraction with positive retrieval score, before ranking. Includes abstentions |
| `by_support` | [Retrieval](retrieval.md) context counts, recall@H, top hit rate and mean top score by number of matching training observations |
| `ece`, `reliability` | Top suggestion's count-weighted absolute gap between confidence and accuracy in ten equal-width bins. Bin 0 starts at 0, bin 9 includes 1 |
| `brier` | Mean squared error of the top suggestion's confidence against its hit indicator |
| `inclusion_brier` | Mean per-context **sum** of squared inclusion errors over tokens, including zero scores on hidden positives |
| `predicted_count` | Mean sum of inclusion scores. Compare with H to detect systematic excess or missing mass |

Calibration uses answered contexts only. Check `calibration_contexts`
and coverage before interpreting it. Partial LOO outputs are ranking
weights, so their probability diagnostics and those of their hybrids
are null until R = 7. Popularity frequencies ignore other evidence.
Use the probability diagnostics to assess that approximation. Lower
ECE and Brier are better on comparable cases. ECE is bin-sensitive and
can hide errors of opposite signs. The inclusion score can exceed one.

`populations` shows deck counts, means and seven recalls ordered by R.
Inspect battle type, recorded arena, new and returning players, and base
sets seen or unseen in usable training. Unknown players are separate.
These overlapping slices describe the scored sample. Arena is no proof
of rank. Run separate `--split player` and `--split deck` manifests and
retrain for stricter generalization checks. Use `exp.py export` filters for
other cohorts. No player or time metadata enters a model.

## Decide whether a gain is credible

`--compare A B` estimates A minus B in **fractions** on the primary endpoint.
Multiply by 100 for percentage points. Choose one planned comparison.
The report gives two conditional 95% intervals and two-sided t tests.

1. `held_out` averages the paired difference across training seeds for each
   battle. For N battles and G players, sum centered differences within each
   player to get S_g. The cluster-robust standard error is
   `sqrt(G / (G - 1) * sum(S_g²)) / N`, with G − 1 degrees of freedom.
   Each unknown owner forms a singleton. This preserves battle weights and
   keeps repeated masks and battles together. It assumes independent owner
   clusters. Shared battles, crawl neighborhoods and time drift can violate
   that assumption. It conditions on these models and this mask protocol.
2. `training` computes paired differences across initialization seeds on the
   fixed holdout. Fixed methods are reused unchanged. The standard error is
   the sample SD of the deltas divided by the square root of the seed count.
   This uses seeds − 1 degrees of freedom and assumes independent,
   approximately normal seed differences. `summary.seed_sd` describes each
   method separately. A single seed cannot estimate training variance.

Neither interval jointly covers both sources of uncertainty. Few independent
units make inference fragile. Zero observed variance or fewer than two units
gives null intervals and p-values. Very small p-values may underflow to zero.
Inspect effect size, both applicable intervals, per-seed deltas, coverage
and reveal curves. A useful win should clear the prespecified practical
threshold with comparable coverage and no unacceptable regressions.
Treat overlapping intervals with the threshold as inconclusive. Validation
selection, repeated testing and searching slices invalidate nominal
confirmatory p-values. Use new holdouts or a planned multiplicity correction.

## Validation checks on December 16, 2026

On 944 December validation battles from 911 owners, exhaustive mean recall
was 13.42% for popularity, 13.68% for tower popularity and 26.63% for
retrieval. The retrieval minus popularity gap was 13.21 percentage points
with a conditional owner-clustered interval of 10.84 to 15.58 points.
Retrieval scored 74.54% on 243 recurring base sets and 10.03% on the other
701 observations. It answered 23.83% of last-card contexts. Its sampled
mean was 26.75%. Those two mask protocols can differ enough to matter
when estimating small changes.

The March validation split had 17,659 battles from 8,792 owners. Retrieval
scored 56.56% under sampled masks, with 13,061 validation observations
repeating a training base set. The population, time window and projection
differ from December. Avoid interpreting the difference as model progress.
Two one-epoch Torch seeds also verified checkpoint and hybrid replay.
These checks used validation only. Run `python -m pytest tests/test_benchmark.py`
for deterministic fixtures. See [research ideas](evaluation_and_benchmarking_ideas.md)
for separate proposals.
