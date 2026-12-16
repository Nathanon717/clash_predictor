# Dataset engineering

## What the model can learn

Use one observation of an opponent's deck in a qualifying battle as the unit
of analysis. For a live prediction, the relevant prior is the frequency with
which an opponent brings a build to that population. An unordered set of eight
cards and a tower produces eight correlated leave-one-out targets or a
[partial-deck example](task_formulation_and_encoding.md) with all hidden labels. The API
capture has no play order. A uniformly hidden eighth card and the random
partial contexts used by `robust@k` are proxies for actual reveals. The data
cannot establish accuracy at a particular point in a live match.

**Recommendation for new research.** Preserve raw observations and repeated
battles. Freeze the catalogue and representation, choose the intended mode,
reserve future battles and keep the final test closed during tuning. Run a
separate player holdout and a separate unseen-deck holdout to understand why
a method works. A popular build recurring in future play is a legitimate
prediction opportunity. An imported copy of the same observation is leakage.

## What changed in the December 16 audit

The original runner shuffled records after optional sampling and deduplication.
That changed the test population with training volume or weighting. Both Torch
trainers and sklearn's internal early stopping also split **after** expansion.
With independent 10% validation assignment, the probability of siblings on
both sides is approximately `1 - 0.9^8 - 0.1^8 = 57%` per deck. Exact counts
depend on the split. Earlier evaluation reconstructed a fresh random subset,
which could include training rows after sampling, changing a seed or replacing
a dataset. Treat old scores as historical observations.

### Live capture

I replayed the local 10,000-row broad observation export offline against its
recorded catalogue. Here are the usable rows under each projection.

| Battle population | Source | Pinned legacy | Catalogue with numeric levels |
| --- | ---: | ---: | ---: |
| Ladder | 4,716 | 4,287 | 4,716 |
| Ranked | 4,729 | 3,876 | 4,729 |
| Clan War | 555 | 0 | 0 |
| Total | 10,000 | 8,163 | 9,445 |

The pinned projection lost 18.0% of Ranked and 9.1% of Ladder to unsupported
tokens. For example, the source contains level 2 Electro Wizard and Ice Wizard,
and cards missing from the pinned list. All 555 Clan War rows lacked support
cards. Imputing the popular tower would manufacture a feature. The recovered
rows improve coverage. Predictive gains require a controlled comparison. Since
this audit, collection and preparation default to the catalogue projection with
numeric levels. A 5-minute broad crawl on December 16 lost 18% of accepted
rows to unsupported tokens under the pinned vocabulary.

The 80,000 playing-card slots had 54,954 missing `evolutionLevel` fields,
17,443 level 1 and 7,603 level 2. Legacy projection combines positive levels.
The opt-in `levels` policy keeps `Knight`, `Evo Knight` and `Evo[2] Knight`
distinct. The number encodes the API value without inferring gameplay semantics.
Missing and zero map to base. As with `strict`, unfamiliar variants are excluded.
The catalogue mapping includes each level through the recorded maximum, so
some output labels may have zero examples. Only a source replay can recover
distinctions that a legacy file erased. `--evo ignore` at training time cannot
restore previously excluded rows.

The rebuilt file has 9,135 owners, 7,766 builds and 7,394 singleton builds.
Its latest 1,889 battles contain 312 rows with a training build and 35 with a
training owner. The breadth-first crawl follows opponents through recent logs,
so player activity, network proximity, seed selection and crawl time all affect
representation. Compare target distributions before generalizing. Even the
separate Ultimate Clash Pit smoke sample shared 73 of its 92 IDs with the
original broad projection.

### Historical inventory

I scanned the nine local files in `data/datasets/historical/` on December 16,
2026. Dates are UTC battle dates recovered from collector IDs. Builds count
distinct unordered playing-token sets **with tower** among structurally complete
rows. Singleton counts are builds seen once. Usability uses the pinned
`b8f159ec2719` vocabulary. Every file had distinct observation IDs internally.

| File stem | UTC range | Rows | Owners | Builds | Singletons | Usable |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 50k_decks | 2025-12-01 to 2026-01-15 | 50,000 | 45,915 | 35,066 | 33,923 | 50,000 |
| 100k_decks | 2025-12-01 to 2026-01-16 | 100,000 | 87,727 | 68,511 | 65,908 | 100,000 |
| 500k_decks | 2025-12-01 to 2026-01-17 | 500,000 | 384,183 | 313,808 | 289,721 | 500,000 |
| 500k_decks_no_evo | same | 500,000 | 384,183 | 313,808 | 289,721 | 500,000 |
| 200k_topladder | 2025-12-04 to 2026-01-21 | 200,000 | 84,035 | 132,795 | 127,652 | 199,159 |
| 200k_topladder_no_evo | same | 200,000 | 84,035 | 132,795 | 127,652 | 199,159 |
| 200k_evo | 2026-01-01 to 2026-03-04 | 200,000 | 87,871 | 72,701 | 56,503 | 199,951 |
| new_set_50k | 2026-01-04 to 2026-03-07 | 50,000 | 43,650 | 36,074 | 34,606 | 50,000 |
| 1million | 2026-01-01 to 2026-03-07 | 1,000,000 | 574,373 | 542,106 | 423,587 | 1,000,000 |

- **January volume tests.** The 50k IDs are contained in 100k and the
  100k IDs in 500k. Both `_no_evo` files match their respective originals
  exactly by ordered canonical row digest. None of the January files contains
  explicit Evo tokens. The first three sizes lack mode fields and mix arenas.
  Use the 500k once for a base-card scale check with a fixed holdout.
- **Ranked comparisons.** The January “topladder” file contains 101,064
  PickMode games and only 70,010 rows tagged `pathOfLegend` among usable rows.
  Warmth excludes 841 rows. March `200k_evo` has 176,601 usable
  `pathOfLegend` rows, 48 four-card event decks and one unsupported Warmth
  row. The January and March 200k files share 98 IDs before exclusions.
  Use `--battle-type pathOfLegend` for the recorded Ranked subset. No league
  rank is established by the filename. The mixed populations and missing
  variants undermine the causal interpretation of [experiment 7](research.md).
- **March Ladder.** The million-row file is all Ladder in Musketeer Street.
  The separate 50k shares 38,467 IDs with it. Its use as an independent test
  would be unsafe. On the million, 611,031 rows fall on March 6 or 7, 892,965
  have Tower Princess and the top 100 builds cover 116,494 rows. The header's
  `unique_count` is 539,961. Use the measured 542,106 under the definition above.
  The default time split has 699,998 / 100,003 / 199,999 rows. Test runs from
  March 7 at 10:45:13 to 19:21:00 UTC. Of these test rows, 100,546 have a
  training owner, 99,732 a training build and 106,580 a training base set.
  This measures same-day recurrence. Use fixed dates and fresh collections for
  longer horizons.

The old minimum-frequency result in experiment 8 is a reason to keep the test
distribution intact. The retrieval gains in 9 and 10 depend on how often a
build recurs. Experiments 2 and 18 also need a fixed holdout for volume curves.
Any embedding pretraining, retrieval index, priors or learned transformations
must use training rows only. A frozen representation can carry information
from a later evaluation population. Historical checkpoints without verifiable
partitions are suitable for exploratory inference, with no clean holdout claim.

## Reproduce the workflow

Run from the checkout. The capture, snapshots and generated gzips are local
and ignored by Git. Substitute another saved source on a different machine.
Use a fresh output name when rebuilding.

```sh
python exp.py prepare --source audit-20261216-000334/observations/broad-live.json.gz.c1e6bf674e0b470a9263819d27ba594a.10000.json.gz --out broad_20261216_levels.json.gz --vocab catalogue --names catalogue --variants levels
python exp.py inspect --dataset broad_20261216_levels.json.gz
python exp.py split --dataset broad_20261216_levels.json.gz --battle-type pathOfLegend --val-from 2026-12-14 --test-from 2026-12-15
python exp.py split --dataset historical/new_set_50k.json.gz --compare historical/1million.json.gz
```

The replay's ordered deck SHA-256 is
`aa83a3d60b86064b0a9446c55bff5f6241dc0e068f87c8c50e60fa576794dd04`.
The saved vocabulary hash is `674a698a818d`. The fixed Ranked windows above
yield 1,409 train, 1,331 validation and 1,989 test observations. This small
capture is a pipeline check. A serious evaluation needs repeated windows
covering the intended modes and changes in the game.

```sh
python exp.py sweep --dataset broad_20261216_levels.json.gz --vocab dataset --battle-type pathOfLegend --val-from 2026-12-14 --test-from 2026-12-15 --seed 41,42 --embed 32,64
python exp.py run --dataset broad_20261216_levels.json.gz --vocab dataset --battle-type pathOfLegend --val-from 2026-12-14 --test-from 2026-12-15 --evaluate validation --save ranked.pt
python exp.py eval --model models/ranked.pt --dataset broad_20261216_levels.json.gz
python exp.py split --dataset broad_20261216_levels.json.gz --battle-type pathOfLegend --val-from 2026-12-14 --test-from 2026-12-15 --train-out ranked_index.json.gz
```

### Partition contract

1. Strictly parse the gzip, validate its mapping and check declared row counts
   and digest. Require eight distinct **base** cards, including when both a
   variant and base appear. Drop structurally invalid rows with counts.
   Collapse repeats of the same nonblank observation ID, even in a different
   card order. Conflicting builds for one ID fail. Missing IDs stay distinct
   and limit what can be verified. Raw preparation rejects duplicate IDs.
2. Optionally require an exact `--battle-type`. A missing type never matches.
   For richer filtering, use `prepare` on raw observations. Choose one split
   from the table below. Every row and all its masked siblings stay together.
3. Apply weighting and `--sample N` to **training only**. Sampling is a cap
   after weighting. Smaller caps are nested with the same seed. No
   minimum-frequency test filter is applied. Use the same switch values on
   `split`, `sweep` and `run`. Keep `--split-seed` fixed when varying the
   initialization and optimizer seed `--seed`.
4. Encode under the chosen vocabulary and Evo mode. Partition statistics
   describe structurally complete records before vocabulary filtering.
   Compare `n_train_scored`, `n_validation_scored` and scored/unsupported
   holdout counts with the selected counts. A zero-coverage fit or validation
   fails. A zero-coverage test has unavailable metrics.

| Split | Question and constraint |
| --- | --- |
| `auto` | Default. Use time if any selected row has a collector timestamp. Completely undated data uses random. Mixed availability fails for time and player. |
| `time` | Future opponents. Keep equal UTC instants together. `--val-from` and `--test-from` define inclusive starts, with validation ending just before test. |
| `player` | New deck owners. The same build can appear for other owners. |
| `deck` | New eight-card base sets. Group across tower, order and variant changes because retrieval can ignore tower. |
| `random` | Contemporaneous interpolation. Player, build and time overlap are possible. |

Without fixed dates, `--val-frac 0.1 --test-frac 0.2` are fractions of the
selected corpus. Whole groups can move the cuts. Empty partitions and too few
groups fail. The collector ID is owner plus UTC battle time. Two sides of the
same real battle can have distinct IDs. Time splits keep timestamp ties
together. Player and deck splits isolate their respective keys only.

| Training weighting | Contribution |
| --- | --- |
| `frequency` | Default. One vote per retained observation. |
| `unique` or `--dedupe` | One representative per unordered build and tower, collapsing variants under `--evo ignore`. |
| `player-deck` | One per owner and build, reducing repeated play of the same build. |
| `player` | One sampled observation per owner. The estimate can have high variance. |

Representative selection is seeded. The last two policies need known training
owners. Collection and preparation `--dedupe` still collapse the entire file
before splitting and discard empirical frequencies. Keep that option for
catalogue-style exports. For research retain the original observations.

### Read and reproduce results

- `inspect` reports build and owner concentration. `inverse_simpson` is
  `(sum counts)^2 / sum(counts^2)`, the number of equally frequent groups
  with the same concentration. It does not estimate independent sample size.
  Token counts cover complete projected rows before vocabulary exclusions.
  Counts for unsupported names can overlap on one row.
- `split` reports held-out rows whose player, exact build or base set occurs
  in training. It measures unseen card slots and tower rows plus total
  variation distance (half the sum of absolute differences in normalized
  counts, from zero to one). Differences include sampling noise. `--compare`
  checks retained IDs and owners across both complete files before subsetting.
- `sweep` and `run` score validation by default. Freeze the configuration, then evaluate
  test once. Match the partition, vocabulary, targets, coverage and reveal
  protocol before ranking results. Use `list --evaluated validation --stale-ok`
  for validation runs across vocabulary versions. Early stopping defaults to
  validation loss. Both architectures also support [mean recall](training_infrastructure.md).
- Each new runner checkpoint and result embeds the partition version, ordered
  canonical row digest, available provenance, selection settings and per-fold
  SHA-256 of sorted zero-based original row numbers as little-endian int64.
  Canonical rows are JSON with sorted keys, ASCII escaping and a newline.
  Header paths and gzip timestamps do not affect the row digest. Retain the
  gzip, source snapshot, code revision and environment alongside the record.
  `eval` verifies membership before replay. `--partition validation` rechecks
  validation. Legacy random evaluation is explicitly unverified.
- `eval --external` scores the entire distinct, structurally valid new corpus.
  For new runner checkpoints it verifies the original corpus and refuses
  missing IDs or any shared ID, including original holdouts. Supply
  `--reference PATH` if that file moved. Disjoint IDs still allow the same
  owners, builds and dates. Verify chronology and variant semantics separately.
- `--train-out` publishes a new retrieval gzip containing only selected training
  records. It preserves original tokens and the embedded mapping. Prediction
  uses exact tokens, so for a base-only index prepare a base projection first.
  Compare its partition digest with the run. Never use a full benchmark file
  as a retrieval index during evaluation.

### Scale and uncertainty

On this Windows checkout (Python 3.13, NumPy 2.4), the million-row time split
and one sequential pass over 5,599,984 training examples in `both` mode with
batches of 4,096 took about 19 s, peaking at 340 MiB process working set.
That excludes model fitting, GPU memory and shuffled epoch indices. Inspection
used about 44 MiB peak in a separate run. Timings depend on disk and cache.

Preparation and inspection use temporary SQLite storage for high-cardinality
counts and staging. Allow scratch disk space proportional to uncompressed
data. Training uses compact arrays proportional to row count, including
128-bit fingerprints of IDs and owners. There is a negligible hash collision
risk. Batch expansion bounds contexts and probabilities. Explicit legacy
`load_dataset`, `encode_sequences` and full-array model APIs still materialize
their results.

The [benchmark runner](evaluation_and_benchmarking.md) freezes the split,
scores training-only baselines, and reports paired player-clustered intervals.
For uncertainty, compare methods on the same held-out observations. Aggregate
the eight targets per deck first. Resample owners or time blocks appropriate
to the claim and report variation over training seeds separately. An interval
treating eight related targets as independent will generally be too narrow.
