# Task formulation and encoding

## What does a prediction mean?

Given a tower troop and a set of distinct playing cards already identified,
rank the cards still hidden in this opponent's deck. With four reveals, a
shortlist containing two of the four remaining cards has recall 0.5. We have
no sequence of plays, timing or cycle state in the captured observations.
These experiments measure **deck completion under random reveals**. A score
cannot establish which card will be played next or accuracy at a particular
minute of a game.

For a fixed reveal set, the expected number of hits in a shortlist is the
sum of the shortlisted cards' probabilities of belonging to the hidden set.
Ranking marginal inclusion probabilities therefore makes sense for this
goal. It neither requires independent cards in real decks nor estimates a
joint probability for a proposed complete build. Even the best marginal
shortlist can contain mutually exclusive alternatives.

The old runner trained and calibrated only on the last card, then shortened
the input at inference. The [notebook](research.md) found an advantage for
multi-label training with several cards hidden (runs 11 to 13), and showed
how a mean score can hide gains concentrated at one hidden card (run 17).
Those comparisons changed training data, context distribution and objective.
They cannot isolate a benefit from a particular loss, establish a universal
routing threshold or rule out variant effects. The [archive audit](dataset_engineering.md)
also found missing variant information and validation leakage in earlier work.

For example, if one uniformly chosen hidden card were the target at a fixed
hidden count h, its class probability would be the inclusion probability
divided by h. This preserves the ranking. The actual LOO training set contains
only h = 1. Its scores for shorter contexts have no such guarantee.

## Version 2 contract

One usable observation contains eight different base identities and exactly
one supported tower. Split and weight observations before generating masks.
All siblings stay in the same partition. The two tasks share the following
representations.

| Setting | Revealed playing card | Target |
| --- | --- | --- |
| `--evo default` | Exact projected token | Exact token |
| `--evo both` | Exact token plus its base for a variant | Exact token once |
| `--evo ignore` | Base only | Base only |

- Hide whole cards before creating any extra features. The tower is always
  present once. It has its own token and never becomes a label. Sum
  pooling and attention without position embeddings treat reveals as a set.
  In `both`, a variant contributes two embeddings. This changes sum magnitude
  and the number of attention tokens. Counting tokens would miscount reveals.
- The vocabulary defines roles independently of column order. The padding
  ID equals its size, and transformer CLS is one greater. Neither has a score.
  Exact labels exclude the entire family of every reveal. A hidden variant
  and its hidden base are distinct alternative guesses under exact scoring.
- Use `exp.py export --vocab catalogue --names catalogue --variants levels` and
  `run --vocab dataset` for a numeric-level experiment. Level 1 uses
  `Evo Knight` and level 2 uses `Evo[2] Knight`. These are recorded numeric
  states. No gameplay meaning is inferred. Legacy and strict projections
  merge positive levels. A base projection removes that information even
  when it reuses a wider vocabulary. Export from the store again to recover it.
- A plain token means the projected base state. The live observer may know
  the card without knowing its equipped variant. Use `ignore` to measure
  that base-only task. Exact-mode results assume the projected variant of
  every reveal is already known. Avoid comparing those results directly.
- Missing or malformed records and duplicate bases invalidate the deck.
  An unsupported card or tower excludes the whole deck from scoring, even
  if that card would be hidden. This keeps the population fixed over masks.
  In `ignore` a well-formed unseen level with a known base is usable.
  Unsupported live input raises an error. Dropping one reveal would silently
  change both the evidence and the number of hidden cards.

### Two ways to train

`--task loo` is the compatibility default for all backends. Each deck gives
eight rows in original card order before shuffling. Each row has one integer
label. Both models use cross entropy over legal candidates.

`--task multilabel` works with Torch and transformer. Each epoch draws one
context per deck. First draw h from 1 through 7, uniformly by default, then
choose h cards without replacement. The remaining 8 - h plus tower form the
input. All h hidden IDs are positive. All other eligible tokens are negative.
Binary cross entropy with logits averages over eligible labels within a row,
then over rows. Excluded logits have zero loss gradient. Independent sigmoid
scores need not sum to h. The head and token order remain checkpoint-local.

```sh
python exp.py run --dataset replay.json.gz --vocab dataset --task multilabel --evo both --mask-seed 31 --hidden-weights 4,3,2,1,1,1,1 --evaluate validation --save partial.pt
python exp.py eval --dataset replay.json.gz --model models/partial.pt --partition validation
python exp.py list --evaluated validation --task multilabel --sort mean_recall --stale-ok
```

Weights run from **one hidden** to **seven hidden**. The example uses the
historical run 17 weighting and trains from scratch. It does not import the
historical frozen embeddings. To pretrain on the same partitions, see
[the model guide](model_implementations.md). Zeros omit individual counts from training.
`--mask-seed` defaults to 0 and controls separate epoch shuffle and mask
streams. `--seed` controls network initialization and `--split-seed` controls
the corpus split. Default multilabel stopping uses one fixed validation mask per deck per
hidden count, equally weighted across counts regardless of training weights.
A LOO epoch has eight times as many examples as a default multilabel epoch.
[Training options](training_infrastructure.md) include more masks per deck
and checkpoint selection by the full sampled recall curve. Compare
the logged `examples_per_epoch`, `optimizer_steps` and training time alongside
epoch counts. Sweeps rank base and exact targets separately.

### Coverage and scoring

Check the logged partition counts, train and validation unsupported names,
and scored fraction before comparing metrics. The experiment runner retains
the source mapping's projection policy even with another column mapping.
Evaluation rejects conflicting known projection semantics on research
partitions and refuses a different evolution mode from the checkpoint.
Files without projection metadata and plain Python lists cannot prove what
their tokens meant. Check their origins separately.

New checkpoints record `train_target_ids` from all usable training decks
before masking. Prediction excludes tokens absent from those decks. A
vocabulary-known but unseen target stays in the evaluation denominator as
a miss and contributes to `n_unseen_targets` in the exhaustive LOO pass.
Neural training and validation loss still use the full legal label space,
including such negatives during training, to keep validation loss defined
for unseen positives. A known input with no training examples can still
have a poorly learned embedding. The CLI warns about inputs absent from training
decks. `n_unseen_input_samples` counts LOO contexts containing at least one.
Input coverage includes the tower and any extra base features before random
masking. Old checkpoints without training coverage
retain their available classes and report this count as unavailable.

Model scoring, evaluation and live prediction suppress towers, padding,
revealed families and labels incompatible with the mode. LOO renormalizes
the remaining scores. Multi-label scores stay on their original sigmoid
scale. Only positive scores enter a shortlist. Equal scores sort by name.
The original local router still uses its own vocabulary and model pair.
Exact retrieval remains a separate empirical frequency estimator that pools
towers. A pool exported with `split --evo ignore` matches by base and returns
base names. Match its mode to the fallback checkpoint when comparing a
hybrid. A plain retrieval dataset defaults to exact matching.

| Report key | Meaning |
| --- | --- |
| `top1`, `top3`, `top5`, `n_samples` | Exhaustive last-card hits and number of last-card rows for either task |
| `ece` | Ten-bin top-prediction calibration error on those same rows, aggregated globally |
| `precision1_hH` | Fraction of contexts whose first guess belongs to the H hidden cards |
| `recall_hH` | Fraction of H hidden cards in the first H guesses, averaged over contexts |
| `mean_recall` | Unweighted mean of the seven recall values, used to rank full sweeps |
| `robust@kK` | Recall in the first five guesses given K **revealed** cards |

For H = 1, the full report reuses all eight LOO rows. For each of K = 1
through 6 reveals it samples three uniform subsets per deck with replacement
between draws. `n_contexts_per_reveal` counts those contexts at each K.
The sampler sorts by base name before applying random ranks. Each K has a
separate stream seeded by [0, K]. Even excluded rows consume draws. Pair
models on the same ordered partition. Reordering observations or removing
rows changes the masks. Averaging over all hidden cards gives the expected
hit for a uniformly selected hidden card without a second random draw.
For seven hidden cards the maximum possible top-five recall is 5/7.

Both tasks and `eval` include the partial report by default. Use `--last-only`
for faster LOO runs. See the [benchmark guide](evaluation_and_benchmarking.md)
for `by_reveal`, the exhaustive option and paired tests. Empty coverage yields unavailable metrics.
Check each H separately. A mask is a repeated measurement on a deck, so use
the observation or player as the resampling unit for uncertainty estimates.
Re-score old checkpoints under version 2 before comparing. Older result rows
are displayed as version 1. Masks, denominators, candidate filtering and
confidence have changed. The historical records and checkpoint files remain
unchanged.

## Local verification and cost

On the December 16 numeric-level replay `broad_20261216_levels.json.gz`
(mapping `674a698a818d`, 210 tokens), the default time split had 6,612
training and 944 validation observations. The embedded mapping covered all
of both partitions. The pinned mapping accepted 1,869 training and 251
validation rows in exact modes, or 6,501 and 925 in ignore mode. These counts
measure applying the pinned columns **after** numeric projection. Replaying
raw observations with legacy merging gives different coverage. Only 188
playing labels appeared in training. One-epoch smoke runs of both Torch tasks
scored all validation decks. These runs verified plumbing and do not estimate
a quality gain.

The following measurements cover the retired sparse encoder. They compare
`encode_sparse` at `df25b2b` with commit `c42baa1` on that training view.
All 52,896 target IDs and every sparse feature agreed in each mode. Numbers
below are median elapsed milliseconds over five warm calls on this PC,
with a separate peak allocation measurement using Python `tracemalloc`.
They exclude corpus loading, splitting and model work.

| Mode | Previous ms | Version 2 ms | Previous peak MiB | Version 2 peak MiB |
| --- | ---: | ---: | ---: | ---: |
| default | 131.5 | 6.2 | 17.37 | 4.44 |
| both | 162.5 | 14.1 | 21.47 | 7.02 |
| ignore | 142.5 | 6.6 | 17.37 | 4.44 |

Packed rows use the smallest unsigned dtype that also fits the padding ID.
The nine-ID array took 59,508 bytes here, down from 238,032. This excludes
lookup tables, coverage indices, shuffle order and working buffers. Use
`PackedDecks.batches` or `masked_batches` for large inputs.
Dense multi-label targets exist only on the training device for one batch.
`full_report` bounds model inputs and scores to batches. Compatibility APIs
`encode_sequences` and `proba` still materialize their
requested results. At one million decks and 210 tokens the LOO probability
array alone takes about 6.26 GiB.

Run `python -m pytest tests/test_encoding.py` for the protocol checks,
including all 254 nonempty proper subsets, then `python -m pytest` for the
offline suite. See [research ideas](task_formulation_and_encoding_ideas.md)
for experiments outside this contract.
