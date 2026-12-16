# Inference and hybrid prediction

The question is which hidden cards to put on a shortlist. Under the
[completion task](task_formulation_and_encoding.md), sorting by marginal
inclusion probability maximizes expected hits at a fixed budget. It does
not estimate play order, cycle, or the probability of a complete build.
Use the first H guesses for comparison with recall@H, where H is eight
minus the number of reveals. The CLI keeps its historical default of eight
suggestions so a caller can inspect alternatives.

## One query or many

```sh
python exp.py predict --seen Knight Zap --tower "Tower Princess" --dataset train.gz --model partial.pt --last-card-model last.pt --json
python exp.py predict --seen Knight Zap --dataset train.gz --model none --details
```

Use a training-only pool for research. The second example works without
a known tower because it pools towers. A miss without a tower abstains.
Exact tower retrieval and every neural model require a tower. A supplied
unknown name never means missing. Supply one to seven distinct base
identities, using the vocabulary's exact spellings. A base name in exact
mode asserts the base token. If variants are unknown, use an ignore-mode
pool and model. Zero reveals, eight reveals, duplicate families, blank
names and a nonpositive result limit are errors.

```python
from clash_predictor.prediction import Predictor, RetrievalIndex

index = RetrievalIndex.from_dataset("train.gz")
router = Predictor(index, model="partial.pt", last_card_model="last.pt")
result = router.predict(["Knight", "Zap"], "Tower Princess", top=6)
print(result.source, result.score_kind, result.matches, result.scores)
results = router.predict_many([
    {"cards": ["Zap"]},
    {"cards": ["Zap", "Knight"], "tower_troop": "Tower Princess"},
])
```

The Python default has no fallback. Pass a checkpoint path, a loaded
DeckModel, or `"historical"`. Omit the index for neural scoring alone.
Use `exact_tower=True` to restrict matches. The optional last-card override
applies only to misses at seven reveals. The string `"none"` disables that
route. A shared `snapshot=` (CLI `--vocab`) can supply a legacy mapping.
Load models separately if they require different snapshots. Rebuild the
predictor to pick up changed files. Use one instance per worker because
the index and model caches are mutable.

The CLI streams one query. For repeated queries the index pays the cost
of validating and packing the pool once. A predictor loads each selected
path lazily, groups misses by network, scores up to 4,096 at once and
returns immutable results in input order. Invalid requests raise instead
of dropping rows. Chunk unbounded streams at the caller. Existing
`prediction.retrieval.predict` returns the original source and list of
pairs. Use `model.score_partial` for dense, vocabulary-aligned arrays.

## Read the result

The CLI's `--json` object mirrors Prediction. Scores are ordered name/value
pairs. `candidates` counts all positive legal outputs before truncation.
`matches` counts supporting observations, zero for a search miss and null
when no search ran. Check `notices` for unsupported retrieval inputs,
missing training coverage and changes between base and exact targets.
`tower_policy` describes retrieval. `task`, `vocab_hash` and `evo_mode`
describe the source of the scores. The hash identifies token order only.
Keep checkpoint and dataset digests separately for reproducibility.

| score_kind | Interpretation |
| --- | --- |
| frequency | Fraction of matching observations containing the card. Full-deck pool scores sum to H before truncation. One vote can give 100%. |
| inclusion | Sigmoid estimate for each missing card. The total can differ from H. |
| last_card | Softmax over legal, supported outputs for a single hidden card. |
| ranking | Relative weights only. Used for short LOO contexts, hidden counts excluded by training weights or inputs recorded as unseen. |
| none | No positive suggestions. |

Never renormalize the displayed slice. Percent formatting does not imply
calibration. Sort descending, break exact ties by token name and omit zeros.
Revealed families, towers, padding, disallowed variants and known unsupported
model targets cannot win. Two variants of an *unrevealed* family can be
alternative guesses. Older artifacts without training IDs cannot establish
target or input coverage. An unsupported retrieval query may still be valid
for a checkpoint with its own mapping. Errors in the chosen model propagate.

## Evidence and limits

[Experiment 10](research.md) found 43.15% last-card top-1 for the hybrid
and 17.57% for its neural model on retrieval misses. Overall neural
accuracy exaggerated fallback performance. [Recent retrieval checks](retrieval.md)
also found that recurrence and coverage vary substantially by population.
Keep exact retrieval first, even at support one, as a reproducible baseline.
The results do not establish that it wins for every support or reveal count.

The CLI defaults to the two hash-checked historical networks, multilabel at
one through six reveals and LOO at seven. Their raw state dictionaries lack
modern split provenance. The adapter verifies the original vocabulary and
weights and restores the missing CE padding row. Use a self-describing
checkpoint for new work. Loading arbitrary historical weights with today's
token order would invalidate the scores.

Use the [frozen benchmark](evaluation_and_benchmarking.md) for paired
validation. Its hybrid uses one checkpoint and pooled retrieval. A two-model
route requires selecting the corresponding per-reveal rows and recomputing
paired uncertainty for that policy. Check support, answer rate, top-card
reliability and inclusion Brier separately by route and reveal count. Fit
any calibrator on disjoint validation predictions for the route where it
will run. No calibrator is fitted or applied by this API.

A local CPU timing check used one OpenMP thread, the historical pair,
Knight and Zap with Tower Princess, no pool and eight suggestions. After
warm-up, the median of five runs of 20 calls was about 0.25 ms for one
query and 1.65 ms for 128 identical queries in one batch. These timings
exclude startup, file loading and index construction. Measure real traffic
and tail latency separately.

See [future studies](inference_and_hybrid_prediction_ideas.md).
