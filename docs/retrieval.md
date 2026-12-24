# Exact retrieval

Given R distinct reveals, predict H = 8 − R hidden cards. Every eligible
training observation containing **all** reveals contributes one vote for each
unrevealed token. Divide by the number of matching observations. This estimates
inclusion under the training distribution, assuming uniformly revealed subsets.
Logs lack play order. These scores sum to H before truncation and need no
softmax. Rank positive scores by decreasing frequency, then token name.
Marginal rankings can include competing variants of an unseen card. They
answer individual card questions and do not guarantee a legal joint deck.

## What the index knows

- Order does not matter. In `default` and `both`, A, Evo A and Evo[2] A are
  distinct when the mapping supports them. Extra base inputs in `both` are
  neural features only. A plain name requests the plain token. `ignore`
  projects both sides and targets to base names. Projection cannot recover
  numeric levels from a merged catalogue. Repeating a base in any form
  invalidates a deck or query.
- Require eight distinct playing cards and a vocabulary-supported tower,
  even when pooling towers. Unknown hidden cards exclude the whole row.
  Known towers with no training rows still work in pooled mode.
  Exact tower retrieval abstains on a tower miss. Neither method scores towers.
- Deduplicate nonblank observation IDs before query filters. A changed card
  order is a replay. Conflicting raw cards or towers for a valid ID fail even
  if the conflict would disappear after projection. Missing IDs vote per row.
  Equal builds from different battles retain their frequency unless the
  training split explicitly reweights them.
- No matches means no scores. Live `predict` may then use its configured
  fallback, including for unsupported retrieval inputs. `--model none`
  distinguishes a supported miss from an unsupported input error.
  `--details` reports support before top-k truncation. No short lists are filled.

## Query a training pool

```sh
python exp.py split --dataset historical/200k_evo.json.gz --battle-type pathOfLegend --train-out train.gz --benchmark-out run.json
python exp.py predict --dataset train.gz --seen Knight Zap --tower "Tower Princess" --model none --details
```

Add `--exact-tower` to restrict the pool. Use `split --evo ignore` for base
identities. When exporting both files, the pool inherits the benchmark
vocabulary including any custom snapshot. Earlier exports retain their
original mapping. Regenerate those pools if the benchmark used an override.

For repeated queries keep the index alive in one process.

```python
from clash_predictor.prediction.index import RetrievalIndex

index = RetrievalIndex.from_dataset("train.gz")
support, scores = index.query(["Zap", "Knight"], "Tower Princess", exact_tower=True)
ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
```

The streaming `retrieve` in `prediction/retrieval.py` returns the same
(support, scores) pair for an iterable. The Python-only cards-only shorthand
accepts small examples without towers for pooled matching. Use complete rows
for research. Both file paths check declared counts and digests on consumption.
The low-level index constructor takes immutable, already replay-checked
`PackedDecks`. Packing alone drops IDs and cannot detect replays.

## Validation on 2026-12-16

Reproduce with the [frozen manifests](evaluation_and_benchmarking.md).
No checkpoints or test partitions were used.

```sh
python exp.py benchmark --dataset broad_20261216_levels.json.gz --manifest benchmarks/broad_20261216_levels.json --compare retrieval_tower retrieval --out broad.json
python exp.py benchmark --dataset historical/200k_evo.json.gz --manifest benchmarks/ranked_200k_evo.json --compare retrieval_tower retrieval --out ranked.json
```

Mean recall gives equal weight to R = 1 through 7. A miss scores zero.
The candidate ceiling counts every hidden token present in any match as a hit.
It measures the best possible reordering of the existing positive candidates
with perfect knowledge of the answers. It is an oracle diagnostic only.

| Validation | Towers | Mean recall | Candidate ceiling | Last-card coverage | Correct when answered | Last-card overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| December broad | pooled | 26.63% | 47.41% | 23.83% | 92.28% | 21.99% |
| December broad | exact | 26.48% | 45.82% | 23.73% | 92.30% | 21.90% |
| March Ranked | pooled | 56.56% | 84.96% | 73.69% | 88.66% | 65.33% |
| March Ranked | exact | 57.06% | 84.25% | 73.33% | 88.86% | 65.17% |

Exact tower minus pooled mean recall was −0.16 percentage points on 944
December battles (paired owner-clustered 95% interval −0.30 to −0.02)
and +0.50 on 17,659 March battles (+0.38 to +0.61). The March gain came
mainly at one to three reveals. Keep pooling as the compatible default.
These exploratory intervals condition on the training pool. The windows,
populations, variant projections and masks differ between manifests.

Recurrence dominates. Pooled mean recall on seen versus new base sets was
74.54% versus 10.03% in December and 71.19% versus 15.03% in March.
At seven reveals a new base set cannot yield the correct last card through
exact retrieval. Even an oracle reranker reaches only 22.67% overall in
December and 71.26% in March at that stage. With one reveal the respective
ceilings are 98.85% and 99.99%, leaving substantial ranking uncertainty.

[Notebook experiments 9 and 10](research.md) measured earlier last-card
systems. A match can support multiple completions. A single matching row
always assigns its top suggestion 100%, yet only 245 of 289 such December
last-card queries were correct. Inspect `by_support` alongside calibration
and coverage. Each nonempty bucket reports context count, recall@H, top-1
hit rate and mean top score. Misses have null confidence. Large counts can
also reflect repeated players and do not imply independent evidence.

## Leakage and scale

Benchmark replay verifies the manifest, collapses observation IDs before
splitting, checks disjoint source rows and indexes only selected training
rows. All masks from a held-out battle stay together. The benchmark never
reads an arbitrary prediction pool. Live lookup cannot detect a held-out
row supplied as training data. Missing IDs preclude replay guarantees.
Use time splits for future play, player splits for unseen owners and deck
splits for novel base sets. Inspect recurrence and coverage before comparing
results. Select policies on validation and compare them on a [fresh test](fresh_test.md).

One-off file queries stream through a temporary SQLite ID ledger. Allow
temporary disk proportional to distinct IDs. Repeated queries use 32-bit
row postings for eight cards, a packed membership bitmap and nine compact
token IDs per row. With N observations, V tokens and b bytes per ID, main
array storage is (32 + 9b)N + V ceil(N/8) bytes. Pair and result caches
each budget up to 16 MiB of array payload. Python objects, loading buffers,
corpus metadata and benchmark outputs are additional. The index searches
rarest first, builds bitmaps in 8,192-row blocks and counts in blocks of
65,536 matches. Common single reveals can still touch most of the pool.

A local synthetic check with one million rows and 180 tokens used 60.56 MiB
for those main arrays. With NumPy seed 42, eight uniformly sampled distinct
base cards per row and a fixed tower, index construction took 0.42 s.
A pooled batch of 2,048 four-card contexts from the first rows took 0.75 s
cold and 0.002 s repeated. These single-run timings exclude file I/O,
packing, ranking and report generation. Real latency depends on the query mix.

See [research ideas](retrieval_ideas.md) for experiments beyond this baseline.
