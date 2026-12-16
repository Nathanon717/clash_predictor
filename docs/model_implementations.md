# Model implementations

## Which model should I start with?

Use the sum-pooling MLP as the inexpensive control. Fit the task that matches
the question. Last-card prediction uses `loo`. Ranking the remaining cards
at every reveal count uses `multilabel`. Both consume an unordered set plus
one known tower. For serious comparisons use the [frozen benchmark](evaluation_and_benchmarking.md),
check coverage and inspect every reveal count. The logs contain no play order.

The [historical notebook](research.md) found a strong frozen-embedding
baseline in runs 15 to 17. Run 19 evaluated one attention pooling layer over
fixed embeddings. That leaves open the value of end-to-end attention. Run 20
also changed the training signal and amount of supervision between probes.
It cannot establish an optimal embedding width. The old validation leakage,
different samples and different variant mappings prevent a model ranking
from those runs alone. Retiring the scikit-learn implementation simplifies
the experiment contract. Its historical scores do not prove dominance on
new holdouts.

## Running the existing models

Use the same prepared corpus, vocabulary and partition flags across commands.
These examples score validation, now the default for `run`.
Use `sweep` for multiple values and unique checkpoint names.

```sh
python exp.py run --dataset replay.json.gz --vocab dataset --evaluate validation --backend torch --task loo --embed 64 --hidden 256,128 --save last.pt
python exp.py run --dataset replay.json.gz --vocab dataset --evaluate validation --backend torch --task multilabel --embed 64 --hidden 256,128 --save partial.pt
python exp.py run --dataset replay.json.gz --vocab dataset --evaluate validation --backend torch --task multilabel --embed 64 --hidden 256,128 --pretrain-epochs 60 --hidden-weights 4,3,2,1,1,1,1 --save frozen.pt
python exp.py run --dataset replay.json.gz --vocab dataset --evaluate validation --backend transformer --task multilabel --embed 64 --heads 4 --layers 3 --dim-ff 256 --save attention.pt
```

For a controlled transfer comparison use the same hidden weights in both
multilabel runs. The third example includes the notebook's weighting for
one through seven **hidden** cards. Omit that option for uniform sampling.

- `torch` sums embeddings including the tower and all extra features in
  `--evo both`. Hidden layers use Linear, ReLU and dropout. `--hidden linear`
  gives a single linear readout over the sum. With trainable embeddings this
  still learns a factorized mapping. Dropout applies only to hidden layers.
- `transformer` uses pre-normalization, GELU, residuals, no positional
  encoding, a learned CLS token and a final LayerNorm before the readout.
  The embedding width must be at least two and divisible by the number of
  heads. Feedforward width defaults to four times the embedding width.
- The CLI defaults to width 64, MLP widths 512 and 256, or four attention
  heads and three layers. The two Python trainers retain their own historical
  defaults. Set parameters explicitly when moving between interfaces.
  `--device cpu` or `--device cuda` selects the training device. Returned
  models are in CPU evaluation mode. The checkpoint loader accepts `device=`.
- `--pretrain-epochs N` on a multilabel MLP trains a separate last-card MLP
  for up to N epochs using the exact same training and validation rows,
  architecture, learning rate, batch size and patience. Its seed is the main
  seed plus one modulo 2^64. Only the best embedding table transfers. A fresh
  head and optimizer train with the table frozen. The old local 200k model
  never enters this path. This reproduces the method on a verifiable split,
  with different data and supervision from the archived runs.

```python
from clash_predictor.models import load_model

model = load_model("models/partial.pt")
scores = model.score_partial([{"cards": ["Knight", "Zap"], "tower_troop": "Tower Princess"}])
by_name = dict(zip(model.vocabulary.tokens, scores[0]))
```

`score_partial` validates names, roles and distinct bases. `score_contexts`
is for batches of already encoded integer IDs with the correct mode, tower,
extras and optional padding. `proba` still materializes all eight last-card
rows per complete deck. For large evaluations use `full_report` or
`benchmark`. All scores have one column per saved token. Only positive
scores can enter a shortlist.

## What the audit changed

**Set semantics and capacity.** Sum pooling preserves evidence from each
reveal and has no ordering signal. CPU uses a gather and sum with a zero
padding row. CUDA fuses these operations with embedding bag. Padding receives
no gradient and the loader resets the row. The Transformer masks padding at
every layer. Its old encoder cloned an initialized layer, giving every depth
the same initial weights, though gradients could diverge. New layers are
initialized independently. CLS already has its own token. The two learned
type offsets could each be absorbed into the corresponding token embeddings
and are gone in new fits. At the final layer only CLS needs a query, residual
update and feedforward output. All tokens still supply keys and values.
Tests compare this calculation and its gradients to a full final layer with
dropout off. Training dropout draws can differ from the old implementation.

**Column mapping.** Towers have embeddings and no trainable output rows.
Variants permanently excluded by the projection or ignore mode consume
neither embeddings nor readout rows. The internal order follows saved token
order with excluded rows removed. The public IDs remain unchanged, including
padding at vocabulary size and CLS one higher. Layout buffers are regenerated
from the mapping on load. Use the model interface for scores. Indexing the
raw parameter matrices by public ID can give the wrong row.

**Loss and prediction.** Single-label training uses masked cross entropy.
Multilabel training uses softplus of the negative logit for positives and
of the logit for negatives. This avoids subtraction cancellation for
confident negatives. Masked terms become zero before reduction. Average
over legal labels per row and then over rows. Validation uses the same loss
and includes vocabulary-known targets unseen in training. Inference and
the diagnostic precision exclude those targets. Removing them from the
loss would make a validation-only positive impossible under cross entropy.
See the [task contract](task_formulation_and_encoding.md) for all exclusions.
Softmax scores sum to one. For fewer than seven reveals they serve only as
ranking weights. Sigmoid scores estimate individual inclusion, with no
constraint that the sum equals the number hidden.

**Stopping and accounting.** By default each stage restores the lowest finite validation
loss. See [training](training_infrastructure.md) for optional recall selection,
additional masks, diagnostics and resumable state.
The default 0.00001 improvement threshold controls patience only. Previously a
smaller improvement could be discarded. Loss and precision aggregate by
context across uneven batches on the training device. The checkpoint and
result include `best_epoch`, `best_val_loss`, epochs actually run, examples
per epoch, optimizer steps, device, PyTorch version, total parameters and
parameters with gradients enabled. Parameter counts include the fixed
padding row in the embedding tensor. For transfer, the main counts describe
the multilabel stage. Add the separate `pretraining` counts when budgeting
work. The experiment log's elapsed fit time includes both stages. A checkpoint's
stage times cover the corresponding training loops. A fixed seed does not
guarantee bitwise equality across devices or PyTorch builds.

## Checkpoints and migration

Model version 2 is independent of task and evaluation versions. A `.pt`
contains CPU float32 weights, JSON-compatible metadata and a SHA-256 digest
of the metadata. The digest catches accidental changes even to settings such
as head count that leave tensor shapes unchanged. It does not authenticate
the file. Load trusted research artifacts only. Loading uses PyTorch's
weights-only reader, verifies vocabulary, architecture, support, finite
weights and strict state keys, and preserves the initialization RNG. The
weights and optional human-readable sidecar are each replaced atomically.
Only the embedded metadata controls loading. These are inference snapshots
without optimizer or sampler state.

- Unversioned PyTorch checkpoints retain the original full-width layers
  and Transformer type offsets. Hash-only vocabularies still need a matching
  snapshot. Re-evaluate old scores under the current protocol. The benchmark
  keeps model versions and pretraining configurations distinct across seeds.
- The local CLI router uses the original multi-label weights for one to six
  reveals and CE for seven. The raw weights carry no column names. The
  adapter checks the two known file digests and the ordered 164-token
  vocabulary hash `af95f77988d3`, adds CE's missing padding row and reuses
  the shared scorer. The two models are cached per process. Other raw
  archives lack verified provenance for this router. Use `--model PATH` on
  a fresh checkout. The routing threshold remains a historical convention.
- The old classifier, pickle loading, sparse feature helpers, `--alpha`
  and scikit-learn and joblib requirements are removed. SciPy supplies the
  benchmark's statistics. Archived logs and local files remain intact.

## Local verification

On December 16 the numeric-level replay `broad_20261216_levels.json.gz`
had 210 tokens and mapping `674a698a818d`. Two-epoch CUDA smoke fits of both
tasks on both architectures, plus a two-stage frozen MLP, trained on 6,612
rows. All five reloaded and scored all 254 nonempty proper reveal subsets of
each of 944 validation decks in the frozen benchmark. The largest absolute
CPU versus CUDA score difference on the first 256 last-card rows was below
0.000026. The two historical router examples preserved their original top
cards and probabilities. These checks cover implementation and compatibility.
No test holdout was used to choose a model.

The table reports median milliseconds for one `score_contexts` call on the
first 4,096 training LOO contexts, including candidate filtering and returning
NumPy scores. Each cell compares commit `b99e58a` with version 2. There were
five warmups then 31 alternating timed calls per implementation, using eight
CPU threads and an RTX 4070 SUPER with PyTorch 2.6.0+cu124. Networks used
random weights, width 64, MLP widths 512 and 256, or three Transformer layers,
four heads and feedforward width 256. Timings depend on batch size, hardware
and runtime load. They exclude encoding, training and ranking.

| Model and mode | Parameters before | Parameters now | CPU before | CPU now | CUDA before | CUDA now |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP default | 232,082 | 231,054 | 5.77 | 5.36 | 1.35 | 0.95 |
| MLP ignore | 232,082 | 204,732 | 4.41 | 4.25 | 1.33 | 0.90 |
| Transformer default | 177,426 | 177,038 | 32.68 | 27.01 | 5.87 | 5.63 |
| Transformer ignore | 177,426 | 166,460 | 33.39 | 27.11 | 5.54 | 5.34 |

Run `python -m pytest` for offline regression checks. See
[model research ideas](model_implementations_ideas.md) for open questions.
