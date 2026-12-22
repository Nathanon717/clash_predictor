# Training infrastructure

## Are we getting the most out of each architecture?

The short multilabel runs left substantial performance on the table for
both models. At batch 1,024 on the frozen broad replay, a default multilabel
epoch gives **7 optimizer steps**. LOO gives **52**. Comparing them at 30
epochs led to the opposite ordering on mean recall from comparing them at
roughly equal numbers of updates. Even after 1,680 updates both multilabel
models usually selected a checkpoint near the end. We have no evidence
that either has reached its ceiling.

Start with the inexpensive sum MLP, measure the learning curve and give
each architecture its own learning-rate search. Match the budget to the
question. Count updates for optimization, contexts for supervision and
wall time for operational cost. Include any embedding pretraining. Keep
the split, vocabulary, observation weighting, validation protocol and
seeds fixed. The [historical notebook](research.md) found useful frozen
embeddings and mixed results for attention, but the objectives, amounts
of supervision and validation procedures varied. Neither that history
nor the checks below settle an architecture ranking.

## Local validation checks

On December 16, 2026, 42 fits used the time partition in
`benchmarks/broad_20261216_levels.json` with its embedded 210-token mapping,
6,612 training decks and 944 validation decks. All fit and scored. The
scores below average seeds 42, 43 and 44. Each model restored its minimum
validation loss. We used the ordinary sampled `full_report` protocol on
validation, including exhaustive last-card scoring. The manifest's full
254-mask benchmark and the test partition were **not** used to tune.

Both architectures used FP32 CUDA, width 64, dropout 0.2, constant Adam at
0.001, no weight decay or clipping, batch 1,024 and default evolution mode.
The MLP used widths 512 and 256. The Transformer used three layers, four
heads and feedforward width 256. Multilabel used uniform hidden counts,
mask seed 0 and no pretraining. The 30-epoch runs had patience 6. The
240-epoch control had patience 48 to allow the same number of passes
without significant improvement. Counts include updates after the best epoch.

| Objective and budget | Updates | MLP mean recall | Transformer mean recall | MLP last-card top-1 | Transformer last-card top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LOO, 30 epochs maximum | 1,456–1,508 MLP, 1,560 Transformer | 0.2611 | 0.2439 | 0.3731 | 0.3640 |
| Multilabel, 1 mask × 30 epochs | 210 | 0.1869 | 0.1367 | 0.1103 | 0.0494 |
| Multilabel, 8 masks × 30 epochs | 1,680 | 0.3274 | 0.2896 | 0.3175 | 0.2554 |
| Multilabel, 1 mask × 240 epochs | 1,680 | 0.3263 | 0.2910 | 0.3166 | 0.2605 |

The longer one-mask control gives similar recall with eight times as many
validation passes. More masks per epoch are convenient for amortizing
validation. They change mask draws, checkpoint frequency and patience in
updates. This comparison provides little evidence of a benefit from
grouping the passes itself. LOO retained higher last-card accuracy. All
three seeds in each eight-mask run picked epoch 30. These are development
results on one modest, time-local population. For a final claim use
[paired comparisons](evaluation_and_benchmarking.md) and an untouched fold.

**Optimizer check.** The Python Transformer defaults for learning rate and
dropout (0.0003 and 0.1) gave 0.2437 LOO and 0.1150 single-pass multilabel
mean recall at 30 epochs. A second recipe used each Python trainer's
learning rate and dropout, AdamW, decay 0.01, gradient clipping at 1,
one epoch of linear warmup and cosine decay. At the same epoch cap the
MLP scored 0.2699 and 0.1573 respectively, the Transformer 0.2381 and
0.0338. Decaying over only 210 updates was particularly unpromising.
Several settings changed together. These checks do not isolate optimizer
effects or justify silently replacing the CLI defaults.

## Running a comparison

```sh
python exp.py sweep --dataset broad_20261216_levels.json.gz --vocab dataset --task multilabel --backend torch --masks-per-deck 1,8 --max-iter 30 --seed 42,43,44 --save "mlp-{index}.pt"
python exp.py sweep --dataset broad_20261216_levels.json.gz --vocab dataset --task multilabel --backend transformer --masks-per-deck 1,8 --max-iter 30 --seed 42,43,44 --save "tf-{index}.pt"
python exp.py list --evaluated validation --stale-ok
```

For the longer control set `--masks-per-deck 1 --max-iter 240 --patience 48`.
For LOO use `--task loo` and omit the mask count. Choose new output names
for each sweep. Replace the dataset with a local prepared file if needed.
The six runs per command use the Cartesian product. Learning rate, batch,
dropout, optimizer, weight decay, schedule and warmup steps also accept
comma lists. Change one factor at a time when attributing an effect.
Repeated seeds under one benchmark label must share the training policy.

**Fold change.** Both `run` and `sweep` now score validation by default.
The previous single-run behavior is available with `run --evaluate test`.
Standalone `eval` still defaults to test. Use `eval --partition validation`
during development. Selection inside the fit always uses validation.
Repeatedly choosing settings on validation makes that score optimistic.

### Optimization and memory

- Both CLI backends retain Adam, LR 0.001, dropout 0.2, batch 1,024,
  60 epochs maximum and patience 6. The [Python trainers](model_implementations.md)
  retain their historical defaults. Set all shared controls explicitly
  across interfaces. The linear MLP has no dropout layer.
- `--optimizer adam` uses coupled L2 when `--weight-decay` is positive.
  `adamw` decouples weight decay. Both default to zero decay and use
  PyTorch betas (0.9, 0.999) and epsilon 1e-8. Decay applies to trainable
  matrices, including embeddings. Biases, normalization vectors and
  frozen parameters are excluded. CUDA uses fused optimizer updates.
- `--warmup-steps W` increases LR linearly from peak/W to peak over W
  updates. Zero disables warmup. `--schedule constant` then holds peak.
  `cosine` reaches 1% at the last planned update if there is room to
  decay. A single update uses peak. Early stopping can truncate the curve.
  Each stage starts its own schedule and W must fit within each stage.
- LOO shuffles all eight siblings of every usable training deck globally.
  Each multilabel pass visits every deck once in shuffled order and samples
  a fresh subset. `--masks-per-deck M` runs M independent passes with
  replacement across passes. Each pass includes its short last batch.
  For N usable decks, LOO takes ceil(8N/batch) steps and multilabel takes
  M × ceil(N/batch). First-pass masks retain the original stream.
- `--micro-batch` limits the forward and backward slice within one
  optimizer batch. Gradients are weighted by actual example count.
  `--clip-grad` limits the combined global L2 norm once per update.
  Slicing can change dropout draws and rounding. `--val-batch` separately
  caps validation forwards, default 4,096. Lower this if validation
  exhausts memory. Rows stay packed on the host. The trainer caches
  small fixed validation inputs on the selected device with a 32 MiB
  tensor-data budget and streams larger panels. Targets and candidate
  masks expand within a batch. There is no worker pool to duplicate the corpus.
- `--precision bf16` uses native CUDA bfloat16 compute on Ampere+ GPUs
  for training forwards/backwards. `--precision fp8` (Ada/Hopper sm_89+
  GPUs) additionally runs delayed-scale FP8 `e4m3fn` Tensor Core GEMMs
  (`torch._scaled_mm`, forward and input gradient) on 16-aligned hidden
  layers in the fast CUDA MLP trainer, falling back to BF16 elsewhere.
  Master parameters, loss computation, validation and saved weights remain
  FP32. Epoch totals use double precision.
- Non-deterministic CUDA multilabel `SumMLP` fits without `--micro-batch`
  automatically use the GPU-resident fast path (`fast_mlp.py`): packed rows
  stay on GPU, subset masks come from a precomputed exact 1,960-row lookup
  table, embedding lookup uses a multi-hot GEMM, logits stay in compact
  output space with fused BCE and in-place ReLU+Dropout backward, and full
  batches replay via chunked CUDA Graphs. Recovery `.train` files stay
  format-identical by syncing master weights and optimizer moments at epoch
  boundaries. CPU and deterministic fits retain the exact NumPy stream with
  cached canonical card order.

### Loss, selection and diagnostics

The [task contract](task_formulation_and_encoding.md) is unchanged.
LOO uses cross entropy over legal candidates. Multilabel uses signed
softplus for positive and negative BCE terms, averaged over legal labels
per context before averaging contexts. Each hidden positive counts once.
A tower, padding or an already revealed base family contributes no loss.
The validation loss includes vocabulary-known positives absent from
training. Predictions exclude unsupported outputs. Reweighting positives
would change the meaning of inclusion scores. Hidden-count weights instead
control how often the trainer presents each task difficulty.

`--monitor val_loss` minimizes exhaustive LOO loss or fixed multilabel
loss with one context per usable deck at each hidden count. Use
`--monitor mean_recall` to maximize sampled Mean Recall@H for either task.
It uses the same three masks at each of one through six reveals and all
eight last-card contexts as the regular report, including skipped-row
alignment, alphabetical ties and positive scores only. Each hidden count
has equal weight. In this mode multilabel loss is measured on the larger
panel, also balanced across counts. LOO loss always uses last-card contexts
only. A GPU monitor can differ slightly from CPU replay because of rounding.

`--min-delta` (default 0.00001) controls the absolute improvement needed
to reset patience. Epochs ending within warmup do not spend patience.
Every strict improvement of the monitor saves the best weights, even
below that threshold. Ties keep the earlier epoch. In two-stage MLP fits,
pretraining always selects on LOO validation loss. The main monitor
selects the frozen-table model.

Inspect `history` in the run log or checkpoint sidecar. It includes
context-weighted training loss during updates, validation loss and
precision at one, first and last learning rates, largest pre-clip gradient
norm, cumulative steps, training examples per second, training and
validation seconds. Recall selection adds mean recall and a curve ordered
from one to seven **hidden** cards. Nonfinite losses or gradient norms
fail the epoch before publication. Compare trajectories within the same
objective and mask distribution. Training loss includes dropout and
moving weights, so it is only a rough overfitting diagnostic.

`best_epoch` and `best_score` describe the selected model.
`best_val_loss` is the minimum ever observed and `selected_val_loss` is
the loss at the selected epoch. Add the separate `pretraining` history
for transfer costs. Stage `train_time_s` sums recorded training and validation
times across resumes. The experiment record's `train_time_s` measures this
invocation's fit, including setup and recovery writes. CUDA experiments
record peak allocated tensor bytes for this invocation, excluding final
scoring. This differs from device-wide usage or reserved allocator memory.

### Recovery and replay

```sh
python exp.py run --dataset replay.json.gz --vocab dataset --task multilabel --pretrain-epochs 30 --masks-per-deck 4 --deterministic --state frozen.train --save frozen.pt
python exp.py run --dataset replay.json.gz --vocab dataset --task multilabel --pretrain-epochs 30 --masks-per-deck 4 --deterministic --resume frozen.train --save frozen.pt
```

Use the second command after interruption. Both paths are relative to
`models/` unless absolute. `--state` creates a new file for a single run.
Keep one writer per file. Every completed epoch atomically replaces the
previous state with current and best weights, optimizer moments, stage,
history, patience and RNG state. A partial epoch is replayed. Before
the first completed epoch, restart from scratch. Recovery works during
either stage and at the transfer boundary. Reopening an already finished
fit repeats no updates but can export and score again, appending a new
result. The portable `.pt` remains an inference artifact. Only load trusted files.

Repeat the same training options, including the original epoch horizon.
The state checks the ordered source rows and fold indices, mapping, task,
architecture, settings and recorded runtime. Inspect its `config` with
`torch.load(path, map_location="cpu", weights_only=True)`. Keep the code
revision with the run. The state cannot detect every library or driver change.
Old inference checkpoints and result records need no conversion.

`--seed` controls network initialization, dropout and LOO shuffle.
`--mask-seed` independently controls multilabel sampling and order.
`--split-seed` fixes the runner partition. Supply explicit validation
records to the Python API for seed comparisons, as its convenience split
uses the model seed. The pretraining seed is the main seed plus one modulo
2^64. Training restores the caller's PyTorch RNG and deterministic mode.
`--deterministic` requires deterministic algorithms and sets
`CUBLAS_WORKSPACE_CONFIG=:4096:8` during CUDA fitting if unset. Use a fresh
process or set this before initializing CUDA. Unsupported operations may
raise. Cross-device and cross-version bit identity is not promised.

```python
from clash_predictor.models import TrainingOptions, train_transformer

policy = TrainingOptions(optimizer="adamw", weight_decay=0.01, clip_grad=1.0,
                         masks_per_deck=4, monitor="mean_recall", micro_batch=256)
model = train_transformer(train, validation_decks=validation, vocabulary=vocabulary,
                          task="multilabel", training=policy, state_path="local.train")
```

Python state paths are used directly. Pass `resume=True` to continue.

## Throughput and verification

On the same replay and CLI shapes above, an RTX 4070 SUPER with PyTorch
2.6.0+cu124 ran ten epochs per configuration with one mask per multilabel
deck. Each timing range spans two medians of synchronized epoch intervals
2 through 10, with the configuration order reversed on repetition. Includes
batch generation and validation, excludes startup, disk state and final
scoring. The baseline uses the training loop from `eae2b13`. Memory is the
peak allocated tensor MiB across the fit. Timings vary with other workloads.

| Fit | Baseline ms | FP32 ms | BF16 ms | Peak MiB baseline / FP32 / BF16 |
| --- | ---: | ---: | ---: | ---: |
| MLP LOO | 69–77 | 69–80 | 78–86 | 72 / 45 / 45 |
| MLP multilabel | 19–20 | 16–17 | 17–18 | 34 / 32 / 30 |
| Transformer LOO | 314–315 | 322–323 | 320–361 | 211 / 191 / 149 |
| Transformer multilabel | 54–59 | 52–53 | 57–62 | 192 / 191 / 149 |

The new loop collects gradient norms and training loss every update.
Transformer LOO took about 2–3% longer here. BF16 saved Transformer memory
without a consistent speed gain. Moving LOO expansion onto this GPU did
not give a clear benefit in local trials, so the shared host representation
remains. Recheck on larger networks before extrapolating.

Run `python -m pytest` for the offline suite. Training tests cover numerical
loss behavior, unequal slices, validation parity, stopping, optimizer state,
two-stage interruptions, atomic failures and CUDA autocast where available.
Separate deterministic CUDA interruption checks on this machine reproduced
uninterrupted weights for both models and tasks.
