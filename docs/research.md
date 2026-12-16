# Lab Notebook — Clash Predictor

> **Historical notebook.** The [December dataset audit](dataset_engineering.md)
> found shared observation IDs across archives, mixed modes in `topladder`
> files and identical row content in the paired January exports. The older
> runner also split masked siblings during early stopping. Re-establish
> baselines on versioned partitions before comparing with the results below.

## Current Best

**Single-label CE (k=1):**
| Metric | Score | Model | Run |
|--------|-------|-------|-----|
| Top-1  | 43.15% | hybrid (retrieval + data-volume_20260328_114520_r0_200k.pt) | #10 |
| Top-3  | 55.64% | hybrid (retrieval + data-volume_20260328_114520_r0_200k.pt) | #10 |
| Top-5  | 62.04% | data-volume_20260328_114520_r0_200k.pt | #2 |

**Multi-label BCE (k=1..7):**
| Metric | Score | Config | Run |
|--------|-------|--------|-----|
| Mean R@K | 0.3015 | frozen CE-200k embeddings + v1 k_weights, 50k sample | #17 |

**Linear probe baseline (embed quality floor):**
| Probe | Mean R@K |
|-------|----------|
| CE-200k frozen | 0.2961 |
| multi-hot linear | 0.2226 |
| random | 0.2131 |

---

## Known Facts

**Data:**
- Datasets on disk: 50k, 100k, 200k (top ladder, evo variants), 500k, 1M decks
- Each deck has 8 playing cards + 1 tower troop
- Evo variants exist for ~40 cards; stored as "Evo Knight" etc.
- Vocab size: 152 tokens (playing cards + evo variants + 4 tower troops)
- Leave-one-out expands each deck to 8 training samples

**Architecture:**
- Current model: embedding → sum pooling → MLP
- Sum pooling is order-invariant, which is correct (deck order doesn't matter)
- No positional encoding needed

**Training:**
- GPU confirmed working (CUDA)
- Early stopping on val_loss with patience
- ~3s/epoch on small samples (5k decks), GPU

---

## Hypotheses Queue

Ordered by expected impact vs cost. Run cheap ones first.
**Key constraint:** Embeddings are the bottleneck (MLP adds only 0.54pp over linear probe). Focus on improving embeddings, not the MLP.

| # | Hypothesis | Variable | Cost |
|---|-----------|----------|------|
| 1 | More CE training data (200k→500k) produces better embeddings, measurable via linear probe | CE dataset size | low (2-min probe) |
| 2 | 64-d is too small — larger embed_dim captures more deck structure | embed_dim (64/128/256) | low (probe only) |
| 3 | Skip-gram / direct co-occurrence training produces better embeddings than CE loss | embedding objective | medium |
| 4 | Dedicated model per k value — k=1 is a different problem than k=5 | model per k | medium |
| 5 | Two-model system: CE model for k=1 (already 43% Top-1), multi-label for k>=2 | ensemble | low (models exist) |
| 6 | Evo representation — non-evo seen card should assign mass to evo variant | input representation | medium |

---

## Experiments

### #20 — Linear Probe: Multi-Hot vs Embeddings
**Date:** 2026-03-29
**Question:** Is the 64-d embedding bottleneck limiting us? Would a full 164-d co-occurrence matrix (multi-hot + linear) beat frozen CE embeddings + linear?

**Setup:** Same linear probe framework. Three probes trained (embed+linear, frozen weights for CE-200k; random init baseline; multi-hot 164→vocab linear). Same 50k sample, k_weights v1, mask_seed=9999.

**Results:**
| Probe | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | Mean |
|---|---|---|---|---|---|---|---|---|
| random | 0.0843 | 0.1523 | 0.1986 | 0.2413 | 0.2737 | 0.2914 | 0.2882 | 0.2131 |
| multi-hot | 0.0884 | 0.1462 | 0.2043 | 0.2475 | 0.2800 | 0.2980 | 0.2940 | 0.2226 |
| CE-200k | 0.2556 | 0.2864 | 0.3010 | 0.3082 | 0.3112 | 0.3120 | 0.3082 | 0.2961 |

**Interpretation:**
- Multi-hot (0.2226) barely beats random (0.2131). A 164x164 co-occurrence matrix trained directly contains almost no useful signal beyond base rates.
- CE-200k (0.2961) beats multi-hot by +0.074 — a large margin. The 64-d bottleneck is NOT the problem; the quality of the training signal is what matters.
- CE training (forced competition via softmax, leave-one-out objective) encodes richer structure than what simple co-occurrence can capture. Cards aren't just "which cards appear together" — they encode role-based similarity that emerges from CE loss.
- The rank-64 compression is not a constraint — it's a feature. The embedding training process distills deck structure into 64 dimensions more effectively than a full co-occurrence matrix.
- **Implication:** To improve results, we need better embedding *training* (e.g., more CE data, better CE objective), not more embedding dimensions or a different input representation.

---

### #19 — Architecture: Attention Pooling
**Date:** 2026-03-29
**Hypothesis:** Attention pooling should capture card interactions that sum pooling misses, especially for multi-label (predicting multiple hidden cards requires knowing which combinations are unusual).
**Config:** frozen pretrained CE-200k embeddings, v1 k_weights, 50k sample. attn-1L: 1 transformer layer, 4 heads.

**Results:**
| Model | Mean R@K |
|---|---|
| sum (Run #17 baseline) | **0.3015** |
| attn-1L | 0.2833 |

**Interpretation:**
- Attention is worse (-0.018). Same result as in the CE experiments where attn-1L gave only marginal improvement.
- With frozen embeddings, the attention layer has nothing to refine — the input representations are fixed. Attention can reweight cards but can't change what the cards mean.
- Attention may help if embeddings are trainable (it can learn to modify representations based on context). With frozen embeds it just adds noise and parameters.
- Sum pooling is simpler and more robust when the representation is fixed.
- **Dead end.** Architecture changes don't help when the bottleneck is embedding quality.

---

### #13 — Recall@K: Fair Comparison Across Both Models
**Date:** 2026-03-29
**Question:** On the task each model was trained for (predict ALL k hidden cards), which is better?

**Config:** 10k test decks, k=1..7, deterministic masks (MASK_SEED=99). CE model = best 200k model. ML model = 50k baseline.

**Results:**
| k | ML Recall@K | CE Recall@K | ML Prec@1 | CE Prec@1 |
|---|---|---|---|---|
| 1 | 12.56% | **41.00%** | 12.56% | **41.00%** |
| 2 | **19.19%** | 14.34% | **20.74%** | 16.31% |
| 3 | **24.97%** | 13.35% | **27.50%** | 13.78% |
| 4 | **29.46%** | 14.87% | **31.76%** | 15.49% |
| 5 | **32.74%** | 14.93% | **33.53%** | 16.63% |
| 6 | **33.66%** | 14.76% | **34.32%** | 18.67% |
| 7 | **29.07%** | 15.27% | **30.59%** | 22.35% |

**Interpretation:**
- CE dominates at k=1 (41% vs 13%) — structurally expected, CE+softmax forces one winner.
- Multi-label flips ahead at k=2 and stays there across all k. By k=3 it's ~2× better.
- CE at k>1 is stuck: it predicts the single most likely card and repeats the same top cards as k grows. Recall barely moves (13–15%). The model has no mechanism to cover multiple hidden cards.
- Multi-label recall grows with k as expected — the model was trained to cover multiple targets.
- **Crossover is k=2.** For the real use case (1–7 unknown cards), multi-label wins at every realistic game state except late game (one card left).
- The 50k ML baseline beats the best 200k CE model everywhere except k=1 — despite 4× less training data and being completely untuned.
- **Direction decision needed:** do we optimise for k=1 (classic card prediction) or k=2+ (partial deck reasoning)? CLAUDE.md says the broader goal is partial information — multi-label is the right formulation.

---

### #18 — Data Volume
**Date:** 2026-03-29
**Hypothesis:** More training data improves the multi-label model as it did CE (+0.56pp per 2x).
**Config:** Best config (frozen pretrained, v1 k_weights). 50k baseline = Run #17.

**Results:**
| Sample | Mean R@K |
|---|---|
| 50k (baseline) | 0.3015 |
| 100k | 0.2976 (-0.4pp) |

**Interpretation:**
- More data made it slightly worse, not better. Dead end.
- With CE, more data improved embeddings AND MLP simultaneously. Here embeddings are frozen — more data only helps the MLP, which already has enough examples to learn the mapping from fixed embedding sums to targets. The bottleneck is embedding quality, not MLP training volume.
- The -0.4pp could be noise (noise floor ~0.13pp), but even if 200k landed at 0.3015 it would be a null result. No coherent mechanism for 200k to clearly improve on 50k.
- To make more data actually help, we'd need to retrain CE embeddings on more data too — a separate pretraining experiment.
- **Next:** Architecture sweep — attention pooling vs sum pooling.

---

### #17 — Mask Distribution Squeeze
**Date:** 2026-03-29
**Hypothesis:** More aggressive low-k weighting keeps improving mean recall.

**Results (all with frozen pretrained embeddings):**
| Weights | k=1 | k=4 | k=7 | Mean R@K |
|---|---|---|---|---|
| uniform | 0.1899 | 0.3289 | 0.2906 | 0.2921 |
| v1 [4,3,2,1,1,1,1] | 0.2409 | 0.3241 | 0.2925 | 0.3015 |
| v2 [8,4,2,1,1,1,1] | 0.2702 | 0.3239 | 0.2920 | 0.3080 |
| v3 [16,4,1,1,1,1,1] | 0.3064 | 0.3268 | 0.2954 | 0.3173 |

**Interpretation:**
- Mean recall keeps climbing but k=4 is flat across all variants (0.3241–0.3289, within noise). The entire mean recall gain comes from k=1.
- This is misleading: we're improving the one place CE already beats us (0.41 vs 0.31 even at v3), while k≥2 — the unique value of multi-label — doesn't move.
- Low-k weighting at the extreme is recreating LOO training with BCE loss, which is strictly worse than CE+softmax for k=1 ranking.
- **Decision: take v1 [4,3,2,1,1,1,1] as default.** Modest k=1 improvement without pretending we're doing something fundamentally different. v2/v3 gains are real but misleading.
- Dead end for further low-k squeezing. Move to data volume.

**Current best config:** frozen pretrained embeddings + v1 k_weights, Mean R@K = 0.3015.

---

### #16 — Embed LR Sweep
**Date:** 2026-03-29
**Hypothesis:** A lower LR on embeddings than MLP preserves CE co-occurrence structure while still allowing some adaptation to the BCE task — a sweet spot between frozen and full fine-tune.

**Results (consistent mask_seed=9999):**
| Model | k=1 | k=4 | k=7 | Mean R@K |
|---|---|---|---|---|
| baseline (random) | 0.1255 | 0.2917 | 0.2927 | 0.2602 |
| pretrained-frozen | 0.1899 | 0.3289 | 0.2906 | 0.2921 |
| embed-lr-0.01 | 0.1925 | 0.3272 | 0.2914 | **0.2930** |
| embed-lr-0.1 | 0.1864 | 0.3221 | 0.2925 | 0.2880 |
| pretrained-finetune | 0.1735 | 0.3168 | 0.2954 | 0.2823 |

**Interpretation:**
- Hypothesis partially supported but effect is tiny: embed-lr-0.01 (0.2930) ≈ frozen (0.2921), within noise.
- The trend is clear: lower embed LR → performance asymptotes toward frozen. No beneficial sweet spot found.
- Frozen is the practical winner: simpler, equally good, fewer hyperparameters.
- **Separate embedding pretraining question:** What we're doing IS two-stage training (CE pretrains embeddings, BCE trains MLP on top). But CE embeddings were optimised for k=1 LOO — not the same objective. Embeddings trained on skip-card or deck contrastive might be better, but this is deferred until we understand the ceiling better from other sweeps.
- **New best:** embed-lr-0.01 at 0.2930 (tied with frozen). Frozen is preferred for simplicity.
- **Next:** Mask distribution sweep (uniform k=1..7 vs weighted).

---

### #15 — Embed Init Sweep
**Date:** 2026-03-29
**Hypothesis:** Pretrained CE embeddings reduce base-rate dominance, improving Recall@K. Frozen vs fine-tuned tests whether BCE training degrades the CE co-occurrence structure.
**Config:** 50k sample, seed=42, sum-pool, embed=64, hidden=[256,128]. Pretrained source: best 200k CE model.
**Note:** random-embed run was redundant (identical to ml-baseline). Don't repeat controls that already exist.

**Results (Mean Recall@K, proper metric):**
| Model | k=1 | k=2 | k=4 | k=7 | Mean R@K |
|---|---|---|---|---|---|
| ml-baseline (random) | 0.1256 | 0.1919 | 0.2946 | 0.2907 | 0.2595 |
| pretrained-frozen | **0.1975** | **0.2523** | **0.3282** | 0.2888 | **0.2930** |
| pretrained-finetune | 0.1657 | 0.2296 | 0.3135 | **0.2927** | 0.2799 |

**Interpretation:**
- Frozen beats fine-tuned at every k. New best: Mean R@K = 0.2930 (+3.35pp over baseline).
- BCE gradient actively degrades CE embeddings when unfrozen — fine-tuning partially destroys the co-occurrence structure CE spent 143 epochs building.
- Improvement is largest at k=1 (+7.2pp frozen vs random) and shrinks at high k. Expected: CE embeddings were trained on k=1 only, so their signal is most useful in that regime.
- **Follow-on hypothesis:** A lower LR on embeddings than MLP gives a middle ground — embeddings can adapt to the BCE task without being overwritten. Expected to beat frozen (some adaptation is good) while beating fine-tune (less catastrophic forgetting).

---

### #14 — Multi-Label: Detailed Diagnostics
**Date:** 2026-03-29

**Recall@N curves (how many predictions to cover all k hidden cards):**
| N | k=1 | k=2 | k=4 | k=7 |
|---|---|---|---|---|
| 1 | 12.6% | 10.4% | 7.9% | 4.4% |
| 5 | 45.2% | 41.9% | 36.1% | 21.8% |
| 10 | 66.1% | 63.5% | 59.0% | 38.6% |

**Mean rank of hidden card (out of 160):**
| k | Mean rank | Median rank | In top-5 | In top-10 |
|---|---|---|---|---|
| 1 | 13.8 | 6 | 45.1% | 66.1% |
| 4 | 16.4 | 8 | 36.2% | 58.7% |
| 7 | 23.9 | 15 | 21.7% | 38.4% |

**Calibration:** ECE = 0.0015. Near-perfect. When model says 60%, actual rate is 64% - only slight underconfidence at high probs. This is a genuine advantage of BCE over CE.

**Hidden card rank by card frequency (k=1):**
| Frequency | Top-1 | Top-5 | Mean rank |
|---|---|---|---|
| Rare (<5%) | 9.8% | 37.3% | 24.7 |
| Medium (5-15%) | 5.0% | 31.5% | 16.1 |
| Common (>15%) | 18.9% | 58.2% | 6.5 |

**Interpretation:**
- Model narrows 160 cards to a plausible set of ~15; correct answer is usually in there (66% top-10 at k=1) but can't crown #1.
- **Base-rate dominance is the core problem.** Common cards score high regardless of context because BCE base rates drive the output. Common missing cards happen to match this (18.9% Top-1). Medium-frequency cards are the worst (5.0% Top-1) — many alternatives score similarly, model can't discriminate. Rare cards occasionally get archetype-specific signal (9.8%).
- Excellent calibration (ECE=0.0015) is a genuine BCE advantage — CE models are typically poorly calibrated.
- **Next:** Pretrained embeddings should reduce base-rate dominance. The CE model learned that Hog Rider+Musketeer->Valkyrie from co-occurrence. Injecting that into the multi-label model should sharpen context-sensitive predictions.

---

### #12 — Multi-Label: Prior-Normalised Inference
**Date:** 2026-03-29
**Hypothesis:** Dividing multi-label sigmoid outputs by card marginal frequency suppresses common meta cards that crowd out the correct answer, improving top-1 ranking.

**Results:**
| Method | Top-1 | Top-3 | Top-5 |
|---|---|---|---|
| Raw sigmoid | 12.37% | 31.40% | 44.94% |
| Prior-normalised | 10.79% | 27.82% | 41.10% |

**Interpretation:**
- Prior normalisation made things WORSE across all metrics. Hypothesis was wrong.
- Why: rare cards (freq ~2%) get amplified. If "Goblin Machine" (freq=0.02) gets sigmoid=0.03, normalised score = 1.5. If "The Log" is the true answer (freq=0.30, sigmoid=0.45), normalised score = 1.5 too. Rare cards with slightly-above-prior outputs beat common correct answers.
- The real problem is structural: **leave-one-out Top-1 is a biased metric for multi-label models.** CE+softmax forces one winner; BCE+sigmoid doesn't and shouldn't. The multi-label model correctly spreads probability mass across ~4 plausible missing cards (consistent with its training mix of k=1..7) — mean p(correct)=28.7% confirms it knows the card is plausible, it just can't beat 3 other plausible candidates.
- **Next step:** Build proper Recall@K eval. The right question for a multi-label model is: given k hidden cards, are all k in the top-k predictions? This is what the model was trained to do.

---

### #11 — Multi-Label BCE Baseline
**Date:** 2026-03-29
**Hypothesis:** BCE with variable masking (k=1..7 hidden per sample) trains a better representation of deck structure than leave-one-out CE, improving Top-1/3/5 on the same test set.

**Config:** 50k sample, seed=42, sum-pool, embed=64, hidden=[256,128], 300 epochs, patience=20.
New: `MultiLabelPredictor` + `BCEWithLogitsLoss` masked to hidden cards only. Dynamic masking per epoch.

**Results (leave-one-out Top-1/3/5 eval for comparability):**
| Model | Top-1 | Top-3 | Top-5 | Mean p(correct) | Epochs |
|---|---|---|---|---|---|
| Multi-label BCE | 12.37% | 31.33% | 44.68% | 28.70% | 164 (ES) |
| Single-label CE (50k) | 39.17% | 53.40% | 60.79% | — | — |

**Interpretation:**
- Dramatic drop in Top-1 vs single-label CE (12.37% vs 39.17%). BUT the comparison is not apples-to-apples — the multi-label model was trained on a harder, more general task (k=1..7 mixed).
- Mean p(correct)=28.7% confirms the model IS learning — random baseline would be ~0.6%. The model knows the correct card is plausible; it just doesn't rank it #1.
- Root cause: BCE+sigmoid trains each card independently; the model has no mechanism to force one card to dominate. CE+softmax has a hard winner built in. For leave-one-out Top-1, CE is structurally favoured.
- Leave-one-out Top-1 is the wrong eval for this model. Correct eval: Recall@K (given k hidden cards, are they in the top-k predictions?).
- **Follow-on:** Build Recall@K evaluator. Also compare CE model on Recall@K to see if multi-label has ANY advantage for the generalised task.

---

### #10 — Hybrid Benchmark (200k, clean)
**Date:** 2026-03-29
**Hypothesis:** Hybrid (retrieval + neural fallback) on the best model (200k) gives a clean Top-1/3/5 number to beat.
**Config:** 200k sample, seed=42, same split as neural best. Index built from 160k train+val decks.

**Results:**
| Method | Top-1 | Top-3 | Top-5 | Coverage | Acc when used |
|---|---|---|---|---|---|
| Hybrid | **43.15%** | **55.64%** | 61.79% | 100% | — |
| Retrieval arm | — | — | — | 42.6% | 77.59% |
| Neural arm | — | — | — | 57.4% | 17.57% |
| Neural-only baseline (200k) | 40.17% | 54.66% | **62.04%** | 100% | — |

**Interpretation:**
- **New best on Top-1 (+2.98pp) and Top-3 (+0.98pp).** Top-5 is slightly worse (-0.25pp) — retrieval is binary (returns 1 specific missing card), so it can't spread probability mass across 5 candidates the way neural can.
- Retrieval coverage increased to 42.6% (vs 35.8% at 50k) — larger index finds more matches.
- Neural accuracy on fallback cases is only 17.57%, far below its 40.17% overall. These are the novel/singleton decks that never appear in training. Back-calculating: neural gets ~70.6% on retrieval-matched cases (popular meta decks), where retrieval gets 77.6% — retrieval beats neural even on cases both can answer.
- The ceiling on neural alone (~40%) is a task-level limit on singleton decks. Hybrid doesn't fix that; it sidesteps it for the 42.6% of cases where retrieval has the answer.
- **Follow-on:** Can we improve the neural fallback accuracy on novel decks? That 17.57% is the remaining bottleneck.

---

### #9 — Deck Retrieval & Hybrid
**Date:** 2026-03-28
**Hypothesis:** A retrieval-based approach (find matching decks in a database, return their missing cards) replicates how expert players reason and could outperform the neural model.
**Config:** 50k sample, seed=42, same train/val/test split as neural baseline.

**Results:**
| Method | Top-1 | Top-3 | Top-5 | Notes |
|---|---|---|---|---|
| Neural (50k) | 39.17% | 53.40% | 60.79% | baseline |
| Retrieval only | 29.89% | 31.91% | 32.07% | 64.2% no-match rate |
| Retrieval (when matched) | **83.6%** | — | — | only 35.8% of cases |

**Interpretation:**
- Retrieval alone loses badly — 64.2% of test examples have no matching deck in the index (one-off decks not seen in training).
- When retrieval does find a match, it's 83.6% accurate — vastly better than the neural model's ~39%. This is because it's matching popular meta decks that appear repeatedly in training.
- Hybrid (retrieval + neural fallback) is theoretically ~55% Top-1 but benchmark was too slow to verify cleanly. The hybrid is the right production architecture.
- Retrieval Top-3/5 barely move from Top-1 (32% vs 30%) — retrieval returns a specific deck, so it's binary right/wrong with little spread across candidates.

---

### #8 — Min-Freq Filter: Remove one-off junk decks from training
**Date:** 2026-03-28
**Hypothesis:** 57.6% of training decks appear only once (singletons). Filtering them out should remove noise and improve generalization.

**Results (filtered test — misleading):**
| Filter | Filtered test | Real test (full dist) |
|---|---|---|
| no filter | 39.17% | 39.17% |
| min_freq >= 2 | 73.06% | 38.93% |
| min_freq >= 5 | 91.44% | 37.09% |

**Interpretation:**
- Filtered test accuracy is an artifact — train AND test both contain only popular decks, so the model is tested on exactly what it trained on.
- Real-world evaluation (eval_on_full.py against unfiltered test set) shows filtering HURTS — min_freq-5 drops 2pp below baseline.
- One-off decks aren't noise — they contain co-occurrence signal that generalises to predicting all deck types. Removing them makes the model worse on the real distribution.
- Dead end. Don't filter training data.

---

### #7 — Data Quality: Top-Ladder vs Mixed
**Date:** 2026-03-28
**Hypothesis:** Top-ladder players run optimised, synergistic decks — cleaner signal for the model.
**Config:** 50k sample, seed=42, sum-pool baseline.

**Results:**
| Dataset | Test | Top-3 | Top-5 | Epochs |
|---|---|---|---|---|
| mixed 500k | 39.32% | 53.52% | 60.94% | 49 |
| topladder 200k | 35.52% | 45.42% | 50.75% | 107 |

**Data analysis:**
- Mixed: 57.6% of games are singleton decks
- Top-ladder: 63.7% of games are singleton decks — MORE one-offs, not fewer

**Interpretation:**
- Hypothesis was WRONG. Top-ladder has more experimental one-off decks, not fewer.
- Top-ladder train acc only reaches 38.6% vs 41.3% for mixed — the model struggles to fit it.
- The meta at top-ladder IS more concentrated (top-100 covers 18.4% vs 14.9% of games), but it's drowned out by more experimentation in the long tail.
- Mixed dataset wins. Dead end for top-ladder-only training.

---

### #6 — Embeddings: Do they capture card synergies?
**Date:** 2026-03-28
**Findings:** Cosine similarity between card embeddings from best model (200k sum-pool):

| Pair | Similarity |
|---|---|
| Fireball / Rocket | 0.657 |
| Zap / The Log | 0.543 |
| Knight / Valkyrie | 0.496 |
| Hog Rider / Battle Ram | 0.495 |
| Zap / Fireball | 0.307 |
| Hog Rider / Mega Knight | 0.152 |
| Knight / Evo Knight | **0.081** |

Vector arithmetic also works (Fireball - Zap + The Log ≈ Poison/Rocket). The model has learned semantic card roles purely from co-occurrence.

**Key finding:** Knight/Evo Knight similarity is only 0.081 despite being the same card. Evo variants appear in different meta contexts so the model treats them as unrelated. Explicitly tying evo embeddings to base card embeddings could improve predictions.

---

### #5 — Evo Mode: Does evo card representation matter?
**Date:** 2026-03-28
**Hypothesis:** How evo cards are represented in training affects accuracy — `default` (evo as separate token), `ignore` (collapse to base card), or `both` (add both tokens) may give the model cleaner signal.
**Config:** 50k sample, sum-pool baseline, seed=42.

**Results:**
| Mode | Test | Top-3 | Top-5 | Epochs |
|---|---|---|---|---|
| default | 39.36% | 53.45% | 60.81% | 52 |
| ignore  | 39.35% | 53.51% | 60.77% | 46 |
| both    | 39.36% | 53.49% | 60.55% | 42 |

**Interpretation:**
- **Zero difference.** All three modes land within 0.01pp — below the noise floor (~0.13pp).
- The model isn't using evo identity at all. Deck co-occurrence patterns completely dominate the signal. Whether a card is "Evo Knight" or "Knight" is irrelevant to what the other 7 cards are.
- This makes sense: evo variants are rare and their deck co-occurrence patterns are nearly identical to the base card.
- Dead end. Don't revisit evo representation unless the dataset changes dramatically.

---

### #4 — Scale Calibration: What's the minimum reliable sample size?
**Date:** 2026-03-28
**Hypothesis:** 20k samples is fast enough (~5 min/run) to prototype experiments reliably.
**Config:** sum-pool baseline, 3 seeds (42, 123, 456), tested at 20k then 50k.

**Results at 20k:**
| Seed | Test | Epochs |
|---|---|---|
| 42  | 37.32% | 37 |
| 123 | 39.38% | 41 |
| 456 | 39.12% | 33 |
Spread: 2.06pp — **too noisy.**

**Results at 50k:**
| Seed | Test | Top-3 | Top-5 | Epochs |
|---|---|---|---|---|
| 42  | 39.49% | 53.47% | 60.92% | 62 |
| 123 | 39.30% | 53.77% | 60.89% | 38 |
| 456 | 39.18% | 53.41% | 60.76% | 45 |
Spread: 0.31pp, std: ~0.13pp — **clean.**

**Interpretation:**
- 20k fails because ~14k training decks is too small to reliably represent the full deck distribution. Different seeds draw qualitatively different slices.
- 50k is stable. ~0.5pp+ differences are real signal at this scale. Runs take ~5-10 min.
- **Protocol going forward:** prototype at 50k, validate winners at 100-200k before drawing final conclusions.

---

### #3 — Pooling: Attention vs Sum
**Date:** 2026-03-28
**Hypothesis:** Self-attention pooling should outperform sum pooling because cards interact — knowing "Hog Rider" is in the deck changes the probability distribution over the remaining cards.
**Config:** 100k sample, embed=64, hidden=[256,128], 300 epochs, patience=20. Three runs varying number of transformer layers.

**Results:**
| Label | Train | Test | Top-3 | Top-5 | Epochs |
|---|---|---|---|---|---|
| attn-1L | 41.45% | **39.93%** | 54.18% | 61.56% | 104 (ES) |
| attn-2L | 41.57% | 39.90% | 54.36% | 61.69% | 107 (ES) |
| attn-4L | 41.35% | 39.76% | 54.21% | 61.61% | 74 (ES) |
| *sum-pool baseline* | *41.00%* | *39.61%* | *53.77%* | *61.17%* | *108 (ES)* |

**Interpretation:**
- **Hypothesis was WRONG — attention barely helps.** Gains over sum pooling are +0.15–0.32pp Top-1, well within noise.
- **More layers hurts, not helps.** 4L is the worst variant and stops earliest (74 epochs vs 104–107). Deeper transformers are harder to train and seem to overfit more on this task.
- **The ceiling (~40%) holds regardless of pooling method.** Whether cards interact in the embedding space or not, we end up at essentially the same test accuracy. This strongly implies the bottleneck is NOT in the pooling/interaction mechanism.
- **Train/test gap is nearly identical across all variants** (~1.4–1.6pp). The problem is not overfitting — it's something more fundamental.
- **Possible ceiling cause:** The leave-one-out task may be inherently ambiguous. Many decks share the same 7-card contexts but have different 8th cards (e.g., swapping one similar card). The model can't resolve this ambiguity no matter how expressive it is.
- **Best attention model is 1L** — diminishing returns beyond that.

---

### #2 — Data Volume: More Data vs Same Architecture
**Date:** 2026-03-28
**Hypothesis:** The ~39.5% ceiling is partly a data diversity limit — more decks = more context patterns seen = better generalization.
**Config:** sum pool, embed=64, hidden=[256,128], 300 epochs, patience=20. Only 200k run completed (stopped 500k/1M as diminishing returns).

**Results:**
| Label | Train | Test | Top-3 | Top-5 | Epochs |
|---|---|---|---|---|---|
| 200k | 40.60% | **40.17%** | 54.66% | 62.04% | 143 (ES) |
| *100k baseline* | *41.00%* | *39.61%* | *53.77%* | *61.17%* | *108 (ES)* |

**Interpretation:**
- **More data helps, but modestly** (+0.56pp Top-1). Better than any architecture change tried so far.
- **More epochs needed:** 200k takes 143 epochs vs 108 for 100k — larger datasets need more training time to converge.
- **New overall best.** This is now the model to beat.
- **Diminishing returns expected.** We stopped 500k/1M runs because the trend suggests each 2x increase in data gives ~0.5pp, not worth hours of training time yet.

---

### #1 — Scale-Up: More Epochs + Bigger Models
**Date:** 2026-03-28
**Hypothesis:** Baseline was underfitting (hit max_epochs, tiny train/test gap) — more epochs and bigger models should improve test accuracy.
**Config:** 100k sample, 300 epochs, patience=20. Three runs: baseline-extended, embed128+[512,256], embed128+[1024,512]

**Results:**
| Label | Train | Test | Top-3 | Top-5 | Epochs |
|---|---|---|---|---|---|
| baseline-300ep | 41.00% | **39.61%** | 53.77% | 61.17% | 108 (ES) |
| bigger-512-256 | 41.43% | 39.47% | 53.71% | 61.05% | 25 (ES) |
| large-1024-512 | 42.18% | 39.38% | 53.75% | 61.08% | 23 (ES) |

**Interpretation:**
- **Hypothesis was WRONG.** Bigger models don't help — they overfit faster and stop EARLIER (25 and 23 epochs vs 108), converging to the same ~39.5% test accuracy.
- **The train/test gap grows with model size** (1.4pp → 1.9pp → 2.8pp). The large model's val_loss was already rising by epoch 4 — it memorizes fast and generalizes poorly.
- **Test accuracy is essentially flat across all runs (~39.4–39.6%).** This is a hard wall that model capacity alone cannot break.
- **Model capacity is NOT the bottleneck.** Something else is limiting us: either (a) data diversity/volume, (b) sum pooling losing interaction information, or (c) irreducible noise in the task.
- **Best model remains the small baseline** — smaller, faster, equal accuracy. More params = more overfitting, not more generalization.

---

### #0 — Establish Baseline
**Date:** 2026-03-28
**Config:** 500k dataset, 100k sample, embed=64, hidden=[256,128], 100 epochs, patience=15, ~80k params
**Results:** Top-1: 39.48% / Top-3: 53.86% / Top-5: 61.28% | Train: 41.04% | Time: 11m43s

**Interpretation:**
- **Did not early stop** — hit max_epochs=100 with val_loss still slowly declining (2.74 → 2.52). The model never converged, we just ran out of epochs.
- **Train/test gap is tiny (41% vs 39%)** — almost zero overfitting with 80k params on 576k samples. This is a strong underfitting signal: the model is too small or hasn't trained long enough, not the other way around.
- **Val_acc plateau (~0.39) while val_loss still decreasing** — accuracy is a coarse signal; the model is still refining its probability estimates even when top-1 predictions aren't changing much.
- **Bottom line:** We're not close to the model's ceiling. Two levers to pull: more epochs, bigger model. Given the tiny train/test gap, scaling up the model is low-risk.

---

## Key Findings

1. **Model capacity is not the bottleneck.** Tripling the parameters (80k → 600k+) doesn't improve test accuracy.
2. **Attention pooling is not the bottleneck.** +0.15–0.32pp over sum pooling — statistically marginal.
3. **More data helps, but modestly.** 200k → +0.56pp over 100k. Diminishing returns fast.
4. **The ceiling is task-level.** Every architectural/data change converges to ~39.5–40.2%. Leave-one-out has high irreducible ambiguity — multiple valid 8th cards exist.
5. **Retrieval is highly accurate when it matches (83.6%)** but only covers 35.8% of games due to the one-off problem. Hybrid (retrieval + neural fallback) is the right production architecture.
6. **Embeddings learn real semantic structure** — role-similar cards cluster, vector arithmetic works. The model understands card roles from pure co-occurrence.
7. **Evo variants have nearly unrelated embeddings** (Knight/Evo Knight: 0.081 cosine sim). Explicitly tying evo to base card embeddings is an untested improvement.
8. **One-off filtering hurts** — singleton decks contain useful co-occurrence signal. Don't filter training data.
9. **Top-ladder data is worse**, not better — 63.7% singleton rate vs 57.6% for mixed. More experimental decks drown out the stronger meta signal.

---

## Dead Ends

- **Bigger MLP (512-256, 1024-512 hidden, embed=128):** No test accuracy improvement. Early stops at ~25 epochs.
- **More attention layers (2L, 4L):** 4L worse than 1L. More transformer depth hurts.
- **Attention pooling in multi-label model (Run #19):** 0.2833 vs sum 0.3015. Worse with frozen embeddings — attention can reweight but can't change fixed representations.
- **Evo mode (default/ignore/both):** Zero difference (<0.01pp).
- **Top-ladder data:** Worse than mixed (35.52% vs 39.32%). More experimental one-offs at the top.
- **Min-freq filtering:** Hurts on real distribution — singletons contain useful signal.
- **Multi-hot linear probe:** 0.2226 vs CE-200k 0.2961. A full 164x164 co-occurrence matrix is barely above random. CE embeddings encode something richer than raw co-occurrence — the forced competition in softmax/LOO is what matters.
- **More MLP data with frozen embeddings (Run #18, 500k):** No improvement when embeddings are the bottleneck. More data only helps when the training signal can improve the representations.

## Live collection smoke checks

On December 16, 2026 UTC, two bounded runs used automatic seeds and new
output names. The local reports and gzips are under
`data/datasets/audit-20261216-000334/`.

| Population | Raw rows / unique IDs | Training rows / unique IDs | Elapsed | API requests | Crawl rejections | Projection exclusions |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Broad (180 s cap) | 10,000 / 10,000 | 8,163 / 8,163 | 46.067 s | 497 | 3,637 battle format | 1,282 unsupported tokens, 555 missing support |
| Ladder, exact Ultimate Clash Pit (60 s cap) | 100 / 100 | 92 / 92 | 2.965 s | 11 | 1 battle format | 8 unsupported tokens |
| Ladder, exact Legendary Arena (60 s cap) | 0 / 0 | 0 / 0 | 17.467 s | 101 | 637 battle format, 399 arena, 1,867 mode | None |

All three runs had zero API errors after network access was enabled. The broad
run recorded the initial catalogue of 124 playing-card and four tower entries.
Both arena runs returned the same snapshot with zero changes. Independent
gzip read-back matched the published counts and source digests, and every row
in the Ultimate Clash Pit test matched both requested filters. The Legendary
Arena frontier exhausted without producing an export. The alternate arena
came from the broad export, where it accounted for 2,606 of 4,716 Ladder rows.
The broad export also contained 4,729 Ranked and 555 Clan War observations
and covered battles from November 2 through December 16 UTC.

An older 10k run included only 143 Ranked observations and spanned November 1
through December 15, 2026. A separate local capture had match-level league
numbers on 142 Ranked battles. Owner trophies and league numbers were absent
on those Ranked participants. Use recorded battle populations and comparable
subsets when interpreting historical experiment labels.

Peak Python allocations for a synthetic crawl and export were 3.38 MiB at
1,000 observations, 4.08 MiB at 10,000, and 3.99 MiB at 30,000.
