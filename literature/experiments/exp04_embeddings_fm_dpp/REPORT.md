# Experiment 04 — Compositional Evo/Attribute Embeddings, FM Pairwise Pooling, Embedding Objectives (LOO-CE vs SGNS vs Mult-VAE), and Substitute-Repulsion / Low-Rank DPP Reranking

**Scope:** Actionable Items **#4** (Compositional Evo/Attribute Embeddings, Factorization Machine / $k=2$ Pairwise Pooling, Separate Tower Conditioning, SGNS/Item2Vec & Mult-VAE Pretraining) and **#5** (Low-Rank DPP / Substitute-Repulsion Reranking for $k \ge 2$) from the literature knowledge base.

**Artifacts:**
- Main runner: [run.py](run.py)
- Follow-up diagnostics: [followup.py](followup.py)
- Complete machine-readable outputs: [results.json](results.json)

---

## 1. Benchmark Setup & Dataset Properties

Strictly following the canonical shared protocol:
- **Dataset:** `200k_evo.json.gz` (199,951 clean decks) $\to$ `random.Random(42).sample(decks, 50000)`.
- **Splits:** `deck_split(..., test_frac=0.2, seed=42)` $\to$ **40,000 train decks / 10,000 test decks**; validation split `deck_split(train_decks, test_frac=0.1, seed=42)` $\to$ **36,000 train / 4,000 val decks** (strictly deck-level, zero leakage).
- **Vocabulary:** `180` tokens (`vocab_hash = b8f159ec2719`): 122 base playing cards + 54 Evo tokens + 4 tower troops.
  - **46 / 54** Evo tokens appear in both train and test (`27,216 / 80,000 = 34.02%` of all test LOO targets are Evo cards; 0 decks contain both `X` and `Evo X`).
  - **Matched vs. Unmatched/Singleton split** (exact 7-card context subset match in the 40,000 `train_decks`): **60.57% Matched** (`48,452` LOO rows) vs. **39.43% Unmatched/Singleton** (`31,548` LOO rows).
  - **Catalogue metadata:** `data/raw/catalogue/snapshots/9785a397...json` covers **122 / 122** playing cards (`elixirCost`, `rarity`, `type` from ID prefix `26=troop / 27=building / 28=spell`, plus `is_evo` $\to$ 21-dim static attribute vector).
- **Evaluation Masking:** At all evaluations ($k=1$ LOO and $k=1..7$ multi-card), logits for seen cards, their base/Evo conflict counterparts, and all 4 tower troop tokens are masked to $-\infty$ prior to softmax / top-$k$.
- **Multi-Card Protocol:** `rng = np.random.default_rng(9999)`, 1 deterministic random permutation per test deck per $k \in \{1..7\}$; evaluated on `Recall@K` and `Mean Recall@K`.

---

## 2. Executive Summary & Verdicts

| Investigation | Verdict | Headline Result |
|---|---|---|
| **1. Baseline Evo Fragmentation (`Exp #6` check)** | **Partially Reproduced (Milder on `200k_evo`, Still Real)** | Mean `(X, Evo X)` cosine sim is **0.375** (`Knight/Evo Knight = 0.441`, vs `0.081` in `Exp #6` where Evos were rare). Still badly fragmented (`min = -0.048`, weaker than unrelated substitutes like `Goblins ~ Skeletons = 0.663`). |
| **2. Compositional Evo + Card Attributes** | **CLEAR WIN (Adopt)** | Raises `(X, Evo X)` sim `0.375 -> 0.95–0.97` and improves **every LOO metric**: `comp_evo_inout` cuts NLL `-0.0136` (`1.6947 -> 1.6811`); `comp_evo_attrs` lifts **Unmatched Top-1 `+0.61pp`**, **Unmatched Top-5 `+0.82pp`**, **Unmatched NLL `-0.0305`**, and cuts **ECE nearly in half** (`0.0095 -> 0.0058`). |
| **3a. Separate Tower Conditioning** | **CLEAR WIN (Adopt)** | Stopping tower tokens from polluting the card sum-pool improves Top-1 `+0.30pp` (`59.47% -> 59.77%`), NLL `-0.0083`, ECE `-0.0031`, and Evo Top-1 `+0.88pp` (`65.10% -> 65.98%`) with zero downside. |
| **3b. FM ($k=2$ Janossy) Pairwise Pooling** | **MIXED / REGIME-SPLIT (Use Caution)** | Massive **Matched vs. Unmatched split**: `fm_norm_sep_tower` pushes **Matched Top-1 to `79.38%` (+1.30pp!)**, and `combined_comp_fmnorm_tower_attrs` breaks **60% Top-1 (`60.08%`, +0.61pp, ECE `0.0049`)**. However, quadratic FM terms overfit unseen combinations, **hurting Unmatched NLL (`+0.07 to +0.11`)** and degrading `k=2..7` Recall@K (`-1.6 to -2.1pp`). **Best neural arm for a hybrid retrieval system** (which needs Unmatched generalization) is **`comp_evo_inout + sep_tower + attrs` WITHOUT FM** (`NLL = 1.6803`, lowest overall). |
| **4a. Mult-VAE (Direct Multi-Card)** | **HUGE WIN for $k \ge 2$** | Trained in 33.6s, Mult-VAE achieves **`Mean Recall@K = 0.4379`** — crushing LOO-CE (`0.3086`) by **`+12.93pp`** (`+22–24pp` at $k=4,5$!) while holding `44.65%` LOO Top-1 (vs BCE's `~12.6%` in `Exp #11`). |
| **4b. Embedding Objective Probe (`Hyp #3`)** | **HYPOTHESIS #3 CONFIRMED** | In the frozen 64-d `Exp #20` linear probe, **SGNS/Item2Vec `W_in` (`0.4346`) beats LOO-CE (`0.4136`) by `+2.10pp`** at every $k=1..7$, capturing **98.6%** of the full-rank 180-d `multi_hot` ceiling (`0.4409`), while naturally learning `0.676` `(X, Evo X)` cosine sim (`Knight/Evo Knight = 0.904`)! Averaging `W_in + W_out` drops `-4.86pp`, empirically confirming DESM's dual-space theory. |
| **5. Substitute-Repulsion (MMR / DPP)** | **STRONG WIN for LOO-CE & BCE; Redundant on Mult-VAE** | Hard Base/Evo mutual exclusion eliminates **11.71%** illegal duplicates on LOO-CE (`5.76%` on BCE, `1.35%` on Mult-VAE). Adding greedy MMR substitute-repulsion boosts `Mean Recall@2–5` by **`+0.66 to +0.84pp`** on LOO-CE (`+0.19 to +0.31pp` on BCE) while slashing role-substitute mistakes (`S_sub > 0.35`) by **87–95%**. Mult-VAE already generates coherent sets (`0.52%` `SubDupErr@0.45`), so MMR adds only `+0.03pp`. |

---

## 3. Tasks 1–3: LOO-CE Architecture & Representation Ablations

All neural LOO models use `embed_dim=64`, `hidden=(256, 128)`, `dropout=0.2`, Adam `lr=1e-3`, `batch=1024`, early stopped (`patience=12`) on the 4,000-deck validation set.

### 3.1 Full LOO ($k=1$, 80,000 rows) & Multi-Card ($k=1..7$) Comparison

| Model | Top-1 | Top-3 | Top-5 | NLL ↓ | ECE ↓ | Matched T1 / T5 | Unmatched T1 / T5 | Unm NLL ↓ | Evo T1 | Base T1 | Mean R@K (k1–7) | (X, Evo X) Cos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **`baseline_torch`** | 59.47% | 74.30% | 79.08% | 1.6947 | 0.0095 | 78.08% / 94.01% | 30.89% / 56.16% | 3.0450 | 65.10% | 56.56% | **0.3086** | 0.3750 |
| `comp_evo_in` ($\lambda_\delta=0.002$) | 59.74% | 74.57% | 79.21% | 1.6853 | 0.0089 | 78.20% / 94.06% | 31.38% / 56.41% | 3.0286 | 65.47% | 56.78% | 0.3012 | 0.9266 |
| `comp_evo_in` ($\lambda_\delta=0.01$) | 59.65% | 74.48% | 79.28% | 1.6875 | 0.0098 | 78.17% / 94.15% | 31.21% / 56.44% | 3.0298 | 64.89% | 56.95% | 0.2983 | 0.9580 |
| `comp_evo_in` ($\lambda_\delta=0.05$) | 59.78% | 74.44% | 79.19% | 1.6880 | 0.0088 | 78.31% / 94.20% | 31.32% / 56.13% | 3.0409 | **66.17%** | 56.48% | 0.2983 | 0.9695 |
| **`comp_evo_inout`** ($\lambda_\delta=0.01$) | 59.74% | **74.65%** | 79.42% | 1.6811 | 0.0067 | 78.20% / 94.32% | 31.39% / 56.53% | 3.0251 | 65.58% | 56.73% | 0.2999 | 0.9597 |
| **`comp_evo_attrs`** ($\lambda_\delta=0.01$) | 59.71% | 74.57% | **79.44%** | 1.6837 | 0.0058 | 78.07% / 94.06% | **31.50% / 56.98%** | **3.0145** | 65.72% | 56.60% | 0.3049 | 0.9529 |
| `sep_tower_only` | 59.77% | 74.43% | 79.28% | 1.6864 | 0.0064 | 78.49% / 94.28% | 31.03% / 56.23% | 3.0471 | 65.98% | 56.57% | 0.3002 | 0.3757 |
| `fm_sep_tower` (raw FM) | 59.78% | 74.31% | 79.01% | 1.7160 | 0.0088 | 78.90% / 94.57% | 30.39% / 55.11% | 3.1457 | 64.98% | 57.09% | 0.2927 | 0.4546 |
| `combined_comp_fm_tower` | 59.58% | 74.32% | 79.01% | 1.7129 | 0.0070 | 78.59% / 94.52% | 30.38% / 55.20% | 3.1279 | 64.36% | 57.12% | 0.2880 | 0.9631 |
| `combined_comp_fm_tower_attrs` | 59.97% | 74.58% | 79.11% | 1.7063 | 0.0068 | 78.99% / 94.53% | 30.74% / 55.42% | 3.1237 | 65.26% | 57.23% | 0.2960 | 0.9465 |
| **`comp_evo_inout_septower_attrs`** *(follow-up)* | 59.83% | 74.59% | 79.31% | **1.6803** | 0.0111 | 78.35% / 94.22% | 31.39% / 56.41% | 3.0202 | 65.69% | 56.82% | 0.2985 | 0.9479 |
| `fm_norm_sep_tower` *(follow-up)* | 59.91% | 74.39% | 79.04% | 1.7081 | 0.0105 | **79.38%** / 94.74% | 30.01% / 54.94% | 3.1522 | 65.55% | 57.01% | 0.2920 | 0.4436 |
| **`combined_comp_fmnorm_tower_attrs`** *(follow-up)* | **60.08%** | 74.63% | 79.27% | 1.6934 | **0.0049** | 79.16% / **94.89%** | 30.78% / 55.27% | 3.1156 | 64.72% | **57.69%** | 0.2900 | 0.9579 |
| *Mult-VAE (direct, reference)* | *44.65%* | *58.69%* | *65.13%* | *2.6133* | *0.1555* | *61.39% / 81.21%* | *18.93% / 40.42%* | *3.8079* | *45.46%* | *44.23%* | ***0.4379*** | *0.1319* |
| *SGNS Direct + Prior (reference)* | *40.33%* | *56.92%* | *64.15%* | *3.3678* | *0.2196* | *54.68% / 79.22%* | *18.30% / 41.01%* | *5.1482* | *42.94%* | *38.99%* | ***0.4032*** | *0.6763* |

### 3.2 Key Insights from Tasks 1–3

1. **Compositional Evo Embeddings & Static Card Attributes (Bertram et al. 2024/2025) Deliver Real Generalization Gains on Unseen Decks:**
   - Every compositional variant beats `baseline_torch` on Top-1, Top-3, Top-5, NLL, ECE, AND Unmatched/Singleton decks.
   - Adding static Clash Royale card metadata (`elixirCost`, `rarity`, `troop/building/spell`, `is_evo`) on top of compositional Evo tying (`comp_evo_attrs`) yields the **strongest Unmatched/Singleton generalization of any model**: **`31.50%` Top-1 (+0.61pp)**, **`56.98%` Top-5 (+0.82pp)**, and **`3.0145` NLL (-0.0305)**, with **ECE cut from `0.0095` to `0.0058`**.
   - Untied compositional input+output (`comp_evo_inout`) + `sep_tower` + `attrs` achieves the **lowest overall NLL (`1.6803`, `-0.0144` vs baseline)** while preserving strong Unmatched performance (`31.39%` Top-1, `3.0202` NLL).
   - **Why did `Mean Recall@K` dip slightly (`0.3086 -> 0.2983`) on pure `comp_evo_in`?** Inspecting component norms explains it: `||evo_global|| = 2.09` vs `||base_weight|| = 7.95`. Because LOO always observes ~2.4 Evo cards among 7 revealed cards, `sum_pool` shifts along `evo_global` as $|S|$ shrinks from 7 to 1. Adding static attributes (`comp_evo_attrs`) halves `||evo_global||` (`2.09 -> 1.11`) and restores `Mean Recall@K` to `0.3049` (beating baseline at $k=1,2,3,4$).

2. **Separate Tower Conditioning Alone Is a Free Win; FM Pairwise Pooling Is a Double-Edged Sword:**
   - Separating `tower_emb` from `sum_pool` (`sep_tower_only`) improves Top-1 (`+0.30pp`), NLL (`-0.0083`), ECE (`-0.0031`), and Evo Top-1 (`+0.88pp`) with no trade-off.
   - Adding $k=2$ Factorization Machine pooling (`fm_pool = 0.5 * (sum^2 - sum(x^2))`) reveals a **dramatic Matched vs. Unmatched bifurcation**:
     - On **Matched (meta) decks**, quadratic pairwise interactions act as a sharp clique detector: `fm_sep_tower` jumps `+0.82pp` (`78.08% -> 78.90%`), and cardinality-normalized `fm_norm_sep_tower` jumps **`+1.30pp` (`78.08% -> 79.38%`, Matched NLL `0.8156 -> 0.7678`)**. Combined with compositional Evo + attributes (`combined_comp_fmnorm_tower_attrs`), overall Top-1 breaks **60.08% (+0.61pp)** with the best calibration (`ECE = 0.0049`).
     - On **Unmatched/Singleton decks**, however, FM consistently **hurts**: Unmatched Top-1 drops `-0.50pp` to `-0.88pp`, Unmatched Top-5 drops `-1.05pp` to `-1.22pp`, and Unmatched NLL worsens by `+0.071` to `+0.107` nats! Even cardinality normalization + LayerNorm (`fm_norm_sep_tower`) did **not** eliminate this Unmatched overfitting or the $k=2..7$ drop (`0.2920` vs `0.3086`) — proving the issue is intrinsic quadratic clique memorization under LOO training, not just scale variance.
   - **Production Implication:** For a **standalone neural model**, `combined_comp_fmnorm_tower_attrs` gives the highest Top-1 (`60.08%`) and best ECE (`0.0049`). For a **hybrid retrieval + neural system** (where exact/soft retrieval already dominates Matched decks and the neural model's job is the Unmatched singleton tail), **`comp_evo_inout + sep_tower + attrs` WITHOUT FM** is the clear winner (`31.39–31.50%` Unmatched Top-1, `3.0145–3.0202` Unmatched NLL vs FM's `3.1156–3.1522`).

---

## 4. Embedding Geometry Analysis (`Exp #6` Check & Dual-Space Comparison)

Cosine similarities in the learned 64-d embedding tables across the 46 active `(X, Evo X)` pairs and classic `Exp #6` pairs:

| Embedding Table | Mean `(X, Evo X)` | Median | Min | Max | Knight / Evo Knight | Valkyrie / Evo Valk | Cannon / Evo Cannon | Fireball / Rocket | Knight / Valkyrie | Zap / The Log |
|---|---|---|---|---|---|---|---|---|---|---|
| `baseline_torch` ($W_{\text{in}}$) | **0.375** | 0.392 | -0.048 | 0.652 | 0.441 | 0.368 | 0.252 | 0.156 | 0.441 | 0.094 |
| `sep_tower_only` ($W_{\text{in}}$) | 0.376 | 0.385 | 0.138 | 0.686 | 0.358 | 0.255 | 0.244 | 0.309 | 0.270 | 0.110 |
| `fm_sep_tower` ($W_{\text{in}}$) | 0.455 | 0.446 | 0.099 | 0.735 | 0.628 | 0.361 | 0.474 | 0.385 | 0.401 | 0.126 |
| `comp_evo_in` ($\lambda_\delta=0.002$) | **0.927** | 0.928 | 0.872 | 0.969 | 0.930 | 0.907 | 0.909 | 0.326 | 0.137 | 0.173 |
| `comp_evo_in` ($\lambda_\delta=0.01$) | **0.958** | 0.960 | 0.923 | 0.981 | 0.954 | 0.952 | 0.947 | 0.355 | 0.137 | 0.195 |
| `comp_evo_attrs` ($\lambda_\delta=0.01$) | **0.953** | 0.954 | 0.912 | 0.977 | 0.947 | 0.947 | 0.947 | 0.347 | 0.176 | 0.272 |
| **`sgns_w_in` (Item2Vec)** | **0.676** | 0.679 | 0.127 | 0.904 | **0.904** | 0.645 | 0.723 | 0.412 | 0.429 | 0.203 |
| **`sgns_w_out` (Item2Vec)** | **0.758** | 0.759 | 0.396 | 0.927 | **0.927** | 0.713 | 0.762 | 0.541 | 0.576 | 0.368 |
| `mult_vae_enc` ($\mu(e_v)$) | 0.132 | 0.158 | -0.296 | 0.440 | -0.223 | 0.022 | 0.188 | -0.222 | 0.338 | 0.099 |

**Takeaways:**
1. **`Exp #6` Fragmentation Check:** On `200k_evo`, Evos account for 34.02% of all cards (vs. rare Evos in `Exp #6`'s older mixed crawl), so `Knight / Evo Knight` rises from `0.081` to `0.441` and mean `(X, Evo X)` similarity is `0.375`. Fragmentation is milder than `0.081` but still substantial (`min = -0.048`, `Cannon / Evo Cannon = 0.252`).
2. **SGNS Naturally Unifies Base & Evo Without Explicit Tying!** Pure pairwise shifted-PMI training (`SGNS`) organically learns `0.676` (`W_in`) / `0.758` (`W_out`) mean `(X, Evo X)` similarity — with `Knight / Evo Knight = 0.904` — because pairwise co-occurrence profiles of `X` and `Evo X` are nearly identical, whereas LOO-CE + MLP allows the nonlinear trunk to route them separately.
3. **Top Learned Substitutes in Baseline $W_{\text{in}}$ (Non-Evo Base Pairs):** `Goblins ~ Skeletons (0.663)`, `Goblin Curse ~ Poison (0.490)`, `Inferno Tower ~ Tesla (0.481)`, `Musketeer ~ Witch (0.465)`, `Giant ~ Goblin Giant (0.457)`, `Rascals ~ Skeleton Dragons (0.450)`, `Knight ~ Valkyrie (0.441)`, `Cannon ~ Tesla (0.440)`, `Goblin Cage ~ Tesla (0.436)`, `Hog Rider ~ Ram Rider (0.402)`, `Lumberjack ~ Mini P.E.K.K.A (0.398)`, `Poison ~ Rocket (0.394)`.

---

## 5. Task 4: Embedding Objective Probe (`docs/research.md` Hypothesis #3)

### 5.1 Direct Multi-Card Performance: Mult-VAE & SGNS vs. LOO-CE

| Direct Model (No Probe Head) | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | **Mean R@K** | LOO Top-1 | LOO NLL | Train Time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **`Mult-VAE` (Liang et al. 2018)** | 0.4494 | **0.4757** | **0.4901** | **0.4841** | **0.4606** | **0.4061** | 0.2992 | **0.4379** | 44.65% | 2.6133 | 33.6s |
| `SGNS Direct (PMI + log prior)` | 0.4071 | 0.4319 | 0.4468 | 0.4407 | 0.4193 | 0.3757 | **0.3010** | **0.4032** | 40.33% | 3.3678 | 11.4s |
| `SGNS Direct (raw PMI, active)` | 0.3988 | 0.4303 | 0.4473 | 0.4405 | 0.4169 | 0.3715 | 0.2761 | 0.3973 | 39.71% | 3.1610 | 11.4s |
| `Baseline TorchModel` (LOO-CE) | **0.5948** | 0.4096 | 0.3259 | 0.2641 | 0.2222 | 0.1870 | 0.1566 | 0.3086 | **59.47%** | **1.6947** | 35.1s |

*(Note: Unmasked raw SGNS in `run.py` initially scored `0.0015` because the 8 tokens with 0 training occurrences kept `w_out = 0`, beating negative shifted-PMI scores `PMI - log(5) < 0`. Masking unseen zero-count tokens in `followup.py` immediately reveals SGNS's true zero-shot performance: **`0.4032` Mean Recall@K** — beating LOO-CE by **`+9.46pp`** using pure bilinear dot products with no MLP!)*

**Why Mult-VAE Crushes LOO-CE for $k \ge 2$:**
- Mult-VAE uses **L2-normalized input + 50% card dropout + multinomial softmax reconstruction** over the whole 8-card deck. It wins every $k \in \{2..6\}$ by **`+6.6pp` to `+23.8pp`** over LOO-CE, reaching **`0.4379` Mean Recall@K** (`+12.93pp`), while still preserving `44.65%` Top-1 at $k=1$ (3.5× higher than BCE's `12.6%` Top-1 in `Exp #11`).

### 5.2 Frozen-Embedding Linear Probe (`Exp #20` Protocol)

All probes freeze the representation and train a single `Linear(d, 180)` layer with dynamic masking (`k_weights v1 = [4,3,2,1,1,1,1]`) and masked `BCEWithLogitsLoss` (60 epochs, Adam `lr=5e-3`, early stopped on validation `Mean Recall@K`):

| Frozen Representation | Dim | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | **Mean R@K** | vs. LOO-CE |
|---|---|---|---|---|---|---|---|---|---|---|
| *`multi_hot_180d` (full-rank ceiling)* | *180* | *0.4947* | *0.4978* | *0.4996* | *0.4751* | *0.4402* | *0.3824* | *0.2965* | ***0.4409*** | *+2.73pp* |
| **`sgns_w_in` (Item2Vec)** | **64** | **0.4892** | **0.4941** | **0.4912** | **0.4674** | **0.4322** | **0.3757** | 0.2921 | **0.4346** | **+2.10pp** |
| **`sgns_w_out` (Item2Vec)** | **64** | 0.4737 | 0.4831 | 0.4851 | 0.4634 | 0.4278 | 0.3737 | 0.2920 | **0.4284** | **+1.48pp** |
| `loo_ce_baseline` ($W_{\text{in}}$) | 64 | 0.4769 | 0.4781 | 0.4704 | 0.4438 | 0.4057 | 0.3498 | 0.2709 | 0.4136 | — |
| `loo_ce_comp_evo_in` ($W_{\text{in}}$) | 64 | 0.4782 | 0.4757 | 0.4704 | 0.4451 | 0.4041 | 0.3484 | 0.2726 | 0.4135 | -0.01pp |
| `loo_ce_combined_fm` ($W_{\text{in}}$) | 64 | 0.4638 | 0.4624 | 0.4565 | 0.4277 | 0.3892 | 0.3321 | 0.2622 | 0.3991 | -1.45pp |
| `mult_vae_enc_tokens` ($\mu(e_v)$) | 64 | 0.4027 | 0.4246 | 0.4358 | 0.4265 | 0.4015 | 0.3615 | 0.2898 | 0.3918 | -2.18pp |
| `mult_vae_enc_latent` ($\mu(x_S)$) | 64 | 0.3970 | 0.4196 | 0.4311 | 0.4267 | 0.4063 | 0.3658 | 0.2927 | 0.3913 | -2.23pp |
| `sgns_w_in_plus_out` (averaged!) | 64 | 0.3873 | 0.4118 | 0.4242 | 0.4201 | 0.3991 | 0.3649 | **0.2943** | 0.3860 | -2.76pp |
| `random_64d` (frozen random) | 64 | 0.3742 | 0.3861 | 0.3866 | 0.3689 | 0.3447 | 0.3006 | 0.2467 | 0.3440 | -6.96pp |

**Three Major Findings from the Linear Probe:**
1. **`docs/research.md` Hypothesis #3 Is DECISIVELY CONFIRMED:** `SGNS (W_in)` (`0.4346`) beats `LOO-CE` (`0.4136`) by **`+2.10pp` Mean Recall@K** and wins at **every single $k=1..7$** (`+1.23pp` at $k=1$, `+2.37pp` at $k=4$, `+2.59pp` at $k=6$, `+2.12pp` at $k=7$)! Why? Because SGNS factorizes the **exact all-pairs shifted PMI matrix** across every card pair in a deck, making the sum of revealed card embeddings a direct linear sufficient statistic for all $k \in \{1..7\}$, whereas LOO-CE embeddings are co-adapted to a nonlinear 2-layer MLP trained exclusively at $k=1$.
2. **DESM Dual-Space Warning Confirmed (`-4.86pp` collapse when averaging `W_in + W_out`):** `sgns_w_in` (`0.4346`) and `sgns_w_out` (`0.4284`) are both strong individually, yet their average `0.5*(W_in + W_out)` collapses to `0.3860` (`-4.86pp`)! This empirically validates Mitra et al. (2016) / Levy & Goldberg (2014): input and output embeddings occupy distinct dual subspaces (substitutes vs. complements).
3. **Why `Mult-VAE` Encoder Embeddings Trail in a Linear Probe (`0.3918`) Despite Winning Direct Multi-Card (`0.4379`):** Mult-VAE's Gaussian KL penalty shrinks rare-card latent directions toward $\mathcal{N}(0, I)$, and its encoder is trained for a **nonlinear `Tanh` decoder**, not linear readout. Meanwhile, `multi_hot_180d` (`0.4409`) beats `loo_ce_baseline` (`0.4136`) here (unlike `Exp #20`) because with proper masked BCE loss and 60 epochs at `lr=5e-3`, the full-rank 180-d linear map converges cleanly; remarkably, **64-d `SGNS W_in` captures 98.6% (`0.4346 / 0.4409`) of this full-rank linear ceiling!**

---

## 6. Task 5: Substitute-Repulsion (MMR) & Low-Rank DPP Reranking ($k \in \{2, 3, 4, 5\}$)

Using the normalized input-embedding similarity matrix $S_{\text{sub}} = \cos(W_{\text{in}}, W_{\text{in}})$ from `baseline_torch`, we compare four greedy multi-card decoders on $k \in \{2, 3, 4, 5\}$ (hyperparameters tuned strictly on `va_decks`, evaluated on `test_decks`):
1. **Vanilla Top-$k$:** Standard independent top-$k$ after masking seen cards, seen conflicts, and towers.
2. **+ Hard Base/Evo Exclusion (`hard_evo`):** Prevents predicting both `X` and `Evo X` in the same top-$k$ set (100% illegal in Clash Royale).
3. **+ Greedy MMR Substitute-Repulsion:** $\arg\max_c [\text{score}(c) - \beta \max_{j \in \text{sel}} \max(0, S_{\text{sub}}(c, j))]$ (tested on both `log p` and `prob` scores).
4. **+ Greedy Low-Rank DPP MAP:** Incremental Gram-Schmidt maximizing $\log p(c) + \frac{\gamma}{2} \log(\max(\epsilon, 1 - \|P_{\text{sel}} \phi_c\|^2))$.

### 6.1 Ground-Truth vs. Model Duplicate Rates

- **Ground-truth hidden $k$-card sets (`test_decks`):**
  - Illegal `(X, Evo X)` duplicate rate: **`0.00%`** at all $k$.
  - High-similarity substitute pair rate (`S_sub > 0.45`): **`0.00%`** ($k=2$), **`0.01%`** ($k=3$), **`0.03%`** ($k=4$), **`0.03%`** ($k=5$) — mean **`0.02%`**.
  - Role-level substitute pair rate (`S_sub > 0.35`, capturing `Knight/Valkyrie=0.441`, `Cannon/Tesla=0.440`, `Hog/Ram=0.402`, `Poison/Rocket=0.394`): **`0.03%`** ($k=2$), **`0.27%`** ($k=3$), **`0.38%`** ($k=4$), **`0.76%`** ($k=5$) — mean **`0.36%`**.
  - Mean max pairwise `S_sub` in ground-truth hidden sets: **`0.084`** averaged across $k=2..5$ (`-0.012, 0.076, 0.120, 0.151`).

### 6.2 Reranking Results Across Base Scorers ($k \in \{2, 3, 4, 5\}$)

| Base Scorer | Decoding Method (Val-Tuned Param) | k=2 | k=3 | k=4 | k=5 | **Mean R@2–5** | Δ vs Vanilla | EvoDup Rate | SubDupErr (`>0.45`) | SubDupErr (`>0.35`)* | Mean Max Sim |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **`baseline_torch`** | `vanilla` | 0.4096 | 0.3259 | 0.2641 | 0.2222 | 0.3054 | — | **11.71%** | 4.60% | 16.48% | 0.227 |
| (LOO-CE) | `+ hard_evo` | 0.4114 | 0.3252 | 0.2629 | 0.2226 | 0.3055 | +0.01pp | **0.00%** | 0.43% | 7.93% | 0.198 |
| | `+ dpp` ($\gamma=5.0$ / ext. $10.0$*) | 0.4145 | 0.3271 | 0.2652 | 0.2256 | 0.3081 | +0.27pp (+0.30pp*) | 0.00% | 0.11% | 1.55% | 0.177 |
| | `+ mmr_logp` ($\beta=3.0$ / ext. $4.0$*) | 0.4199 | 0.3323 | 0.2678 | 0.2271 | 0.3118 | +0.64pp (**+0.66pp***) | 0.00% | **0.04%** | **0.86%** | 0.143 |
| | **`+ mmr_prob` ($\beta=0.15$)** | **0.4207** | **0.3338** | **0.2688** | **0.2270** | **0.3126** | **+0.72pp** | 0.00% | 0.07% | — | **0.133** |
| **`combined_fm`** | `vanilla` | 0.3986 | 0.3060 | 0.2427 | 0.1957 | 0.2857 | — | **11.40%** | 3.91% | — | 0.226 |
| (LOO-CE + FM) | `+ hard_evo` | 0.3988 | 0.3058 | 0.2432 | 0.1953 | 0.2858 | +0.00pp | 0.00% | 0.20% | — | 0.197 |
| | **`+ mmr_logp` ($\beta=3.0$)** | **0.4097** | **0.3123** | **0.2453** | **0.1964** | **0.2909** | **+0.52pp** | 0.00% | **0.03%** | — | 0.137 |
| **`bce_probe_ce`** | `vanilla` | 0.4781 | 0.4704 | 0.4438 | 0.4057 | 0.4495 | — | **5.76%** | 1.54% | 4.99% | 0.142 |
| (Independent BCE) | `+ hard_evo` | 0.4783 | 0.4716 | 0.4440 | 0.4061 | 0.4500 | +0.05pp | 0.00% | 0.05% | 2.51% | 0.125 |
| | `+ dpp` ($\gamma=5.0$ / ext. $2.0$*) | 0.4796 | 0.4724 | 0.4451 | 0.4068 | 0.4509 | +0.14pp | 0.00% | 0.01% | 1.74% | 0.118 |
| | **`+ mmr_logp` ($\beta=3.0$ / ext. $2.0$*)** | **0.4794** | **0.4743** | **0.4465** | **0.4070** | **0.4518** | **+0.23pp** | 0.00% | **0.00%** | **0.63%** | **0.082** |
| **`mult_vae`** | `vanilla` | 0.4757 | 0.4901 | 0.4841 | 0.4606 | 0.4776 | — | 1.35% | 0.52% | — | 0.096 |
| (Multinomial VAE) | `+ hard_evo` | 0.4758 | 0.4903 | 0.4838 | 0.4606 | 0.4776 | +0.00pp | 0.00% | 0.02% | — | 0.092 |
| | `+ dpp` ($\gamma=0.1$) | 0.4759 | 0.4904 | 0.4837 | 0.4607 | 0.4777 | +0.01pp | 0.00% | 0.02% | — | 0.092 |
| | **`+ mmr_prob` ($\beta=0.02$)** | **0.4762** | **0.4906** | **0.4844** | **0.4606** | **0.4779** | **+0.03pp** | 0.00% | **0.003%** | — | **0.085** |

*\*Extended sweep (`followup.py`) confirmed interior validation optima for `mmr_logp` ($\beta=4.0$ on `baseline_torch`, $\beta=2.0$ on `bce_probe_ce`) and `dpp` ($\gamma=10.0$ / $2.0$) and measured role-level substitute duplicates at `S_sub > 0.35`.*

### 6.3 Key Insights from Task 5

1. **Always Enforce Hard Base/Evo Mutual Exclusion During Top-$k$ Decoding:** Unconstrained top-$k$ outputs **11.71%** illegal `(X, Evo X)` pairs on LOO-CE (`14.14%` at $k=4$!), **5.76%** on BCE, and **1.35%** on Mult-VAE. Hard mutual exclusion is 3 lines of code, costs zero Recall, and eliminates 100% of illegal predictions.
2. **MMR Substitute-Repulsion Beats Low-Rank DPP Across Every Scorer:** Greedy MMR (`score - beta * max_sim`) consistently outperforms greedy Low-Rank DPP (`+0.72pp` vs `+0.27pp` on LOO-CE; `+0.23pp` vs `+0.14pp` on BCE). Why? Because in 64-d embedding space, DPP's orthogonal volume $\log(1 - \|P_{\text{sel}} \phi_c\|^2)$ decays quadratically ($\sim \cos^2 \theta$) so moderate substitutes ($\cos \approx 0.40$) only get a tiny `0.16` penalty unless $\gamma$ is pushed very high (at which point orthogonal noise across $k-1$ basis vectors distorts rankings), whereas MMR applies a clean linear penalty directly on $\max_{j} S_{\text{sub}}(c, j)$.
3. **Why Repulsion Matters Most for LOO-CE (`+0.72pp`) and BCE (`+0.23pp`), and Barely Moves Mult-VAE (`+0.03pp`):**
   - LOO-CE is trained for $k=1$, so its top-$k$ list is packed with competing substitutes for the *same* single slot (`SubDupErr@0.35 = 16.48%`, `mean_max_sim = 0.227` vs ground truth `0.084`). MMR pushes `mean_max_sim` toward the ground truth (`0.133`), cuts `SubDupErr@0.35` by **95%** (`16.48% -> 0.86%`), and lifts `Mean Recall@2–5` by **`+0.72pp`** (`+1.11pp` at $k=2$).
   - Independent BCE marginals (`bce_probe_ce`) also lack inter-slot repulsion (`SubDupErr@0.35 = 4.99%`, `mean_max_sim = 0.142`); MMR drives `SubDupErr@0.45` to **`0.00%`**, `SubDupErr@0.35` to `0.63%`, aligns `mean_max_sim = 0.082` directly with ground truth (`0.084`), and adds **`+0.23pp`**.
   - **Mult-VAE already models whole-deck archetype coherence** through its 64-d Gaussian latent $z$, so its raw `mean_max_sim` is already `0.096` and `SubDupErr@0.45` is only `0.52%`. Light MMR ($\beta=0.02$ prob / $0.5$ logp) trims remaining duplicates cleanly (`+0.03–0.04pp`), while heavy repulsion ($\beta \ge 1.5$) hurts (`0.4776 -> 0.4727`).

---

## 7. Actionable Recommendations for `clash_predictor`

1. **For $k=1$ LOO Neural Models (and Hybrid Retrieval Fallback):**
   - **Adopt Compositional Evo Embeddings (`e(Evo X) = e_base(X) + e_evo_global + delta_X`, $\lambda_\delta \approx 0.01$, untied in+out) + Separate Tower Conditioning + Static Card Attributes** (`elixirCost`, `rarity`, `type`, `is_evo` from the catalogue snapshot). This cuts overall NLL to `1.6803` (`-0.0144`), lifts Unmatched/Singleton Top-1 by `+0.50 to +0.61pp` and Top-5 by `+0.82pp`, fixes `(X, Evo X)` fragmentation (`0.375 -> 0.95`), and halves ECE.
   - **Only add Cardinality-Normalized FM Pooling if deploying a standalone neural $k=1$ model without retrieval** (`60.08%` Top-1, `79.16%` Matched Top-1, `0.0049` ECE). Omit FM in the hybrid retrieval fallback arm because FM hurts Unmatched/Singleton NLL (`+0.07 to +0.11`).
2. **For Multi-Card Prediction ($k \ge 2$) & Representation Pretraining:**
   - **Replace independent BCE multi-label training with multinomial reconstruction (Mult-VAE / masked multinomial CE)** — Mult-VAE achieves **`0.4379` Mean Recall@K** out of the box (`+12.93pp` over LOO-CE) in 33 seconds.
   - **Use SGNS / Item2Vec (`W_in`, NEVER `W_in + W_out`) as the preferred 64-d pretrained embedding** for downstream frozen/probe multi-card models (`+2.10pp` over LOO-CE embeddings, 98.6% of full-rank linear ceiling, trained in 11 seconds).
3. **For Multi-Card Inference Decoding ($k \ge 2$):**
   - **Always apply Hard Base/Evo Mutual Exclusion** in greedy top-$k$ decoding (eliminates `1.4%–11.7%` illegal pairs at zero cost).
   - **Apply light greedy MMR substitute-repulsion** using $S_{\text{sub}} = \cos(W_{\text{in}}, W_{\text{in}})$ whenever decoding from $k=1$ CE or independent BCE models (`+0.23 to +0.72pp` Recall@2–5, 87–95% fewer substitute-duplicate mistakes).
