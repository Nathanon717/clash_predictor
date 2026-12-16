# 03 — Orderless Autoregressive Models & Discrete Masked Diffusion

## Why This Matters for `clash_predictor`

Our single sharpest architectural tension in `docs/research.md` (`Exp #11`, `#13`, `#14`, `#17`) is the **CE vs. BCE split across $k \in \{1..7\}$**:
- **Single-label CE (`k=1`):** Gets 41% Top-1 at $k=1$, but collapses at $k \ge 2$ (`13–15%` Recall@K) because it was only trained with 7-card contexts and has no joint multi-card generation mechanism.
- **Multi-label BCE (`k=1..7`):** Wins at $k \ge 2$ (`19–34%` Recall@K) with near-perfect marginal calibration (`ECE = 0.0015`), but collapses at $k=1$ (`12.6%` Top-1) and **factorizes the $k$ hidden cards as conditionally independent**:
  $$P_{\text{BCE}}(U \mid S) = \prod_{v \in U} P(v \mid S)$$
  That independence assumption is **structurally false** for Clash Royale decks! For example, if $S = \{\text{Hog Rider, Musketeer, Ice Golem}\}$ ($k=5$ hidden), `The Log`, `Zap`, and `Barbarian Barrel` might *each* have high marginal probability, yet virtually **no real deck runs all three** (negative correlation between substitutes), whereas if `Lava Hound` is predicted as hidden card #1, the probability of `Balloon` as hidden card #2 jumps massively (positive correlation between complements)!

The exact mathematical solution to predicting an **unordered set of arbitrary missing cardinality $k \in \{1..7\}$ with full joint dependencies** is **Orderless Autoregressive Modeling / Absorbing Masked Diffusion**.

---

## Key Papers

### 1. Orderless NADE: A Deep and Tractable Density Estimator
- **Citation:** Benigno Uria, Iain Murray, Hugo Larochelle. *A Deep and Tractable Density Estimator* (Deep / Orderless NADE). ICML 2014.
- **Access:** Open access — [arXiv:1310.1757](https://arxiv.org/abs/1310.1757).
- **Core Idea:** Standard autoregressive models fix a left-to-right order $\pi$, making arbitrary conditional queries $P(x_U \mid x_S)$ intractable. Orderless NADE trains a **single shared neural network across all $D!$ factorizations** simultaneously by sampling a random mask size $m \sim \text{Uniform}\{0, \dots, D-1\}$, observing $m$ variables $x_S$, and maximizing the scaled conditional log-likelihood of the remaining $k = D - m$ variables:
  $$\mathcal{L}_{\text{O-NADE}}(x) = \mathbb{E}_{m, S}\left[ \frac{D}{D - m} \sum_{j \in U} \log p_\theta(x_j \mid x_S) \right]$$
- **Why It Fits `clash_predictor` Like a Glove:**
  - Every deck has $D = 8$ unordered cards. Because we predict *categorical cards drawn without replacement* rather than binary pixels, the set-analog is: given $m$ revealed cards $S$, predict the next unrevealed card from the remaining $k = 8 - m$ hidden cards via **softmax cross-entropy**, weighting by $\frac{1}{k}$ (or sampling one random target from $U$ with softmax over $\mathcal{V} \setminus S$, which is an unbiased estimator of the exact $D!$-averaged negative log-likelihood of the entire 8-card set!).
  - Notice the stunning contrast with `Exp #17` (*Mask Distribution Squeeze*)! In `Exp #17`, hand-tuned `k_weights` (`[4,3,2,1,1,1,1]`) gave huge gains at $k=1$ empirically — Orderless NADE derives the **exact principled weighting** ($\propto 1/k$ per hidden card, or uniform over $m \in \{0..7\}$ with a single softmax target) directly from the chain rule of probability!
  - **At inference time:**
    - For $k=1$: a single forward pass gives exact $P(c_8 \mid S)$ with full softmax competition (recovering CE's 41% Top-1!).
    - For $k \ge 2$: you can EITHER read calibrated marginals directly OR run **$k$-step iterative autoregressive / beam decoding** ($c^{(1)} \sim P(\cdot \mid S)$, then $c^{(2)} \sim P(\cdot \mid S \cup \{c^{(1)}\})$, ..., up to 8 cards) to sample **coherent full 8-card decks** that automatically respect both synergy and non-redundancy!

### 2. Autoregressive Diffusion Models (ARDM)
- **Citation:** Emiel Hoogeboom, Alexey A. Gritsenko, Jasmijn Bastings, Ben Poole, Rianne van den Berg, Tim Salimans. *Autoregressive Diffusion Models*. ICLR 2022.
- **Access:** Open access — [arXiv:2110.02037](https://arxiv.org/abs/2110.02037).
- **Core Idea:** Proves that **Order-Agnostic Autoregressive Models (OA-ARM / Orderless NADE)** and **Discrete Absorbing Diffusion Models (D3PM-absorbing)** are mathematically equivalent formulations of the exact same variational lower bound! Shows that:
  1. Training with random subset masking and cross-entropy loss over masked elements maximizes a valid likelihood lower bound over unordered/arbitrary-order objects.
  2. At inference time, you can trade off accuracy vs. compute by unmasking 1 token at a time (exact joint modeling) or multiple tokens in parallel (fast approximate completion).

### 3. Simple and Effective Masked Diffusion Language Models (MDLM)
- **Citation:** Subham Sekhar Sahoo, Marianne Arriola, Yair Schiff, Aaron Gokaslan, Edgar Marroquin, Justin T. Chiu, Alexander Rush, Volodymyr Kuleshov. *Simple and Effective Masked Diffusion Language Models*. NeurIPS 2024.
- **Access:** Open access — [arXiv:2406.07524](https://arxiv.org/abs/2406.07524).
- **Core Idea:** Derives a clean, low-variance Rao-Blackwellized continuous-time masked diffusion objective that reduces to a **weighted mixture of classical masked prediction cross-entropy losses** on a standard encoder-only architecture, with **SUBS (SUBStitution) parameterization**:
  - Zero masking probabilities on already-unmasked tokens (exact carry-over, which in our setting is masking out already-seen cards and their Evo/base conflicts *inside the softmax logits during training*, not only at inference!).
  - Closes the perplexity gap with autoregressive models while supporting arbitrary conditioning masks.

### 4. Recent Bridges: Any-Order / Any-Subset Autoregressive & Learned-Order Masked Diffusion
- **Masked Diffusion Models are Secretly Learned-Order Autoregressive Models:** Garg et al., 2025 ([arXiv:2511.19152](https://arxiv.org/abs/2511.19152)) — shows that confidence-based unmasking (unmasking the highest-confidence hidden slot first!) dynamically discovers the optimal easy-to-hard inference order!
  - **Clash Royale intuition:** If the opponent has only played `Ice Spirit` + `Skeletons` ($m=2, k=6$), confidence-based unmasking first locks in the highest-certainty structural anchor (e.g., `The Log` or `Cannon`), then conditions on it to narrow down the win condition (`Hog Rider` vs. `X-Bow`), and leaves the ambiguous flex slot for last!
- **Any-Order GPT as Masked Diffusion Model:** 2025 ([arXiv:2506.19935](https://arxiv.org/abs/2506.19935)); **Autoregressive Models Rival Diffusion Models at ANY-ORDER Generation (A3):** Du et al., 2026 ([arXiv:2601.13228](https://arxiv.org/abs/2601.13228)) — clarifies when encoder-only masked architectures (like our `TorchModel` / `TransformerModel`) excel at arbitrary-subset infilling.

---

## Why Softmax-Over-Hidden-Set (Orderless NADE) Fixes Three Bugs in Our Current Pipeline

Look closely at what happens if we train a **single** model with the Orderless NADE / ARDM set objective:
For each training deck $(C, \tau)$ of 8 cards:
1. Sample revealed count $m \in \{1, \dots, 7\}$ (or $m \in \{0, \dots, 7\}$ if including tower-only prior!), and split $C = S \cup U$ with $|S| = m, |U| = k = 8 - m$.
2. **Mask out invalid logits during training** (already-seen cards $S$ and their base/Evo conflict tokens set to $-\infty$ before softmax — MDLM's SUBS constraint!). Currently `clash_predictor` only masks seen cards at inference (`retrieval.py` line 50), forcing the model to waste capacity learning not to output its own input!
3. Compute the **multi-positive softmax (normalized Pick-All-Labels / Orderless NADE)** loss:
   $$\mathcal{L}(S, U) = -\frac{1}{|U|} \sum_{u \in U} \log \frac{\exp(z_u)}{\sum_{v \in \mathcal{V}_{\text{valid}}(S)} \exp(z_v)}$$
   *(Or equivalently, sample one target $u \in U$ uniformly and apply standard `CrossEntropyLoss` over $\mathcal{V}_{\text{valid}}(S)$!)*
4. **Optionally pass $m$ (or $k = 8 - m$)** as a scalar/learned cardinality embedding so the network explicitly knows how many cards remain hidden.

### What this unlocks immediately:
- **One unified model for all $k \in \{1..7\}$** — no fragile two-model router (`README.md` lines 28–30).
- **Exact $k=1$ equivalence to CE+softmax** (zero Top-1 collapse at $k=1$).
- **Kills BCE base-rate dominance** because softmax forces cards to compete for probability mass at every $m$.
- **Exact coherent joint deck completion at $k \ge 2$:** Using beam search or Monte Carlo rollouts of length $k$ (unmasking one card per step, adding it to $S$, re-evaluating $P(\cdot \mid S \cup \{\hat{c}_1, \dots\})$), we can:
  - Generate the **top-$B$ most probable complete 8-card opponent decks** given partial play!
  - Compute **marginal probabilities $P(v \in U \mid S)$** by averaging over sampled/beam complete decks — which automatically obeys exact combinatorial constraints (total expected hidden cards = $k$, never co-predicting `Knight` + `Evo Knight`, suppressing redundant substitutes!).

---

## Implications & Actionable Takeaways for `clash_predictor`

1. **Top-priority modeling experiment:** Implement the **Orderless NADE / Masked-Logit Softmax** training loop (variable $m \in \{1..7\}$, $-\infty$ mask on seen cards & their variants in the logits, uniform target distribution over the $k$ hidden cards) and compare against both our `200k CE` model (at $k=1$) and our `ML BCE` model (at $k=1..7$ Recall@K and ECE).
2. **Test Confidence-Guided Iterative Unmasking / Beam Search at $k \ge 2$:** Measure whether beam-decoded complete decks (marginalized back to card scores, or evaluated via exact set-match / joint log-likelihood) outperform single-shot top-$k$ ranking.
3. **Logit-Masking During Training (SUBS):** Even in the existing LOO ($k=1$) CE trainer (`clash_predictor/models/base.py`), masking the 7 seen cards and their base/Evo variants to $-\infty$ *during training* is a 3-line change that aligns training and inference supports cleanly.

---

## Empirical Update (`exp02`, `exp03`)

- **All three predictions strongly confirmed (`exp02`):**
  1. **SUBS `-inf` training logit masking** is a zero-cost win: **`+1.13 pp` Unmatched Top-1 (`31.03% -> 32.16%`)**, `+1.37 pp` Unmatched Top-5, and `-0.086` Unmatched NLL.
  2. **Unified Orderless NADE (`PAL-N`)** strictly dominates multi-label BCE on both LOO (`+1.41–1.53 pp` Top-1, `-0.11` NLL, `~2x` better LOO ECE) and $k=1..7$ (`49.69%` Mean R@K, `ML-ECE = 0.0018`), beats standard LOO-CE on Unmatched singletons (`31.48%` vs `31.03%`), and pairs with Sub-Simplicial retrieval for **`55.26%` Mean R@K** (`exp03`). Adding an explicit `k`-cardinality embedding gave only a tiny $k=1$ NLL/ECE bump (`1.7537 -> 1.7501`).
  3. **Beam-8 / Greedy Iterative Unmasking** at $k \ge 2$ lifts Exact Full-Set Match at $k=5$ by **`+4.51 pp` (+31% rel, `14.55% -> 19.06%`)**, eliminates illegal base/Evo conflicts (`6.55% -> 0.00%`), cuts duplicate-role collisions **14×**, cuts anti-synergy pairs **>100×**, and raises verbatim real-deck validity to `58.25%` (matching ground truth `58.07%`). See [../experiments/exp02_orderless_nade/REPORT.md](../experiments/exp02_orderless_nade/REPORT.md).
