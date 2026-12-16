# 06 — Retrieval-Augmented & Hybrid Parametric/Non-Parametric Models

## Why This Matters for `clash_predictor`

Our single largest accuracy jump in `docs/research.md` (`Exp #9` and `Exp #10`) came NOT from neural architecture tweaks, but from **hybrid retrieval + neural prediction**:
- **Exact retrieval** achieves **77.6%–83.6% Top-1** when it matches (`42.6%` of test contexts at 200k decks), beating the neural model even on those exact same matched decks (`~70.6%` neural vs. `77.6%` retrieval)!
- **Hard fallback** (`if matches: retrieval else: neural`, currently implemented in `clash_predictor/prediction/retrieval.py` lines 21–48) boosted Top-1 by **+2.98 pp** (`40.17% -> 43.15%`) and Top-3 by **+0.98 pp**, **but slightly hurt Top-5 (`62.04% -> 61.79%`)** because exact retrieval returns degenerate/sparse counts when match count `matches` is small (e.g., 1–3 matching decks have zero probability mass on ranks 2–5!).
- Meanwhile, **57.4%** of test contexts have **zero exact matches** (`singleton` decks), where neural fallback gets only `17.57%` Top-1.

This exact dichotomy — **memorizing high-frequency head structures while generalizing smoothly across a heavy-tailed long tail** — is the core subject of **Nearest-Neighbor / Retrieval-Augmented Neural Models (`kNN-LM`)** and **Bayesian non-parametric smoothing**.

---

## Key Papers

### 1. Generalization through Memorization: Nearest Neighbor Language Models (kNN-LM)
- **Citation:** Urvashi Khandelwal, Omer Levy, Dan Jurafsky, Luke Zettlemoyer, Mike Lewis. *Generalization through Memorization: Nearest Neighbor Language Models*. ICLR 2020.
- **Access:** Open access — [arXiv:1911.00172](https://arxiv.org/abs/1911.00172).
- **Core Idea:** Indexes every training context's neural representation $h(c_i)$ alongside its target token $w_i$ in a fast nearest-neighbor datastore. At inference time, retrieves the $K$ nearest training contexts by embedding distance $d(h(c), h(c_i))$, forms a non-parametric kernel-weighted distribution:
  $$p_{\text{kNN}}(y \mid c) \propto \sum_{(h_i, w_i) \in \mathcal{N}_K(c)} \mathbb{1}[w_i = y] \exp\left(-\frac{d(h(c), h_i)}{T}\right)$$
  and **linearly interpolates** it with the parametric neural distribution:
  $$p(y \mid c) = (1 - \lambda) p_{\text{neural}}(y \mid c) + \lambda p_{\text{kNN}}(y \mid c)$$
- **Why This Directly Upgrades `clash_predictor/prediction/retrieval.py`:**
  1. **Zero retraining needed to adapt to meta patches!** Updating the datastore with fresh battle logs immediately reflects a brand-new meta deck without retraining the neural weights!
  2. **Solves the 57.4% zero-match problem:** Even when an opponent's 7 revealed cards never appeared *exact-matched* in the training pool (a singleton deck), embedding-space kNN (or **6-of-7 card Hamming/Jaccard overlap** retrieval!) finds decks that differ by only 1 flex card (e.g., a deck running `Valkyrie` instead of `Knight` in the same Hog cycle shell), unlocking retrieval signal inside the 57.4% fallback tail!
  3. **Solves the Top-5 degradation in `Exp #10`:** Linear interpolation preserves the neural model's calibrated tail probabilities for ranks 2–5 instead of letting a 1-match retrieval zero them out!

### 2. Follow-Up Analyses of kNN-LM Mechanics & Long-Tail Behavior
- ***Re-visiting kNN-LM: Do Nearest Neighbor Language Models Really Improve Prediction for Low-Frequency Tokens?*** (arXiv) — shows that naive fixed-$\lambda$ kNN-LM helps memorized patterns and high-similarity contexts most, and warns that **adaptive $\lambda$** (depending on retrieval distance / match count / neural entropy) is crucial so noisy distant neighbors don't hurt genuinely novel inputs.
- ***Why do Nearest Neighbor Language Models Work?*** & ***Efficient Nearest Neighbor Language Models*** (ACL Anthology) — analyze the critical role of **retrieval temperature $T$**, representation geometry, and approximate nearest-neighbor indexing (FAISS / inverted card indices).

### 3. Empirical Bayes / Dirichlet-Prior Smoothing (Connecting Exact Counts to Neural Posteriors)
- Classical statistical language modeling and Bayesian non-parametrics (Dirichlet-Multinomial / Pitman-Yor smoothing) give the exact closed-form optimal interpolation weight $\lambda(n)$ as a function of exact match count $n$ (`matches` in `retrieval.py`!):
  $$p_{\text{EB}}(v \mid S) = \frac{n \cdot \hat{p}_{\text{retrieval}}(v \mid S) + \alpha \cdot p_{\text{neural}}(v \mid S)}{n + \alpha} = \frac{n}{n + \alpha} \hat{p}_{\text{retrieval}}(v \mid S) + \frac{\alpha}{n + \alpha} p_{\text{neural}}(v \mid S)$$
  where $\alpha > 0$ is the effective prior strength (a single scalar tuned on validation NLL / Top-1 / Top-5!).
- **Look how clean and principled this is:**
  - When $n = 0$ (unmatched singleton deck): $\lambda(0) = 0 \implies$ pure calibrated neural posterior (or soft kNN-backed posterior).
  - When $n = 1$ (only 1 matching deck in training): if $\alpha = 3$, the single observed match gets weight $1/4 = 25\%$ (boosting its candidate sharply for Top-1!) while the neural prior retains $75\%$ weight (keeping ranks 2–5 strong and fixing `Exp #10`'s Top-5 drop!).
  - When $n = 100$ (popular meta deck): $\lambda(100) = 100/103 \approx 97\% \implies$ converges smoothly to the empirical meta-deck distribution (`~83%` accurate!).

### 4. Multi-Tier Backoff Retrieval (Exact $\to$ 1-Card-Away Simplicial Neighbors $\to$ Neural)
- Combining **Benson et al. (PNAS 2018)** ([Topic 02](02_basket_and_itemset_completion.md)) with **kNN-LM** yields a three-tier hierarchical backoff over an inverted index of decks (fast over 200k–1M decks because each deck has only 8 cards):
  1. **Tier 1 (Exact subset match):** decks containing all $m$ seen cards (+ optional tower-troop weight — note `retrieval.py` currently ignores tower troop completely!).
  2. **Tier 2 (Fuzzy / $(m-1)$ overlap or embedding-space kNN):** decks containing $m-1$ of the $m$ seen cards (weighted by **substitute similarity** of the mismatched card, e.g., matching a `Knight` deck when the opponent played `Valkyrie` using our CE embedding cosine similarity from `Exp #6`!).
  3. **Tier 3 (Calibrated neural posterior):** temperature-scaled Orderless NADE / Deep Sets / EASE^R distribution.

---

## Implications & Actionable Takeaways for `clash_predictor`

1. **Immediate drop-in upgrade to `clash_predictor/prediction/retrieval.py`:**
   Replace the binary `if matches: ... else: model` switch with **Dirichlet / Empirical Bayes smoothing** $\frac{n \hat{p}_{\text{ret}} + \alpha p_{\text{neural}}}{n + \alpha}$ (using temperature-calibrated neural probabilities). Tune $\alpha$ on validation decks and check Top-1, Top-3, Top-5, and ECE simultaneously — this should beat *both* hard-hybrid Top-1 (`43.15%`) and neural-only Top-5 (`62.04%`)!
2. **Add Tower Troop Awareness to Retrieval:**
   Currently `retrieval.py` states *"Tower troop only affects model inference."* Weighting matching decks with the same tower troop higher (or adding an exact `(cards, tower)` tier backing off to cards-only) is trivial and leverages free signal.
3. **Implement Soft / Substitute-Aware kNN Retrieval (kNN-LM style) for the 57.4% Unmatched Tail:**
   Use our already-trained CE embeddings (`Exp #6`, where `Knight ~ Valkyrie = 0.496`, `Zap ~ The Log = 0.543`) to index training decks (via mean/sum deck embeddings or inverted index of $(m-1)$ overlaps) and retrieve soft neighbors when exact `matches` is low. This directly attacks the `17.57%` singleton-fallback bottleneck from `Exp #10`!
4. **Keep Retrieval Store Temporal / Patch-Fresh:**
   Because the Clash Royale meta shifts after every balance update, recency-weighted retrieval (`weight = exp(-age / half_life)`) using recorded UTC battle-time timestamps allows instant adaptation to meta shifts without retraining neural models.

---

## Empirical Update (`exp03`)

- **All three core upgrades strongly confirmed (`exp03`):**
  1. **Empirical Bayes Smoothing ($\alpha = 0.5$):** Even `n=1` exact matches are **88.15% accurate**, so optimal shrinkage is smaller than initially conjectured (`0.5` vs `3.0`) — preserving `88.13%` Top-1 on `n=1` while lifting `n=1` Top-5 by **`+8.04 pp`** (`88.15% -> 96.19%`) and cutting `n=1` NLL `1.984 -> 0.692` (overall Top-5 `+1.60 pp` over hard fallback).
  2. **Tower-Aware Retrieval ($\eta = 0.1$):** Free win overall (`65.57%` Top-1, `ECE = 0.0151`) and adds **`+0.63` to `+0.86 pp`** early-game ($k=5..7$ Recall@K).
  3. **Simplicial 6/7 + `emb_sum` kNN-LM + Scaling:** 6-of-7 neighbors lift coverage `60.57% -> 74.00%` (40k) / `73.25% -> 83.43%` (190k) and add `+2.5–3.3 pp` Top-1 in the 1-card-away ring; `emb_sum` (64-d) kernel-adaptive kNN-LM beats `penult` (128-d) and fixed-$\lambda$ kNN-LM, and is the only tier lifting $\ge 2$-cards-away deep singletons. Combined **All-3 Hybrid** hits **`65.98%` Top-1 / `81.95%` Top-5 / `1.460` NLL** at 40k, scaling to **`72.56%` Top-1 / `85.98%` Top-5 / `1.167` NLL** at 190k with **zero neural retraining**. Pairing Sub-Simplicial with an Orderless Variable-$k$ neural prior hits **`55.26%` Mean Recall@K** across $k=1..7$. See [../experiments/exp03_hybrid_knn/REPORT.md](../experiments/exp03_hybrid_knn/REPORT.md).
