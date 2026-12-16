# Clash Predictor — Literature Knowledge Base

This knowledge base synthesizes machine learning, recommender systems, network science, and game AI literature on the **general class of problems that share the mathematical shape of Clash Royale card prediction**: predicting the hidden elements of a fixed-size, unordered, human-constructed combinatorial set from a partial observation and side context.

Every note is mapped directly back to `clash_predictor`'s codebase (`clash_predictor/models/`, `clash_predictor/prediction/retrieval.py`, `clash_predictor/experiments/evaluation.py`) and empirical findings in `docs/research.md`.

---

## Navigation

| File | Scope |
| --- | --- |
| [experiments/SUMMARY.md](experiments/SUMMARY.md) | **Empirical synthesis of all 4 subagent studies (`exp01`–`exp04`)** on the canonical 50k `200k_evo` benchmark (confirmed wins, falsified ideas, unified architecture blueprint) |
| [problem_formulation.md](problem_formulation.md) | Formal mathematical shape of the card prediction task, the 7 isomorphic problem families, and theoretical explanations for `docs/research.md` Experiments #0–#20 |
| [paywalled.md](paywalled.md) | Tracker of relevant papers behind publisher paywalls (IEEE Xplore, ACM DL, Springer, Elsevier) encountered during search, with DOIs, access notes, and what to extract if full text is obtained |
| [topics/01_set_modeling_and_completion.md](topics/01_set_modeling_and_completion.md) | Deep Sets, Set Transformer, Wagstaff universal approximation bounds, Janossy Pooling, BRUNO, Neural Statistician, SetExpan, S2SRec2, NPA |
| [topics/02_basket_and_itemset_completion.md](topics/02_basket_and_itemset_completion.md) | EASE^R, SLIM, Mult-VAE, RecVAE, Within-Basket Recommendation (PerNIR, ReCANet), Simplicial Closure & Hyperedge Prediction (Benson et al., AHP, CASH, HEAT), Outfit FITB / Playlist Continuation / Bundle Completion |
| [topics/03_orderless_generative_and_masked_diffusion.md](topics/03_orderless_generative_and_masked_diffusion.md) | Orderless NADE, Autoregressive Diffusion Models (ARDM), Masked Diffusion (MDLM), Any-Order Autoregressive Models — unifying $k=1 \dots 7$ and joint coherent set generation |
| [topics/04_substitutes_complements_and_embeddings.md](topics/04_substitutes_complements_and_embeddings.md) | SGNS as PMI (Levy & Goldberg), Dual Embedding Space Model (Mitra), Item2Vec, Sceptre, Triple2Vec, SHOPPER, P-Companion, Low-Rank & Tensorized DPPs, Factorization Machines & DCN-v2 |
| [topics/05_losses_calibration_and_long_tail.md](topics/05_losses_calibration_and_long_tail.md) | Multilabel Reductions (Menon et al. 2019), Logit Adjustment (Menon et al. 2021), Asymmetric Loss (Ridnik et al. 2021), Base-rate dominance, Irreducible Bayes error ceiling & evaluation |
| [topics/06_retrieval_and_hybrid_models.md](topics/06_retrieval_and_hybrid_models.md) | kNN-LM (Khandelwal et al. 2020), Long-tail analysis of kNN-LMs, Smooth parametric/non-parametric interpolation vs. hard fallback for the ~60% singleton regime |
| [topics/07_ccg_and_game_draft_literature.md](topics/07_ccg_and_game_draft_literature.md) | Direct CCG & MOBA analogues: Clash Royale, Magic: The Gathering (Draftsim, Bertram CPR & Generalized Card Representations, Rigaux & Kashima), Hearthstone (Eger, Mora, Bhatt, Q-DeckRec, Dockhorn, Stiegler), MOBA drafting |

---

## Executive Synthesis: How Literature Explains Our Empirical Results

Our lab notebook (`docs/research.md`) uncovered several surprising empirical patterns. Literature from adjacent domains explains nearly all of them cleanly:

1. **Why Deep Sets (`embed -> sum -> MLP`) nearly ties 1L–4L Transformers (`Exp #3`, `Exp #19`):**
   - Wagstaff et al. (ICML 2019 / JMLR 2022) proved that continuous Deep Sets is a universal approximator on sets of max cardinality $N$ **as long as latent dimension $L \ge N$**. Here $N = 7$ (or $8$ with tower troop) while `embed_dim = 64` ($L \gg N$). Sum-pooling is *not* an expressivity bottleneck at set size 7; extra attention layers add variance and overfit faster.
2. **Why CE-trained 64-d embeddings beat a full $164 \times 164$ multi-hot linear probe by +7.4pp (`Exp #20`) and learn role substitutes like `Fireball ~ Rocket` (`Exp #6`):**
   - By Levy & Goldberg (NeurIPS 2014) and Mitra et al. (WWW 2016, DESM), softmax prediction with separate input/output embeddings ($W_{\text{in}}, W_{\text{out}}$) places **functional substitutes** (cards sharing similar 7-card contexts, e.g., `Zap` & `The Log`, `Knight` & `Valkyrie`) close in $W_{\text{in}}$, while **complements** (cards co-occurring in the same deck) align via inner product across $W_{\text{in}} \cdot W_{\text{out}}^\top$. Raw multi-hot regression conflates co-occurrence with base rates and misses second-order distributional equivalence.
3. **Why CE+softmax dominates at $k=1$ (41% vs 13% Top-1) while BCE+sigmoid dominates at $k \ge 2$ (`Exp #11`, `#13`, `#14`):**
   - Menon et al. (NeurIPS 2019, *Multilabel Reductions*) proved that **no single standard reduction is simultaneously optimal for Precision@$k$ and Recall@$k$**: unnormalized softmax cross-entropy over positive labels (Pick-All-Labels / PAL) optimizes Precision@$k$ and enforces winner-take-all competition, whereas independent BCE estimates calibrated marginals ($ECE = 0.0015$) but suffers from base-rate dominance and treats the $k$ missing cards as conditionally independent.
4. **Why exact retrieval gets 78–84% when matched but hard fallback hurts Top-5 (`Exp #9`, `#10`):**
   - In heavy-tailed regimes (~57–64% singleton decks), hard binary fallback (`if matches: return empirical counts else: neural`) throws away the neural prior when `matches` is small (e.g., 1–3 decks) and loses probability spread across plausible flex cards. **kNN-LM** (Khandelwal et al., ICLR 2020) and Bayesian/Dirichlet shrinkage interpolate $p = \lambda(n) p_{\text{retrieval}} + (1 - \lambda(n)) p_{\text{neural}}$ smoothly as a function of match count $n$ and embedding-space neighborhood similarity.
5. **Why `Knight` and `Evo Knight` had only `0.081` cosine similarity (`Exp #6`):**
   - Pure token-ID embeddings cannot share statistical strength across variants or survive card additions/meta shifts. Bertram et al. (IEEE CoG 2024 / *IEEE Trans. on Games* 2025) solve this via **generalized/compositional card representations** (e.g., `e(Evo X) = e(X) + e(Evo_modifier) + delta_X`, plus card attributes like elixir cost, role, and target type).

---

## Prioritized Literature-Backed Experiment Backlog & Status

All six backlog items have now been empirically investigated on a canonical shared benchmark (`200k_evo.json.gz`, 50k split: 40k train / 10k test). See [experiments/SUMMARY.md](experiments/SUMMARY.md) for the full cross-study comparison.

| Priority | Idea | Status & Empirical Verdict | Study |
| --- | --- | --- | --- |
| **1** | **EASE^R closed-form baseline** on the $V \times V$ Gram matrix with zero-diagonal constraint | **Verified (strong 116ms CPU baseline):** `47.90%` Top-1 / `69.95%` Top-5 / `40.62%` Mean R@K (+30 pp over co-occurrence). Drop reference tower to avoid collinearity; dedup training wins Unmatched singletons (+0.77–1.01 pp). | [exp01](experiments/exp01_easer_and_ceiling/REPORT.md) |
| **2** | **Smooth Bayesian / kNN-LM hybrid interpolation** (Tower-Aware EB + 6/7 Simplicial + `emb_sum` kNN-LM) | **Verified (largest overall win):** `65.98%` Top-1 / `81.95%` Top-5 / `1.460` NLL at 40k (`72.56%` Top-1 / `85.98%` Top-5 at 190k, zero retraining); `55.26%` Mean R@K with Orderless neural prior. | [exp03](experiments/exp03_hybrid_knn/REPORT.md) |
| **3** | **Orderless NADE (`PAL-N`) + SUBS `-inf` logit masking + Iterative/Beam Unmasking** | **Verified (unifies $k=1..7$ + huge joint coherence win):** SUBS adds +1.13 pp Unmatched Top-1 for free; Orderless NADE strictly beats BCE (`49.69%` Mean R@K); Beam-8/Greedy lifts Exact Full-Set Match at $k=5$ by +4.51 pp (+31% rel) & cuts anti-synergy >100×. *(ASL falsified.)* | [exp02](experiments/exp02_orderless_nade/REPORT.md) |
| **4** | **Compositional Evo/Attribute Embeddings, FM Pooling, Sep-Tower, SGNS vs. Mult-VAE vs. CE Probe** | **Verified with nuance:** Comp-Evo + Attrs + Sep-Tower lifts Evo Top-1 (+1.07 pp) & Unmatched Top-1 (+0.61 pp); `SGNS W_in` beats LOO-CE (+2.10 pp) on 64-d probe. **FM helps Matched (+1.30 pp, `60.08%` standalone) but hurts Unmatched — omit FM in hybrids.** | [exp04](experiments/exp04_embeddings_fm_dpp/REPORT.md) |
| **5** | **Low-Rank DPP / Substitute-Repulsion Reranker** | **Partially verified (superseded by Beam/Iterative Unmasking):** Hard Base/Evo mutual exclusion is mandatory; greedy MMR beats DPP (`+0.72 pp` on LOO-CE, `+0.23 pp` on BCE), but Orderless NADE iterative unmasking (`exp02`) is strictly stronger. | [exp04](experiments/exp04_embeddings_fm_dpp/REPORT.md) |
| **6** | **Empirical Bayes Ceiling & Stratified Diagnostics** | **Verified (reframed the bottleneck):** Repeated 7-card shells ($n \ge 5$) have `89.53%` Bayes Top-1 ($H=0.288$ nats) vs. `15.0%` ($H=1.97$ nats) on dedup flex shells — proving ~25 pp reducible memorization headroom on Matched decks. | [exp01](experiments/exp01_easer_and_ceiling/REPORT.md) |
