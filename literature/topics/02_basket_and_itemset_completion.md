# 02 — Basket Completion, Collaborative Autoencoders & Hyperedge Prediction

## Why This Matters for `clash_predictor`

Viewed structurally, an 8-card Clash Royale deck is simultaneously:
1. **A shopping basket / implicit-feedback itemset** over a catalog of $|\mathcal{V}| \approx 160$ items (every deck is a binary row $x \in \{0, 1\}^{|\mathcal{V}|}$ with $\|x\|_0 = 8$).
2. **An 8-uniform hyperedge** $e \in \mathcal{E}$ on vertex set $\mathcal{V}$ (predicting the 8th card from 7 is **simplicial closure** / **incomplete hyperedge completion**).
3. **A combinatorial bundle / outfit / playlist**, where items must be jointly compatible and non-redundant.

This isomorphism gives us decades of battle-tested algorithms — including closed-form linear baselines and variational autoencoders that often **beat complex deep networks** on small-vocabulary itemset completion.

---

## Key Papers

### 1. EASE^R: Embarrassingly Shallow Autoencoders for Sparse Data
- **Citation:** Harald Steck. *Embarrassingly Shallow Autoencoders for Sparse Data*. WWW 2019.
- **Access:** Open access — [arXiv:1905.03375](https://arxiv.org/abs/1905.03375).
- **Core Idea:** Solves regularized linear item-item reconstruction $\min_B \|X - XB\|_F^2 + \lambda \|B\|_F^2$ subject to **$\text{diag}(B) = 0$** (preventing the trivial identity solution where an item predicts itself). The exact global optimum has a **closed-form solution** via a single matrix inversion of the $V \times V$ Gram matrix $G = X^\top X$:
  $$P = (G + \lambda I)^{-1}, \qquad B = I - P \cdot \text{diag}(1 / \text{diag}(P))$$
- **Why This Is Huge for `clash_predictor`:**
  - Our vocabulary is only $V \approx 164$! Inverting a $164 \times 164$ matrix takes **under 1 millisecond** on CPU!
  - In `docs/research.md` `Exp #20`, the `multi-hot` linear probe scored poorly (`0.2226`) likely because it was trained with SGD + independent BCE without EASE^R's exact zero-diagonal closed-form Ridge inversion (which explicitly computes partial correlations / precision-matrix entries, suppressing spurious marginal popularity correlations!).
  - EASE^R handles **any $k \in \{1..7\}$ automatically** by multiplying the partial multi-hot vector $x_S$ by $B$, and has only **one hyperparameter ($\lambda$)**!

### 2. SLIM: Sparse Linear Methods for Top-N Recommender Systems
- **Citation:** Xia Ning, George Karypis. *SLIM: Sparse Linear Methods for Top-N Recommender Systems*. IEEE ICDM 2011, pp. 497–506.
- **Access:** Official IEEE Xplore paywalled (`10.1109/ICDM.2011.134`), author/UMN mirrors & official code open ([paywalled.md](../paywalled.md)).
- **Core Idea:** Precursor to EASE^R using Elastic Net ($\ell_1 + \ell_2$) regularization with $W \ge 0$ and $\text{diag}(W) = 0$. Sparsity ($\ell_1$) acts as automatic feature selection, isolating the exact core synergy partners of each card.

### 3. Mult-VAE / Mult-DAE: Variational Autoencoders for Collaborative Filtering
- **Citation:** Dawen Liang, Rahul G. Krishnan, Matthew D. Hoffman, Tony Jebara. *Variational Autoencoders for Collaborative Filtering*. WWW 2018.
- **Access:** Open access — [arXiv:1802.05814](https://arxiv.org/abs/1802.05814).
- **Core Idea:** Models a binary itemset $x \in \{0, 1\}^V$ with a latent Gaussian variable $z \in \mathbb{R}^d$ (capturing latent deck archetype) and a **multinomial likelihood** (softmax over all $V$ items, NOT Gaussian MSE or independent Bernoulli BCE!). Shows theoretically and empirically that **multinomial likelihood vastly outperforms logistic (BCE) and Gaussian losses** for Top-$N$ itemset completion because the softmax forces probability mass to compete across the catalog. Uses KL annealing ($\beta < 1$) and input dropout (denoising, which naturally simulates hiding $k \in \{1..7\}$ cards!).
- **Follow-up — RecVAE:** Ilya Shenbin, Anton Alekseev, Elena Tutubalina, Valentin Malykh, Sergey I. Nikolenko. *RecVAE: A New Variational Autoencoder for Top-N Recommendations*. WSDM 2020 ([arXiv:1912.11160](https://arxiv.org/abs/1912.11160)). Improves Mult-VAE via a composite prior, alternating encoder/decoder updates, and adaptive $\beta$ scaling.
- **Direct Connection to `clash_predictor`:** Mult-VAE/Mult-DAE with **multinomial loss + variable input masking** is the exact missing bridge between our single-label CE model and our multi-label BCE model! Notice how `docs/research.md` `Exp #11` used independent **BCE** for variable masking and saw Top-1 collapse (`12.37%` vs `39.17%`), whereas Mult-DAE/Mult-VAE uses **multinomial softmax cross-entropy** over all hidden cards simultaneously!

### 4. Within-Basket Recommendation & Reality Checks
- **PerNIR:** Mozhdeh Ariannezhad, Ming Li, Sebastian Schelter, Maarten de Rijke. *A Personalized Neighborhood-based Model for Within-basket Recommendation in Grocery Shopping*. ACM WSDM 2023 (`10.1145/3539597.3570417`, UvA OA). Shows that **simple neighborhood / retrieval-style models** are extraordinarily competitive with complex deep models for within-basket completion (echoing our `Exp #9–#10`!).
- **A Next Basket Recommendation Reality Check:** Ming Li, Sami Jullien, Mozhdeh Ariannezhad, Maarten de Rijke. *ACM TOIS* 2023 (`10.1145/3587153`, arXiv preprint). Demonstrates that aggregate Recall@$K$ hides huge differences between **memorized/repeat items** and **novel/exploration items** — directly mirroring our finding in `Exp #10` that overall 40.2% Top-1 hides a massive split between ~70.6% on repeated meta decks and 17.6% on unseen singleton decks!
- **DREAM / ReCANet:** Feng Yu et al. (SIGIR 2016, `10.1145/2911451.2914683`); Mozhdeh Ariannezhad et al. (SIGIR 2022, `10.1145/3477495.3531991`). Study temporal basket sequences (relevant if we ever incorporate a player's *previous match history* or opponent-tag personalization, though our current task is single-match cold-start opponent prediction).

### 5. Simplicial Closure & Higher-Order Hyperedge Prediction
- **Simplicial Closure and Higher-Order Link Prediction:** Austin R. Benson, Rediet Abebe, Michael T. Schaub, Ali Jadbabaie, Jon Kleinberg. *PNAS* 115(48), 2018. Open access — [arXiv:1802.06916](https://arxiv.org/abs/1802.06916).
  - **Core Insight:** Formalizes predicting missing higher-order group interactions (simplices / hyperedges) from observed lower-order subsets. Proves that **local higher-order neighborhood features** (e.g., how many observed decks contain 6 of the 7 revealed cards plus candidate $v$) carry dramatically stronger signal than pairwise graph features or long-range paths.
- **AHP (Adversarial Hyperedge Prediction):** *AHP: Learning to Negative Sample for Hyperedge Prediction*. 2022 ([arXiv:2204.06353](https://arxiv.org/abs/2204.06353)). Highlights that **hard negative sampling** (e.g., substituting 1 valid card with a plausible wrong card of the same role) is critical for training hyperedge discriminators — random negative sampling produces weak decision boundaries.
- **CASH:** *Enhancing Hyperedge Prediction with Context-Aware Self-Supervised Learning* (arXiv). Uses masked hyperedge self-supervision to learn group-wise node representations.
- **HEAT:** *Hyperedge Attention Networks* (arXiv). Attention over qualified/typed hyperedges (maps cleanly to Clash Royale decks where slots have implicit/explicit qualifiers like `Evo` slot and `Tower Troop`).

### 6. Parallel Cross-Domain Benchmarks: Outfit FITB, Playlist Continuation & Bundle Completion
- **Outfit Completion (Fill-in-the-Blank / FITB):** Polyvore Outfits / IQON3000 benchmarks — structurally identical to leave-one-card-out (`7 cards -> 8th card`), where items belong to functional slots (top, bottom, shoes, bag = win-condition, small spell, big spell, tank) and must be compatible rather than similar.
- **Spotify Million Playlist Dataset (ACM RecSys Challenge 2018):** Seed-set continuation (predict hidden tracks given $m$ seed tracks), where **hybrid retrieval + denoising autoencoder / EASE^R + reranking** ensembles consistently won!
- **Bundle Recommendation Survey:** *A Survey on Bundle Recommendation: Methods, Applications, and Challenges* (arXiv) — synthesizes bundle/set completion, emphasizing that **intra-set cohesion + role diversity** must be optimized jointly, not via independent item scoring.

---

## Implications & Actionable Takeaways for `clash_predictor`

1. **Immediate 1-hour baseline: Implement EASE^R** on `clash_predictor` training decks (with tower troop included as a column in $X$, zero-diagonal constraint on $B$, tune single scalar $\lambda \in [1, 10^4]$). Evaluate on both LOO ($k=1$) and `Recall@K` ($k=1..7$). Because $V \approx 164$, exact Gram inversion is instantaneous and will tell us immediately how much non-linearity our neural models are actually adding over optimal linear partial correlations!
2. **Test Mult-DAE / Mult-VAE (Multinomial Loss with Variable Masking):** Instead of independent BCE (`Exp #11`), train our existing `TorchModel` / VAE with **multinomial cross-entropy** over the hidden $k$ cards (`target_dist = y_hidden / k`, loss = $-\sum_v \text{target\_dist}_v \log \text{softmax}(z)_v$) while randomly masking $k \in \{1..7\}$ cards per epoch. This directly tests Liang et al.'s (2018) central finding on our exact problem!
3. **Always stratify evaluation by Repeated vs. Singleton decks** (following Li et al., TOIS 2023) so future improvements on the 17.6% singleton fallback ceiling are directly visible rather than masked by popular meta-deck memorization.
4. **Local Simplicial Features (Benson et al., 2018):** Exact retrieval currently only looks for decks containing *all* $m$ seen cards (`seen.issubset(deck["cards"])`). Incorporating $(m-1)$-subset matches (decks sharing 6 of 7 revealed cards — simplicial neighbors!) is theoretically justified by Benson et al.'s local higher-order closure principle and can lift retrieval coverage dramatically.

---

## Empirical Update (`exp01`, `exp03`, `exp04`)

- **EASE^R verified (`exp01`):** Fits in **~116 ms on CPU** and reaches **`47.90%` LOO Top-1 / `69.95%` Top-5 / `40.62%` Mean Recall@K** ($\lambda=300$) on canonical 50k (+30 pp over raw co-occurrence). **Critical caveat caught:** including all 4 one-hot tower columns induces exact rank deficiency ($\sum_c x_c = 8 = 8\sum_t x_t$) and collapses Mean R@K by `-7.70 pp`; dropping the reference tower (`Tower Princess`) fixes it cleanly. **Bonus discovery:** deduplicated EASE^R beats raw EASE^R on Unmatched singletons (`+0.77` to `+1.01 pp` Top-1, `+2.06` to `+2.72 pp` Top-5).
- **Mult-VAE verified (`exp04`):** Achieves **`43.79%` Mean Recall@K** (`+12.93 pp` over LOO-CE) and `44.65%` LOO Top-1, though Unified Orderless NADE (`exp02`: `49.69%` Mean R@K / `57.65%` LOO Top-1) beats it across the board.
- **Stratified Evaluation & Simplicial Neighbors confirmed (`exp01`, `exp03`):** 6-of-7 simplicial neighbors lift coverage from `60.57% -> 74.00%` (50k) and `72.38% -> 83.02%` (200k), rescuing **34–39% of the unmatched tail** and adding `+2.5–3.3 pp` Top-1 in the 1-card-away ring. See [../experiments/SUMMARY.md](../experiments/SUMMARY.md).
