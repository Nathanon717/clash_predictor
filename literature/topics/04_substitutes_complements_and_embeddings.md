# 04 — Substitutes vs. Complements, Dual Embedding Spaces & Combinatorial Interactions

## Why This Matters for `clash_predictor`

Two of the most revealing empirical discoveries in `docs/research.md` are about **representation geometry**:
1. **Experiment #6 (Embeddings):** Our CE-trained 64-d embeddings clustered **functional substitutes** — cards that *rarely appear together in the same deck* (`Fireball / Rocket: 0.657`, `Zap / The Log: 0.543`, `Knight / Valkyrie: 0.496`, `Hog Rider / Battle Ram: 0.495`) — and even supported role analogies (`Fireball - Zap + The Log ≈ Poison/Rocket`). Meanwhile, `Knight / Evo Knight` had only `0.081` cosine similarity!
2. **Experiment #20 (Linear Probe):** Frozen 64-d CE embeddings (`0.2961`) crushed a full $164 \times 164$ multi-hot linear model (`0.2226`) by +7.4 pp.

This is a **textbook phenomenon** in distributional semantics and e-commerce recommendation: the fundamental distinction between **substitutes** (paradigmatic / role equivalence) and **complements** (syntagmatic / within-set synergy).

---

## Key Papers

### 1. Neural Word Embedding as Implicit Matrix Factorization
- **Citation:** Omer Levy, Yoav Goldberg. *Neural Word Embedding as Implicit Matrix Factorization*. NeurIPS 2014.
- **Access:** Open access — [NeurIPS 2014 Proceedings](https://proceedings.neurips.cc/paper/2014/hash/feab05aa91085b7a8012516bc3533958-Abstract.html).
- **Core Idea:** Proves that Skip-Gram with Negative Sampling (SGNS) implicitly factorizes the **shifted Pointwise Mutual Information (PMI)** matrix $M_{ij} = \text{PMI}(i, j) - \log k$ via two distinct matrices: input embeddings $W \in \mathbb{R}^{V \times d}$ and context/output embeddings $C \in \mathbb{R}^{V \times d}$.
- **Why This Explains `Exp #6` & `#20`:**
  - In our `TorchModel`, `self.embed` is $W$ and the final linear projection (composed with the MLP) plays the role of $C$.
  - Two cards $a, b$ get high cosine similarity in $W$ (`Fireball` & `Rocket`) **not** because they co-occur in the same deck (they almost never do!), but because they have **high second-order distributional equivalence** — they predict the exact same surrounding 7-card contexts!
  - Conversely, **complements** (cards played *together* in the same deck, like `Lava Hound` + `Balloon`) have high cross-space inner product $w_a^\top c_b$, NOT necessarily high $w_a^\top w_b$!
  - Raw co-occurrence matrices conflate popularity bias with synergy; shifted PMI / softmax normalization removes marginal frequency inflation (explaining why `Exp #20`'s CE embeddings beat raw multi-hot by +7.4 pp).

### 2. A Dual Embedding Space Model (DESM)
- **Citation:** Bhaskar Mitra, Eric Nalisnick, Nick Craswell, Rich Caruana. *A Dual Embedding Space Model for Document Ranking*. WWW 2016 / arXiv 2016.
- **Access:** Open access — [arXiv:1602.01137](https://arxiv.org/abs/1602.01137).
- **Core Idea:** Explicitly operationalizes the $W_{\text{in}}$ vs. $W_{\text{out}}$ duality:
  - $W_{\text{in}} \cdot W_{\text{in}}^\top$ measures **substitutability** (same functional role / interchangeable).
  - $W_{\text{in}} \cdot W_{\text{out}}^\top$ measures **complementarity** (appears together in the same context/set).
- **Relevance:** When inspecting or regularizing `clash_predictor` embeddings, **never tie input and output embedding matrices ($W_{\text{in}} = W_{\text{out}}$) carelessly**! Weight tying forces $w_a^\top w_b$ to be large for complements (co-occurring cards), which directly fights the substitutability geometry (where `Fireball` and `Rocket` need similar $w$ yet must *repel* each other in prediction!). Keeping $W_{\text{in}} \ne W_{\text{out}}$ lets the model cleanly separate "plays the same role as" from "belongs in a deck with".

### 3. Item2Vec & Sceptre & Triple2Vec & P-Companion
- **Item2Vec:** Oren Barkan, Noam Koenigstein. *Item2Vec: Neural Item Embedding for Collaborative Filtering*. IEEE MLSP 2016 ([arXiv:1603.04259](https://arxiv.org/abs/1603.04259)). Applies SGNS directly to unordered itemsets/baskets (infinite window = all pairs in a basket). Directly tests Hypothesis #3 in `docs/research.md` ("Skip-gram / direct co-occurrence training produces better embeddings than CE loss").
- **Sceptre:** Julian McAuley, Rahul Pandey, Jure Leskovec. *Inferring Networks of Substitutable and Complementary Products*. ACM KDD 2015 ([arXiv:1506.08839](https://arxiv.org/abs/1506.08839)). Foundational framework separating directed substitute graphs from complement graphs.
- **Triple2Vec:** Mengting Wan, Di Wang, Jie Liu, Paul N. Bennett, Julian McAuley. *Representing and Recommending Shopping Baskets with Complementarity, Compatibility, and Loyalty*. ACM CIKM 2018 (`10.1145/3269206.3271786`, UCSD OA PDF). Embeds `(item_i, item_j, basket/context)` triples to capture **within-basket complementarity** explicitly rather than conflating it with user-level similarity.
- **BB2vec:** Ilya Trofimov. *Inferring Complementary Products from Baskets and Browsing Sessions*. 2018 ([arXiv:1809.09621](https://arxiv.org/abs/1809.09621)). Uses dual-space embeddings on basket data specifically for complementary item prediction and cold-start handling.
- **P-Companion:** Junheng Hao et al. *P-Companion: A Principled Framework for Diversified Complementary Product Recommendation*. ACM CIKM 2020 (`10.1145/3340531.3412732`, Amazon Science OA). Key insight: **complementary recommendations must be diversified across functional item types** (don't recommend 3 different small spells when a partial deck is missing a small spell, a building, and a win condition!).

### 4. SHOPPER: A Probabilistic Model of Consumer Choice with Substitutes and Complements
- **Citation:** Francisco J. R. Ruiz, Susan Athey, David M. Blei. *SHOPPER: A Probabilistic Model of Consumer Choice with Substitutes and Complements*. *The Annals of Applied Statistics* 2020.
- **Access:** Open access preprint — [arXiv:1711.03560](https://arxiv.org/abs/1711.03560).
- **Core Idea:** A sequential probabilistic basket-generation model that explicitly parameterizes each item $i$ with two vectors: a **choice embedding** $\rho_i$ and a **context/interaction embedding** $\alpha_i$, modeling the conditional probability of adding item $c$ to partial basket $S$ via $\rho_c^\top \left(\frac{1}{|S|} \sum_{j \in S} \alpha_j\right) + \text{popularity/cost terms}$. Proves mathematically how **substitutes** emerge (items with similar $\rho$ compete in the softmax denominator!) while **complements** emerge (items with positive $\rho_c^\top \alpha_j$ boost each other!).
- **Relevance:** SHOPPER is an interpretable, probabilistically principled cousin of our `TorchModel` that also natively incorporates item cost (elixir cost!) as a structured covariate.

### 5. Determinantal Point Processes (DPPs) for Combinatorial Set Completion
- **Low-Rank Factorization of Determinantal Point Processes:** Mike Gartrell, Ulrich Paquet, Noam Koenigstein. AAAI 2017 ([arXiv:1602.05436](https://arxiv.org/abs/1602.05436)).
- **Tensorized Determinantal Point Processes for Recommendation:** Romain Warlop, Jérémie Mary, Mike Gartrell. ACM KDD 2019 (`10.1145/3292500.3330968` — paywalled, see [paywalled.md](../paywalled.md)).
- **Learning Nonsymmetric Determinantal Point Processes:** Mike Gartrell et al., NeurIPS 2019 ([arXiv:1905.12962](https://arxiv.org/abs/1905.12962)).
- **Core Idea:** A DPP defines a probability distribution over subsets $Y \subseteq \mathcal{V}$ proportional to $\det(L_Y)$, where $L = V V^\top$ is a low-rank kernel matrix. Crucially:
  - Standard symmetric DPPs capture **repulsion between substitutes** (two items with parallel vectors $v_i \approx v_j$ yield $\det \approx 0$, automatically preventing a deck from containing two identical-role cards!).
  - **Nonsymmetric DPPs** ($L = V V^\top + B C^\top - C B^\top$) capture **BOTH repulsion (substitutes) AND positive attraction (complements)** simultaneously in a tractable closed-form conditional distribution $P(U \mid S)$!
  - And with $V \approx 164$, exact DPP matrix determinants and conditional kernels are trivially fast!

### 6. Explicit Higher-Order Feature Interactions: Factorization Machines & DCN-v2
- **Factorization Machines (FM):** Steffen Rendle. IEEE ICDM 2010 (`10.1109/ICDM.2010.127`, author PDF OA). Models all $\binom{V}{2}$ pairwise card interactions in $O(d \cdot |S|)$ time via $\frac{1}{2}\sum_{f=1}^d \left[\left(\sum_{i \in S} v_{i,f}\right)^2 - \sum_{i \in S} v_{i,f}^2\right]$ — notice this is just **two lines of PyTorch** added alongside `emb.sum(1)` in `clash_predictor/models/mlp.py`!
- **DCN V2 (Improved Deep & Cross Network):** Ruoxi Wang et al. WWW 2021 ([arXiv:2008.13535](https://arxiv.org/abs/2008.13535)). Learns explicit bounded-degree polynomial feature crosses (2-way, 3-way, 4-way card synergies) via low-rank cross layers — far more parameter-efficient for binary multi-hot sets than deep self-attention.

---

## Implications & Actionable Takeaways for `clash_predictor`

1. **Do NOT tie input and output embeddings** (`embed.weight` vs. `head.weight`), because input space learns *substitutability* while input-to-output cross-space learns *complementarity* (Levy & Goldberg 2014; Mitra et al. 2016; Ruiz et al. 2020).
2. **Fix the `Knight / Evo Knight` (`0.081` cosine sim) bug via compositional embeddings:**
   Parameterize $e(\text{Evo } X) = e_{\text{base}}(X) + e_{\text{evo\_global}} + \delta_X$ with $\ell_2$ regularization on $\delta_X$ (shrinking rare Evo tokens toward their base card while allowing genuine meta divergences where supported by data). Optionally add static card attributes (elixir cost, card type = troop/spell/building, rarity) via linear projection — see also Bertram et al. in [Topic 07](07_ccg_and_game_draft_literature.md).
3. **Add a 2-line Factorization Machine pooling branch to `TorchModel`:**
   Concatenate `sum_pool = emb.sum(1)` with `fm_pool = 0.5 * (sum_pool.pow(2) - emb.pow(2).sum(1))` before the MLP. This gives exact second-order pairwise synergy features across all $\binom{|S|}{2}$ revealed card pairs with zero extra embedding parameters!
4. **Test Low-Rank Nonsymmetric DPP or SGNS/Item2Vec Pretraining:**
   - Directly resolves `docs/research.md` Hypothesis #3 (SGNS vs. LOO-CE embeddings).
   - A Nonsymmetric DPP on $|\mathcal{V}| \approx 164$ is exact, tiny, and natively outputs joint conditional distributions $P(U \mid S)$ that enforce both synergy and role non-redundancy!

---

## Empirical Update (`exp04`, `exp02`)

- **Dual-Space Theory Confirmed (`exp04`):** Averaging `SGNS W_in + W_out` collapsed the frozen 64-d linear probe by **`-4.86 pp`** (`0.4346 -> 0.3860`), directly proving DESM's input/output separation.
- **SGNS (`Item2Vec`) Beats LOO-CE on Linear Probe (`exp04`):** `sgns_w_in` scored **`0.4346`** Mean R@K vs `0.4136` for LOO-CE (**`+2.10 pp`**, capturing 98.6% of full-rank 180-d ceiling) and naturally learned `0.676` `(X, Evo X)` cosine sim (`Knight/Evo Knight = 0.904`) without explicit Evo tying.
- **Compositional Evo Embeddings + Static Attributes Confirmed (`exp04`):** Lifted `(X, Evo X)` cosine sim from `0.375 -> 0.93–0.97`, boosted **Evo Top-1 (`+1.07 pp`)**, halved `evo_to_base_confusion` (`2.59% -> 1.51%`), and improved **Unmatched Top-1 (`+0.61 pp`)** & **ECE (`-39%`)**.
- **FM Pooling Nuance (`exp04`):** Normalized FM boosts standalone Matched memorization (`+1.30 pp`, reaching `60.08%` combined standalone Top-1) **but hurts Unmatched singletons (`-0.50` to `-0.88 pp`)** — omit FM in hybrid retrieval-fallback backbones.
- **MMR vs. Low-Rank DPP vs. Iterative Unmasking (`exp04`, `exp02`):** Hard Base/Evo mutual exclusion is mandatory (removes up to `14.1%` illegal duplicates); greedy MMR beats Low-Rank DPP on single-shot scorers (`+0.72 pp` on LOO-CE, `+0.23 pp` on BCE), but **Orderless NADE iterative unmasking (`exp02`)** is strictly superior for joint multi-card coherence. See [../experiments/exp04_embeddings_fm_dpp/REPORT.md](../experiments/exp04_embeddings_fm_dpp/REPORT.md).
