# 01 — Permutation-Invariant Set Modeling & Neural Set Completion

## Why This Matters for `clash_predictor`

An opponent's revealed cards $S \subset \mathcal{V}$ ($|S| \in \{1..7\}$) form an **unordered set** (the order in which cards were played may carry slight gameplay tempo signal in live matches, but deck membership itself is strictly permutation-invariant). Our current architectures in `clash_predictor/models/` are direct instantiations of the two canonical set-learning families:
- `TorchModel` (`clash_predictor/models/mlp.py`): `embed -> sum -> MLP` = **Deep Sets** ($\rho(\sum_{x \in S} \phi(x))$).
- `TransformerModel` (`clash_predictor/models/transformer.py`): `embed + CLS (no positional encoding) -> TransformerEncoder -> head` = **Set Transformer** (self-attention + seed/CLS pooling).

Understanding the theoretical expressivity and finite-sample tradeoffs of set architectures directly explains **Experiment #3** and **Experiment #19** in `docs/research.md`, where 1L–4L self-attention barely moved Top-1 (+0.15–0.32 pp) over sum pooling and hurt when embeddings were frozen.

---

## Key Papers

### 1. Deep Sets
- **Citation:** Manzil Zaheer, Satwik Kottur, Siamak Ravanbakhsh, Barnabas Poczos, Ruslan Salakhutdinov, Alexander J. Smola. *Deep Sets*. NeurIPS 2017.
- **Access:** Open access — [arXiv:1703.06114](https://arxiv.org/abs/1703.06114).
- **Core Idea:** Proves a representation theorem for permutation-invariant set functions: any set function $f(X)$ over countable domains can be decomposed as $f(X) = \rho\left(\sum_{x \in X} \phi(x)\right)$. Also introduces permutation-equivariant layers for set-to-set tasks and explicitly demonstrates **set expansion / completion** (predicting missing elements from a seed set of words/concepts) as a flagship application.
- **Relevance:** Our `TorchModel` is literally Deep Sets with $\phi = \text{nn.Embedding}$ and $\rho = \text{MLP}$.

### 2. On the Limitations of Representing Functions on Sets / Universal Approximation of Functions on Sets
- **Citations:**
  - Edward Wagstaff, Fabian B. Fuchs, Martin Engelcke, Ingmar Posner, Michael A. Osborne. *On the Limitations of Representing Functions on Sets*. ICML 2019. ([arXiv:1901.09006](https://arxiv.org/abs/1901.09006))
  - Edward Wagstaff, Fabian B. Fuchs, Martin Engelcke, Michael A. Osborne, Ingmar Posner. *Universal Approximation of Functions on Sets*. JMLR 2022. ([arXiv:2107.01959](https://arxiv.org/abs/2107.01959))
- **Access:** Open access (PMLR / JMLR / arXiv).
- **Core Idea:** Shows that Zaheer et al.'s fixed-dimension universal approximation relies on discontinuous mappings. For **continuous** mappings (neural networks), sum-pooling Deep Sets is a universal approximator over sets of maximum cardinality $N$ **if and only if the latent pooling dimension $L \ge N$** (with a sharp cliff when $L < N$). Also extends the analysis to **Janossy pooling** and attention-based architectures.
- **Direct Explanation of `docs/research.md` Exp #3:** In Clash Royale, max input set cardinality is $N = 8$ (7 playing cards + 1 tower troop), while our smallest `embed_dim` is $L = 64$ ($8\times$ larger than $N$!). Therefore, **sum pooling is NOT an expressivity bottleneck** for encoding a 7-card set — every higher-order card interaction is already representable in principle by `embed(64) -> sum -> MLP`. This explains why adding 1–4 Transformer layers in `Exp #3` gave only noise-level gains (+0.15–0.32 pp) and overfit faster at 4L.

### 3. Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks
- **Citation:** Juho Lee, Yoonho Lee, Jungtaek Kim, Adam R. Kosiorek, Seungjin Choi, Yee Whye Teh. *Set Transformer*. ICML 2019.
- **Access:** Open access — [arXiv:1810.00825](https://arxiv.org/abs/1810.00825).
- **Core Idea:** Replaces independent element-wise encoding + sum pooling with Set Attention Blocks (SAB, self-attention without positional encodings) and Pooling by Multihead Attention (PMA, using $k$ learned seed vectors — a multi-seed generalization of our single `CLS` token).
- **Relevance:** Notice two subtle differences from `clash_predictor/models/transformer.py`:
  1. Our `TransformerModel` uses a **single** CLS seed token (`tpe[:, 0] = 1`), whereas Set Transformer's PMA can use **$K$ seed vectors** (e.g., multiple latent "deck role slots" like win-condition, small spell, big spell, anti-air).
  2. When trained end-to-end (unfrozen embeddings) with careful regularization on large data, Set Transformer's explicit pairwise interaction inductive bias can still yield slightly better sample efficiency (`README.md` 73k benchmark: `transformer` 0.260 Top-1 vs `torch` 0.256 Top-1), though `Exp #3` and `Exp #19` confirm it is a minor lever compared to objective and representation quality.

### 4. Janossy Pooling: Learning Deep Permutation-Invariant Functions for Variable-Size Inputs
- **Citation:** Ryan L. Murphy, Balasubramaniam Srinivasan, Vinayak A. Rao, Bruno Ribeiro. *Janossy Pooling*. ICLR 2019.
- **Access:** Open access — [arXiv:1811.01900](https://arxiv.org/abs/1811.01900).
- **Core Idea:** Expresses any permutation-invariant function as an average over all permutations (or tractable $k$-ary tuples, "$k$-ary Janossy pooling") of a permutation-sensitive function $\vec{f}$. Shows that $k=1$ reduces to Deep Sets, $k=2$ explicitly aggregates all pairwise interactions $\sum_{i \ne j} \phi(x_i, x_j)$ (analogous to Factorization Machines / bilinear pooling), and canonical orderings (e.g., sorting cards by elixir cost or frequency!) provide a tractable approximation without losing permutation invariance.
- **Relevance:** $k=2$ Janossy pooling over 7 revealed cards has only $\binom{7}{2} = 21$ pairs — tiny and exact! And canonical ordering (e.g., sorting a partial deck by `(elixir_cost, card_id)`) allows any sequence/MLP model to remain strictly permutation-invariant.

### 5. Exchangeable Generative Set Models: Neural Statistician & BRUNO
- **Citations:**
  - Harrison Edwards, Amos Storkey. *Towards a Neural Statistician*. ICLR 2017. ([arXiv:1606.02184](https://arxiv.org/abs/1606.02184))
  - Iryna Korshunova, Jonas Degrave, Ferenc Huszár, Yarin Gal, Arthur Gretton, Joni Dambre. *BRUNO: A Deep Recurrent Model for Exchangeable Data*. NeurIPS 2018. ([arXiv:1802.07535](https://arxiv.org/abs/1802.07535))
- **Access:** Open access (arXiv / ICLR / NeurIPS).
- **Core Idea:** Applies de Finetti's theorem for exchangeable sequences: given a latent "set context" $z$ (in our domain, the hidden deck archetype / playstyle), elements are generated conditionally on $z$ (or sequentially with exact Bayesian updates as new elements arrive in BRUNO).
- **Relevance:** Directly models the **sequential reveal process** in a Clash Royale match: as the opponent reveals card 1, card 2, ..., card 7, the posterior belief over the latent deck archetype $p(z \mid x_1, \dots, x_m)$ sharpens via Bayesian updating, yielding calibrated predictions at every $m \in \{1..7\}$ from a single unified probabilistic model.

### 6. Applied Set Completion & Expansion Architectures
- **SetExpan:** Jiaming Shen, Zeqiu Wu, Dongming Lei, Jingbo Shang, Xiang Ren, Jiawei Han. *SetExpan: Corpus-Based Set Expansion via Context Feature Selection and Rank Ensemble*. ECML-PKDD 2017 ([arXiv:1910.08192](https://arxiv.org/abs/1910.08192)). Iteratively expands a small seed set by selecting informative context features and ensembling rankings to avoid semantic drift.
- **S2SRec2:** *S2SRec2: Set-to-Set Recommendation for Basket Completion with Recipe*. 2025 ([arXiv:2507.09101](https://arxiv.org/abs/2507.09101)). Uses a Set Transformer encoder-decoder with multi-task learning to complete an incomplete ingredient set into a cohesive target set (plus completeness prediction).
- **Neural Pattern Associator (NPA):** *Within-basket Recommendation via Neural Pattern Associator*. 2024 ([arXiv:2401.16433](https://arxiv.org/abs/2401.16433)). Uses **vector quantization (codebook of latent combination patterns / archetypes)** with attention lookup over an incomplete set — a direct architectural parallel to memorizing latent Clash Royale deck archetypes inside a neural network!

---

## Implications & Actionable Takeaways for `clash_predictor`

1. **Stop chasing deeper Transformer encoders on fixed embeddings.** Wagstaff et al. explain mathematically why `Exp #3` and `Exp #19` plateaued: at $N \le 8$ and $L = 64$, Deep Sets already has universal set-function capacity.
2. **Test Multi-Seed PMA or Prototype/Codebook Attention (NPA-style):** Instead of a single `CLS` token or deeper self-attention, pooling into $K$ learned archetype prototypes (or a discrete VQ codebook of meta deck patterns) aligns directly with how Clash Royale decks cluster around archetypes plus flex slots.
3. **Explicit Pairwise ($k=2$ Janossy / Bilinear) Pooling:** With at most 7 cards ($\le 21$ pairs), adding a lightweight pairwise interaction term $\sum_{i < j} (e_i \odot e_j)$ to `TorchModel` (equivalent to a Factorization Machine layer — see [Topic 04](04_substitutes_complements_and_embeddings.md)) costs almost zero parameters and avoids Transformer overfitting.
4. **Separate Tower Troop Conditioning:** Currently `tower_troop` is summed into the same bag as playing cards (`clash_predictor/data/encoding.py` line 45). Because the tower troop is a *distinct typed context variable* $\tau$, conditioning via FiLM (feature-wise linear modulation) or concatenating `e(tower)` after summing the playing cards preserves exact separation between card cardinality ($m=1..7$) and tower context.

---

## Empirical Update (`exp01`–`exp04`)

- **Separate Tower Conditioning confirmed (`exp04`):** Concatenating `e(tower)` separately instead of summing it into the playing-card bag gave a clean free win (`+0.30 pp` Top-1, `-0.0083` NLL, `ECE 0.0095 -> 0.0064`, `+0.88 pp` Evo Top-1).
- **$k=2$ Janossy / FM Pairwise Pooling bifurcated (`exp04`):** Pair-normalized FM pooling lifted standalone Matched Top-1 by `+1.30 pp` (`60.08%` combined standalone Top-1), **but degraded Unmatched/Singleton generalization** (`-0.50` to `-0.88 pp` Top-1, worse NLL). Keep pure Deep Sets sum-pooling (without FM) for hybrid retrieval-fallback backbones.
- **Open for future testing:** Multi-seed PMA and VQ-codebook archetype pooling (NPA-style) remain untested on this benchmark. See [../experiments/SUMMARY.md](../experiments/SUMMARY.md).
