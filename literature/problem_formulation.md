# Problem Formulation & Cross-Domain Isomorphisms

## 1. Exact Mathematical Shape of `clash_predictor`

Let $\mathcal{V}$ be a finite discrete catalogue of playing cards ($|\mathcal{V}| \approx 120\text{--}160$, including evolution variants `Evo X` linked to base cards `X`) and $\mathcal{T}$ be a small set of side-context tokens (tower troops, $|\mathcal{T}| \approx 4$).

A valid Clash Royale deck is a **fixed-cardinality, unordered subset without replacement** paired with context:
$$D = (C, \tau), \quad C \subset \mathcal{V}, \quad |C| = 8, \quad \tau \in \mathcal{T}$$
subject to domain structural constraints:
- **Base-card uniqueness:** at most one token per base card (a deck cannot contain both `Knight` and `Evo Knight`).
- **Variant cardinality cap:** at most a small number of active evolution slots per deck.
- **Latent combinatorial structure:** human-built decks satisfy implicit *functional role coverage* (win condition, small spell, big spell, anti-air, mini-tank, building/cycle), *resource curve* (average elixir cost), and *synergy cliques* (e.g., `Hog Rider` + fast cycle; `Lava Hound` + `Balloon`), all shifting over time across balance patches ("meta drift").

At inference time, we observe an unordered revealed subset $S \subset C$ of size $m = |S| \in \{1, \dots, 7\}$ and the tower troop $\tau$, and must infer the hidden complement $U = C \setminus S$ of size $k = 8 - m$:

1. **Marginal prediction:** estimate $P(v \in U \mid S, \tau)$ for every valid candidate $v \in \mathcal{V}_{\text{valid}}(S)$.
2. **Joint set completion:** estimate the full distribution $P(U \mid S, \tau)$ over coherent $k$-card completions (critical when $k \ge 2$, because hidden cards are **strongly negatively correlated if they are substitutes** and **positively correlated if they are complements**).

### Key Statistical Regime of Our Data (`docs/research.md`)
- **Small vocabulary, small fixed set size:** $|\mathcal{V}| \approx 152\text{--}164$, $|C| = 8$.
- **Heavy-tailed / power-law set distribution:** ~15–18% of matches come from the top 100 meta decks, while **57.6% (mixed) to 63.7% (top-ladder)** of observed decks are **singletons** (never repeated in the sample).
- **High functional substitutability (flex slots):** many distinct 8-card decks share identical 7-card prefixes and differ only in one interchangeable role card (e.g., `Fireball` vs. `Poison` vs. `Rocket`, or `Zap` vs. `The Log`).

---

## 2. Seven Isomorphic Problem Families in the Literature

Although Clash Royale itself has only a handful of direct academic papers, the *shape* of this problem is isomorphic to seven deep, mature research areas:

| # | General Problem Family | Exact Mapping to `clash_predictor` | Primary Literature Note |
| --- | --- | --- | --- |
| 1 | **Permutation-Invariant Neural Set Modeling & Set Completion** | Input $S$ is an unordered set of size $1..7$; model must be permutation-invariant over $S$ and predict missing elements | [01_set_modeling_and_completion.md](topics/01_set_modeling_and_completion.md) |
| 2 | **Within-Basket / Itemset Completion, Sparse Autoencoders & Hyperedge Prediction** | An 8-card deck is an 8-item shopping basket / an 8-uniform hyperedge; predicting $U$ from $S$ is within-basket completion / simplicial closure | [02_basket_and_itemset_completion.md](topics/02_basket_and_itemset_completion.md) |
| 3 | **Orderless Autoregressive & Discrete Masked Diffusion Models** | Unmasking $k \in \{1..7\}$ arbitrary hidden slots in an unordered 8-element object without fixed left-to-right order | [03_orderless_generative_and_masked_diffusion.md](topics/03_orderless_generative_and_masked_diffusion.md) |
| 4 | **Substitutability vs. Complementarity & Dual-Space Representation Learning** | Same-role cards (`Zap`/`Log`) are *substitutes* (rarely co-occur, share contexts); synergy pairs (`Lava`/`Balloon`) are *complements* (co-occur) | [04_substitutes_complements_and_embeddings.md](topics/04_substitutes_complements_and_embeddings.md) |
| 5 | **Multi-Label Reductions, Long-Tail / Base-Rate Debiasing & Calibration** | Softmax CE vs. BCE tradeoff across $k=1..7$; base-rate dominance of meta staples; Bayes-error ceiling under flex-slot ambiguity | [05_losses_calibration_and_long_tail.md](topics/05_losses_calibration_and_long_tail.md) |
| 6 | **Retrieval-Augmented / Hybrid Parametric + Non-Parametric Prediction** | Memorizing repeated meta decks (top head) while generalizing to the ~60% singleton tail via smooth interpolation | [06_retrieval_and_hybrid_models.md](topics/06_retrieval_and_hybrid_models.md) |
| 7 | **CCG Deck Completion, Drafting & MOBA Team Completion** | Directly adjacent competitive game domains: MTG draft/deck completion, Hearthstone opponent deck/archetype prediction, MOBA hero draft completion | [07_ccg_and_game_draft_literature.md](topics/07_ccg_and_game_draft_literature.md) |

---

## 3. Diagnostic Map: Connecting Literature to `docs/research.md`

| Empirical Observation in `docs/research.md` | Literature Explanation | Recommended Follow-Up |
| --- | --- | --- |
| **Exp #1 & #3:** Tripling MLP capacity or using 1L–4L Transformer attention adds $\le 0.3$ pp over `embed -> sum -> MLP` (`~39.6–40.2%` Top-1) | **Wagstaff et al. (2019, 2022):** Deep Sets is already universally expressive when latent dim $L \ge N$ ($64 \gg 7$). Attention does not unlock missing expressivity at $N=7$; deeper transformers just overfit faster. | Keep encoder lightweight; invest in objective, embeddings, and retrieval blending rather than deeper attention stacks. |
| **Exp #20:** Frozen 64-d CE embeddings + linear probe (`0.2961`) crush full $164 \times 164$ multi-hot linear (`0.2226`) | **Levy & Goldberg (2014); Mitra et al. (2016):** Leave-one-out softmax factorizes shifted PMI with separate input/output spaces, distilling *second-order role similarity* (substitutes). Naive multi-hot BCE lacks competitive normalization and zero-diagonal regularization (**Steck 2019 EASE^R**). | Test **EASE^R** (zero-diagonal Ridge regression on $X^\top X$) as a true linear baseline; compare **Mult-VAE / RecVAE** & **SGNS/InfoNCE** pretraining against LOO-CE. |
| **Exp #11, #13, #14:** CE+softmax dominates $k=1$ (`41%` vs `13%`), BCE dominates $k \ge 2$ with `ECE=0.0015` but suffers base-rate dominance | **Menon et al. (NeurIPS 2019):** Unnormalized softmax (PAL) optimizes Precision@$k$; independent BCE optimizes calibrated marginals. Neither captures conditional dependencies among the $k$ hidden cards. | Replace independent BCE with **Orderless NADE / ARDM / MDLM** ($1/k$-weighted softmax over hidden cards) + iterative/beam unmasking at inference. |
| **Exp #9 & #10:** Exact retrieval gets `77.6–83.6%` when matched (`42.6%` coverage) vs `17.6%` neural fallback; hybrid boosts Top-1/3 but hurts Top-5 (`-0.25 pp`) | **Khandelwal et al. (ICLR 2020, kNN-LM):** Hard binary fallback ignores sample-size uncertainty (e.g., 1 matching deck gives degenerate 0/1 scores) and misses near-duplicate decks (6/7 card matches). | Replace hard switch with **smooth Bayesian/kNN-LM interpolation** combining exact-subset counts, 1-card-away neighbor decks (or embedding kNN), and neural posteriors. |
| **Exp #6 & #5:** `Knight` / `Evo Knight` cosine similarity is only `0.081`; `evo_mode` (`default`/`ignore`/`both`) shows zero difference | **Bertram et al. (2024, 2025):** Independent token IDs fragment rare variants and cannot transfer knowledge across balance patches or new cards. | Parameterize embeddings compositionally: $e(\text{Evo } X) = e_{\text{base}}(X) + e_{\text{evo}} + \delta_X$ with weight decay on $\delta_X$, plus card attribute features. |
| **Exp #3 & #10:** Every model plateaus around `~40%` Top-1 overall and `~17.6%` on unseen singleton decks | **Functional substitutability / Bayes error ceiling:** When multiple cards validly fill a flex slot, even the Bayes-optimal predictor has irreducible Top-1 error bounded by conditional entropy $H(c_8 \mid c_{1..7})$. | Measure empirical conditional entropy on repeated 7-card prefixes and evaluate **role-level Top-1**, **set log-likelihood**, and **joint completion coherence** alongside Top-$k$. |
