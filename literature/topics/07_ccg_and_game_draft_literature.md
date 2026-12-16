# 07 — Collectible Card Game (CCG) & Competitive Draft Literature

## Why This Matters for `clash_predictor`

Direct game-AI research on **Clash Royale**, **Magic: The Gathering (MTG)**, **Hearthstone**, and **MOBA hero drafting (Dota 2 / Honor of Kings / League of Legends)** deals with the exact same domain constraints we face:
- Small fixed deck/team sizes (5 heroes, 8 Clash Royale cards, 30 Hearthstone cards, 40 MTG draft cards).
- Explicit **synergy cliques**, **mana/elixir curve constraints**, **archetype clusters**, and **patch-driven meta shifts**.
- **Card additions / balance patches** that break fixed one-hot vocabularies and motivate preserved vocabularies and attribute-based card representations.

---

## Key Papers by Game Domain

### 1. Clash Royale (Direct Domain)
- **Janusz, Grad, Grzegorowski (2019):** *Clash Royale Challenge: How to Select Training Decks for Win-rate Prediction*. FedCSIS / IEEE 2019 (DOI: `10.15439/2019F365`).
  - **Focus:** Summarizes the KnowledgePit Clash Royale data mining competition predicting 1v1 win-rates from 8-card decks + active subset selection. Highlights engineered deck features (elixir curve, splash/tank/spell/cycle role histograms) and t-SNE card synergy embeddings.
- **Zang & Luo (2022):** *A User-based Collaborative Filtering System for Deck Recommendation in Game Clash Royale*. IEEE ICCRD 2022 (DOI: `10.1109/ICCRD54409.2022.9730614` — **paywalled**, see [paywalled.md](../paywalled.md)).
  - **Focus:** Applies collaborative filtering directly to Clash Royale player/deck histories.
- **Heo & Kim:** *When to Switch, Not Just What: Transition Quality Prediction in Clash Royale*. IEEE CoG / arXiv.
  - **Focus:** Analyzes 900k+ Clash Royale match records to model player deck-switching behavior and meta dynamics. Relevant background for understanding temporal non-stationarity and repeated-player bias in battle-log crawls.

### 2. Magic: The Gathering (MTG) — Closest Methodological Cousins
MTG Limited/Booster Draft and Constructed Deck Completion are the single richest academic benchmark for neural card-set modeling:

- **Ward, Brooks, Troha, Mills, Khakhalin (2020):** *AI Solutions for Drafting in Magic: the Gathering*. IEEE CoG / [arXiv:2009.00655](https://arxiv.org/abs/2009.00655) (Open access).
  - **Core Idea:** Released 100k+ human Draftsim drafts and benchmarked heuristics, Naive Bayes, and Deep Neural Networks predicting the next card added to a partial pool. Established deep neural context-to-card predictors as clearly superior to Naive Bayes / heuristic baselines.
- **Bertram, Fürnkranz, Müller (2021):** *Predicting Human Card Selection in Magic: The Gathering with Contextual Preference Ranking*. IEEE CoG 2021 (Best Paper Award) — [arXiv:2105.11864](https://arxiv.org/abs/2105.11864) (Open access).
  - **Core Idea:** Introduces **Contextual Preference Ranking (CPR)** via a Siamese neural network scoring candidate extensions $(S, c)$ against alternatives $(S, c')$ using contrastive / InfoNCE ranking loss. Crucially, the network directly scores **the coherence of candidate card $c$ with the partial pool $S$** rather than treating classification logits independently.
- **Bertram, Fürnkranz, Müller (2024 / 2025):**
  - *Learning With Generalised Card Representations for "Magic: The Gathering"*. IEEE CoG 2024 (Best Student Paper) — [arXiv:2407.05879](https://arxiv.org/abs/2407.05879) (Open access).
  - *Drafting Magic: The Gathering With High-Dimensional Card Embeddings*. *IEEE Transactions on Games* 18(3), pp. 483–492 (DOI: `10.1109/TG.2025.3646029`).
  - **Core Idea:** Replaces pure one-hot card IDs (which break on new cards and fail to share strength between related cards!) with **rich attribute/multimodal card representations** (cost, stats, types, text embeddings) paired with Siamese CPR. Achieves strong **zero-shot generalization to completely unseen cards**!
  - **Direct Relevance to `clash_predictor`:** Directly solves both our `Knight` vs `Evo Knight` embedding split (`Exp #6`: `0.081` similarity) and future catalogue updates (new cards/evolutions added by Supercell)! Even simple structured card attributes from the Clash Royale API (`elixirCost`, `rarity`, `type`, `base_card_id`, `is_evo`) concatenated or summed with learned ID embeddings will share statistical strength across variants and newly released cards.
- **Rigaux & Kashima (2026):** *Predicting Drafted Deck Strength for "Magic: the Gathering"*. IEEE CoG — [arXiv:2607.04782](https://arxiv.org/abs/2607.04782) (Open access; code: `github.com/akulen/MtGDraftEncoder`).
  - **Core Idea:** Uses an encoder-based architecture producing **set-contextualized card embeddings** to evaluate combinatorial deck synergies under partial information.
- **Summerville & Mateas (2016):** *Mystical Tutor: A Magic: The Gathering Design Assistant via Denoising Sequence-to-Sequence Learning*. AIIDE 2016.
  - **Core Idea:** Early denoising neural model for partial-deck completion — historically important proof-of-concept for framing deck completion as denoising corrupted decks.

### 3. Hearthstone — Opponent Deck Prediction & Archetype Structure
- **Eger & Sauma Chacón (2020):** *Deck Archetype Prediction in Hearthstone*. ACM FDG '20 (DOI: `10.1145/3402942.3402959`, author PDF open access — see [paywalled.md](../paywalled.md)).
  - **Core Idea:** Directly predicts an opponent's deck archetype from early-turn revealed cards (as early as turn 1!) comparing association rules vs. neural networks. Demonstrates that **archetype-level latent structure** is identifiable far earlier than exact 1-of-1 card identity (supporting hierarchical prediction: `partial cards -> archetype posterior -> card distribution`).
- **Mora, Tonda, Fernández-Ares, García-Sánchez (2022):** *Looking for Archetypes: Applying Game Data Mining to Hearthstone Decks*. *Entertainment Computing* (Elsevier, DOI `10.1016/j.entcom.2022.100498`; open preprint at HAL `hal-03815494` & open Zenodo dataset `10.5281/zenodo.10198503`).
  - **Core Idea:** Clusters 500k+ community decks into graph/archetype communities, revealing the exact bimodal structure we observed in Clash Royale: tight popular meta-archetype cores surrounded by a diffuse cloud of experimental/singleton variants.
- **Chen et al. (2018):** *Q-DeckRec: A Fast Deck Recommendation System for Collectible Card Games*. IEEE CIG 2018 — [arXiv:1806.09771](https://arxiv.org/abs/1806.09771) (Open access).
  - **Core Idea:** Frames deck construction as sequential combinatorial search; relevant for thinking about beam/MCTS decoding over valid 8-card completions.
- **Dockhorn, Frick, Akkaya, Kruse (2018):** *Predicting Opponent Moves for Improving Hearthstone AI*. IPMU 2018, Springer (`10.1007/978-3-319-91476-3_51` — **paywalled**, see [paywalled.md](../paywalled.md)).
- **Bhatt et al. (2018):** *Exploring the Hearthstone Deck Space*. ACM FDG '18 (`10.1145/3235765.3235791` — **paywalled**, see [paywalled.md](../paywalled.md)).
- **Stiegler, Messerschmidt, Maucher, Dahal (2016):** *Hearthstone Deck-Construction with a Utility System*. IEEE SKIMA 2016 (`10.1109/SKIMA.2016.7916192`, UWS repository OA). Encodes explicit domain utility features (mana curve, role balance) — useful inspiration for auxiliary features or structural constraints.
- **Xiao et al. (2023):** *Mastering Strategy Card Game (Hearthstone) with Improved Techniques*. IEEE CoG / [arXiv:2303.05197](https://arxiv.org/abs/2303.05197) (Open access).

### 4. MOBA Hero Drafting (Fixed-Cardinality Combinatorial Team Completion)
- ***The Art of Drafting: A Team-Oriented Hero Recommendation System for MOBA Games*** (arXiv) and ***Which Heroes to Pick? Learning to Draft in MOBA Games with Neural Networks and Tree Search* (*JueWuDraft*, arXiv):**
  - **Why Isomorphic:** A 5-hero Dota 2 / Honor of Kings team drawn from ~120 heroes has nearly the **exact same vocabulary size ($V \approx 120$) and set cardinality ($N = 5$ vs. $8$)** as Clash Royale, with identical role-coverage constraints (carry, support, tank, etc.) and synergy/counter dynamics!
  - **Key Lesson:** Pure co-occurrence/classification baselines struggle with subtle role balance, while **set-contextualized neural evaluators + tree/beam search over full team completions** handle multi-pick completion cleanly.
  - **Note on Gameplay Context (Future Direction):** In live Clash Royale matches, we actually observe *both* the opponent's revealed cards AND *our own deck* + elixir/play order! In MOBA drafting, conditioning on the opponent's picks matters; in Clash Royale, decks are locked *before* matchmaking (so our own deck is statistically independent of the opponent's deck, conditioned on arena/trophy band — unlike MOBA drafts!), **except** that the *order in which an opponent plays their cards* in a live match is non-uniform (cycle cards & defensive responses are played earlier than hidden surprise win conditions like `Freeze` or `Graveyard`!). This is a critical domain nuance if `clash_predictor` ever moves from random-subset masking to **live match-order reveal prediction**!

---

## Implications & Actionable Takeaways for `clash_predictor`

1. **Adopt Generalized / Feature-Enriched Card Representations (Bertram et al. 2024/2025):**
   Enrich card tokens with structured metadata already available in the Clash Royale API (`elixirCost`, `rarity`, base-card ID tying `Evo X` to `X`, and optional role tags). This fixes `Exp #6`'s Evo fragmentation and prepares models for smooth adaptation across game updates.
2. **Test Contextual Preference / Siamese Scoring (Bertram et al. 2021) or Hierarchical Archetype Mixture Models (Eger 2020; Mora 2022):**
   Explicitly modeling a latent deck-archetype mixture $P(U \mid S) = \sum_{a=1}^A P(a \mid S) P(U \mid a, S)$ matches the real generative process of Clash Royale decks (players pick an archetype $a$, then customize 1–2 flex slots!).
3. **Beware Reveal-Order Bias When Moving from Offline Masking to Live Gameplay:**
   Offline evaluation (`eval.py` `robustness_curve`) samples revealed subsets $S$ **uniformly at random** from the 8 cards. In live Clash Royale matches, cheap cycle cards (`Skeletons`, `Ice Spirit`, `The Log`) are revealed early while situational finishers (`Freeze`, `Rocket`, `Lightning`, `Clone`) are held until late game (MNAR — Missing Not At Random!). If replay turn-order data is ever collected, training/evaluating under **realistic reveal-order masking** will matter substantially.

---

## Empirical Update (`exp04`)

- **Generalized / Attribute-Enriched Card Representations Confirmed (`exp04`):** Combining compositional Evo tying (`e_base + e_evo + delta`) with static catalogue attributes from our local API snapshots (`elixirCost`, `rarity`, `type`, `is_evo`, covering 122/122 playing cards) raised `(X, Evo X)` cosine similarity from `0.375 -> 0.93–0.97`, lifted **Evo Top-1 (`+1.07 pp`)**, halved `evo_to_base_confusion` (`2.59% -> 1.51%`), and achieved the best Unmatched/Singleton neural generalization (`+0.61 pp` Top-1, `+0.82 pp` Top-5, `-0.0305` NLL, `-39%` ECE). See [../experiments/exp04_embeddings_fm_dpp/REPORT.md](../experiments/exp04_embeddings_fm_dpp/REPORT.md).
