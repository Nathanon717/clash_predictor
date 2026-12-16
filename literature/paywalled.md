# Paywalled Literature Tracker

This file records relevant papers encountered during the literature search whose official publisher full text is behind a paywall (IEEE Xplore, ACM Digital Library, SpringerLink, Elsevier ScienceDirect).

Where a legal open-access preprint or institutional repository mirror was found, it is noted explicitly so we know which papers still truly require institutional/library access to read in full.

---

## 1. Strictly Paywalled (No Open-Access Full Text Verified)

### 1.1 *A User-based Collaborative Filtering System for Deck Recommendation in Game Clash Royale*
- **Authors:** Lin-Feng Zang, Wen-Yi Luo
- **Venue:** 2022 IEEE 14th International Conference on Computer Research and Development (ICCRD), 2022
- **DOI / URL:** https://doi.org/10.1109/ICCRD54409.2022.9730614 (IEEE Xplore)
- **Paywall Status:** Paywalled on IEEE Xplore; no arXiv preprint or open-access PDF found (only abstract/metadata on ResearchGate and Semantic Scholar).
- **Why It Matters for `clash_predictor`:** One of the very few peer-reviewed papers directly applying collaborative filtering to Clash Royale 8-card decks. Worth reading for how they formulate similarity over Clash Royale decks/players and what baselines or metrics they report.

### 1.2 *Predicting Opponent Moves for Improving Hearthstone AI*
- **Authors:** Alexander Dockhorn, Max Frick, Ünal Akkaya, Rudolf Kruse
- **Venue:** Information Processing and Management of Uncertainty in Knowledge-Based Systems (IPMU 2018), Springer CCIS vol. 854
- **DOI / URL:** https://doi.org/10.1007/978-3-319-91476-3_51 (SpringerLink)
- **Paywall Status:** Paywalled on SpringerLink; ResearchGate lists full text as "Request full-text" only (no public OA PDF found).
- **Why It Matters for `clash_predictor`:** Directly studies predicting an opponent's hidden cards/moves under partial observability in a competitive CCG (*Hearthstone*) and integrating probabilistic opponent predictions into gameplay search.

### 1.3 *Tensorized Determinantal Point Processes for Recommendation*
- **Authors:** Romain Warlop, Jérémie Mary, Mike Gartrell
- **Venue:** Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD '19), pp. 1605–1615, 2019
- **DOI / URL:** https://doi.org/10.1145/3292500.3330968 (ACM Digital Library)
- **Paywall Status:** Paywalled on ACM Digital Library; no verified arXiv preprint located (only metadata/abstract indexed on DBLP/KDD/ResearchGate).
- **Why It Matters for `clash_predictor`:** Extends low-rank DPPs (see open-access prequel Gartrell et al., AAAI 2017, `arXiv:1602.05436`) using a tensorized kernel for conditional next-item / basket completion — directly applicable to avoiding redundant substitute predictions when completing $k \ge 2$ hidden deck cards.

### 1.4 *Exploring the Hearthstone Deck Space*
- **Authors:** Aditya Bhatt, Scott Lee, Fernando de Mesentier Silva, Christopher W. Watson, Julian Togelius, Amy K. Hoover
- **Venue:** Proceedings of the 13th International Conference on the Foundations of Digital Games (FDG '18), ACM, 2018
- **DOI / URL:** https://doi.org/10.1145/3235765.3235791 (ACM Digital Library)
- **Paywall Status:** Paywalled on ACM Digital Library; ResearchGate shows preview/request-only status and no verified arXiv version was found.
- **Why It Matters for `clash_predictor`:** Maps the combinatorial geometry and archetype clusters of human/viable CCG deck spaces using Quality-Diversity (MAP-Elites), relevant for understanding deck-space manifold structure and singleton vs. archetype density.

---

## 2. Publisher-Paywalled Official Versions With Known Open-Access Mirrors / Preprints

These papers are behind publisher paywalls at their official DOI, so the published camera-ready PDF is paywalled, **but** we located an open-access author copy, institutional repository PDF, or arXiv preprint during verification (listed here so no one wastes effort re-hunting them or paying for publisher access):

| Paper | Venue & Official Paywalled DOI | Paywall | Open-Access Alternative Located |
| --- | --- | --- | --- |
| **SLIM: Sparse Linear Methods for Top-N Recommender Systems** — X. Ning & G. Karypis (2011) | IEEE ICDM 2011, `10.1109/ICDM.2011.134` | IEEE Xplore | Author/University of Minnesota mirror & KarypisLab official code (`github.com/KarypisLab/SLIM`) |
| **Factorization Machines** — S. Rendle (2010) | IEEE ICDM 2010, `10.1109/ICDM.2010.127` | IEEE Xplore | Author PDF via University of Hildesheim / Semantic Scholar |
| **Hearthstone Deck-Construction with a Utility System** — A. Stiegler, C. Messerschmidt, J. Maucher, K. Dahal (2016) | IEEE SKIMA 2016, `10.1109/SKIMA.2016.7916192` | IEEE Xplore | Institutional copy archived on UWS Academic Portal (`researchportal.uws.ac.uk`) |
| **A Dynamic Recurrent Model for Next Basket Recommendation (DREAM)** — F. Yu et al. (2016) | ACM SIGIR 2016, `10.1145/2911451.2914683` | ACM DL | Author-hosted PDF copies (NLPR/CAS & university mirrors) |
| **Representing and Recommending Shopping Baskets with Complementarity, Compatibility, and Loyalty (Triple2Vec)** — M. Wan et al. (2018) | ACM CIKM 2018, `10.1145/3269206.3271786` | ACM DL | Open author PDF hosted by UCSD (`cseweb.ucsd.edu` / McAuley lab) |
| **P-Companion: A Principled Framework for Diversified Complementary Product Recommendation** — J. Hao et al. (2020) | ACM CIKM 2020, `10.1145/3340531.3412732` | ACM DL | Open author/Amazon Science PDF (`amazon.science/publications/...`) |
| **Deck Archetype Prediction in Hearthstone** — M. Eger & P. Sauma Chacón (2020) | ACM FDG 2020, `10.1145/3402942.3402959` | ACM DL | Author mirror PDF at SLOTHLab (`Eger_FDG_2020.pdf`) |
| **Looking for Archetypes: Applying Game Data Mining to Hearthstone Decks** — A. M. Mora et al. (2022) | Elsevier *Entertainment Computing*, `10.1016/j.entcom.2022.100498` | ScienceDirect | Open preprints at HAL (`hal-03815494`) and UGR (`hdl.handle.net/10481/78011`); open dataset on Zenodo (`10.5281/zenodo.10198503`) |
| **A Personalized Neighborhood-based Model for Within-basket Recommendation in Grocery Shopping (PerNIR)** — M. Ariannezhad et al. (2023) | ACM WSDM 2023, `10.1145/3539597.3570417` | ACM DL | Open access via University of Amsterdam IRLab / UvA repository |
| **SetExpan: Corpus-Based Set Expansion via Context Feature Selection and Rank Ensemble** — J. Shen et al. (2017) | Springer ECML-PKDD 2017, `10.1007/978-3-319-71249-0_18` | SpringerLink | arXiv preprint (`arXiv:1910.08192`) |
| **SHOPPER: A Probabilistic Model of Consumer Choice with Substitutes and Complements** — F. J. R. Ruiz, S. Athey, D. M. Blei (2020) | *Annals of Applied Statistics* (Project Euclid) | Journal / Project Euclid | arXiv preprint (`arXiv:1711.03560`) |
| **Drafting Magic: The Gathering With High-Dimensional Card Embeddings** — T. Bertram, J. Fürnkranz, M. Müller (2025/2026) | *IEEE Transactions on Games*, `10.1109/TG.2025.3646029` | IEEE Xplore (CC BY OA on select portals) | Closely related conference version open on arXiv (`arXiv:2407.05879`, IEEE CoG 2024) |

---

## 3. Priority Order If Institutional Access Becomes Available

1. **Warlop, Mary, Gartrell (KDD 2019)** — highest methodological leverage for modeling negative correlation among substitute cards during multi-card ($k \ge 2$) deck completion.
2. **Dockhorn et al. (IPMU 2018)** — directly studies sequential opponent hidden-card inference in CCGs.
3. **Zang & Luo (IEEE ICCRD 2022)** — directly on Clash Royale deck recommendation; useful as a domain benchmark comparison.
4. **Bhatt et al. (ACM FDG 2018)** — useful background on combinatorial deck-space structure and archetype clustering.
