# 05 — Multi-Label Losses, Base-Rate Bias, Calibration & Irreducible Ambiguity

## Why This Matters for `clash_predictor`

Four core mysteries in `docs/research.md` stem directly from **loss-function theory, class imbalance / base-rate bias, and metric-loss alignment**:
1. **The CE vs. BCE crossover (`Exp #11`, `#13`):** Single-label CE wins overwhelmingly at $k=1$ (`41.0%` vs `12.6%`), while BCE flips ahead at $k=2$ and achieves ~2x higher Recall@K by $k=3$.
2. **Base-rate dominance & failed naive prior division (`Exp #12`, `#14`):** Multi-label BCE ranks common meta staples (`>15%` frequency) at `58.2%` Top-5 while medium-frequency cards (`5–15%`) get only `5.0%` Top-1 (`31.5%` Top-5). Yet naively dividing probabilities by marginal priors (`p / pi`) hurt Top-1 (`12.37% -> 10.79%`) because rare cards get noisily amplified!
3. **Calibration vs. sharpness (`Exp #14`, `README.md`):** Multi-label BCE is extraordinarily well-calibrated (`ECE = 0.0015`), and `torch` beats `transformer` on ECE (`0.011` vs `0.056`) even when `transformer` wins Top-1.
4. **The ~40% Top-1 ceiling (`Exp #1–#3`):** Every model architecture converges to ~39.5–40.2% Top-1 at $k=1$ — pointing to **irreducible Bayes error** from functional flex slots.

---

## Key Papers

### 1. Multilabel Reductions: What Is My Loss Optimising?
- **Citation:** Aditya Krishna Menon, Ankit Singh Rawat, Sashank J. Reddi, Sanjiv Kumar. *Multilabel reductions: what is my loss optimising?* NeurIPS 2019.
- **Access:** Open access — [NeurIPS 2019 Proceedings](https://proceedings.neurips.cc/paper/2019/hash/2b6921f2c64dee16ba21ebf17f3c2c92-Abstract.html).
- **Core Idea:** Formally analyzes standard reductions that turn a multi-label problem into binary or multiclass losses:
  - **OVA (One-Versus-All / independent BCE):** estimates exact marginal probabilities $\eta_v(x) = P(y_v = 1 \mid x)$. Consistent for **Precision@$k$** (sorting by $\eta_v(x)$), and naturally produces calibrated marginals — explaining our `ECE = 0.0015` in `Exp #14`!
  - **PAL (Pick-All-Labels / unnormalized multiclass softmax):** sums $-\log \text{softmax}_v(f(x))$ over all positive labels $v \in U$. Implicitly estimates $P(y_v = 1 \mid x) / \sum_{u} P(y_u = 1 \mid x)$, enforcing competition among classes and optimizing **Precision@$k$** with sharp top-1 margins.
  - **PAL-N (Normalized Pick-All-Labels):** divides each sample's loss by $|U| = k$. Proves that **no single unnormalized reduction is simultaneously Bayes-consistent for both Precision@$k$ and Recall@$k$** — normalization by label cardinality $|U|$ is mathematically necessary for Recall@$k$ consistency!
- **Direct Mapping to `docs/research.md`:**
  - Explains why our `Exp #17` low-$k$ weighting (`[4,3,2,1,1,1,1]`) improved mean Recall@K: dividing by $k$ (`PAL-N` / `OVA-N`) naturally weights $k=1$ samples $7\times$ higher per positive label than $k=7$ samples!
  - Explains why `PAL-N` (softmax normalized by $1/k$) is strictly better aligned with our task than independent BCE when $k$ is known (`k = 8 - |S|`).

### 2. Long-Tail Learning via Logit Adjustment
- **Citation:** Aditya Krishna Menon, Sadeep Jayasumana, Ankit Singh Rawat, Himanshu Jain, Andreas Veit, Sanjiv Kumar. *Long-tail learning via logit adjustment*. ICLR 2021.
- **Access:** Open access — [arXiv:2007.07314](https://arxiv.org/abs/2007.07314).
- **Core Idea:** Explains **why `Exp #12` (naive post-hoc `p / pi`) failed**, and gives the exact mathematically valid fix!
  - In `Exp #12`, dividing raw probabilities by marginal prior $\pi_v$ corresponds to subtracting $\log \pi_v$ with full strength $\tau = 1.0$, which explodes on rare cards (`pi = 0.02`) when neural estimates have estimation variance.
  - Menon et al. prove that **tunable logit adjustment** — either post-hoc ($z'_v = z_v - \tau \log \pi_v$ with $\tau \in [0, 1]$) or **at training time** ($\mathcal{L} = -\log \frac{\exp(z_y + \tau \log \pi_y)}{\sum_v \exp(z_v + \tau \log \pi_v)}$) — is Fisher-consistent for balanced error while letting $\tau$ control the exact tradeoff between raw Top-1 accuracy (which favors head/common cards) and balanced/archetype-specific accuracy (which favors medium & rare cards)!
  - Notice a subtle crucial insight: if your evaluation metric is **unweighted accuracy on the natural population**, the Bayes-optimal predictor *must* include the prior ($\tau = 0$)! Adjusting $\tau > 0$ intentionally trades away natural-distribution Top-1 to boost rare/medium-frequency recall (useful for embedding learning or archetype discovery, NOT for raw natural Top-1 unless the model is over-biased by optimization).

### 3. Asymmetric Loss for Multi-Label Classification (ASL)
- **Citation:** Emanuel Ben-Baruch, Tal Ridnik, Nadav Zamir, Asaf Noy, Itamar Friedman, Matan Protter, Lihi Zelnik-Manor. *Asymmetric Loss For Multi-Label Classification*. ICCV 2021.
- **Access:** Open access — [arXiv:2009.14119](https://arxiv.org/abs/2009.14119).
- **Extension:** *Robust Asymmetric Loss for Multi-Label Long-Tailed Learning* ([arXiv:2308.05542](https://arxiv.org/abs/2308.05542)).
- **Core Idea:** In multi-label prediction over $V \approx 160$ tokens with only $k \in \{1..7\}$ positives, **95.6% to 99.4% of labels are negative**! Standard BCE spends almost all its gradient pushing down easy negatives (cards that obviously don't belong in the deck), washing out the gradient that separates the true positive card from the 5–10 plausible substitute hard negatives. ASL uses asymmetric focal focusing ($\gamma_- > \gamma_+$) and probability shifting ($p_m = \max(p - m, 0)$) to zero out gradients from easy negatives and concentrate capacity on **hard negatives** (e.g., deciding between `Fireball` and `Poison`!).
- **Relevance:** Directly explains why `Exp #15` found that fine-tuning CE embeddings with BCE **degraded** them: standard BCE's easy-negative gradient overwhelms the fine-grained hard-negative discrimination that softmax CE built! If BCE is ever kept, ASL is strictly superior to vanilla `BCEWithLogitsLoss`.

### 4. Irreducible Ambiguity (Bayes Error Rate) & Evaluation Beyond Top-1
- **Theoretical Bound on Top-1:** Suppose a 7-card context $S$ occurs across decks with conditional distribution $p^*(v \mid S)$ over the 8th card. Even an **oracle** knowing the exact true distribution $p^*$ can achieve at most:
  $$\text{Top-1}_{\text{Bayes}}(S) = \max_{v} p^*(v \mid S)$$
  If a popular 7-card shell runs `Fireball` 45% of the time, `Poison` 35% of the time, and `Rocket` 20% of the time, the **Bayes-optimal Top-1 accuracy is strictly 45%**, while Top-3 is **100%**!
- **Why this explains `docs/research.md`:**
  - In `Exp #14`, the model narrows 160 cards to a plausible set of ~10–15 (`66.1%` Top-10 at $k=1$), and every architecture from `80k` MLP to `4L` Transformer hits `~39.5–40.2%` Top-1 (`Exp #1–#3`).
  - Furthermore, **singleton decks** (~58% of data) are by definition idiosyncratic human modifications where the 8th card has higher conditional entropy than copy-pasted meta decks — explaining why neural accuracy is `~70.6%` on repeated meta decks vs `17.6%` on singletons (`Exp #10`).
- **Proper Scoring Rules & Set-Level Metrics:**
  - Top-1 accuracy is an improper scoring rule that saturates once the Bayes ceiling is reached (recall `Exp #0`: `val_acc` plateaued at `0.39` while `val_loss` kept dropping from `2.74 -> 2.52`!).
  - **Negative Log-Likelihood (NLL / perplexity)**, **Brier Score**, **Recall@$K$ / NDCG@$K$**, **Role-Level Accuracy** (did we predict the right *functional role*, e.g., big spell, even if we guessed `Fireball` instead of `Poison`?), and **Joint Set Log-Likelihood** (for $k \ge 2$) are strictly more sensitive diagnostic metrics.

---

## Implications & Actionable Takeaways for `clash_predictor`

1. **Estimate the Empirical Bayes Ceiling on Our Dataset!**
   On our 200k/500k datasets, group all decks by identical 7-card contexts (+ tower) that appear $\ge 5$ times, and compute the empirical upper bound $\mathbb{E}[\max_v \hat{p}(v \mid S)]$ and conditional entropy $H(c_8 \mid S)$. This immediately tells us how close `43.15%` (hybrid) and `40.17%` (neural) are to the theoretical ceiling on repeated contexts!
2. **Replace Vanilla BCE with Either Normalized Softmax (`PAL-N` / Orderless NADE) or Asymmetric Loss (ASL):**
   - For unified $k=1..7$ training, `PAL-N` (see [Topic 03](03_orderless_generative_and_masked_diffusion.md)) avoids easy-negative drowning entirely.
   - If keeping a multi-label BCE head for calibrated marginal probabilities, test **ASL** ($\gamma_- = 2\text{--}4, \gamma_+ = 0, m = 0.05$) so gradients focus on hard negatives instead of corrupting embeddings (`Exp #15`).
3. **Add `NLL` (cross-entropy), `MRR` (Mean Reciprocal Rank), and `Singleton vs. Matched` Stratified Metrics to `clash_predictor/experiments/evaluation.py`:**
   Currently `eval.py` reports `top1`, `top3`, `top5`, `ece`, and `robust@k`. Tracking test NLL and stratifying by whether the context has a training-set match prevents mistaking meta-deck memorization for true generalization.
4. **Post-Hoc Temperature Scaling for Calibration:**
   For CE/Transformer models (`ECE = 0.056` in `README.md`), fitting a single scalar temperature $T$ on the validation split (`softmax(logits / T)`) preserves exact Top-$k$ rankings while bringing ECE close to `0.01`, which is essential before blending neural probabilities with retrieval counts (see [Topic 06](06_retrieval_and_hybrid_models.md)).

---

## Empirical Update (`exp01`, `exp02`, `exp03`)

- **Empirical Bayes Ceiling Quantified (`exp01`):** On `200k_evo`, repeated 7-card contexts ($n \ge 5$) have $H = 0.288\text{ nats}$ and **Bayes Top-1 = `89.53%` / Top-3 = `98.92%`** (unbiased held-out oracle `87.83%` on 50k / `89.09%` on 200k), whereas deduplicated unique-deck flex shells sit at `15.0%` Top-1 ($H = 1.97\text{ nats}$). Overall Bayes ceiling is `~63–67%` (50k) and `~71–75%` (200k).
- **Normalized Softmax (`PAL-N`) Confirmed, Asymmetric Loss (`ASL`) Falsified (`exp02`):** `PAL-N` strictly beats vanilla BCE on both LOO (`+1.41 pp` Top-1, `-0.11` NLL) and Mean R@K (`49.69%`, `ML-ECE = 0.0018`). **Reject ASL:** both `gamma_neg=4` and `gamma_neg=2` degraded Top-1 (`-1.1` to `-2.0 pp`), rare-card recall (`-2.3` to `-3.1 pp`), and Mean R@K while wrecking calibration (`ML-ECE 0.0014 -> 0.1335–0.2739`) because decks have zero unannotated false negatives.
- **Temperature Scaling Nuance (`exp03`):** `TorchModel` LOO-CE with `dropout=0.2` is already well-calibrated (`T=1.0`, Test ECE `0.0097`); NLL-optimal `T=1.037` nudged NLL (`1.7065 -> 1.7053`) at a small Top-1 ECE tradeoff (`0.0175`). Temperature scaling remains essential for `EASE^R` (`exp01`) and uncalibrated Transformers. See [../experiments/SUMMARY.md](../experiments/SUMMARY.md).
