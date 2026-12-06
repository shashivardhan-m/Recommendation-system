# Research Methodology: Evaluating LLM-Augmented Hybrid Recommendation Systems for Accuracy, Diversity and Cold-Start Performance

This document specifies the reproducible experimental protocol implemented in [`run_benchmark.py`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/run_benchmark.py) and the [`recommendation`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/__init__.py) package.

---

## 1. Research Questions

- **RQ1:** Does hybrid recommendation (`M4`) outperform standalone collaborative (`M2`) and content-based (`M3`) methods?
- **RQ2:** Does Gemini reranking (`M6`) improve recommendation relevance?
- **RQ3:** Does Gemini (`M6`) improve recommendation diversity without significantly reducing accuracy?
- **RQ4:** How do different recommendation methods perform under controlled cold-start conditions (`k_obs ∈ {0, 1, 3, 5}`)?
- **RQ5:** Are LLM-based improvements worth the additional computational cost and latency?

---

## 2. Dataset, Splitting, and Eligibility

- **Dataset:** Verified MovieLens 100K (`100,000` ratings, `943` users, `1,682` movies, `0` duplicates, `1997-09-20` to `1998-04-22` UTC; SHA-256 fingerprints documented in [`DATASET.md`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/DATASET.md)).
- **Chronological Split:** Deterministic per-user `70% / 15% / 15%` split ordered by `(timestamp, item_id)` (`train = 70,042`, `val = 14,979`, `test = 14,979`, `0` overlapping `(user_id, item_id)` pairs).
- **Positive Relevance Definition:** Binary ground-truth relevance is `rating >= 4` (`POSITIVE_RATING_THRESHOLD = 4.0`).
- **Cohort Eligibility & Zero-Relevant Users:**
  - Total users in `test_df`: **`943`**
  - Eligible test users (`>= 1` rating `>= 4` in `test_df`): **`887`**
  - Users with **`0` relevant test items** (`rating >= 4` count = `0` in `test_df`): **`56`** (explicitly counted and excluded from ranking accuracy denominators where Recall/MAP/MRR are undefined, preventing division-by-zero distortion).
  - All comparable methods are evaluated on the **exact same user cohort and identical held-out targets**.

---

## 3. Candidate Generation & Reranking Protocol

1. **Full-Catalog Candidate Protocol:** For each test user $u$, candidate items consist of the entire MovieLens catalog (`1,682` items) minus all items previously observed by $u$ in `train_df` and `val_df` ($\mathcal{C}_u = \mathcal{I} \setminus (\text{Train}_u \cup \text{Val}_u)$).
2. **Identical Candidate Pool for Reranking (`M5` and `M6`):**
   - `M4` (Hybrid) ranks $\mathcal{C}_u$ and emits a fixed top-$C$ pool ($C = 20$ by default).
   - Both `M5` (Hybrid + MMR) and `M6` (Hybrid + Gemini) rerank this **exact same** top-$C$ candidate pool.
   - **Candidate Recall@$C$** is logged before reranking to establish the theoretical recall ceiling of the candidate generator.
3. **Leak-Free Prompt Guard:** For `M6`, user preference summaries are constructed exclusively from `train_df` (`build_safe_user_prompt_context`) with explicit assertion guards rejecting any `val_df` or `test_df` item IDs.

---

## 4. Compared Methods

| Code | Method | Description |
|---|---|---|
| **M1** | Popularity Baseline | Bayesian damped rating average over `train_df` (`damping=10.0`), excluding observed items |
| **M2** | SVD Collaborative Filtering | Surprise `SVD` trained exclusively on `train_df` (`random_state=42`), vectorized exact scoring |
| **M3** | Content-Based Filtering | L2-normalized user profile built from positive `train_df` ratings (`>= 4`) over 19-D multi-hot genre vectors + cosine similarity |
| **M4** | SVD + Content-Based Hybrid | Weighted linear fusion ($\alpha \cdot \hat{s}_{\text{collab}} + (1 - \alpha) \cdot \hat{s}_{\text{content}}$) over min-max normalized signals, with popularity fallback |
| **M5** | Hybrid + MMR Reranking | Maximum Marginal Relevance ($\lambda \cdot \text{rel}(i) - (1 - \lambda) \max_{j \in S} \text{sim}(i, j)$) applied to M4's top-$C$ pool |
| **M6** | Hybrid + Gemini Reranking | `google-genai` structured JSON reranker over M4's top-$C$ pool with strict ID validation, config-aware caching, and deterministic fallback |

---

## 5. Validation-Only Hyperparameter Tuning & Freeze

All hyperparameters were tuned exclusively on `val_df` (`898` validation users with `>= 1` rating `>= 4`) and **frozen prior to any `test_df` evaluation**:

1. **SVD Grid (`n_factors, n_epochs, reg_all`):**
   - `(20, 15, 0.02)` -> `NDCG@10 = 0.0388`, `P@10 = 0.0330`
   - **`(50, 20, 0.02)` -> `NDCG@10 = 0.0422`, `P@10 = 0.0335` (Selected)**
   - `(50, 20, 0.05)` -> `NDCG@10 = 0.0393`, `P@10 = 0.0314`
2. **Hybrid Fusion Weight (`alpha ∈ {0.0, 0.25, 0.5, 0.75, 1.0}`):**
   - `0.00` -> `NDCG@10 = 0.0274`, `P@10 = 0.0189`
   - `0.25` -> `NDCG@10 = 0.0403`, `P@10 = 0.0276`
   - `0.50` -> `NDCG@10 = 0.0469`, `P@10 = 0.0340`
   - **`0.75` -> `NDCG@10 = 0.0507`, `P@10 = 0.0370` (Selected)**
   - `1.00` -> `NDCG@10 = 0.0422`, `P@10 = 0.0335`
3. **MMR Diversity Weight (`mmr_lambda ∈ {0.3, 0.5, 0.7, 0.9}` on M4 top-20 validation pool):**
   - **`0.30` -> `NDCG@10 = 0.0539`, `ILD@10 = 0.5230` (Selected)**
   - `0.50` -> `NDCG@10 = 0.0526`, `ILD@10 = 0.4897`
   - `0.70` -> `NDCG@10 = 0.0511`, `ILD@10 = 0.4494`
   - `0.90` -> `NDCG@10 = 0.0506`, `ILD@10 = 0.4141`

---

## 6. Mathematical Metric Definitions

Implemented in [`evaluator.py`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/evaluator.py) and [`diversity.py`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/diversity.py) with order preservation and deduplication:

- **Precision@K:** $\frac{|\text{Rec}_{1:K}(u) \cap \text{Rel}(u)|}{K}$ ($K \in \{5, 10\}$)
- **Recall@K:** $\frac{|\text{Rec}_{1:K}(u) \cap \text{Rel}(u)|}{|\text{Rel}(u)|}$ ($K \in \{5, 10\}$)
- **Hit Rate@K:** $\mathbb{I}(|\text{Rec}_{1:K}(u) \cap \text{Rel}(u)| > 0)$
- **NDCG@K:** $\frac{\sum_{i=1}^{\min(K, |\text{Rec}|)} \frac{\mathbb{I}(\text{Rec}_i \in \text{Rel}(u))}{\log_2(i + 1)}}{\sum_{i=1}^{\min(K, |\text{Rel}(u)|)} \frac{1}{\log_2(i + 1)}}$
- **MAP@10:** Mean over users of $\frac{1}{\min(|\text{Rel}(u)|, 10)} \sum_{i=1}^{\min(10, |\text{Rec}|)} \text{Precision@}i(u) \cdot \mathbb{I}(\text{Rec}_i \in \text{Rel}(u))$
- **MRR@10:** Mean over users of $\frac{1}{r_u}$ where $r_u$ is the 1-based rank of the first relevant item in $\text{Rec}_{1:10}(u)$ (or `0` if none)
- **RMSE & MAE:** $\sqrt{\frac{1}{|E|} \sum (\hat{r}_{ui} - r_{ui})^2}$ and $\frac{1}{|E|} \sum |\hat{r}_{ui} - r_{ui}|$, reported **exclusively for `M2: SVD`** (the only method predicting calibrated 1–5 ratings)
- **Aggregate Catalog Coverage@10 (%):** $\frac{|\bigcup_{u} \text{Rec}_{1:10}(u) \cap \mathcal{I}|}{|\mathcal{I}|} \times 100$
- **Intra-List Diversity@10 (ILD):** Mean over users of $1 - \frac{2}{m(m-1)} \sum_{a < b} \text{cos\_sim}(\text{Rec}_a, \text{Rec}_b)$ over 19-D genre vectors
- **Novelty@10 (bits):** Mean self-information $-\log_2 \frac{\text{count}_{\text{train}}(i) + 1}{N_{\text{train}} + |\mathcal{I}|}$
- **Popularity Bias@10 (ARP):** Mean $\text{count}_{\text{train}}(i)$ over $\text{Rec}_{1:10}(u)$
- **Operational Metrics:** Mean, median, and P95 per-user inference latency (`ms`), API request count, token counts, estimated USD cost, failure rate, and fallback rate.

---

## 7. Statistical Testing Protocol

Implemented in [`statistics.py`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/statistics.py):
- **Confidence Intervals:** Paired user-level bootstrap percentile 95% CIs (`n_bootstrap = 2000`, `seed = 42`).
- **Hypothesis Tests:** Two-sided paired *t*-test and non-parametric Wilcoxon signed-rank test (`zero_method="wilcox"`) on per-user paired differences $\Delta_u = M_B(u) - M_A(u)$.
- **Effect Size:** Paired Cohen's $d_z = \bar{\Delta} / s_{\Delta}$.
- **Multiple-Comparison Correction:** Step-down Holm-Bonferroni correction applied per metric across the set of pairwise comparisons (`M1 vs M4`, `M2 vs M4`, `M3 vs M4`, `M4 vs M5`).

---

## 8. Controlled Cold-Start Protocol

For `k_obs ∈ {0, 1, 3, 5}`:
- Cohort: first `100` eligible test users who have `>= 5` training ratings and `>= 1` positive test target (`rating >= 4`).
- At each level `k_obs`, evaluation users' `train[k_obs:]`, `val`, and `test` rows are withheld from model training; only background users' training data plus each evaluation user's earliest `k_obs` chronological training interactions are exposed.
- All compared methods (`M1..M5`) are scored against the **identical** held-out test targets at every level.
