# Research Methodology: Evaluating LLM-Augmented Hybrid Recommendation Systems for Accuracy, Diversity and Cold-Start Performance

This document specifies the reproducible experimental protocol implemented in [`run_benchmark.py`](../RecommendationSystems/experiments/run_benchmark.py) and the [`recommendation`](../RecommendationSystems/recommendation/__init__.py) package.

---

## 1. Research Questions

- **RQ1:** Does hybrid recommendation (`M4`) outperform standalone collaborative (`M2`) and content-based (`M3`) methods?
- **RQ2:** Does Gemini reranking (`M6`) improve recommendation relevance?
- **RQ3:** Does Gemini (`M6`) improve recommendation diversity without significantly reducing accuracy?
- **RQ4:** How do different recommendation methods perform under controlled cold-start conditions (`k_obs ∈ {0, 1, 3, 5}`)?
- **RQ5:** Are LLM-based improvements worth the additional computational cost and latency?

---

## 2. Dataset, Splitting, and Eligibility

- **Dataset:** Verified MovieLens 100K (`100,000` ratings, `943` users, `1,682` movies, `0` duplicates, `1997-09-20` to `1998-04-22` UTC; SHA-256 fingerprints documented in [`DATASET.md`](DATASET.md)).
- **Primary Split — Per-User Chronological (`split_train_val_test`):** Deterministic per-user `70% / 15% / 15%` split ordered by `(timestamp, item_id)` (`train = 70,042`, `val = 14,979`, `test = 14,979`, `0` overlapping `(user_id, item_id)` pairs; all `943` users span `1997-09-20` to `1998-04-22`). Enforces *within-user* temporal order ($t_{\text{train}}(u) \le t_{\text{val}}(u) \le t_{\text{test}}(u)$), preserving per-user personalization at the cost of potential cross-user wall-clock overlap.
- **Supplementary Split — Global Temporal (`split_global_temporal`):** Deterministic global wall-clock `70% / 15% / 15%` chronological split (`train = 70,001` up to `1998-02-09T15:47:51Z`, `val = 14,999` from `1998-02-09T15:48:49Z` to `1998-03-27T22:06:54Z`, `test = 15,000` from `1998-03-27T22:07:03Z` onward; strictly `max(train.ts) < min(val.ts) < min(test.ts)` with `0` overlap). Eliminates cross-user future leakage completely, yielding `212` eligible test users of whom `155` (`73.1%`) have zero training history (`57` warm users).
- **Positive Relevance Definition:** Binary ground-truth relevance is `rating >= 4` (`POSITIVE_RATING_THRESHOLD = 4.0`).
- **Cohort Eligibility & Zero-Relevant Users (Per-User Split):**
  - Total users in `test_df`: **`943`** (`226` in global temporal split)
  - Eligible test users (`>= 1` rating `>= 4` in `test_df`): **`887`** (`212` in global temporal split)
  - Users with **`0` relevant test items**: **`56`** (`14` in global temporal split), excluded consistently across all ranking metrics to avoid undefined Recall/MAP/MRR denominators.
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
3. **MMR Diversity Weight (`mmr_lambda ∈ {0.3, 0.5, 0.7, 0.9}`):**
   - At fixed `C = 20` (`full_non_llm/`): `0.30` -> `NDCG@10 = 0.0539`, `ILD@10 = 0.5230` (selected for `C=20`).
4. **Validation-Only Candidate Pool Sensitivity (`C ∈ {20, 50, 100, 200}`, `per_user_v2` & `global_temporal`):**
   - Selection criterion specified *a priori* on `val_df` only: maximize `M5` validation `NDCG@10` (tie-break: higher `Candidate Recall@C`, then smaller `C`).
   - **Per-User Split Freeze (`N_val = 898`):** Frozen at **`C = 100, mmr_lambda = 0.50`** (`val NDCG@10 = 0.0554`, `val Candidate Recall@100 = 0.2252`), improving validation accuracy over `C=20` (`0.0539`) while avoiding `C=200` tail dilution (`0.0550`) and 2x LLM token bloat (`~12,255` tok/req).
   - **Global Temporal Split Freeze (`N_val = 239`):** Frozen at **`C = 50, mmr_lambda = 0.70`** (`val NDCG@10 = 0.1639`, `val Candidate Recall@50 = 0.1887`).

---

## 6. Mathematical Metric Definitions

Implemented in [`evaluator.py`](../RecommendationSystems/recommendation/evaluator.py) and [`diversity.py`](../RecommendationSystems/recommendation/diversity.py) with order preservation and deduplication:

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

Implemented in [`statistics.py`](../RecommendationSystems/recommendation/statistics.py):
- **Confidence Intervals:** Paired user-level bootstrap percentile 95% CIs (`n_bootstrap = 2000`, `seed = 42`).
- **Hypothesis Tests:** Two-sided paired *t*-test and non-parametric Wilcoxon signed-rank test (`zero_method="wilcox"`) on per-user paired differences $\Delta_u = M_B(u) - M_A(u)$.
- **Effect Size:** Paired Cohen's $d_z = \bar{\Delta} / s_{\Delta}$.
- **Multiple-Comparison Correction:** Step-down Holm-Bonferroni correction applied per metric across the set of pairwise comparisons (`M1 vs M4`, `M2 vs M4`, `M3 vs M4`, `M4 vs M5`).

---

## 8. Controlled Cold-Start Protocol & Adaptive Hybrid Formulation

For `k_obs ∈ {0, 1, 3, 5}`:
- **Cohort & Candidate Pools:** First `100` eligible test users having `>= 5` training ratings (`56` in `global_temporal`). After auditing the initial cold-start runner (`full_non_llm/`), candidate pool construction was corrected so **both `observed[:k_obs]` and `val_df` items are uniformly excluded** ($\mathcal{C}_{u,k} = \mathcal{I} \setminus (\text{Train}_{u,1:k} \cup \text{Val}_u)$), matching the full-cohort protocol cleanly (`full_non_llm/` is preserved untouched for provenance).
- **Hidden Interaction Isolation Verification:** At every level `k_obs`, all hidden interactions ($\text{Train}_{u,k+1:} \cup \text{Val}_u \cup \text{Test}_u$) are stripped before constructing `level_trainset`, training `SVD`, fitting `fit_popularity_baseline`, extracting content vectors, running `hybrid`/`adaptive_hybrid`, or building LLM prompts (`build_safe_user_prompt_context` assertions + adversarial invariance test).
- **Why Static `M2/M4/M5` Trail `M1: Popularity` in `0–5` Cold-Start:**
  1. At $k_{\text{obs}}=0$, `SVD` predicts un-weighted item bias ($\mu + b_i$) rather than support-damped Bayesian popularity (top-10 Bayesian popular films average `212.0` training ratings and hit `171 / 898` validation users), while `M4` (`hybrid.py`) collapses into `M2` whenever `collab_raw` is non-empty and `content_raw` is empty.
  2. At $k_{\text{obs}}=1$, `38.2%` (`360/943`) of users have zero positive (`>= 4`) ratings (`10.0%` at $k=3$, `5.1%` at $k=5$), starving `M3` and causing `M4` ($\alpha=0.75$ tuned on dense warm histories) to overweight noisy low-support latent factors without a popularity anchor.
- **History-Dependent Adaptive Hybrid (`adaptive_hybrid_recommendations`) & Ablations:**
  Uses ridge-regularized user fold-in $\hat{p}_u = (Q_u^\top Q_u + \lambda_{\text{fold}} I)^{-1} Q_u^\top (r_u - \mu - b_i)$ over frozen item factors together with smooth history-confidence gates ($k = |I_u|$, $k_+ = |\{i \in I_u : r_{ui} \ge 4\}|$):
  $$w_{\text{cf}}(k) = w_{\text{cf,max}} \frac{k}{k + \tau_{\text{cf}}}, \qquad w_{\text{cb}}(k_+) = w_{\text{cb,max}} \frac{k_+}{k_+ + \tau_{\text{cb}}}, \qquad w_{\text{pop}}(k, k_+) = 1 - w_{\text{cf}}(k) - w_{\text{cb}}(k_+)$$
  This guarantees exact popularity fallback at $k=0$ ($w_{\text{pop}} = 1.0$) and monotonically shifts weight toward content and regularized collaborative filtering as history grows. Four variants are compared identically on validation-frozen hyperparameters (`tune_adaptive_cold_start_on_validation`, zero `test_df` access): `M1: Popularity` (fallback baseline), `A1: Pop+Content` ($w_{\text{cf,max}}=0$), `A2: SVD-FoldIn` ($w_{\text{cf,max}}=1, w_{\text{cb,max}}=0, \tau_{\text{cf}}=0$), and `A3: Adaptive-Hybrid`.

---

## 9. Stratified User Sampling, Quota-Aware Scheduling & Cost Accounting (`gemini_randomized_v2`)

To remediate two methodological weaknesses identified in `gemini_100` (which took `eligible_users[:100]` (`user_id` `1..104`, yielding an inflated `M4` baseline `NDCG@10 = 0.0775` vs. `0.0486` on remaining `787` users) and ran at `C = 20` rather than the validation-frozen `C = 100`):
1. **History-Length Stratified Sampling (`sample_stratified_users`):** Eligible test users (`N = 887`) are sorted strictly by `(observed_train_history_length, user_id)` using `train_df` counts only (zero validation/test leakage), partitioned into `4` quantile quartiles (`222, 222, 222, 221` users across `14..25`, `25..49`, `49..106`, and `106..515` training ratings), and allocated `25` sampled users per quartile (`N = 100`, `seed = 42`, Hamilton proportional apportionment). Sample mean (`74.71`) and median (`48.5`) closely match the population (`77.08` / `49.0`), yielding `M4 NDCG@10 = 0.0524` vs. full-cohort `0.0519`. Complete user IDs and strata diagnostics are saved in [`sampling_procedure.json`](../RecommendationSystems/experiments/results/gemini_randomized_v2/sampling_procedure.json).
2. **Quota-Aware Scheduling & Adaptive Output Tokens:** `QuotaAwareScheduler` enforces sliding 60-second `RPM` (`12`) and `TPM` (`200,000`) ceilings, extracts server `retryDelay` hints on HTTP `429` responses up to bounded `--gemini-max-retries 3`, and adaptively scales `max_output_tokens` (`min(4096, 18 * C + 256) = 2056` for `C = 100`) so `100`-item JSON permutations cannot truncate.
3. **Model-Specific Pricing & Estimated vs. Billed Cost Separation:** [`config.py`](../RecommendationSystems/recommendation/config.py) maps verified Google AI Studio rates ([`ai.google.dev/gemini-api/docs/pricing`](https://ai.google.dev/gemini-api/docs/pricing), verified `2026-12-07`: `gemini-3.5-flash-lite` `$0.30 / 1M` input, `$2.50 / 1M` output incl. thinking tokens). Telemetry records both `requested_model` and SDK `actual_model` (`model_version`), checks pre-dispatch projected cost against `--max-api-cost`, and distinguishes **`paid_tier_equivalent_cost_usd`** (`estimated_cost_usd`) from **`actual_billed_cost_usd`** (`$0.00` under Free Tier, or `null` unverified against Cloud Billing on Paid Tier).
