# Evaluating LLM-Augmented Hybrid Recommendation Systems for Accuracy, Diversity, and Cold-Start Performance

A reproducible recommender-systems research codebase and Django workbench evaluating Popularity (`M1`), Surprise SVD (`M2`), 19-Genre Content-Based Filtering (`M3`), Weighted Hybrid Fusion (`M4`), MMR Diversity Reranking (`M5`), Adaptive Cold-Start Weighting (`A1`–`A3`), and Google Gemini Listwise Reranking (`M6`) on **MovieLens 100K**.

> **Research Integrity Notice:** This repository is a course/portfolio engineering and empirical benchmark project, **not published peer-reviewed research**. All metrics come verbatim from saved artifacts under [`RecommendationSystems/experiments/results/`](RecommendationSystems/experiments/results/). Offline benchmarks (`M1`–`M5`) cover the full eligible test cohort (`N = 887`), while live `gemini-3.5-flash-lite` (`M6`) results come from budget-capped runs: `gemini_smoke_5/` (`N = 5`), `gemini_100/` (`N = 100`, `86` live + `14` `429` fallbacks, `C = 20`), and stratified `gemini_randomized_v2/` (`N = 100`, `70` live + `2` cache + `28` `503`/validation fallbacks, `C = 100`). Live Gemini reranking showed **no statistically demonstrated accuracy advantage** over deterministic baselines across either `C = 20` or `C = 100`.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Experimental Tracks Overview](#2-experimental-tracks-overview)
3. [Methodology & Algorithms](#3-methodology--algorithms)
4. [Dataset, Splitting, and Leakage Controls](#4-dataset-splitting-and-leakage-controls)
5. [Verified Benchmark Results](#5-verified-benchmark-results)
6. [Sampling Bias & Cross-Population Incomparability](#6-sampling-bias--cross-population-incomparability)
7. [Gemini Negative Results, Latency, Diversity & Pricing](#7-gemini-negative-results-latency-diversity--pricing)
8. [Cold-Start Analysis & Adaptive History Weighting](#8-cold-start-analysis--adaptive-history-weighting)
9. [Installation, Usage & Reproducibility](#9-installation-usage--reproducibility)
10. [Testing, Security & CI Status](#10-testing-security--ci-status)
11. [Known Limitations & Future Work](#11-known-limitations--future-work)
12. [Dataset Attribution & Academic References](#12-dataset-attribution--academic-references)

---

## 1. Project Overview

1. **Recommendation & Benchmarking Core** (`RecommendationSystems/recommendation/`, `RecommendationSystems/experiments/`): Implements and evaluates `M1`–`M6` and cold-start baselines `A1`–`A3` with strict train/validation/test isolation, order-aware ranking metrics, bootstrap percentile CIs (`n = 2000`, `seed = 42`), paired `t`/Wilcoxon tests, Cohen's $d_z$, and Holm-Bonferroni correction.
2. **Django Web Application** (`RecommendationSystems/users/`, `RecommendationSystems/admins/`): Separates authenticated web accounts from MovieLens benchmark IDs (`1..943`), enforces staff approval, PBKDF2 authentication, CSRF/rate-limiting, SHA-256 artifact checksum verification, PDF export (`xhtml2pdf`), and an interactive evaluation dashboard (`/research/`).

Supporting documentation:
[docs/METHODOLOGY.md](docs/METHODOLOGY.md) · [docs/DATASET.md](docs/DATASET.md) · [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md) · [docs/GEMINI_INTEGRATION.md](docs/GEMINI_INTEGRATION.md) · [docs/LIMITATIONS.md](docs/LIMITATIONS.md) · [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) · [SECURITY.md](SECURITY.md) · [FINAL_VERIFICATION_REPORT.md](FINAL_VERIFICATION_REPORT.md) · [CHANGELOG.md](CHANGELOG.md)

---

## 2. Experimental Tracks Overview

Four distinct experimental tracks are preserved cleanly so earlier baselines remain intact alongside subsequent methodological remediations:

| Track Directory | Split Protocol | Cohort ($N$) | Candidate Pool & MMR | What It Evaluates |
|---|---|---|---|---|
| [`full_non_llm/`](RecommendationSystems/experiments/results/full_non_llm/) *(Original)* | Per-user `70/15/15` | `887` test (`100` cold) | `C = 20`, $\lambda = 0.30$ | Original `M1`–`M5` full-cohort baseline + legacy cold-start (`val_df` unexcluded, preserved for provenance) |
| [`per_user_v2/`](RecommendationSystems/experiments/results/per_user_v2/) *(Improved)* | Per-user `70/15/15` | `887` test (`100` cold) | `C = 100`, $\lambda = 0.50$ *(val-frozen)* | Pool sensitivity (`C ∈ {20,50,100,200}`), improved `M5`, corrected `val_df`-excluded cold-start (`A1`–`A3`) |
| [`global_temporal/`](RecommendationSystems/experiments/results/global_temporal/) *(Global-Temporal)* | Wall-clock `70/15/15` | `212` test (`56` cold) | `C = 50`, $\lambda = 0.70$ *(val-frozen)* | Strict cross-user temporal holdout (`train <= 1998-02-09`, `test >= 1998-03-27`; `73.1%` cold users) |
| [`gemini_smoke_5/`](RecommendationSystems/experiments/results/gemini_smoke_5/) & [`gemini_100/`](RecommendationSystems/experiments/results/gemini_100/) | Per-user `70/15/15` | `5` / `100` (`first_sorted`) | `C = 20`, $\lambda = 0.30$ | Live `gemini-3.5-flash-lite` `M6` vs. `M4`/`M5` (`86` live + `14` fallbacks in `gemini_100`) |
| [`gemini_randomized_v2/`](RecommendationSystems/experiments/results/gemini_randomized_v2/) | Per-user `70/15/15` | `100` (`stratified_random`) | `C = 100`, $\lambda = 0.50$ | Stratified 4-quartile `C=100` live Gemini (`70` live + `2` cache + `28` fallbacks vs. `M4`/`M5`) |

---

## 3. Methodology & Algorithms

* **M1: Popularity** ([`popularity.py`](RecommendationSystems/recommendation/popularity.py)): Bayesian damped training average over `train_df` (`damping = 10.0`).
* **M2: SVD** ([`collaborative.py`](RecommendationSystems/recommendation/collaborative.py)): `surprise.SVD` (`n_factors = 50`, `n_epochs = 20`, `lr_all = 0.005`, `reg_all = 0.02`, `random_state = 42` for per-user split; `(20, 15, 0.02)` selected on validation for `global_temporal`), $\hat{r}_{ui} = \text{clip}(\mu + b_u + b_i + \mathbf{q}_i^\top \mathbf{p}_u, 1, 5)$. Online web-user scoring uses ridge fold-in `score_svd_fold_in` (`reg = 0.5`) via [`_score_svd_fold_in`](RecommendationSystems/users/services.py) and [`score_svd_fold_in`](RecommendationSystems/recommendation/collaborative.py).
* **M3: Content-Based** ([`content_based.py`](RecommendationSystems/recommendation/content_based.py)): 19-D binary multi-hot genre vector $\mathbf{g}_i \in \{0,1\}^{19}$; L2-normalized user profile from positive `train_df` ratings ($r_{ui} \ge 4.0$) scored by cosine similarity.
* **M4: Hybrid** ([`hybrid.py`](RecommendationSystems/recommendation/hybrid.py)): Per-user min-max normalization over unseen candidates $\mathcal{C}_u$ with validation-tuned fusion weight $\alpha = 0.75$: $s_{\text{hybrid}} = \alpha \hat{s}_{\text{collab}} + (1 - \alpha)\hat{s}_{\text{content}}$, deterministic fallback to `M1`.
* **M5: Hybrid + MMR** ([`diversity.py`](RecommendationSystems/recommendation/diversity.py)): Greedy Maximal Marginal Relevance over `M4`'s top-$C$ pool maximizing $\lambda \cdot \text{rel}(i) - (1 - \lambda)\max_{j \in S}\text{cos\_sim}(\mathbf{g}_i, \mathbf{g}_j)$ (`C=20, λ=0.30` in Original/`gemini_100`; validation-frozen `C=100, λ=0.50` in `per_user_v2`/`gemini_randomized_v2`; `C=50, λ=0.70` in `global_temporal`).
* **M6: Hybrid + Gemini** ([`gemini_reranker.py`](RecommendationSystems/recommendation/gemini_reranker.py)): `google-genai` (`3.7.0` locked) listwise JSON reranker (`GeminiRerankOutput`) over `M4`'s exact top-$C$ pool using `gemini-3.5-flash-lite` (note: legacy `gemini-2.5-flash` / `gemini-2.5-flash-lite` returned `404 NOT_FOUND` on new Google AI Studio projects). Prompts delimit untrusted metadata, cache hits key on SHA-256 config+data, exact candidate permutation membership is enforced (`set(reranked) == set(original)`), and any API/schema error falls back deterministically to `M4` (`source="fallback"`, `is_fallback=True`).

---

## 4. Dataset, Splitting, and Leakage Controls

Download MovieLens locally with the setup command in section 9 before training or
testing. The downloader verifies the GroupLens ZIP against a pinned SHA-256 and
extracts only the required inputs and original README. If the GroupLens TLS
certificate fails verification, the script uses a pinned GitHub mirror over HTTPS.
All seven files must match the sizes and SHA-256 hashes from the official ZIP
before any are installed. An invalid archive checksum stops the download. Keep local datasets and
Docker images containing them private. SVD and popularity loads now require matching
checksums in a trusted model directory. The web service rebuilds invalid caches.

The current `global_temporal` protocol freezes the movie catalog at the final
training timestamp. Titles with later or missing release dates are excluded from
training, validation, relevance judgments and candidate generation. The run config
records each exclusion count under `catalog_filter`. Split statistics describe the
original windows. The historical results below used the full catalog.

* **MovieLens 100K (`RecommendationSystems/ml-100k/`):** `100,000` explicit ratings (`1–5`) across `943` users (`20–737` ratings, median `65.0`) and `1,682` movies (`19` genre flags), `0` nulls/duplicates, timestamps `1997-09-20` to `1998-04-22` UTC. Positive threshold: `rating >= 4` (`55,375` positive ratings, `55.38%`).
* **Per-User Split (`70/15/15`):** Ordered per user by `(timestamp, item_id)` (`train=70,042`, `val=14,979`, `test=14,979`, `0` `(user_id, item_id)` overlap). Ranks $\mathcal{I} \setminus (\text{Train}_u \cup \text{Val}_u)$. Out of `943` users, **`887`** have $\ge 1$ positive test rating (`56` zero-relevant users excluded consistently).
* **Global Temporal Split (`70/15/15`):** Partitioned strictly by wall-clock timestamp (`train <= 1998-02-09`, `test >= 1998-03-27`), removing cross-user future overlap (`N = 212` eligible test users; `155 / 212` = `73.1%` cold users).
* **Metrics & Leakage Guards:** Ranks evaluate `Precision@5/10`, `Recall@5/10`, `NDCG@5/10`, `Hit Rate@5/10`, `MAP@10`, `MRR@10`, `ILD@10`, `Catalog Coverage@10`, `Novelty@10`, `Popularity Bias@10` (`ARP`), `Candidate Recall@C`, plus explicit `RMSE`/`MAE` on `M2` (`evaluator.py`, `_dedupe_ordered`). `build_safe_user_prompt_context` and `evaluate_controlled_cold_start` in [`benchmark_pipeline.py`](RecommendationSystems/recommendation/benchmark_pipeline.py) assert zero held-out items enter `SVD`, popularity counts, content profiles, or LLM prompts.

---

## 5. Verified Benchmark Results

### 5.1 Full-Cohort Per-User Offline Evaluation (`N = 887`)

**Original (`full_non_llm/`, `C = 20, λ = 0.30`, `Candidate Recall@20 = 0.0763`):**

| Method | P@5 | P@10 | R@10 | NDCG@10 `[95% CI]` | HR@10 | MAP@10 | MRR@10 | ILD@10 | Cov@10 | Latency |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **M1: Popularity** | 0.0320 | 0.0352 | 0.0419 | 0.0443 `[0.0375, 0.0520]` | 0.2277 | 0.0202 | 0.0850 | **0.7581** | 3.21% | **0.083 ms** |
| **M2: SVD** | 0.0383 | 0.0364 | 0.0395 | 0.0439 `[0.0374, 0.0508]` | 0.2345 | 0.0187 | 0.0892 | 0.7476 | 11.24% | 1.197 ms |
| **M3: Content-Based** | 0.0178 | 0.0145 | 0.0174 | 0.0208 `[0.0169, 0.0253]` | 0.1251 | 0.0086 | 0.0547 | 0.1350 | **26.93%** | 0.803 ms |
| **M4: Hybrid** | 0.0476 | 0.0413 | 0.0467 | 0.0519 `[0.0449, 0.0587]` | 0.2672 | 0.0222 | 0.1093 | 0.3987 | 13.26% | 2.975 ms |
| **M5: Hybrid+MMR** | **0.0503** | **0.0417** | **0.0476** | **0.0535** `[0.0468, 0.0604]` | **0.2807** | **0.0225** | **0.1169** | 0.5221 | 12.84% | 3.162 ms |

*`M2` explicit rating error on `test_df`: `RMSE = 1.0049`, `MAE = 0.7986`.*
*Paired Holm-Bonferroni (`full_non_llm/`): `M4` beats `M2` (`NDCG@10 Δ=+0.0080, p_w=0.0038`) and `M3` (`+0.0311, p_w=8.90e-15`), while collapsing genre `ILD@10` (`-0.3490, p_w=9.06e-146`). `M5` recovers diversity (`+0.1234, d_z=+1.591, p_w=1.89e-143`) without hurting accuracy (`p_w=0.669`).*

**Improved Validation-Selected Pool (`per_user_v2/`, `C = 100, λ = 0.50`, `Candidate Recall@100 = 0.2099`):**
- Validation tuning (`N_val = 898`) froze `C = 100, λ = 0.50`, raising `M5: Hybrid+MMR` on test (`N = 887`) to **`P@10 = 0.0445`**, **`R@10 = 0.0506`**, **`NDCG@10 = 0.0557`** `[0.0487, 0.0625]`, **`HR@10 = 0.2943`**, **`ILD@10 = 0.6214`**, `Cov@10 = 13.44%` at **`3.60 ms`** (`M4 -> M5 P@10 p_w_holm = 0.0371`, `ILD@10 p_w_holm = 9.64e-146`).

### 5.2 Release-filtered global temporal evaluation

The training cutoff excluded 28 late or undated movies. Of 209 eligible test
users, 154 had no training history. The MMR reranker scored 0.1905 nDCG@10 overall.
The direction of the difference against popularity varied by user history.

| nDCG@10 difference | New to training | Returning |
|---|---:|---:|
| MMR minus popularity | −0.0107 | +0.0282 |
| MMR minus hybrid | +0.0113 | +0.0059 |

[Paired bootstrap intervals and exclusion counts](docs/temporal_catalog.json)
use 2,000 user resamples. The interval for MMR minus hybrid among returning
users includes zero. Reproduce from `RecommendationSystems/` with

```bash
python experiments/run_benchmark.py --seed 42 --top-k 5,10 --methods M1,M2,M3,M4,M5 \
  --cold-start-users 100 --cold-start-levels 0,1,3,5 --candidate-pool-size 50 \
  --candidate-pool-sizes 20,50,100,200 --select-pool-on-validation \
  --split-protocol global_temporal --include-adaptive-cold-start --output-dir /tmp/release-filtered
```

#### Historical full-catalog temporal evaluation (`global_temporal/`, `N = 212`)

Under non-overlapping wall-clock windows (`train <= 1998-02-09`, `test >= 1998-03-27`; `73.1%` cold users; `C = 50, λ = 0.70`, `Candidate Recall@50 = 0.1687`):
- `M2` rating error rises to **`RMSE = 1.0411`**, **`MAE = 0.8335`** (`+0.0362 RMSE` vs. per-user split).
- **`M1: Popularity`** achieves `P@10 = 0.2000`, `NDCG@10 = 0.1875` (`[0.1589, 0.2183]`), beating `M4` on `P@10` (`0.1844, p_w_holm = 0.00038`) because `73.1%` of test users have no training history.
- **`M5: Hybrid+MMR`** leads slightly on `NDCG@10 = 0.1901` (`[0.1629, 0.2201]`), `HR@10 = 0.7264`, `ILD@10 = 0.7140` (`M4 -> M5 NDCG@10 p_w_holm = 0.00077`).

### 5.3 Live Gemini Controlled Evaluation (`gemini_100/` & `gemini_randomized_v2/`)

| Cohort / Method | $N$ | Pool | P@10 | R@10 | NDCG@10 `[95% CI]` | ILD@10 `[95% CI]` | Mean Latency |
|---|---:|---:|---:|---:|---|---|---:|
| **`gemini_100` `M4`** *(E2E)* | 100 | 20 | 0.0530 | 0.0619 | 0.0775 `[0.0539, 0.1046]` | 0.4178 `[0.3896, 0.4479]` | 2.75 ms |
| **`gemini_100` `M5`** *(E2E)* | 100 | 20 | **0.0580** | **0.0667** | **0.0801** `[0.0567, 0.1055]` | **0.5378** `[0.5124, 0.5628]` | 2.93 ms |
| **`gemini_100` `M6_e2e`** *(86 live + 14 fallback)* | 100 | 20 | 0.0520 | 0.0616 | 0.0739 `[0.0499, 0.1003]` | 0.4775 `[0.4532, 0.5014]` | **2744.14 ms** |
| **`gemini_100` `M6_succ`** *(Live only)* | 86 | 20 | 0.0523 | 0.0649 | 0.0773 `[0.0502, 0.1060]` | 0.4733 `[0.4456, 0.5001]` | 2570.70 ms |
| **`gemini_randomized_v2` `M4`** *(Stratified)* | 100 | 100 | **0.0400** | **0.0519** | **0.0524** `[0.0328, 0.0748]` | 0.4056 `[0.3744, 0.4382]` | 3.24 ms |
| **`gemini_randomized_v2` `M5`** *(Stratified)* | 100 | 100 | 0.0370 | 0.0492 | 0.0452 `[0.0281, 0.0652]` | **0.6262** `[0.5998, 0.6518]` | 4.08 ms |
| **`gemini_randomized_v2` `M6_e2e`** *(72 succ + 28 fallback)* | 100 | 100 | 0.0380 | 0.0500 | 0.0508 `[0.0312, 0.0735]` | 0.4293 `[0.3978, 0.4608]` | **12122.87 ms** |
| **`gemini_randomized_v2` `M6_succ`** *(70 live + 2 cache)* | 72 | 100 | 0.0361 | 0.0488 | 0.0468 `[0.0258, 0.0711]` | 0.4611 `[0.4246, 0.4953]` | 9535.46 ms |

*Note: On the 5-user pre-check (`gemini_smoke_5/`, `5/5` live successes), `NDCG@10` was `M4 = 0.1953`, `M5 = 0.1895`, `M6 = 0.1851`.*

---

## 6. Sampling Bias & Cross-Population Incomparability

- **Sampling Bias in `gemini_100`:** `gemini_100` selected `eligible_users[:100]` (`user_id 1..104`). On those `100` users, `M4` scores **`NDCG@10 = 0.0775`** (`Candidate Recall@20 = 0.0976`) versus **`0.0486`** on the remaining `787` users (`59.5%` higher baseline). `gemini_randomized_v2` remediates this via 4-quartile observed training-history stratified sampling (`seed = 42`, mean history `74.71` vs. population `77.08`; `M4 NDCG@10 = 0.0524` vs. full-cohort `0.0519`).
- **Why Cross-Population Numbers Cannot Be Compared Directly:** Metrics across `full_non_llm` (`N = 887`), `gemini_100` (`N = 100`, `user_ids 1..104`), `gemini_smoke_5` (`N = 5`), and `global_temporal` (`N = 212`, `73.1%` cold users with higher relevant test-item density per active target) are **not horizontally comparable**. Only paired within-cohort comparisons over identical users, candidate pools, and held-out targets are valid.

---

## 7. Gemini Negative Results, Latency, Diversity & Pricing

- **No Accuracy Advantage (Negative Result for RQ2):** On `gemini_100` (`C=20`), `M6` trails both `M4` and `M5` in E2E (`0.0739` vs. `0.0775` / `0.0801`) and live-success (`0.0773` vs. `0.0815` / `0.0840`) evaluations (`p_Holm >= 0.17`). On unbiased stratified `gemini_randomized_v2` (`C=100`, `Candidate Recall = 0.2011`), `M6` again shows **zero significant accuracy gains** (`M4 -> M6_e2e NDCG@10 = -0.0016 [-0.0067, +0.0030]`, `p_Holm = 1.0`; `M6_succ = 0.0468` vs. `M4_succ = 0.0491`, `M5_succ = 0.0463`, all Holm accuracy `p >= 0.21`), while `P@5` slightly ticks up (`0.0520` vs `0.0500`, `p_Holm >= 0.37`, non-significant; non-significance is not proof of equivalence).
- **Latency, Diversity & Reliability Trade-Offs (RQ3, RQ5):** On `gemini_100` (`C=20`), `M6` lifted `ILD@10` over `M4` (`+0.0598`) while trailing `M5` (`0.4775` vs. `0.5378`) at `~936x` latency (`2744.14 ms`) and `14.0%` HTTP `429` fallbacks. At `C=100` (`gemini_randomized_v2`), `M6_e2e` achieves half the diversity lift over `M4` (`0.4293` vs. `0.4056`, `p_t = 0.0034`) and still trails `M5` substantially (`0.6262`, `p_t = 1.15e-29`, `d_z = -1.655`), while suffering **`28.0%` fallbacks** (`14` transient `503` `server_error`s + `14` `validation_error`s from out-of-pool hallucinated/missing IDs caught by permutation validation) at **`~2,973x` slower E2E latency** (`12,122.87 ms`, median `8,661.75 ms`, `P95 29,849.63 ms`, including `603.73 s` scheduler waits).
- **Verified Pricing Accounting:** Pre-correction artifact logs in `gemini_100/` (`$0.048142`) and `gemini_smoke_5/` (`$0.002714`) applied legacy `$0.15 / $0.60` defaults per 1M tokens. Under verified `gemini-3.5-flash-lite` Paid Tier rates ([`ai.google.dev/gemini-api/docs/pricing`](https://ai.google.dev/gemini-api/docs/pricing), `$0.30` input / `$2.50` output per 1M tokens), **Paid Tier equivalents are `$0.116826`** (`gemini_100`), **`$0.006600`** (`gemini_smoke_5`), and **`$0.354082`** (`gemini_randomized_v2`, `839,589` total tokens: `793,132` prompt + `46,457` completion under `$0.50` cap), while **actual Free Tier billed cost is `$0.00`**.

---

## 8. Cold-Start Analysis & Adaptive History Weighting

Controlled cold-start results (`per_user_v2/`, `N = 100`, `obs ∪ val` symmetrically excluded across all 8 variants; original `full_non_llm/` preserved separately):

| $k_{\text{obs}}$ | M1 Pop | M2 SVD | M3 CB | M4 Hybrid | M5 MMR | A1 Pop+CB | A2 SVD-FoldIn | A3 Adaptive-Hybrid (`NDCG@10` / `HR@10` / `ILD`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **0** | **0.0490** | 0.0370 | 0.0000 | 0.0370 | 0.0386 | **0.0490** | **0.0490** | **0.0490** / **0.270** / 0.7496 |
| **1** | **0.0490** | 0.0359 | 0.0122 | 0.0319 | 0.0318 | 0.0428 | 0.0407 | 0.0372 / 0.220 / 0.7057 |
| **3** | **0.0491** | 0.0363 | 0.0182 | 0.0326 | 0.0394 | 0.0449 | 0.0414 | 0.0421 / 0.250 / 0.5936 |
| **5** | **0.0491** | 0.0351 | 0.0384 | 0.0314 | 0.0408 | 0.0460 | 0.0399 | 0.0461 / **0.320** / 0.5194 |

* **Adaptive Hybrid Formulation (`A1`–`A3`, `val_df`-tuned):** Uses ridge fold-in $\hat{\mathbf{p}}_u = (\mathbf{Q}_u^\top \mathbf{Q}_u + \lambda_{\text{fold}}\mathbf{I})^{-1}\mathbf{Q}_u^\top(\mathbf{r}_u - \mu - \mathbf{b}_i)$ with smooth history gates $w_{\text{cf}}(k) = w_{\text{cf,max}}\frac{k}{k+\tau_{\text{cf}}}$, $w_{\text{cb}}(k_+) = w_{\text{cb,max}}\frac{k_+}{k_++\tau_{\text{cb}}}$, and $w_{\text{pop}} = 1 - w_{\text{cf}} - w_{\text{cb}}$ (`k=0 -> w_pop = 1.0`).
* **Why Static Models Lose at $k \le 5$:** At $k=1$, `38.2%` (`360/943`) of users lack any rating $\ge 4$, starving `M3` and exposing `M4` ($\alpha=0.75$) to noisy sparse factors without a popularity anchor. Top-10 Bayesian popular films average `212.0` training ratings and hit `171 / 898` validation users directly.
* **Adaptive Negative Results:** `A3` guarantees exact popularity fallback at $k=0$ and leads on `P@10` (`0.0410`), `R@10` (`0.0504`), and `HR@10` (`0.320`) at $k=5$ (and reaches `NDCG@10 = 0.0865` vs. `M1 0.0728` in `global_temporal/`), yet **`M1: Popularity` still beats `A3` at $k=1$ (`p_w_holm = 0.0134`)**, Holm-corrected `NDCG@10` differences at $k \in \{3, 5\}$ remain non-significant ($p_w \ge 0.15$), and `A3` lowers genre diversity (`ILD@10 = 0.5194` vs. `0.7463`).

---

## 9. Installation, Usage & Reproducibility

Supported Python: **`>=3.12,<3.14`** (matching `Django>=6.0.8,<6.1`; verified in Python `3.12.9`; CI matrix tests `3.12` and `3.13`).

```bash
git clone https://github.com/shashivardhan-m/Recommendation-system.git
cd Recommendation-system
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install -r requirements-dev.txt
cp .env.example .env

python RecommendationSystems/scripts/setup_dataset.py --download --json
cd RecommendationSystems
python manage.py migrate --noinput
python scripts/train_models.py --seed 42 --json
DJANGO_DEBUG=True python manage.py runserver
```

Run a deterministic offline benchmark (`M1`–`M5`, zero API key needed):

```bash
cd RecommendationSystems
python experiments/run_benchmark.py --seed 42 --num-users 10 --methods M1,M2,M3,M4,M5 --cold-start-users 10 --output-dir /tmp/repro_smoke_bench
```

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for locked installs (`requirements-lock.txt`), Docker + Gunicorn deployment, and full CLI flags.

---

## 10. Testing, Security & CI Status

Executed **2026-12-07** in an isolated Python `3.12.9` virtual environment (`requirements-dev.txt`) offline without `GOOGLE_API_KEY`:
- **`pytest --cov`**: **`78 passed, 1 warning`** (`0` failed, `0` skipped), **`79%` statement coverage (`2,852 / 3,597` statements)**.
- **Static, Dependency, Migration & Container Checks**: `python -m compileall -q RecommendationSystems`, `ruff check .` (`0` errors), `pip check`, `pip-audit -r requirements-lock.txt` (`0` known vulnerabilities across `Django==6.0.11`, `python-dotenv==1.2.4`, `gunicorn==25.3.0`), `manage.py check` (`0` issues), `manage.py check --deploy` (`4` default non-TLS dev warnings `W004, W008, W012, W016`), `manage.py makemigrations --check --dry-run`, `manage.py migrate`, and non-root Gunicorn `Dockerfile` build/E2E test (`200 / 403 / fallback`) all passed locally.
- **GitHub Actions CI Status:** Remote workflow runs [`47795254898`](https://github.com/shashivardhan-m/Recommendation-system/actions/runs/47795254898) (`1ff3da5`), [`47802504798`](https://github.com/shashivardhan-m/Recommendation-system/actions/runs/47802504798) (`873e8cb`), and [`47804637901`](https://github.com/shashivardhan-m/Recommendation-system/actions/runs/47804637901) (`735361f` on rewritten secret-free history) **passed all 4 jobs (`4/4` green)**: `dependency-vulnerability-scan`, `secret-scan`, `quality-and-tests (3.12)`, and `quality-and-tests (3.13)`.
- **Security & Historical Credential Resolution:** Pre-remediation `AIza...` literals (`91770f8` / `df0d688`) were scrubbed from Git history via `git-filter-repo` (`0` exposed key literals remain in `git rev-list --all`) and confirmed deleted by the repository owner on `2026-12-07` ([SECURITY.md](SECURITY.md), [`FINAL_VERIFICATION_REPORT.md`](FINAL_VERIFICATION_REPORT.md)).

---

## 11. Known Limitations & Future Work

1. **Coarse Features:** MovieLens 100K provides only 19 binary genres (`M3 NDCG@10 = 0.0208`); richer plot/text metadata could change both `M3` and `M6` behavior.
2. **Gemini Hallucination & API Reliability at `C = 100`:** In `gemini_randomized_v2/`, increasing candidate pool size from `20` to `100` raised LLM fallback rate from `14.0%` (`429`) to `28.0%` (`14` transient `503` errors + `14` out-of-pool/missing-ID validation rejections) and increased latency to `12.1 s/user`.
3. **Production Deployment Caveats:** Multi-worker Gunicorn rate limiting requires switching `LocMemCache` to Redis, plus configuring TLS/HSTS environment flags and an external persistent DB.

**Future Directions:** Test pairwise/listwise prompt compression or embedding side-information to curb `C = 100` ID hallucinations; evaluate textual synopses on MovieLens 1M / Amazon Reviews; combine adaptive cold-start weighting with post-hoc MMR. See [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

---

## 12. Dataset Attribution & Academic References

Uses **MovieLens 100K** from **GroupLens Research** (`https://grouplens.org/datasets/movielens/100k/`, non-commercial research license; download locally with the setup script). Do not redistribute local data or built images containing it.

1. F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4, Article 19 (December 2015). DOI: [`10.1145/2827872`](https://doi.org/10.1145/2827872)
2. Jonathan L. Herlocker, Joseph A. Konstan, Al Borchers, and John Riedl. 1999. *An Algorithmic Framework for Performing Collaborative Filtering.* Proceedings of ACM SIGIR '99. DOI: [`10.1145/312624.312682`](https://doi.org/10.1145/312624.312682)
3. Yehuda Koren, Robert Bell, and Chris Volinsky. 2009. *Matrix Factorization Techniques for Recommender Systems.* IEEE Computer 42, 8 (2009), 30–37. DOI: [`10.1109/MC.2009.263`](https://doi.org/10.1109/MC.2009.263)
4. Jaime Carbonell and Jade Goldstein. 1998. *The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries.* Proceedings of ACM SIGIR '98. DOI: [`10.1145/290941.291025`](https://doi.org/10.1145/290941.291025)
5. Nicolas Hug. 2020. *Surprise: A Python library for recommender systems.* Journal of Open Source Software 5, 52 (2020), 2174. DOI: [`10.21105/joss.02174`](https://doi.org/10.21105/joss.02174)
