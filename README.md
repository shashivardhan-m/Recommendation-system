# Evaluating LLM-Augmented Hybrid Recommendation Systems for Accuracy, Diversity and Cold-Start Performance

A reproducible research codebase and Django recommendation workbench evaluating traditional collaborative filtering, genre-based content profiles, weighted hybrid fusion, Maximum Marginal Relevance (MMR) diversity reranking, and structured Google Gemini LLM reranking on the **MovieLens 100K** dataset.

> **Evaluation Scope Notice:** All numerical performance results reported below come directly from saved execution artifacts under [`RecommendationSystems/experiments/results/`](RecommendationSystems/experiments/results/). Offline evaluation of traditional algorithms (`M1`–`M5`) is complete on the full test cohort (`N = 887` eligible users). Offline live evaluation of `M6` (Hybrid + Gemini) remains **pending** (`GOOGLE_API_KEY` unset; `api_telemetry.json` reports `status="pending"`), and this repository does not claim live Gemini performance gains where unmeasured. Mocked API, validation, and deterministic fallback paths are verified via automated tests.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Research Motivation](#2-research-motivation)
3. [Research Questions](#3-research-questions)
4. [System Architecture](#4-system-architecture)
5. [Dataset Description](#5-dataset-description)
6. [Mathematical Formulation of SVD](#6-mathematical-formulation-of-svd)
7. [Content-Based Filtering Methodology](#7-content-based-filtering-methodology)
8. [Hybrid Ranking Formulation](#8-hybrid-ranking-formulation)
9. [MMR Reranking Methodology](#9-mmr-reranking-methodology)
10. [Gemini Reranking Methodology](#10-gemini-reranking-methodology)
11. [Experimental Protocol](#11-experimental-protocol)
12. [Evaluation Metrics](#12-evaluation-metrics)
13. [Actual Verified Benchmark Results](#13-actual-verified-benchmark-results)
14. [Statistical Analysis](#14-statistical-analysis)
15. [Cold-Start Evaluation](#15-cold-start-evaluation)
16. [Accuracy–Diversity Trade-Offs](#16-accuracydiversity-trade-offs)
17. [API Cost and Latency Analysis](#17-api-cost-and-latency-analysis)
18. [Installation Instructions](#18-installation-instructions)
19. [Usage Instructions](#19-usage-instructions)
20. [Testing and CI Status](#20-testing-and-ci-status)
21. [Reproducibility Instructions](#21-reproducibility-instructions)
22. [Known Limitations](#22-known-limitations)
23. [Future Research Directions](#23-future-research-directions)
24. [Dataset Attribution](#24-dataset-attribution)
25. [Relevant Academic References](#25-relevant-academic-references)

---

## 1. Project Overview

This project combines two tightly decoupled layers:
1. **Reproducible Recommendation & Benchmarking Core** (`RecommendationSystems/recommendation/`, `RecommendationSystems/experiments/`): Implements six comparable pipelines—Popularity Baseline (`M1`), Surprise SVD Collaborative Filtering (`M2`), 19-Genre Content-Based Filtering (`M3`), Normalized Hybrid Fusion (`M4`), Hybrid + MMR Diversity Reranking (`M5`), and Hybrid + Google Gemini LLM Reranking (`M6`)—under strict chronological `70/15/15` train/validation/test isolation.
2. **Security-Hardened Django Web Application** (`RecommendationSystems/users/`, `RecommendationSystems/admins/`, `RecommendationSystems/Recommendation_Systems/`): Provides account registration with staff moderation, PBKDF2 authentication, movie search & rating over all 1,682 MovieLens 100K items, genre preference onboarding, real-user vs. benchmark-demo separation, recommendation history, PDF export (`xhtml2pdf`), grounded metadata explanations, and an interactive Research Evaluation Dashboard rendering saved experimental CSV/JSON outputs.

Supporting portfolio documentation:
- [AUDIT_REPORT.md](AUDIT_REPORT.md) — Baseline technical audit and verified remediation status
- [METHODOLOGY.md](METHODOLOGY.md) — Experimental protocol, validation tuning, metric equations, and statistical tests
- [DATASET.md](DATASET.md) — MovieLens 100K integrity checks, licensing, SHA-256 fingerprints, and chronological splits
- [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md) — Full benchmark tables, statistical comparisons, and cold-start results
- [GEMINI_INTEGRATION.md](GEMINI_INTEGRATION.md) — Gemini SDK integration, prompt-injection defense, caching, and fallback guarantees
- [LIMITATIONS.md](LIMITATIONS.md) — Data, algorithmic, evaluation, LLM, and deployment limitations
- [SECURITY.md](SECURITY.md) — Application security model, authorization, secret redaction, and threat mitigations
- [REPRODUCIBILITY.md](REPRODUCIBILITY.md) — Exact setup, training, CI, Docker, and experiment commands
- [CHANGELOG.md](CHANGELOG.md) — Chronological engineering history

---

## 2. Research Motivation

Classical collaborative filtering (e.g., matrix factorization via SVD) captures latent user-item affinity well when interaction histories are dense, yet suffers from three structural challenges:
1. **Sparsity and Cold-Start Degradation:** New users or sparse-history users lack sufficient ratings to anchor latent user vectors.
2. **Diversity Narrowing & Filter Bubbles:** Score-maximizing fusion frequently concentrates top-$K$ slates on narrow dominant genres.
3. **LLM Reranking Trade-Offs:** Large Language Models (LLMs) such as Gemini 2.5 Flash can jointly inspect candidate titles, genres, and continuous ranking scores to reorder candidate pools with human-readable rationales, but introduce hallucination risks (invented or dropped IDs), prompt-injection surfaces, monetary API costs, and orders-of-magnitude higher latency. Measuring both **statistical gains** and **operational cost** relative to deterministic hybrid and MMR baselines is therefore essential before deployment.

---

## 3. Research Questions

- **RQ1:** Does normalized hybrid recommendation (`M4`) outperform standalone collaborative (`M2`) and content-based (`M3`) methods?
- **RQ2:** Does Gemini LLM reranking (`M6`) improve recommendation relevance over identical hybrid candidate pools?
- **RQ3:** Does Gemini reranking (`M6`) improve intra-list diversity without significantly reducing accuracy compared to `M4` and `M5`?
- **RQ4:** How do recommendation methods perform under controlled cold-start conditions ($k_{\text{obs}} \in \{0, 1, 3, 5\}$ earliest chronological interactions)?
- **RQ5:** Are any LLM-driven ranking gains worth the additional computational latency and API cost compared to sub-5 ms traditional methods?

---

## 4. System Architecture

```mermaid
flowchart LR
    U["Authenticated Web User or Benchmark Runner"] --> W["Django Views & Security Layer"]
    W -->|"Real User Ratings & Genres"| S["RecommendationService (Lazy Artifact Loader)"]
    W -->|"Benchmark Demo User (1..943)"| S
    D["MovieLens 100K (u.data / u.item / u.genre)"] -->|"Chronological 70/15/15 Split"| M["M1 Popularity · M2 SVD · M3 19-Genre Content"]
    M -->|"Trained on train_df only"| S
    S -->|"Normalized Fusion (M4)"| P["Top-C Candidate Pool"]
    P -->|"M5"| MMR["MMR Diversity Reranker"]
    P -->|"M6 (Optional, Leak-Free Guard)"| GEM["GeminiReranker (google-genai + JSON Schema + Cache)"]
    GEM -->|"Validated Permutation or Fallback"| R["Ranked Recommendations + Grounded Explanations + History/PDF"]
    MMR --> R
    E["experiments/run_benchmark.py"] -->|"Saved CSV/JSON/Charts"| RD["Research Evaluation Dashboard (/research/)"]
```

---

## 5. Dataset Description

Experiments use the verified **MovieLens 100K** (`ml-100k`) dataset from GroupLens Research (canonical directory: `RecommendationSystems/ml-100k/`):
- **Scale:** `100,000` explicit ratings (`1–5` integer scale) across `943` users and `1,682` movies, with `0` null values, `0` duplicate rows, and `0` duplicate `(user_id, item_id)` pairs.
- **Temporal Span:** Unix epoch timestamps `874724710` to `893286638` (`1997-09-20T03:05:10Z` to `1998-04-22T23:10:38Z`).
- **Minimum Activity:** Every MovieLens user has between `20` and `737` ratings (median `65.0`); `55,375` ratings (`55.38%`) meet the positive threshold `rating >= 4`.
- **Metadata (`u.item`):** Parsed with `latin-1` across all 24 pipe-delimited columns: `item_id`, `title`, `release_date`, `release_year`, `imdb_url`, and all **19 binary genre flags** (`unknown` plus 18 active genres). Item `video_release_date` is empty across all 1,682 entries.
- **User Isolation:** MovieLens IDs (`1..943`) are explicitly validated (`validate_movielens_user_id(..., user_source="movielens")`) and kept strictly isolated from Django `auth_user.id` web accounts.

Full SHA-256 dataset fingerprints and split audits are recorded in [DATASET.md](DATASET.md).

---

## 6. Mathematical Formulation of SVD

Implemented in [`collaborative.py`](RecommendationSystems/recommendation/collaborative.py) using `surprise.SVD`:

$$\hat{r}_{ui} = \text{clip}\!\left(\mu + b_u + b_i + \mathbf{q}_i^\top \mathbf{p}_u,\; 1.0,\; 5.0\right)$$

where $\mu$ is the training global rating mean, $b_u \in \mathbb{R}$ and $b_i \in \mathbb{R}$ are regularized user and item biases, and $\mathbf{p}_u, \mathbf{q}_i \in \mathbb{R}^f$ are $f$-dimensional latent factors trained on `train_df` by minimizing regularized squared error via stochastic gradient descent:

$$\min_{\mathbf{p}, \mathbf{q}, b} \sum_{(u,i) \in \mathcal{K}_{\text{train}}} \left(r_{ui} - \mu - b_u - b_i - \mathbf{q}_i^\top \mathbf{p}_u\right)^2 + \lambda_{\text{reg}}\left(b_u^2 + b_i^2 + \|\mathbf{p}_u\|_2^2 + \|\mathbf{q}_i\|_2^2\right)$$

For interactive Django web users who rate movies outside the static offline `Trainset`, [`services.py`](RecommendationSystems/users/services.py#L210-L248) computes an online ridge fold-in user vector ($\lambda_{\text{ridge}} = 0.5$) over frozen item factors $\mathbf{Q}_u$:

$$\mathbf{p}_u^{\text{web}} = \left(\mathbf{Q}_u^\top \mathbf{Q}_u + \lambda_{\text{ridge}} \mathbf{I}_f\right)^{-1} \mathbf{Q}_u^\top \left(\mathbf{r}_u - \mu \mathbf{1} - \mathbf{b}_u\right)$$

Tuned offline parameters (frozen on `val_df`): `n_factors = 50`, `n_epochs = 20`, `lr_all = 0.005`, `reg_all = 0.02`, `random_state = 42`.

---

## 7. Content-Based Filtering Methodology

Implemented in [`content_based.py`](RecommendationSystems/recommendation/content_based.py):
- Each movie $i \in \mathcal{I}$ is encoded as a 19-dimensional binary multi-hot genre vector $\mathbf{g}_i \in \{0, 1\}^{19}$.
- A personalized user profile vector $\mathbf{u}_c$ is constructed exclusively from positive training interactions ($r_{ui} \ge \tau = 4.0$) weighted by $w_{ui} = r_{ui} - \tau + 1.0$:

$$\tilde{\mathbf{u}}_c = \sum_{(i, r_{ui}) \in \text{Train}_u,\, r_{ui} \ge \tau} (r_{ui} - \tau + 1.0)\,\mathbf{g}_i, \qquad \mathbf{u}_c = \frac{\tilde{\mathbf{u}}_c}{\|\tilde{\mathbf{u}}_c\|_2}$$

- Candidate items are scored by cosine similarity $\text{sim}_{\text{content}}(u, i) = \frac{\mathbf{u}_c^\top \mathbf{g}_i}{\|\mathbf{u}_c\|_2 \|\mathbf{g}_i\|_2}$ (or from explicit `UserGenrePreference` selections for web users without $\ge 4$ ratings).

---

## 8. Hybrid Ranking Formulation

Implemented in [`hybrid.py`](RecommendationSystems/recommendation/hybrid.py):
Over the unseen candidate pool $\mathcal{C}_u$, collaborative predictions $s_{\text{collab}}(u, i)$ and content similarities $s_{\text{content}}(u, i)$ are min-max normalized independently across $\mathcal{C}_u$ to $[0, 1]$ (`_normalize_score_dict`). Under the default `"alpha"` fusion strategy (with `"ce"` equal-weight and `"wrec"` reciprocal-rank fusion also supported):

$$s_{\text{hybrid}}(u, i) = \alpha \cdot \hat{s}_{\text{collab}}(u, i) + (1 - \alpha) \cdot \hat{s}_{\text{content}}(u, i), \qquad \alpha \in [0, 1]$$

Validation tuning selected **`alpha = 0.75`** (`75%` SVD collaborative signal, `25%` 19-genre content signal). If neither signal exists (strict zero-history cold-start), the system falls back deterministically to the damped Bayesian Popularity baseline [`popularity.py`](RecommendationSystems/recommendation/popularity.py) (`damping = 10.0`).

---

## 9. MMR Reranking Methodology

Implemented in [`diversity.py`](RecommendationSystems/recommendation/diversity.py) (`mmr_rerank`):
Starting from `M4`'s top-$C$ candidate pool ($C = 20$ in offline evaluation), candidate relevance scores are normalized to $\text{rel}(i) \in [0, 1]$. Items are selected greedily into result set $S$ by maximizing:

$$\text{MMR}(i) = \lambda \cdot \text{rel}(i) - (1 - \lambda) \cdot \max_{j \in S} \text{cos\_sim}(\mathbf{g}_i, \mathbf{g}_j)$$

Validation tuning selected **`mmr_lambda = 0.30`** (`30%` relevance retention, `70%` redundancy penalty against previously selected items' genre vectors).

---

## 10. Gemini Reranking Methodology

Implemented in [`gemini_reranker.py`](RecommendationSystems/recommendation/gemini_reranker.py):
- **Client & Schema:** Uses the official `google-genai` SDK (`>=1.0.0`, tested `3.6.1`) requesting structured JSON (`GeminiRerankOutput`: `reranked_item_ids: List[int]`, optional `rationale`).
- **Candidate Metadata & Zero-Leakage User Context:** Supplies `CandidateItem` records (`item_id`, `title`, `genres`, `collab_score`, `content_score`, `hybrid_score`) alongside user positive history constructed strictly from `train_df` (`build_safe_user_prompt_context`), raising `ValueError` if any held-out `val`/`test` item appears.
- **Security & Validation:** Wraps untrusted movie strings in delimited JSON blocks with system instructions rejecting embedded prompt directives; validates exact permutation equality (`set(reranked_ids) == set(original_ids)` with zero duplicates or invented IDs); aligns scores strictly by `item_id` lookup.
- **Caching, Retries & Deterministic Fallback:** Configuration-aware SHA-256 disk/memory cache (`GEMINI_CACHE_DIR`); bounded exponential retries on transient `429`/`5xx`/timeouts; deterministic fallback (`source="fallback"`, `is_fallback=True`) returning `M4`'s exact hybrid ranking whenever credentials are absent or validation/API calls fail.

---

## 11. Experimental Protocol

- **Splitting:** Deterministic per-user chronological `70% / 15% / 15%` split ordered by `(timestamp, item_id)`: `train = 70,042`, `val = 14,979`, `test = 14,979`, verified `0` train/val, `0` train/test, and `0` val/test `(user_id, item_id)` overlaps.
- **Cohort & Eligibility:** All `943` users appear in `test_df`; **`887` users** have at least one positive test rating (`rating >= 4`) and form the identical ranking evaluation cohort across all methods (`56` zero-relevant users excluded consistently to avoid undefined Recall/MAP/MRR).
- **Full-Catalog Protocol:** Every test user ranks $\mathcal{I} \setminus (\text{Train}_u \cup \text{Val}_u)$.
- **Reranking Protocol:** `M5` and `M6` operate on the identical `M4` top-`20` candidate pool (`Candidate Recall@20 = 0.0763` across `N = 887`).
- **Validation-Only Tuning:** SVD grid, Hybrid $\alpha \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$, and MMR $\lambda \in \{0.3, 0.5, 0.7, 0.9\}$ were tuned solely on `val_df` (`898` validation users) and frozen prior to test evaluation.

---

## 12. Evaluation Metrics

Implemented in [`evaluator.py`](RecommendationSystems/recommendation/evaluator.py) and [`diversity.py`](RecommendationSystems/recommendation/diversity.py) with order preservation and deduplication:
- **Accuracy (`K ∈ {5, 10}`):** Precision@K, Recall@K, NDCG@K, Hit Rate@K, MAP@10, MRR@10.
- **Rating Error (`M2: SVD` only):** RMSE and MAE over explicit ratings on `test_df`.
- **Beyond-Accuracy (`@10`):** Intra-List Diversity (`ILD@10 = 1 - mean pairwise genre cosine similarity`), Novelty (`-log2((count + 1) / (N_train + |I|))` bits), Aggregate Catalog Coverage (`%` of 1,682 items), and Popularity Bias (Average Recommendation Popularity).
- **Operational:** Mean/Median/P95 per-user latency (`ms`), API requests, token usage, estimated USD cost, and fallback/failure rates.

---

## 13. Actual Verified Benchmark Results

Results below come verbatim from [`RecommendationSystems/experiments/results/full_non_llm/`](RecommendationSystems/experiments/results/full_non_llm/) (`N = 887` eligible test users):

| Method | P@5 | NDCG@5 | P@10 | R@10 | NDCG@10 [95% CI] | HR@10 | MAP@10 | MRR@10 | ILD@10 | Novelty@10 | Cov@10 | Mean Latency |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **M1: Popularity** | 0.0320 | 0.0373 | 0.0352 | 0.0419 | 0.0443 `[0.0375, 0.0520]` | 0.2277 | 0.0202 | 0.0850 | **0.7581** | 8.8486 | 3.21% | **0.083 ms** |
| **M2: SVD** | 0.0383 | 0.0411 | 0.0364 | 0.0395 | 0.0439 `[0.0374, 0.0508]` | 0.2345 | 0.0187 | 0.0892 | 0.7476 | 9.0402 | 11.24% | 1.197 ms |
| **M3: Content-Based** | 0.0178 | 0.0216 | 0.0145 | 0.0174 | 0.0208 `[0.0169, 0.0253]` | 0.1251 | 0.0086 | 0.0547 | 0.1350 | **11.1813** | **26.93%** | 0.803 ms |
| **M4: Hybrid** | 0.0476 | 0.0512 | 0.0413 | 0.0467 | 0.0519 `[0.0449, 0.0587]` | 0.2672 | 0.0222 | 0.1093 | 0.3987 | 9.1873 | 13.26% | 2.975 ms |
| **M5: Hybrid+MMR** | **0.0503** | **0.0542** | **0.0417** | **0.0476** | **0.0535** `[0.0468, 0.0604]` | **0.2807** | **0.0225** | **0.1169** | 0.5221 | 9.0935 | 12.84% | 3.162 ms |
| **M6: Hybrid+Gemini** | *Pending* | *Pending* | *Pending* | *Pending* | *Experiment pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

Additional verified figures:
- `M2: SVD` explicit rating prediction error on `test_df`: **`RMSE = 1.0049`**, **`MAE = 0.7986`**.
- Note on negative/nuanced empirical findings: `M3: Content-Based` underperforms Popularity (`NDCG@10 = 0.0208` vs. `0.0443`) because 19 coarse binary genres lack fine semantic discriminability, and `M4: Hybrid` sharply reduces genre diversity (`ILD@10` drops from `0.7476` to `0.3987`) prior to MMR diversification.

---

## 14. Statistical Analysis

Paired per-user comparisons (`N = 887`, `2000` bootstrap resamples, Holm-Bonferroni corrected $p$-values from [`statistical_comparisons.csv`](RecommendationSystems/experiments/results/full_non_llm/statistical_comparisons.csv)):

| Comparison | Metric | Mean Diff ($\Delta$) | 95% CI | Cohen's $d_z$ | $p_t$ (Holm) | $p_{\text{Wilcoxon}}$ (Holm) |
|---|---|---:|---|---:|---:|---:|
| `M1 -> M4` | `ndcg@10` | `+0.0075` | `[+0.0005, +0.0140]` | `+0.0711` | `0.0690` | **`0.0126`** |
| `M2 -> M4` | `ndcg@10` | `+0.0080` | `[+0.0026, +0.0136]` | `+0.1011` | **`0.0080`** | **`0.0038`** |
| `M3 -> M4` | `ndcg@10` | `+0.0311` | `[+0.0241, +0.0383]` | `+0.2785` | **`1.60e-15`** | **`8.90e-15`** |
| `M4 -> M5` | `ndcg@10` | `+0.0017` | `[-0.0013, +0.0048]` | `+0.0352` | `0.2952` | `0.6690` |
| `M2 -> M4` | `ild@10` | `-0.3490` | `[-0.3607, -0.3372]` | `-2.0076` | **`9.35e-313`** | **`9.06e-146`** |
| `M4 -> M5` | `ild@10` | **`+0.1234`** | `[+0.1185, +0.1287]` | **`+1.5907`** | **`4.56e-245`** | **`1.89e-143`** |

**RQ1 Verdict:** Hybrid `M4` achieves statistically significant ranking accuracy improvements over both `M2` ($p_t = 0.0080$, $p_w = 0.0038$) and `M3` ($p < 10^{-14}$), and improves Wilcoxon `NDCG@10` over `M1` ($p_w = 0.0126$), though effect sizes over `M1`/`M2` are modest ($d_z \le 0.101$).

---

## 15. Cold-Start Evaluation

Controlled cold-start results across identical targets (`N = 100` users, [`cold_start_results.csv`](RecommendationSystems/experiments/results/full_non_llm/cold_start_results.csv)):

| $k_{\text{obs}}$ | M1 Popularity (`NDCG@10`) | M2 SVD (`NDCG@10`) | M3 Content (`NDCG@10` / `Cov@10`) | M4 Hybrid (`NDCG@10`) | M5 Hybrid+MMR (`NDCG@10` / `ILD@10`) |
|---:|---:|---:|---|---:|---|
| **0** | **0.0484** | 0.0363 | 0.0000 / 0.00% | 0.0363 | 0.0445 / **0.7836** |
| **1** | **0.0485** | 0.0345 | 0.0118 / 8.44% | 0.0319 | 0.0290 / 0.5789 |
| **3** | **0.0485** | 0.0349 | 0.0176 / 17.42% | 0.0308 | 0.0346 / 0.5434 |
| **5** | **0.0486** | 0.0320 | 0.0379 / 18.25% | 0.0307 | 0.0341 / 0.5215 |

**RQ4 Finding (Negative Result for Complex Models at Low $k$):** At `0–5` observed ratings per user, the non-personalized `M1: Popularity` baseline beats all personalized models (`M2`–`M5`) on `NDCG@10` because ML-100K exhibits steep head-item popularity skew. Meanwhile, `M3: Content-Based` climbs steeply from `0.0000` ($k=0$) to `0.0379` ($k=5$), overtaking both `M2` and `M4` at $k=5$ while expanding catalog coverage to `18.25%`.

---

## 16. Accuracy–Diversity Trade-Offs

- Adding `25%` 19-genre content weight in `M4` improves `NDCG@10` (`0.0439 -> 0.0519`) relative to pure `M2: SVD`, but collapses intra-list diversity (`ILD@10`: `0.7476 -> 0.3987`, $d_z = -2.008$) because top-scoring candidates share the user's dominant positive genres.
- Applying MMR (`M5`, $\lambda = 0.30$) over `M4`'s top-20 pool recovers substantial diversity (`ILD@10`: `0.3987 -> 0.5221`, $d_z = +1.591$, $p < 10^{-142}$) **without accuracy loss** (`NDCG@10`: `0.0519 -> 0.0535`, $p_w = 0.669$), while raising P95 latency by only `0.19 ms/user`.

---

## 17. API Cost and Latency Analysis

- **Traditional Pipelines (`M1`–`M5`):** Mean inference latency ranges from **`0.083 ms`** (`M1`) to **`3.162 ms`** (`M5`, P95 `3.626 ms`) per user on CPU at `$0.00` external API cost.
- **Gemini LLM (`M6`):** Offline live benchmark telemetry in [`api_telemetry.json`](RecommendationSystems/experiments/results/full_non_llm/api_telemetry.json) records `status = "pending"`, `total_requests = 0`, `total_tokens = 0`, `estimated_cost_usd = 0.0`, `max_api_cost_usd = 0.50` (`reason: "GOOGLE_API_KEY / GEMINI_API_KEY not configured"`). Configured pricing estimators default to `$0.15 / 1M` input tokens and `$0.60 / 1M` output tokens for `gemini-2.5-flash`. **RQ2, RQ3, and RQ5 for live `M6` remain open until a funded API key is evaluated.**

---

## 18. Installation Instructions

Supported Python versions: **`>=3.10,<3.14`** (verified on Python `3.13.5`; CI matrix tests `3.11`, `3.12`, `3.13`).

```bash
git clone https://github.com/shashivardhan-m/Recommendation-system.git
cd Recommendation-system
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
cp .env.example .env
```

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for pinned lockfile installation (`requirements-lock.txt`) and Docker Compose setup.

---

## 19. Usage Instructions

```bash
# 1. Verify dataset integrity and SHA-256 fingerprints
python RecommendationSystems/scripts/setup_dataset.py --verify-only --json

# 2. Apply migrations & train versioned models on the 70% chronological train split
cd RecommendationSystems
python manage.py migrate --noinput
python scripts/train_models.py --seed 42 --json

# 3. Optional: create a Django staff superuser for /AdminLogin/ moderation
python manage.py createsuperuser

# 4. Run the local web application (DEBUG=True for local dev runserver)
DJANGO_DEBUG=True python manage.py runserver
```

Key application routes:
- `/` — Project overview & benchmark summary
- `/research/` — Interactive Research Evaluation Dashboard (accuracy CIs, diversity tradeoffs, cold-start curves, latency, telemetry, statistical tests)
- `/methodology/` — Protocol & limitations
- `/register/`, `/UserLogin/`, `/AdminLogin/` — Registration, login, and staff user moderation
- `/UserHome/`, `/onboarding/`, `/movies/`, `/genai-recommender/`, `/history/` — Personalized workspace, 1,682-movie search & rating, method comparison, history, and PDF export

---

## 20. Testing and CI Status

All automated checks run completely **offline without `GOOGLE_API_KEY`**:
- **Test Suite (`pytest -v`):** **`69 passed, 1 warning`** (`0` failed, `0` skipped), spanning dataset integrity & leakage guards (`test_dataset_pipeline.py`), metric & statistical test correctness (`test_metrics_and_statistics.py`), core algorithms (`test_recommendation.py`), mocked Gemini API retries/schema/prompt-injection/secret-hygiene (`test_gemini_reranker.py`), MLOps reproducibility (`test_mlops_reproducibility.py`), Django auth/CSRF/rate-limiting/E2E UI (`users/tests.py`), and staff moderation security (`admins/tests.py`).
- **Measured Statement Coverage (Python stdlib `trace` across `pytest`):** **`2520 / 3208` statements (`78.6%`)**.
- **Static & Migration Checks:** `python3 -m compileall -q RecommendationSystems`, `manage.py check`, `manage.py makemigrations --check --dry-run`, `flake8` lint pass, and `scripts/setup_dataset.py --verify-only` all passed cleanly.
- **GitHub Actions CI:** Configured in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (Python `3.11`, `3.12`, `3.13` + `pip-audit`).

*(Local environment note: `ruff`, `pytest-cov`, and `pip-audit` are declared in `requirements-dev.txt` for CI but were not installed in the offline host Python environment; see [REPRODUCIBILITY.md](REPRODUCIBILITY.md).)*

---

## 21. Reproducibility Instructions

Run a fast 10-user end-to-end smoke benchmark:

```bash
cd RecommendationSystems
python experiments/run_benchmark.py \
  --seed 42 \
  --num-users 10 \
  --methods M1,M2,M3,M4,M5 \
  --cold-start-users 10 \
  --output-dir /tmp/repro_smoke_bench
```

Run the full 887-user evaluation (`M1`–`M5`, plus `M6` pending when budget=0):

```bash
cd RecommendationSystems
python experiments/run_benchmark.py \
  --seed 42 \
  --top-k 5,10 \
  --methods M1,M2,M3,M4,M5,M6 \
  --cold-start-users 100 \
  --cold-start-levels 0,1,3,5 \
  --gemini-budget 0 \
  --output-dir experiments/results/full_non_llm
```

Complete CLI flags, Docker commands, and artifact manifest schemas are detailed in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

---

## 22. Known Limitations

1. **Pending Live Gemini Benchmark:** Offline `M6` evaluation over live API calls has not yet been executed (`api_telemetry.json`: `status="pending"`), preventing empirical claims about live Gemini relevance/diversity/cost ratios.
2. **Coarse 19-Genre Content Features:** `u.item` lacks synopses, cast, directors, or tags, limiting `M3` accuracy.
3. **Cross-User Timestamp Window:** Per-user chronological splits enforce within-user temporal causality, not a single global timestamp cutoff across users.
4. **Popularity & Survivorship Skew:** ML-100K omits users with `<20` ratings, and `108` catalog items never appear in the `70%` chronological training split.
5. **Single-Process Cache Rate Limiting:** Django rate limits rely on `LocMemCache` unless replaced by a shared backend (e.g., Redis) in multi-worker production.

See [LIMITATIONS.md](LIMITATIONS.md) for the full analysis.

---

## 23. Future Research Directions

- Execute budget-capped live `M6` Gemini 2.5 Flash experiments (`--gemini-budget 100 --max-api-cost 0.50`) and compare `M6` vs. `M4` and `M5` via paired Holm-Bonferroni tests.
- Enrich item representations with textual synopses / dense sentence embeddings to test whether richer content features reduce `M3` vs. `M1` cold-start deficits.
- Evaluate sensitivity under **global wall-clock chronological splits** (eliminating cross-user future information) and extend testing to larger benchmarks (e.g., MovieLens 1M / Amazon Reviews).
- Benchmark prompt-level listwise vs. pairwise LLM reranking and calibration of explanation faithfulness.

---

## 24. Dataset Attribution

This repository uses the **MovieLens 100K** dataset collected by the **GroupLens Research Project** at the University of Minnesota (`https://grouplens.org/datasets/movielens/100k/`), distributed under the **GroupLens Research License** (non-commercial research use, no implied institutional endorsement, and no unauthorized redistribution). Dataset files reside in [`RecommendationSystems/ml-100k/`](RecommendationSystems/ml-100k/).

---

## 25. Relevant Academic References

1. F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4, Article 19 (December 2015), 19 pages. DOI: [`10.1145/2827872`](https://doi.org/10.1145/2827872) *(Verified in [`ml-100k/README`](RecommendationSystems/ml-100k/README))*
2. Jon Herlocker, Joseph A. Konstan, Al Borchers, and John Riedl. 1999. *An Algorithmic Framework for Performing Collaborative Filtering.* Proceedings of the 22nd Annual International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR '99). *(Verified in [`ml-100k/README`](RecommendationSystems/ml-100k/README))*
3. Yehuda Koren, Robert Bell, and Chris Volinsky. 2009. *Matrix Factorization Techniques for Recommender Systems.* IEEE Computer 42, 8 (2009), 30–37. DOI: [`10.1109/MC.2009.263`](https://doi.org/10.1109/MC.2009.263)
4. Jaime Carbonell and Jade Goldstein. 1998. *The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries.* Proceedings of the 21st Annual International ACM SIGIR Conference (SIGIR '98). DOI: [`10.1145/290941.291025`](https://doi.org/10.1145/290941.291025)
5. Nicolas Hug. 2020. *Surprise: A Python library for recommender systems.* Journal of Open Source Software 5, 52 (2020), 2174. DOI: [`10.21105/joss.02174`](https://doi.org/10.21105/joss.02174)
