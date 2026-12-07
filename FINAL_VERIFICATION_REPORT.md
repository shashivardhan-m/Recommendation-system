# Independent Portfolio Verification Report

**Project:** *Evaluating LLM-Augmented Hybrid Recommendation Systems for Accuracy, Diversity and Cold-Start Performance*  
**Review Date:** 2026-12-07  
**Reviewer Role:** Skeptical Independent Reviewer (Adversarial ML / Research / Systems Audit)  
**Final Verdict:** **`CONDITIONAL PASS`**

---

## 1. Executive Verdict & Skeptical Assessment

An independent, adversarial verification of the source code, saved raw CSV/JSON experimental outputs, mathematical metrics, statistical tests, Gemini API response logs, cold-start/reranking fairness, Django security controls, Docker container behavior, and portfolio documentation confirms that the core engineering and empirical claims are **real, mathematically consistent, and backed by actual execution artifacts rather than fabricated numbers**.

Specifically, independent recalculation across all five saved result directories (`full_non_llm`, `per_user_v2`, `global_temporal`, `gemini_smoke_5`, `gemini_100`) matched `summary_metrics.csv` and `gemini_subset_summary.csv` with **`0` numerical discrepancies** (`max_diff = 0.000000`), matched every paired `t`-test, Wilcoxon test, Cohen's $d_z$, and Holm-Bonferroni correction in `statistical_comparisons.csv` and `gemini_paired_comparisons.csv` (`0` mismatches), and verified that live Gemini `M6` runs (`86` live successes, `14` deterministic rate-limit fallbacks, `0` mocks, `0` cache hits) are cleanly separated from traditional baselines and faithfully report negative accuracy outcomes.

The review issues **`CONDITIONAL PASS`** (rather than unconditional `PASS`) for **four concrete unresolved reasons**:
1. **Unscrubbed Historical Credentials in Git History:** Pre-remediation commits `91770f8` and `df0d688` still retain `2` real exposed Google `AIza...` API key occurrences in `RecommendationSystems/users/views.py`. These keys must be revoked by the owner and repository history cleaned (`git filter-repo` with owner permission) prior to public release.
2. **Missing Local CI Audit Tools & Unobserved Remote CI:** `ruff`, `pip-audit`, and `pytest-cov` are absent from the local host Python environment (so exact GitHub Actions `ruff check .`, `pip-audit -r requirements-lock.txt`, and `pytest --cov` checks have not passed remotely on GitHub), even though local `flake8`, `compileall`, `75/75` `pytest`, and clean Docker `python:3.12-slim` `pip check` passed.
3. **Live Gemini `M6` Scope & Sampling Skew:** `gemini_100` (`N = 100`) evaluated the first `100` sorted eligible MovieLens users (`user_id` `1..104`), which is a warmer non-random slice (`M4 NDCG@10 = 0.0775` vs. `0.0486` on the remaining `787` users), suffered `14%` HTTP `429` fallbacks, ran on `gemini-3.5-flash-lite` while `config.py`/`README.md` still cite `gemini-2.5-flash` defaults and `$0.15/$0.60` per 1M token estimates, and operated at `C = 20` rather than `per_user_v2`'s frozen `C = 100`.
4. **Minor Deployment & Documentation Drift:** `Dockerfile` boots Django's development `runserver` rather than Gunicorn/WSGI; `README.md` has one broken TOC anchor (`#15-cold-start-evaluation`), and multiple docs report slightly stale test/warning counts (`69` or `74` tests vs. `75` passing today; `4` deploy warnings vs. `5` emitted by `manage.py check --deploy`).

---

## 2. Independent Numerical & Statistical Verification (Raw CSV Recalculation)

Rather than trusting summary markdown tables or prior AI audit scores, an independent Python/SciPy verification script recomputed summary means, medians, P95 latencies, paired `mean_diff`, Cohen's $d_z = \bar{d}/s_d$, paired $t$-test (`scipy.stats.ttest_rel`), Wilcoxon signed-rank (`scipy.stats.wilcoxon` over $|d| > 10^{-12}$), and Holm-Bonferroni corrections (per-metric hypothesis family) directly from `per_user_metrics.csv`.

### 2.1 Summary Metrics & CI Integrity Across All Runs

| Run Directory | Eligible Users ($N$) | Summary CSV Mismatches | Max Abs Diff vs. Raw CSV | CI Mean & Bounds Valid | Paired Stat & Holm Mismatches |
|---|---:|---:|---:|---|---:|
| [`full_non_llm/`](RecommendationSystems/experiments/results/full_non_llm/) | `887` (`M1..M5`, `C=20`) | `0` | `0.000000` | `mean` = CSV mean (`0` invalid) | `0` |
| [`per_user_v2/`](RecommendationSystems/experiments/results/per_user_v2/) | `887` (`M1..M5`, `C=100`, `λ=0.5`) | `0` | `0.000000` | `mean` = CSV mean (`0` invalid) | `0` |
| [`global_temporal/`](RecommendationSystems/experiments/results/global_temporal/) | `212` (`M1..M5`, `C=50`, `λ=0.7`) | `0` | `0.000000` | `mean` = CSV mean (`0` invalid) | `0` |
| [`gemini_smoke_5/`](RecommendationSystems/experiments/results/gemini_smoke_5/) | `5` (`M4, M5, M6`) | `0` | `0.000000` | `mean` = CSV mean (`0` invalid) | `0` |
| [`gemini_100/`](RecommendationSystems/experiments/results/gemini_100/) | `100` E2E / `86` Live (`M4, M5, M6`) | `0` | `0.000000` | `mean` = CSV mean (`0` invalid) | `0` |

*Note on bootstrap CIs:* Re-sampling `per_user_metrics.csv` with an independent seed (`500` draws) confirmed CI widths and endpoints closely match `confidence_intervals.json` (only unnormalized `popularity_bias@10` around `150–180` and `N=5` small-sample recall differed by `<1.5%` Monte Carlo noise).

### 2.2 Spot-Checked Key Figures (`README.md` & `EXPERIMENT_RESULTS.md` vs. Raw Artifacts)

| Claimed Metric / Finding | Documented Value | Independently Verified Artifact Value | Status |
|---|---|---|---|
| `full_non_llm` `M1` `NDCG@10` / `ILD@10` / `Cov@10` | `0.0443` / `0.7581` / `3.21%` | `0.0443` / `0.7581` / `3.21%` | **Exact Match** |
| `full_non_llm` `M2` `NDCG@10` / `RMSE` / `MAE` | `0.0439` / `1.0049` / `0.7986` | `0.0439` / `1.004948` / `0.798636` | **Exact Match** |
| `full_non_llm` `M3` `NDCG@10` / `ILD@10` / `Cov@10` | `0.0208` / `0.1350` / `26.93%` | `0.0208` / `0.1350` / `26.93%` | **Exact Match** |
| `full_non_llm` `M4` `NDCG@10` / `ILD@10` / `CandR@20` | `0.0519` / `0.3987` / `0.0763` | `0.0519` / `0.3987` / `0.076327` | **Exact Match** |
| `full_non_llm` `M5` `NDCG@10` / `ILD@10` / `Latency` | `0.0535` / `0.5221` / `3.162 ms` | `0.0535` / `0.5221` / `3.162 ms` | **Exact Match** |
| `per_user_v2` `M5` (`C=100, λ=0.5`) `NDCG@10` / `ILD@10` | `0.0557` / `0.6214` | `0.0557` / `0.6214` (`CandR=0.2099`) | **Exact Match** |
| `global_temporal` (`N=212`) `M1` vs `M5` `NDCG@10` / `SVD RMSE` | `0.1875` vs `0.1901` / `1.0411` | `0.1875` vs `0.1901` / `1.041106` | **Exact Match** |
| `gemini_100` `M6_e2e` (`N=100`) `NDCG@10` / `ILD@10` | `0.0739` / `0.4775` | `0.073876` / `0.477540` | **Exact Match** |
| `gemini_100` `M6_succ` (`N=86`) `NDCG@10` / `ILD@10` | `0.0773` / `0.4733` | `0.077273` / `0.473306` | **Exact Match** |
| `per_user_v2` `A3: Adaptive-Hybrid` `k=5` `P@10`/`R@10`/`HR@10` | `0.0410` / `0.0504` / `0.3200` | `0.0410` / `0.050369` / `0.3200` | **Exact Match** |

### 2.3 Statistical Methodological Observation on Holm-Bonferroni Scope

All `t_pvalue_holm` and `wilcoxon_pvalue_holm` values match `0`-discrepancy Holm adjustments **grouped per metric** (`(metric)` family in `statistical_comparisons.csv` and `gemini_paired_comparisons.csv`, and `(k_obs, metric)` family of size `8` in `cold_start_comparisons.csv`) rather than globally across every metric × pair combination simultaneously. This is standard in multi-metric IR reporting, though readers should note that accuracy vs. diversity hypotheses are corrected separately rather than under one joint family.

---

## 3. Gemini Response Authenticity, Fallback Integrity & Telemetry Verification

Direct inspection of [`gemini_smoke_5/gemini_per_user_responses.json`](RecommendationSystems/experiments/results/gemini_smoke_5/gemini_per_user_responses.json), [`gemini_100/gemini_per_user_responses.json`](RecommendationSystems/experiments/results/gemini_100/gemini_per_user_responses.json), and [`api_telemetry.json`](RecommendationSystems/experiments/results/gemini_100/api_telemetry.json) confirms:

1. **Zero Mocked or Cached Inflation:**
   * `gemini_smoke_5`: `5/5` responses have `source="gemini_live"`, `is_fallback=False`, `is_mock=False`, `cache_hit=False`, `0` invalid permutations, `4/5` lists genuinely reordered relative to `M4`, `15,392` tokens (`14,491 + 901`), `$0.002714`.
   * `gemini_100`: `86/100` responses have `source="gemini_live"`, `is_fallback=False`, `is_mock=False`, `cache_hit=False` (`78/86` genuinely reordered from `M4`), and `14/100` have `source="fallback"`, `is_fallback=True`, `error_type="rate_limit"` (`429 RESOURCE_EXHAUSTED` after `3` attempts).
2. **Exact Deterministic Fallback Fidelity:** For all `14` fallback users (e.g., `user_id=20`), `reranked_ranking == original_ranking`, token counts are `0`, cost is `$0.0`, and paired `M6` metrics equal `M4` metrics with **`0.0` discrepancy**.
3. **Separate E2E vs. Live-Only Reporting Verified:** [`gemini_subset_summary.csv`](RecommendationSystems/experiments/results/gemini_100/gemini_subset_summary.csv) and [`gemini_paired_comparisons.csv`](RecommendationSystems/experiments/results/gemini_100/gemini_paired_comparisons.csv) match independent subsets over the `86` live users (`_succ`) and all `100` users (`_e2e`) with **`0` mismatches**.
4. **Identified Gemini Limitations / Weaknesses:**
   * **Non-Random Slice Bias:** `gemini_100` evaluated `eval_users[:100]` (`user_id` `1..104`). On those exact `100` users, `M4` achieves `NDCG@10 = 0.0775` vs. `0.0486` on the remaining `787` users. Horizontal comparison of `M6` (`0.0739`) against `full_non_llm` `M4` (`0.0519`) would be misleading; only paired `M4` vs. `M5` vs. `M6` comparisons on `gemini_100` are valid (and show `M6` trails both `M4` and `M5` on accuracy).
   * **Configured Pricing Assumption:** `$0.04814235` equals `(257,745 * 0.15 + 15,801 * 0.60) / 1e6` from [`config.py`](RecommendationSystems/recommendation/config.py#L104-L105) (`gemini-2.5-flash` rate defaults), whereas actual requests hit **`gemini-3.5-flash-lite`**. Thus reported cost is a configured token-rate estimate, not an invoiced billing export.
   * **Zero-Cost Baselines Preserved:** `full_non_llm/api_telemetry.json`, `per_user_v2/api_telemetry.json`, and `global_temporal/api_telemetry.json` accurately show `total_requests = 0`, `estimated_cost_usd = 0.0`, and `M6` `pending` / `not_requested`.

---

## 4. Cold-Start & Reranking Fairness Audit

Code inspection of [`benchmark_pipeline.py`](RecommendationSystems/recommendation/benchmark_pipeline.py), [`hybrid.py`](RecommendationSystems/recommendation/hybrid.py), and [`run_benchmark.py`](RecommendationSystems/experiments/run_benchmark.py) establishes:

1. **Identical Candidate Pools & Targets for Reranking (`M4`, `M5`, `M6`):**
   * Both `M5` (`mmr_rerank`) and `M6` (`rerank_candidates`) consume `candidate_pools_m4[u]` generated identically by `M4`. Both `M5` and `M6` latencies in `per_user_metrics.csv` explicitly include `latencies_by_method["M4"][u]` plus reranking runtime (`M4=2.75 ms`, `M5=2.93 ms`, `M6=2744.14 ms` in `gemini_100`).
2. **Cold-Start Isolation & `val_df` Remediation:**
   * Legacy `full_non_llm` cold-start (`val_df` unexcluded) is preserved unmodified and clearly separated from `per_user_v2` and `global_temporal`, where `evaluate_controlled_cold_start()` excludes `obs_ids | val_ids_u` symmetrically for all 8 methods (`M1..M5`, `A1..A3`) and asserts (`assert ts_items_u == obs_ids`, `assert prompt_ids.issubset(obs_ids)`) that hidden `train_df[k_obs:]`, `val_df`, and `test_df` never enter SVD training, Bayesian popularity counts, content profiles, or LLM prompts.
   * **Residual Cold-Start Caveat Observed in Code (`benchmark_pipeline.py:630-631`):** `excluded_pool_ids = obs_ids | val_ids_u` intentionally does **not** exclude hidden `train_df[k_obs:]` items from the scored `candidate_pool` (so `test_df` targets remain untouched and all 8 methods compete over the exact same `candidate_pool`). This is symmetric across methods, though any top-10 slot landing on a hidden `train[k_obs:]` movie scores zero against `test_df`.
   * **Cold-Start Sampling Bias Note:** `per_user_v2` selects `eligible_users[:100]` (`max_eval_users=100`), leaving ~843 users in `background_df`; `global_temporal` has only `57` warm users in `train_df`, yielding `n_eval_users = 56` for `evaluate_controlled_cold_start`, while validation cold-start tuning drew `100` validation users (`n_val_users = 100`). Negative outcomes at $k_{\text{obs}} = 1$ (`M1` leads `A3: Adaptive-Hybrid`, `p_w_holm = 0.0134`) and non-significant `NDCG@10` vs. `M1` at $k \in \{3, 5\}$ (`p_w_holm >= 0.15`) are accurately retained.

---

## 5. README Verification, Reproducibility Execution & Code/Security Evidence

### 5.1 Links, Citations & Documentation Consistency
* **Local Links in `README.md`:** `0` broken local file links; `0` machine-specific absolute home-directory links or `file`-scheme URLs remain in any `*.md` file (`md_abs_links: []`).
* **Broken TOC Anchor Found in `README.md`:** Line 25 links to `[#15-cold-start-evaluation](#15-cold-start-evaluation)`, whereas Section 15 heading is `## 15. Cold-Start Evaluation & Adaptive History Weighting` (`#15-cold-start-evaluation--adaptive-history-weighting`).
* **Academic References Verified:** [`RecommendationSystems/ml-100k/README`](RecommendationSystems/ml-100k/README) explicitly references Harper & Konstan (2015) and Herlocker et al. (1999); DOIs for Koren et al. (2009), Carbonell & Goldstein (1998), and Hug (2020) are cleanly formatted.
* **Documentation Drift Identified:**
  * [`README.md`](README.md#L319) and [`EXPERIMENT_RESULTS.md`](EXPERIMENT_RESULTS.md#L11) report `74 passed` and [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md#L136) reports `69 passed`, whereas the live test suite now runs **`75 passed, 1 warning`** (after adding SHA-256 artifact checksum tamper verification).
  * [`README.md`](README.md#L63) still describes "Gemini 2.5 Flash" while live runs used `gemini-3.5-flash-lite` (documented in `EXPERIMENT_RESULTS.md` / `LIMITATIONS.md`).
  * [`LIMITATIONS.md`](LIMITATIONS.md#L54) cites `4` `manage.py check --deploy` warnings, whereas running `DJANGO_DEBUG=False python3 manage.py check --deploy` with `DJANGO_SECRET_KEY` unset emits **`5` warnings** (`W004`, `W008`, `W009`, `W012`, `W016`).
  * [`RecommendationSystems/users/research_data.py`](RecommendationSystems/users/research_data.py#L91-L92) sorts `"full"` directories first, so `/research/` defaults to `full_non_llm` (`M6` shown as pending) unless the user selects `?run=gemini_100` or `?run=per_user_v2` in the dashboard selector.

### 5.2 Actual Command & Container Execution Evidence (Observed This Review)

1. **Reproducible 10-User Smoke Benchmark (Exact `README.md` Command):**
   * Executed `cd RecommendationSystems && python3 experiments/run_benchmark.py --seed 42 --num-users 10 --methods M1,M2,M3,M4,M5 --cold-start-users 10 --output-dir /tmp/repro_verify_bench` -> **exit `0`**, deterministic match to documented outputs (`M4 NDCG@10=0.2154`, `M5=0.2052`, `M2=0.1657`, `M1=0.1566`, `M3=0.0220`, `Candidate Recall@20=0.1660`, `RMSE=1.0764`, `MAE=0.8531`).
2. **Dataset Integrity & Split Verification:**
   * `python3 RecommendationSystems/scripts/setup_dataset.py --verify-only --json` -> **exit `0`** (`100,000` ratings, `943` users, `1,682` items, `0` duplicates, `0` unmatched items, `0` split overlaps, SHA-256 fingerprints intact).
3. **Full Test Suite & Django Checks:**
   * `python3 -m compileall -q RecommendationSystems` -> **exit `0`**
   * `flake8 --ignore=E501,W503,W504,E402,E203 ...` -> **exit `0`**
   * `DJANGO_DEBUG=False python3 manage.py check` -> **exit `0`** (`0 silenced`)
   * `DJANGO_DEBUG=False python3 manage.py check --deploy` -> **exit `0`** (`5` expected unset-TLS/dev-secret warnings: `W004, W008, W009, W012, W016`)
   * `python3 manage.py makemigrations --check --dry-run` -> `No changes detected` (exit `0`)
   * `python3 manage.py migrate --noinput` -> **exit `0`**
   * `pytest -v` -> **`75 passed, 1 warning in 36.80s`** (`0` failed, `0` skipped)
4. **Docker Build & Runtime Smoke Verification:**
   * `docker build -t recsys-audit:latest .` -> **`13/13` steps passed** (`python:3.12-slim`, `pip install -r requirements.txt && pip check` clean inside container, dataset verification, Django checks/migrations, `train_models.py --seed 42`).
   * Runtime container probe verified `/app/.env` and `/app/RecommendationSystems/.env` absent, `GET /` HTTP `200`, `GET /research/` HTTP `200`, and noted Django's development-server warning from `CMD ["python", "manage.py", "runserver", "0.0.0.0:8000"]`.

---

## 6. Uninflated Admissions-Committee Evaluation & Blockers

* **Engineering & Experimental Rigor:** Strong. Clean separation of ML offline/experimental code from Django web views, strict chronological splits, validation-only tuning, deterministic fallback/schema guards, secret-redacting logging, SHA-256 artifact checksum validation before `pickle.load()`, and admirable scientific honesty (retaining negative results for `M3`, live `M6` accuracy, `k=1` adaptive cold-start, and cross-user leakage sensitivity).
* **Remaining Weaknesses / Unresolved Blockers:**
  1. **Security Blocker (Critical):** Exposed `AIza...` keys still live in git commits `91770f8` and `df0d688` (`RecommendationSystems/users/views.py`); revoke and rewrite history before public release.
  2. **CI / Dependency Blocker:** `ruff`, `pip-audit`, and `pytest-cov` are absent locally (`ruff: None`, `pip-audit: None`, `pytest_cov: False`), host Anaconda `pip check` has unrelated global package conflicts, and remote GitHub Actions CI has not been observed passing on GitHub.
  3. **Production Serving Caveat:** [`Dockerfile`](Dockerfile) needs `gunicorn` + static file handling instead of `manage.py runserver`, and production deployment must set `DJANGO_SECRET_KEY`, `DJANGO_SECURE_SSL_REDIRECT=True`, `DJANGO_SECURE_COOKIES=True`, HSTS, and Redis-backed rate limiting.
  4. **Documentation Polish:** Fix the `#15-cold-start-evaluation` anchor in `README.md` and synchronize `75 passed` / `5` `--deploy` warnings / `gemini-3.5-flash-lite` notes across docs.

**Final Verdict: `CONDITIONAL PASS`** — Upgradeable to **`PASS`** once the historical Git API keys are revoked and scrubbed (`git filter-repo`), the `.github/workflows/ci.yml` pipeline passes remotely on GitHub Actions (`ruff`, `pip-audit`, `pytest --cov`), and the minor README anchor/count mismatches are synced.
