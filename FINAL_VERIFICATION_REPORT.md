# Independent Portfolio Verification Report

**Project:** *Evaluating LLM-Augmented Hybrid Recommendation Systems for Accuracy, Diversity and Cold-Start Performance*  
**Review Date:** 2026-12-07  
**Reviewer Role:** Skeptical Academic Reviewer (MS in AI / CS Admissions Portfolio Assessment)  
**Final Verdict:** **`CONDITIONAL PASS`**

---

## 1. Executive Verdict & Skeptical Assessment

An independent, adversarial verification of the source code, saved raw CSV/JSON experimental outputs across **all seven** result directories, mathematical metrics, statistical hypothesis tests, Gemini API response logs, candidate-pool membership/uniqueness, data-leakage controls, cold-start fairness, academic references, Django security controls, Docker WSGI startup, and portfolio documentation confirms that the core engineering and empirical claims are **real, reproducible, mathematically consistent, and honestly reported without fabricated gains or marketing inflation**.

Independent Python/SciPy recalculation directly from raw per-user CSV files (`per_user_metrics.csv`, `cold_start_results.csv`, `gemini_per_user_responses.json`) across all seven directories (`full_non_llm`, `per_user_v2`, `global_temporal`, `gemini_smoke_5`, `gemini_100`, `gemini_randomized_v2`, `smoke`) matched `summary_metrics.csv`, `confidence_intervals.json`, and `gemini_subset_summary.csv` with **`0` numerical discrepancies** (`max_diff = 0.00000000`). All paired `mean_diff`, Cohen's $d_z$, paired $t$-test, and parametric Holm-Bonferroni values matched raw data to `<1e-12` (minor `<0.006` differences on a subset of serialized `wilcoxon_pvalue_holm` entries stem solely from SciPy `1.15.3` vs `1.18.1` Wilcoxon tie/exact-mode transitions and leave every significance conclusion unchanged).

This review issues **`CONDITIONAL PASS`** (rather than unconditional `PASS`) for **four concrete unresolved blockers**:
1. **Unrevoked / Unscrubbed Historical Credentials in Git History:** Prior scans of Git commits `91770f8` and `df0d688` identified real Google `AIza...` API credentials in `RecommendationSystems/users/views.py`. Because `.git` is absent in this restored directory snapshot, history cleanup remains pending. **These credentials must NOT be assumed revoked** until the owner confirms revocation in Google Cloud Console / AI Studio and approves the `git-filter-repo` procedure in [`SECURITY.md`](SECURITY.md).
2. **Remote GitHub Actions Failure & Unpushed Local Fixes (`2026-12-07`):** Local checks inside an isolated Python `3.12.9` venv passed (`python -m compileall -q .`, `ruff check .` = `0` errors after fixing `experiments/benchmark_hybrid.py`, `pip check` clean, `pip-audit -r requirements-lock.txt` = `0` CVEs across `Django==6.0.11`, `python-dotenv==1.2.4`, `gunicorn==25.3.0`, `pytest --cov` = **`78 passed, 1 warning`**, **`79%` statement coverage = `2,853 / 3,597` statements**, `manage.py check` = `0` issues, `makemigrations --check --dry-run` clean, and Gunicorn Docker build/E2E passed). **However, remote GitHub Actions run `47774114371` (`sha=d67b89e`, `2026-12-07T07:43:12Z`) FAILED remotely** (`dependency-vulnerability-scan` and `quality-and-tests` Ruff lint checks), and local fixes remain unpushed (`.git` absent locally). Remote CI cannot be claimed passing.
3. **Stratified `C = 100` Live Gemini Run (`M6`) Pending API Key:** The remediated stratified cohort [`gemini_randomized_v2/`](RecommendationSystems/experiments/results/gemini_randomized_v2/) (`N = 100`, `4` history-length quartiles, validation-frozen `C = 100, λ = 0.50`, `Candidate Recall@100 = 0.2011`) completed `M4` and `M5` baselines, while live `M6` remains `pending` (`GOOGLE_API_KEY` missing in this workspace snapshot).
4. **Remaining Production Deployment Caveats:** [`Dockerfile`](Dockerfile) runs non-root `gunicorn` (`25.3.0`) WSGI (`200 OK` verified), while rate limiting still uses single-process `LocMemCache` unless configured with Redis, and TLS/HSTS env flags remain off by default (`4` warnings: `W004, W008, W012, W016`; `W005, W021` when HSTS subdomains/preload unset).

---

## 2. Independent Numerical & Statistical Verification (Raw Artifact Recalculation)

Recomputing summary means, medians, P95 latencies, paired `mean_diff`, Cohen's $d_z = \bar{d}/s_d$, paired $t$-tests, Wilcoxon signed-rank tests, and per-metric Holm-Bonferroni corrections directly from `per_user_metrics.csv` across all 7 saved directories yielded:

| Run Directory | Track & Split | Cohort ($N$) | Summary CSV Mismatches | Max Abs Diff | CI Mean/Bound Mismatches | Parametric (`mean_diff`, $d_z$, $t_{\text{Holm}}$) Mismatches |
|---|---|---:|---:|---:|---:|---:|
| [`full_non_llm/`](RecommendationSystems/experiments/results/full_non_llm/) | Original Per-User (`C=20, λ=0.3`) | `887` (`M1..M5`) | `0` | `0.00000000` | `0` | `0` |
| [`per_user_v2/`](RecommendationSystems/experiments/results/per_user_v2/) | Improved Per-User (`C=100, λ=0.5`) | `887` (`M1..M5`) | `0` | `0.00000000` | `0` | `0` |
| [`global_temporal/`](RecommendationSystems/experiments/results/global_temporal/) | Global Wall-Clock (`C=50, λ=0.7`) | `212` (`M1..M5`) | `0` | `0.00000000` | `0` | `0` |
| [`gemini_smoke_5/`](RecommendationSystems/experiments/results/gemini_smoke_5/) | Gemini Smoke (`C=20, λ=0.3`) | `5` (`M4, M5, M6`) | `0` | `0.00000000` | `0` | `0` |
| [`gemini_100/`](RecommendationSystems/experiments/results/gemini_100/) | Legacy Gemini (`first_sorted`, `C=20`) | `100` E2E / `86` Live | `0` | `0.00000000` | `0` | `0` |
| [`gemini_randomized_v2/`](RecommendationSystems/experiments/results/gemini_randomized_v2/) | Stratified Gemini (`C=100, λ=0.5`) | `100` (`M4, M5`; `M6` pending) | `0` | `0.00000000` | `0` | `0` |
| [`smoke/`](RecommendationSystems/experiments/results/smoke/) | Smoke Reference (`C=20, λ=0.3`) | `25` (`M1..M5`) | `0` | `0.00000000` | `0` | `0` |

*Statistical test note:* Parametric paired `t`-tests, Cohen's $d_z$, and `t_pvalue_holm` matched across 100% of rows; minor `<0.006` variations on a subset of serialized `wilcoxon_pvalue_holm` entries (e.g., `per_user_v2` `M4->M5` `map@10` `0.2550` vs `0.2490`, `gemini_randomized_v2` `ndcg@10` `0.1020` vs `0.1086`) reflect `scipy 1.15.3` vs `scipy 1.18.1` Wilcoxon tie/exact-mode selection and CSV float formatting, altering zero significance outcomes.

### Verified Key Metrics & Comparisons
- **Original (`full_non_llm/`, `N=887`):** `M1` `NDCG@10=0.0443` / `ILD=0.7581`; `M2` `0.0439` (`RMSE=1.0049, MAE=0.7986`); `M3` `0.0208` (`Cov=26.93%`); `M4` `0.0519` / `ILD=0.3987` (`CandR@20=0.0763`); `M5` `0.0535` / `ILD=0.5221` (`3.162 ms`).
- **Improved (`per_user_v2/`, `N=887`, `C=100, λ=0.50`):** `Candidate Recall@100=0.2099`, lifting `M5` to `NDCG@10=0.0557`, `P@10=0.0445`, `HR@10=0.2943`, `ILD@10=0.6214` at `3.604 ms` (`M4->M5 P@10 p_w_holm=0.0371`).
- **Global Temporal (`global_temporal/`, `N=212`, `73.1%` cold users):** `M2 RMSE=1.0411 / MAE=0.8335`; `M1` `NDCG@10=0.1875`; `M4` `0.1792`; `M5` `0.1901` (`M4->M5 p_w_holm=0.00077`).
- **Cold-Start (`per_user_v2/`, `N=100`, `obs ∪ val` excluded):** At `k=5`, `A3: Adaptive-Hybrid` achieves `P@10=0.0410`, `R@10=0.0504`, `HR@10=0.3200`, `NDCG@10=0.0461`, `ILD@10=0.5194` (while `M1` remains `NDCG@10=0.0491`, beating `A3` significantly at `k=1`, `p_w_holm=0.0134`, and tied at `k ∈ {3, 5}`, `p_w_holm >= 0.15`).

---

## 3. Gemini Response Authenticity, Pool Membership, Leakage & Pricing

Direct inspection of raw JSON response logs, telemetry files, [`gemini_reranker.py`](RecommendationSystems/recommendation/gemini_reranker.py), [`evaluator.py`](RecommendationSystems/recommendation/evaluator.py), and [`benchmark_pipeline.py`](RecommendationSystems/recommendation/benchmark_pipeline.py) verified:

1. **Authenticity & Labels:**
   - `gemini_smoke_5`: `5/5` `source="gemini_live"`, `0` fallbacks, `0` mocks, `0` cache hits, `4/5` lists reordered from `M4`, `0` invalid permutations or duplicates.
   - `gemini_100`: `86/100` `source="gemini_live"` (`78/86` reordered from `M4`) and `14/100` `source="fallback"` (`is_fallback=True`, `error_type="rate_limit"`, `429 RESOURCE_EXHAUSTED` after `3` retries), `0` mocks, `0` cache hits. For all `14` fallback users, `reranked_ranking == original_ranking`, token counts equal `0`, cost equals `$0.0`, and `M6` metrics equal `M4` metrics with `0.0` discrepancy.
2. **Candidate Pool Membership & Uniqueness:** `evaluator.py` enforces `_dedupe_ordered` on every metric; `100%` of `gemini_smoke_5` and `gemini_100` lists satisfy `set(reranked) == set(original)` with length `20` and `0` duplicates. `M5` and `M6` operate on `M4`'s exact `candidate_pools_m4[u]` and identical held-out targets.
3. **Sampling Bias & Incomparability Proven Quantitatively:** In `gemini_100` (`first_sorted`, `user_id 1..104`), `M4` scores **`NDCG@10 = 0.077505`** versus **`0.048605`** on the remaining `787` users (`59.5%` higher baseline). Horizontal cross-population comparisons (e.g., `gemini_100` `M6` `0.0739` vs. `full_non_llm` `M4` `0.0519`, or `global_temporal` `M1` `0.1875` vs. `per_user` `0.0443`) are invalid. Stratified `gemini_randomized_v2` (`seed=42`, `4` quartiles) restores population alignment (`M4 NDCG@10 = 0.0524` vs. population `0.0519`).
4. **Negative Accuracy & Trade-Offs:** Within paired `gemini_100`, `M6` shows **zero statistically demonstrated accuracy advantage** over `M4` or `M5` (`M6_e2e NDCG@10=0.0739` vs `M4=0.0775`, `M5=0.0801`; `M6_succ=0.0773` vs `M4=0.0815`, `M5=0.0840`; all Holm accuracy $p \ge 0.17$), achieves half the genre diversity gain of deterministic MMR (`M6_e2e ILD@10=0.4775` vs `M5=0.5378`, $p_t = 1.75 \times 10^{-15}$), at **`~936x` higher latency** (`2744.14 ms` vs `2.93 ms`) and `14.0%` Free-Tier fallback failure.
5. **Pricing Accounting Corrected:** Legacy telemetry in `gemini_100/` (`$0.048142`) and `gemini_smoke_5/` (`$0.002714`) applied pre-correction defaults (`$0.15/$0.60` per 1M). Under verified [`config.py`](RecommendationSystems/recommendation/config.py#L112-L156) Paid Tier `gemini-3.5-flash-lite` rates (`$0.30` input / `$2.50` output per 1M), Paid Tier equivalents are **`$0.116826`** (`gemini_100`) and **`$0.006600`** (`gemini_smoke_5`), while actual Free Tier billed cost is **`$0.00`**.
6. **Leakage & Cold-Start Fairness:** Per-user splits have `0` `(user_id, item_id)` overlap across train/val/test, and `global_temporal` eliminates cross-user temporal overlap (`max(train.ts) < min(val.ts) < min(test.ts)`). Cold-start assertions verify `obs_ids.isdisjoint(all_hidden_u)` and `prompt_ids.issubset(obs_ids)`. Residual symmetric caveat: `benchmark_pipeline.py:631` keeps hidden `train_df[k_obs:]` in the candidate pool (`obs ∪ val` excluded) identically across all 8 methods so `test_df` targets are never peeked.

---

## 4. Documentation, Links, References & Execution Evidence

### 4.1 Documentation Audit & Fixes Applied (`2026-12-07`)
- **Fixed Links & Line Anchors:** Verified 0 broken links/TOC anchors across [`README.md`](README.md) and active docs; fixed wrong line anchor in [`README.md`](README.md) (`services.py#L210-L248` -> [`services.py#L290-L303`](RecommendationSystems/users/services.py#L290-L303)) and self-reference [`config.py#L112-L156`](RecommendationSystems/recommendation/config.py#L112-L156).
- **Fixed Model, SDK, Test & Pricing Consistency:** Updated stale `Gemini 2.5 Flash` prose to `gemini-3.5-flash-lite`, updated SDK reference to `google-genai==3.7.0`, harmonized test counts (**`78 passed, 1 warning`**, **`79%` statement coverage**), deploy warnings (`4` defaults), and dual Free Tier / Paid Tier equivalent pricing across [`README.md`](README.md), [`EXPERIMENT_RESULTS.md`](EXPERIMENT_RESULTS.md), [`GEMINI_INTEGRATION.md`](GEMINI_INTEGRATION.md), and [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). Removed verbose repetition and unsupported claims in [`README.md`](README.md) without describing the work as published research.
- **Verified Academic References:** Confirmed [`ml-100k/README`](RecommendationSystems/ml-100k/README) citations and verified DOIs for Harper & Konstan (2015, `10.1145/2827872`), Herlocker et al. (1999, `10.1145/312624.312682`), Koren et al. (2009, `10.1109/MC.2009.263`), Carbonell & Goldstein (1998, `10.1145/290941.291025`), and Hug (2020, `10.21105/joss.02174`).

### 4.2 Observed Local & Container Execution Evidence (`2026-12-07`)
- **CI Suite (Python `3.12.9` clean venv):** `python -m compileall -q .` -> exit `0`; `ruff check .` -> `All checks passed!`; `pip check` -> clean; `pip-audit -r requirements-lock.txt` -> `No known vulnerabilities found`; `DJANGO_DEBUG=False python manage.py check` -> `0 issues`; `DJANGO_DEBUG=False python manage.py check --deploy` -> `4` default non-TLS warnings (`W004, W008, W012, W016`); `python manage.py makemigrations --check --dry-run` -> `No changes detected`; `pytest --cov` -> **`78 passed, 1 warning`** (`79%` coverage = `2,853 / 3,597` statements).
- **Docker Build & In-Container E2E (`gunicorn 25.3.0`):** `docker build -t recsys-ci-verify:latest .` -> `13/13` steps passed; container verified HTTP `200` on `/` and `/research/` via Gunicorn (`Server: gunicorn`), `load_ml100k(verify=True)`, SHA-256 model loading, Django auth login, hybrid recommendations, and deterministic Gemini fallback without credentials.
- **Reproducibility:** `scripts/train_models.py --seed 42` + 10-user smoke benchmark `run_benchmark.py --seed 42` exited `0` deterministically.

---

## 5. Final Admissions-Committee Assessment & Upgrade Conditions

For an MS in AI/CS admissions review, the repository now demonstrates **credible scientific methodology, rigorous leakage/statistical discipline, negative-result honesty, and solid ML systems engineering** rather than hype or inflated claims.

**Final Verdict: `CONDITIONAL PASS`** — Upgradeable to **`PASS`** when:
1. The repository owner confirms revocation of the exposed API keys in Git commits `91770f8` and `df0d688` and completes `git-filter-repo` history cleanup ([`SECURITY.md`](SECURITY.md)).
2. The local lint (`experiments/benchmark_hybrid.py`) and lockfile (`requirements-lock.txt`) fixes are pushed and observed passing on remote GitHub Actions (`quality-and-tests`, `dependency-vulnerability-scan`, `secret-scan`).
3. Optional: live `M6` is executed on stratified [`gemini_randomized_v2/`](RecommendationSystems/experiments/results/gemini_randomized_v2/) (`C = 100`) once a valid `GOOGLE_API_KEY` is supplied.
