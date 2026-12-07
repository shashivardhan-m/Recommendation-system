# Independent Final Verification Report

**Project:** *Evaluating LLM-Augmented Hybrid Recommendation Systems for Accuracy, Diversity and Cold-Start Performance*  
**Review Date:** 2026-12-07  
**Reviewer Role:** Skeptical Academic & Engineering Reviewer (Fall 2027 MS AI/CS Admissions Audit)  
**Final Verdict:** **`CONDITIONAL PASS`**

---

## 1. Executive Summary

Independent adversarial verification of the source tree (`55` Python files), Git history (`8` commits on `main` through `1ff3da5`), **all seven completed experimental result directories** (including the newly executed stratified `C = 100` live Gemini run in `gemini_randomized_v2/`), Django security controls, Docker WSGI execution, automated tests, remote GitHub Actions run `47795254898` (`4/4` passing), and documentation confirms that the recommendation codebase, mathematical metrics, statistical tests, and experimental evidence are **authentic, reproducible, and faithfully reported without synthetic inflation**.

However, **`CONDITIONAL PASS`** (rather than `PASS`) is issued because two external security/production deployment blockers remain outside automated resolution:
1. **Unconfirmed Server-Side Revocation of Previously Exposed Keys:** Pre-scrub Git history (`91770f8` / `df0d688`) exposed an `AIza...` Google API key literal in `RecommendationSystems/users/views.py`. While `git-filter-repo --replace-text` has now scrubbed all exposed key literals across rewritten Git history (`0` hits in `git rev-list --all`) and force-pushed cleanly, **server-side revocation in Google AI Studio / Cloud Console cannot be executed via CLI (`gcloud` absent) and remains UNCONFIRMED by the owner**.
2. **Multi-Worker Production Operational Settings:** Rate limiting relies on `LocMemCache` (needs Redis for multi-worker Gunicorn), and TLS/HSTS flags remain env-gated (`4` default dev-HTTP `check --deploy` warnings).

*(Note: Both remote CI and the stratified `C = 100` live Gemini `M6` experiment are now **resolved and verified**.)*

---

## 2. Project Architecture

- **ML & Experimentation Core** ([`RecommendationSystems/recommendation/`](RecommendationSystems/recommendation/), [`RecommendationSystems/experiments/`](RecommendationSystems/experiments/)): Implements Bayesian Popularity (`M1`), Surprise SVD + ridge user fold-in (`M2`), 19-Genre Content Filtering (`M3`), Min-Max Weighted Hybrid (`M4`), Greedy MMR (`M5`), Structured `google-genai` Gemini Reranker (`M6`), History-Weighted Adaptive Cold-Start (`A1`–`A3`), order-aware IR metrics, bootstrap CIs, and Holm-Bonferroni tests.
- **Django Web Layer** ([`RecommendationSystems/users/`](RecommendationSystems/users/), [`RecommendationSystems/admins/`](RecommendationSystems/admins/), [`RecommendationSystems/Recommendation_Systems/`](RecommendationSystems/Recommendation_Systems/)): Staff-moderated registration, PBKDF2 auth, MovieLens search/rating across 1,682 films, strict MovieLens ID vs. Django user isolation, PDF report export, SHA-256 artifact checksum verification, secret-redacting structured logging, and an interactive `/research/` evaluation dashboard.

---

## 3. Verified Strengths

- Zero discrepancies (`max_diff = 0.00000000`) between raw `per_user_metrics.csv` and `summary_metrics.csv` / `confidence_intervals.json` across all 7 saved result directories.
- Honest retention of negative results (`M3 < M1`, `M4` diversity collapse vs. `M2`, `M6 < M4/M5` accuracy, and `M1 > A3` at cold-start `k_obs = 1`).
- Strict data-leakage assertions (`_validate_user_preferences_no_leakage`, `obs_ids.isdisjoint(all_hidden_u)`) plus supplementary strict global wall-clock temporal split (`global_temporal/`).
- Remediation of `gemini_100` selection bias (`first_sorted` `user_id 1..104`) and pool constraint (`C=20`) via 4-quartile stratified sampling (`gemini_randomized_v2/`, `C = 100`, `λ = 0.50`) and model-specific pricing/quota telemetry.
- Zero runtime CVEs in `requirements-lock.txt`, zero Ruff lint findings, `78/78` passing tests (`79%` statement coverage), and verified non-root Gunicorn Docker container execution.

---

## 4. Critical Issues

1. **Previously Exposed Credentials Now Scrubbed From Git History — Server-Side Revocation Unconfirmed:** Pre-scrub commits `91770f8` / `df0d688` contained `AIza...` literals in `RecommendationSystems/users/views.py`. Under owner authorization, `git-filter-repo --replace-text` scrubbed those literals across the entire rewritten Git history (`0` real secret hits across `git rev-list --all`). **Because `gcloud` is not available and Google AI Studio/Cloud Console access is restricted to the owner, server-side revocation of historical keys (and rotation of the `.env` key) remains UNCONFIRMED until performed by the owner.**

---

## 5. High-Priority Issues

- **Resolved — Remote CI Matrix (`1ff3da5`):** Removing Python `3.11` from [`.github/workflows/ci.yml`](.github/workflows/ci.yml) resolved the `Django>=6.0.8` install incompatibility; remote run [`47795254898`](https://github.com/shashivardhan-m/Recommendation-system/actions/runs/47795254898) (`1ff3da5`) **passed all `4/4` jobs**.
- **Resolved — Stratified `C = 100` Live Gemini Evaluation (`gemini_randomized_v2/`):** Completed across all `100` stratified users (`70` fresh live + `2` cache hits + `28` deterministic fallbacks). No high-priority experimental execution gaps remain.
- **Note on Prompt/Session Key Rotation:** The owner should rotate the newly supplied `GOOGLE_API_KEY` (`AQ.Ab...`) stored in gitignored `.env` if chat transcripts are ever shared externally.

---

## 6. Medium-Priority Issues

1. **Single-Process Rate-Limit Cache (`LocMemCache`):** [`Dockerfile`](Dockerfile) launches `gunicorn --workers 2`, where per-worker `LocMemCache` divides effective limits across workers until switched to shared Redis in production.
2. **Symmetric `train_df[k_obs:]` Presence in Cold-Start Candidate Pool (`benchmark_pipeline.py:631`):** `excluded_pool_ids = obs_ids | val_ids_u` leaves hidden future training items in the candidate pool so `test_df` is never touched; while fair across all 8 compared models, slots landing on hidden `train[k_obs:]` score zero against `test_df`.
3. **Coarse 19-Genre Content Features:** MovieLens 100K provides binary genre bits without synopses, tags, or dense semantic embeddings, constraining `M3` (`NDCG@10 = 0.0208`) and zero-shot `M6` context.

---

## 7. Low-Priority Issues

1. **Default Non-TLS `check --deploy` Warnings (`4` warnings):** `W004, W008, W012, W016` trigger cleanly whenever `DJANGO_DEBUG=False` is evaluated with local non-HTTPS defaults (`W005, W021` remain unless HSTS subdomains/preload are explicitly enabled).
2. **Legacy Historical Pre-Correction Pricing & Archive Snapshot:** Pre-remediation `gemini_100` (`$0.048142`) and `gemini_smoke_5` (`$0.002714`) JSON telemetry computed costs using `$0.15/$0.60` defaults rather than verified `$0.30/$2.50` Paid Tier rates (`$0.116826` and `$0.006600` Paid Tier equivalents / `$0.00` Free Tier), and archival [`AUDIT_REPORT.md`](AUDIT_REPORT.md) retains pre-refactor line links. Both are transparently qualified across active docs.

---

## 8. Actual Test Execution Results

Executed `2026-12-07` in an isolated Python `3.12.9` venv (`requirements-dev.txt`) with `DJANGO_SECRET_KEY=ci-ephemeral-testing-key GEMINI_ENABLED=False`:
- **Command:** `pytest --cov --cov-report=term-missing`
- **Outcome:** **`78 passed, 1 warning in 79.05s (0:01:19)`** (`0` failed, `0` skipped; `1` SciPy `RuntimeWarning` in `test_bootstrap_ci_cohens_dz_and_holm_bonferroni`) across `users/tests.py` (`14`), `admins/tests.py` (`3`), `test_dataset_pipeline.py` (`15`), `test_gemini_reranker.py` (`13`), `test_metrics_and_statistics.py` (`5`), `test_mlops_reproducibility.py` (`9`), and `test_recommendation.py` (`19`).

---

## 9. Actual Coverage Results

- **`pytest-cov` (`pyproject.toml` source scope across `recommendation`, `users`, `admins`, `Recommendation_Systems`):** **`79%` statement coverage (`2,852 / 3,597` statements; `745` missed)**.
- Key modules: `security.py` `91%`, `settings.py` `88%`, `admins/views.py` `91%`, `artifact_versioning.py` `91%`, `data_loader.py` `87%`, `evaluator.py` `88%`, `diversity.py` `87%`, `statistics.py` `88%`, `collaborative.py` `85%`, `hybrid.py` `77%`, `gemini_reranker.py` `76%`, `users/services.py` `80%`, `users/views.py` `78%`.

---

## 10. Actual Dependency Audit Results

- **`pip check`:** `No broken requirements found.` (`exit 0`).
- **`pip-audit -r requirements-lock.txt`:** `No known vulnerabilities found` (`exit 0`) across `Django==6.0.11`, `python-dotenv==1.2.4`, `gunicorn==25.3.0`, `google-genai==3.7.0`, `numpy==2.5.5`, `pandas==2.3.3`, `pydantic==2.14.4`, `scikit-learn==1.9.1`, `scikit-surprise==1.1.5`, `scipy==1.18.1`, `matplotlib==3.11.2`, and `xhtml2pdf==0.2.29`.

---

## 11. Actual Django Security Results

- **Checks (`2026-12-07`):** `python -m compileall -q RecommendationSystems experiments` -> exit `0`; `ruff check .` -> `All checks passed!`; `DJANGO_DEBUG=False python manage.py check` -> `0` issues; `DJANGO_DEBUG=False python manage.py check --deploy` -> `4` default non-TLS warnings (`W004, W008, W012, W016`); `python manage.py makemigrations --check --dry-run` -> `No changes detected`; `python manage.py migrate --noinput` -> all `23` migrations cleanly applied.
- **Verified Hardening:** PBKDF2 hashing + validators, active user gating, `@staff_required` (`403` tested), `@require_POST` + CSRF across state-changing endpoints, strict `request.user` query scoping, `validate_movielens_user_id(..., user_source="movielens")` separation from Django `auth_user.id`, SHA-256 verification before `pickle.load`, secret-redacting JSON logs, and `HEAD`/`secret-scan` clean.

---

## 12. Actual Docker Verification Results

- **Build & Startup:** `docker build -t recsys-phase6:latest .` (`python:3.12-slim`) succeeded cleanly (`13/13` steps): `pip check` clean, dataset verified, `manage.py check`/`migrate`/`collectstatic`, `scripts/train_models.py --seed 42`, non-root `appuser`, `gunicorn 25.3.0` (`2` workers / `4` threads).
- **Runtime & Interactive E2E (`IN_CONTAINER_E2E_VERIFIED: 200 403 5 fallback True 200`):** Verified `/` and `/research/` HTTP `200` with `Server: gunicorn`, `/app/.env` absent, `load_ml100k(verify=True)` (`100,000` ratings), authenticated `Client` `/UserHome/` (`200`), non-staff `/AdminHome/` (`403`), `hybrid` top-5 generation, deterministic `gemini` fallback without API key (`source="fallback"`, `fallback_used=True`), and graceful invalid `demo_user_id="99999"` POST handling (`200`). Temporary container & image cleaned up afterwards.

---

## 13. Actual GitHub Actions Status

- **Run `47774114371` (`d67b89e`):** Failed on legacy lockfile CVEs (`pip-audit`) and `experiments/benchmark_hybrid.py` (`ruff`).
- **Run `47790694512` (`93ce032`):** `dependency-vulnerability-scan`, `secret-scan`, `quality-and-tests (3.12)`, and `(3.13)` passed; `(3.11)` failed because `Django>=6.0.8` requires Python ≥ 3.12.
- **Run [`47795254898`](https://github.com/shashivardhan-m/Recommendation-system/actions/runs/47795254898) (`1ff3da5`):** **`completed -> success` (`4/4` jobs green)**: `dependency-vulnerability-scan` (`success`), `secret-scan` (`success`), `quality-and-tests (3.12)` (`success`), `quality-and-tests (3.13)` (`success`). *(Latest documentation/results updates await push approval to trigger an updated CI run.)*

---

## 14. Dataset Integrity Assessment

- Verified `RecommendationSystems/scripts/setup_dataset.py --verify-only --json`: `100,000` ratings, `943` users, `1,682` movies, all `19` genre columns parsed cleanly, `0` nulls/duplicates, and SHA-256 digests (`u.data` `06416e59...`, `u.item` `553841eb...`, `u.genre` `9757e0d3...`, etc.) validated across runtime loading and training manifests.

---

## 15. Data Leakage Assessment

- Per-user chronological `70/15/15` split (`70,042 / 14,979 / 14,979`) has `0` `(user_id, item_id)` overlap; `global_temporal` eliminates cross-user wall-clock overlap (`train <= 1998-02-09`, `test >= 1998-03-27`); cold-start tests assert `obs_ids.isdisjoint(all_hidden_u)` across SVD, popularity, content, hybrid, and Gemini prompts (`_validate_user_preferences_no_leakage`). Residual: per-user splitting naturally allows cross-user global time overlap (explicitly quantified via `global_temporal` `RMSE: 1.0049 -> 1.0411`).

---

## 16. Algorithm Correctness Assessment

- Verified source implementations and tests for `M1` Bayesian Popularity (`damping=10.0`), `M2` `surprise.SVD` + ridge user fold-in, `M3` 19-D multi-hot cosine filtering, `M4` min-max normalized weighted fusion (`α=0.75`) + popularity fallback, `M5` duplicate-free greedy MMR, `M6` structured permutation-validated Gemini reranking, and `A1`–`A3` history-gated cold-start models.

---

## 17. Traditional Benchmark Verification

Recalculating every metric from `per_user_metrics.csv` across `full_non_llm/` (`N=887, C=20, λ=0.3`), `per_user_v2/` (`N=887, C=100, λ=0.5`), `global_temporal/` (`N=212, C=50, λ=0.7`), and `smoke/` (`N=25`) produced **`0` summary mismatches (`max_diff = 0.00000000`)** and **`0` CI mean/bound mismatches**. Re-running `train_models.py --seed 42` + 10-user smoke benchmark in Python `3.12.9` reproduced deterministic `Candidate Recall@20 = 0.1660` and `M2 RMSE = 1.0764 / MAE = 0.8531`.

---

## 18. Gemini Experiment Verification

- **`gemini_smoke_5/` (`N=5`, `C=20`):** `5/5` `gemini_live`, `0` fallbacks, `0` mocks, `4/5` lists reordered, `0` invalid permutations (`NDCG@10`: `M4=0.1953`, `M5=0.1895`, `M6=0.1851`).
- **`gemini_100/` (`N=100`, `first_sorted` `user_ids 1..104`, `C=20`):** `86/100` `gemini_live` (`78/86` reordered), `14/100` `fallback` (`rate_limit` `429`), `0` mocks, `0` cache hits, `0` invalid permutations, fallback metrics identical to `M4` (`0.0` diff). `M6` showed **zero accuracy gain** (`M6_e2e NDCG@10=0.0739` vs. `M4=0.0775` / `M5=0.0801`; `M6_succ=0.0773` vs. `M4=0.0815` / `M5=0.0840`, all Holm $p \ge 0.17$).
- **`gemini_randomized_v2/` (`N=100`, `stratified_random` `4` quartiles `seed=42`, `C=100, λ=0.50`):** Resolves `gemini_100` selection bias (`M4 NDCG@10 = 0.0524` vs. full-cohort `0.0519`, `Candidate Recall@100 = 0.2011`). Live `M6` completed cleanly (`status="completed"`, `budget_halted=False`): **`70` fresh `gemini_live` + `2` `gemini_cache` hits = `72` validated successes (`26/72` reordered)**, **`28` deterministic fallbacks** (`14` `503` `server_error`s + `14` `validation_error` out-of-pool hallucinations/missing IDs rejected by schema/pool check), `0` mocks, `0` invalid permutations, `fallback_mismatch=0`, `summary_max_diff=0.0000000000`. `M6` shows **zero significant accuracy advantage** over `M4`/`M5` (`M6_e2e NDCG@10=0.0508` vs `M4=0.0524`, `M5=0.0452`; `M6_succ=0.0468` vs `M4=0.0491`, `M5=0.0463`; all Holm accuracy $p \ge 0.21$), while lifting `ILD@10` slightly over `M4` (`+0.0238` E2E, $p_t = 0.0034$) and trailing `M5` heavily (`0.4293` vs `0.6262`, $p_t = 1.15 \times 10^{-29}$).

---

## 19. Statistical Analysis Verification

All paired `mean_diff`, Cohen's $d_z$, paired $t$-tests, and parametric Holm-Bonferroni corrections (`t_pvalue_holm`) matched raw `per_user_metrics.csv` (`0` mismatches) across all 7 runs including `gemini_randomized_v2`. Minor `<0.006` variations on a subset of serialized `wilcoxon_pvalue_holm` fields stem from SciPy `1.15.3` vs. `1.18.1` tie/exact-mode switching and leave all significance verdicts identical.

---

## 20. API Cost and Latency Verification

- `M1`–`M5` execute in `0.08–4.62 ms/user` at `$0.00` external cost.
- `gemini_100` (`C=20`) incurred `2,744.14 ms` mean E2E latency (`~936x` slower than `M5`'s `2.93 ms`), `273,546` tokens (`257,745` prompt + `15,801` completion), `$0.048142` legacy pre-correction estimate (`$0.15/$0.60`), **`$0.116826` verified Paid Tier equivalent** (`$0.30/$2.50` per 1M), and **`$0.00` actual Free Tier billed cost** (`gemini_smoke_5`: `$0.002714` legacy / `$0.006600` Paid Tier eq. / `$0.00` Free Tier).
- `gemini_randomized_v2` (`C=100`, `100` users) incurred **`12,122.87 ms`** mean E2E latency (`median 8,661.75 ms`, `P95 29,849.63 ms`, incl. `603.73 s` scheduler waits; `~2,973x` slower than `M5`'s `4.08 ms`), **`839,589` total tokens** (`793,132` prompt + `46,457` completion, `0` thoughts), **`$0.354082` verified Paid Tier equivalent** (`$0.30/$2.50`), and **`$0.00` actual Free Tier billed cost**.

---

## 21. Reproducibility Assessment

Deterministic training (`train_models.py --seed 42`) and smoke benchmarking (`run_benchmark.py --seed 42`) ran cleanly offline in Python `3.12.9` with SHA-256 dataset/model manifests (`0` split overlaps) and full Docker reproducibility (`python:3.12-slim`). Full `887`-user reruns follow the documented `per_user_v2` / `global_temporal` CLI invocations.

---

## 22. Documentation Accuracy Assessment

`README.md`, `FINAL_VERIFICATION_REPORT.md`, `SECURITY.md`, `REPRODUCIBILITY.md`, `LIMITATIONS.md`, `EXPERIMENT_RESULTS.md`, `GEMINI_INTEGRATION.md`, and `CHANGELOG.md` are mutually consistent on metrics, pricing basis, completed `gemini_randomized_v2` `M6` results, test counts (`78 passed`), coverage (`79%`), warning counts (`4` default), verified DOIs, green CI run `47795254898`, and negative results, with zero broken anchors/paths across active docs.

---

## 23. Remaining Research Limitations

1. Coarse 19-binary-genre MovieLens features (`M3` `NDCG@10 = 0.0208`).
2. `global_temporal` places `73.1%` cold users into the future split; cold-start `A3` trails `M1` at `k_obs = 1` (`p_w_holm = 0.0134`) and ties `M1` statistically at `k ∈ {3, 5}`.
3. Scaling `M6` candidate pools to `C = 100` (`gemini_randomized_v2/`) increased fallback rate to `28.0%` (`14` transient `503`s + `14` out-of-pool/missing-ID hallucinations rejected safely) and latency to `12.12 s/user`.

---

## 24. Unresolved Security Issues

1. **Server-Side Revocation of Previously Exposed Keys (`91770f8` / `df0d688`):** Git history has been scrubbed via `git-filter-repo` (`0` secret hits remain in `git rev-list --all`), **but server-side revocation in Google AI Studio / Cloud Console requires owner sign-in and remains UNCONFIRMED**.
2. **Production Rate Limiting & TLS Flags:** Requires Redis cache backend for multi-worker Gunicorn and production TLS/HSTS env activation.

---

## 25. Master's Application Readiness

Strong graduate admissions portfolio quality for MS AI/CS applications: demonstrates empirical discipline, bias identification/remediation (`gemini_100 -> gemini_randomized_v2`), temporal leakage quantification (`global_temporal`), negative-result honesty across both `C=20` and `C=100`, and full-stack MLOps/security execution rather than marketing claims.

---

## 26. Exact Remaining Blockers

1. Owner confirmation in Google AI Studio / Google Cloud Console that the previously exposed historical key(s) (`91770f8` / `df0d688`, now scrubbed from Git history via `git-filter-repo`) have been revoked server-side, plus rotation of the `.env` session key if transcripts are shared.
2. Optional: decide whether to tag `v1.0.0` once server-side key revocation is confirmed.

---

## Evidence-Based Evaluation Rubric (Out of 100)

| Dimension | Score | Evidence-Backed Justification |
|---|---:|---|
| **Algorithm correctness** | **90 / 100** | Clean Surprise SVD, ridge fold-in, 19-D content cosine, min-max hybrid, duplicate-safe MMR, adaptive history gates, and exact permutation-validated Gemini reranker; slight deduction only for simple 19-D genre representation. |
| **Code quality** | **88 / 100** | Clean modular architecture across ML core and Django layers, type annotations, `0` Ruff errors after cleanup; `benchmark_pipeline.py` (`957` lines) could be further modularized. |
| **Research methodology** | **88 / 100** | Validation-only tuning, leakage guards, global temporal split, `val_df`-excluded cold-start, and quartile-stratified `C=100` `v2` sampling; legacy `gemini_100` slice preserved with bias clearly explained. |
| **Experimental credibility** | **92 / 100** | `0` discrepancies between raw per-user CSVs and summaries across all 7 runs, separate E2E vs. live subsets, faithful preservation of negative results (`M6 < M4/M5` at both `C=20` and `C=100`, `M1 > A3` at `k=1`). |
| **Statistical analysis** | **89 / 100** | Paired user-level bootstrap CIs (`n=2000`), paired $t$-tests, Wilcoxon signed-rank, Cohen's $d_z$, and Holm-Bonferroni correction across cohorts; small SciPy tie-handling version sensitivity noted. |
| **Generative AI integration** | **88 / 100** | Official `google-genai` structured output, prompt-injection delimiters, SHA-256 cache, RPM/TPM `QuotaAwareScheduler`, model-specific pricing, exact fallback preserving pool integrity even against 14 `C=100` ID hallucinations; docked for `28%` `503`/validation fallback rate at `C=100`. |
| **Security** | **82 / 100** | Strong runtime Django controls (PBKDF2, `@staff_required`, CSRF, isolation, SHA-256 pickle checks, `0` runtime CVEs, redacting JSON logs, non-root Gunicorn, `secret-scan` green) + historical Git secrets now scrubbed via `git-filter-repo` (`0` hits in `git rev-list --all`); held at `82` because server-side key revocation in Google AI Studio/Cloud Console remains unconfirmed and rate limiting uses single-process `LocMemCache` by default. |
| **Automated testing** | **85 / 100** | `78/78` passing tests (`79%` statement coverage = `2,852 / 3,597`), covering ML, leakage, sampling, pricing/scheduler mocks, Django auth/CSRF/isolation; `benchmark_pipeline.py` coverage (`58%`) leaves headroom. |
| **Reproducibility** | **92 / 100** | Deterministic seeds, SHA-256 dataset & model manifests, pinned `requirements-lock.txt`, Docker Gunicorn E2E verified, smoke benchmark verified, and green remote CI run `47795254898` (`4/4` jobs). |
| **Documentation** | **91 / 100** | Concise `README.md` with verified DOIs, explicit taxonomy across all tracks, dual pricing clarity, honest negative results across `C=20`/`C=100`, and `0` broken links across active docs. |
| **Graduate admissions portfolio readiness** | **90 / 100** | Demonstrates genuine scientific rigor, negative-result honesty, live stratified LLM evaluation under strict budget/quota constraints, and full-stack ML engineering; conditioned only on clearing historical Git credential revocation/cleanup. |

**Final Verdict: `CONDITIONAL PASS`** — All core ML, statistical, live stratified `C=100` experimental, Docker, local CI, `git-filter-repo` history scrub, and remote GitHub Actions (`4/4`) checks are complete; upgrades to **`PASS`** strictly once the owner confirms server-side revocation of the previously exposed API key(s) in Google AI Studio / Cloud Console.
