# Changelog

All notable changes verified in git history and the workspace are recorded below.

---

## [Unreleased] — Repository Cleanup, Code Consolidation & Hygiene

### Changed & Cleaned
- **Documentation & Layout Consolidation:** Moved reference guides (`DATASET.md`, `METHODOLOGY.md`, `GEMINI_INTEGRATION.md`, `LIMITATIONS.md`, `REPRODUCIBILITY.md`) into [`docs/`](docs/), consolidated redundant pre-remediation/intermediate audit snapshots (`AUDIT_REPORT.md`, `FINAL_AUDIT_REPORT.md`) into [`FINAL_VERIFICATION_REPORT.md`](FINAL_VERIFICATION_REPORT.md), removed redundant root `experiments/benchmark_hybrid.py`, `RecommendationSystems/experiments/benchmark.py`, and `RecommendationSystems/.gitignore`, and removed unused `requirements-dev.txt` copy from [`Dockerfile`](Dockerfile).
- **Algorithmic & Benchmark Modularization (Zero Functional/Result Changes):** Shared `normalize_score_dict` across [`diversity.py`](RecommendationSystems/recommendation/diversity.py), [`hybrid.py`](RecommendationSystems/recommendation/hybrid.py), [`benchmark_pipeline.py`](RecommendationSystems/recommendation/benchmark_pipeline.py), and [`users/services.py`](RecommendationSystems/users/services.py); shared `compute_adaptive_weights` and `default_svd_hyperparameters()`; extracted [`experiments/reporting.py`](RecommendationSystems/experiments/reporting.py) and unified validation tuning in `tune_hyperparameters_on_validation()`; removed unused symbols (`ConfigurationError`, `validate_candidate_items`, `fallback_rerank`, unused `get_user_model`, dead `iid_to_pos`).
- **Bug Fixes & Reproducibility Hygiene:** Fixed positional `predict_rating(svd, trainset, uid, iid)` argument ordering bug in [`users/services.py`](RecommendationSystems/users/services.py) and [`test_mlops_reproducibility.py`](RecommendationSystems/tests/test_mlops_reproducibility.py); normalized paths in [`ml100k_split_metadata.json`](RecommendationSystems/models/ml100k_split_metadata.json) to repo-relative strings; isolated `pytest` model writes to an auto-cleaned temporary directory in [`conftest.py`](RecommendationSystems/conftest.py); updated stale template defaults/labels and normalized CRLF line endings.

---

## [Unreleased] — Stratified Gemini `v2` Methodology, Verified Pricing & Quota Scheduling

### Added & Updated
- Implemented history-length stratified user sampling (`sample_stratified_users` in [`benchmark_pipeline.py`](RecommendationSystems/recommendation/benchmark_pipeline.py), `--user-sampling stratified_random` in [`run_benchmark.py`](RecommendationSystems/experiments/run_benchmark.py)) recording strata diagnostics and selected user IDs in `sampling_procedure.json` and `config.json`.
- Added `QuotaAwareScheduler` (sliding-window RPM/TPM pacing + `retryDelay` extraction), adaptive `C=100` `max_output_tokens` scaling, SDK `actual_model` (`model_version`) tracking, verified per-model token pricing (`GEMINI_MODEL_PRICING` in [`config.py`](RecommendationSystems/recommendation/config.py)), and separate `paid_tier_equivalent_cost_usd` vs. `actual_billed_cost_usd` telemetry.
- Executed and audited [`results/gemini_randomized_v2/`](RecommendationSystems/experiments/results/gemini_randomized_v2/) (`N = 100` stratified cohort, frozen `C = 100, λ = 0.50`, `Candidate Recall@100 = 0.2011`): completed live `M6` (`70` live + `2` cache + `28` fallbacks [`14` `503` + `14` `validation_error`], `839,589` tokens, `$0.354082` Paid Tier equivalent / `$0.00` Free Tier billed; zero accuracy gain over `M4`/`M5`), scrubbed historical pre-remediation `AIza...` literals via `git-filter-repo` (`0` remaining secret hits across `git rev-list --all`, with owner confirmation of key deletion on `2026-12-07`), verified `78/78` `pytest --cov` tests passing (`79%` coverage, `2,852 / 3,597`), `ruff check .` clean, `pip-audit -r requirements-lock.txt` clean, non-root Gunicorn Docker container E2E verified (`200 / 403 / fallback`), green remote GitHub Actions CI (`4/4` jobs, run [`47804637901`](https://github.com/shashivardhan-m/Recommendation-system/actions/runs/47804637901)), and final **`PASS`** audit verdict in [`FINAL_VERIFICATION_REPORT.md`](FINAL_VERIFICATION_REPORT.md).

---

## Cold-Start Audit, Global Temporal Split, Pool Sensitivity & Adaptive Hybrid

### Added & Evaluated
- Added **Global Wall-Clock Temporal Split** (`ML100KLoader.split_global_temporal()` in [`data_loader.py`](RecommendationSystems/recommendation/data_loader.py) and `--split-protocol global_temporal` in [`run_benchmark.py`](RecommendationSystems/experiments/run_benchmark.py)) enforcing strict `max(train.ts) < min(val.ts) < min(test.ts)` bounds, executed in [`results/global_temporal/`](RecommendationSystems/experiments/results/global_temporal/).
- Implemented shared ridge user fold-in (`score_svd_fold_in()` in [`collaborative.py`](RecommendationSystems/recommendation/collaborative.py), reused by [`services.py`](RecommendationSystems/users/services.py)) and history-dependent **`adaptive_hybrid_recommendations()`** in [`hybrid.py`](RecommendationSystems/recommendation/hybrid.py), with validation-only tuning (`tune_adaptive_cold_start_on_validation()`) and 95% CIs + Holm-Bonferroni tests (`cold_start_cis.json`, `cold_start_comparisons.csv`).
- Added validation-only candidate pool sensitivity analysis (`--candidate-pool-sizes 20,50,100,200 --select-pool-on-validation`), executed cleanly in [`results/per_user_v2/`](RecommendationSystems/experiments/results/per_user_v2/) (`C=100, mmr_lambda=0.5` frozen prior to test) while preserving [`full_non_llm/`](RecommendationSystems/experiments/results/full_non_llm/).

### Fixed
- Fixed inconsistent `val_df` inclusion in cold-start candidate pools inside [`benchmark_pipeline.py`](RecommendationSystems/recommendation/benchmark_pipeline.py) and [`run_benchmark.py`](RecommendationSystems/experiments/run_benchmark.py), adding explicit hidden-interaction isolation checks covering SVD, popularity, content profiles, hybrid scoring, and LLM prompts (`cold_start_isolation_audit`).

---

## Live Gemini `M6` Evaluation, Secret Redaction & Bug Fixes

### Added & Evaluated
- Executed verified live Gemini (`gemini-3.5-flash-lite`) `M6` reranking benchmarks while preserving `full_non_llm/`:
  - 5-user smoke benchmark (`RecommendationSystems/experiments/results/gemini_smoke_5/`): `5/5` live successes, `$0.002714`, mean API latency `1.728 s`.
  - 100-user controlled benchmark (`RecommendationSystems/experiments/results/gemini_100/`): `86/100` live successes, `14` `429` rate-limit fallbacks, `$0.048142`, mean API latency `2.741 s`, paired CIs (`M4`/`M5`/`M6_e2e` and `N=86` live subset), and Holm-Bonferroni tests confirming negative accuracy results (`NDCG@10` E2E `0.0739` vs. `0.0775`/`0.0801`) and partial diversity lift over `M4` (`ILD@10` `0.4178 -> 0.4775`, trailing `M5`'s `0.5378`).
- Enhanced [`run_benchmark.py`](RecommendationSystems/experiments/run_benchmark.py) with `.env` loading, per-user Gemini response logging (`gemini_per_user_responses.json`), separate `E2E` vs. `live-success` summaries (`gemini_subset_summary.csv`, `gemini_subset_cis.json`), and Holm-Bonferroni paired comparisons (`gemini_paired_comparisons.csv`).
- Updated [`config.py`](RecommendationSystems/recommendation/config.py) (`resolve_ml100k_dir` repo-root fallback) and [`logging_utils.py`](RecommendationSystems/recommendation/logging_utils.py) (`AQ.` Google AI Studio key redaction pattern).

### Fixed
- Fixed latent bug in [`run_benchmark.py`](RecommendationSystems/experiments/run_benchmark.py) passing `observed_by_user[u]` (`train ∪ val`) instead of strictly `held_out_by_user[u]` (`val ∪ test`) to `rerank_candidates()`, which previously triggered false leakage rejections on live `M6` runs.

---

## `e8d4352` — Django Security Hardening, Frontend & MLOps Reproducibility

### Added
- **Frontend & User Experience:**
  - Zero-dependency warm editorial design system ([`_styles.html`](RecommendationSystems/templates/partials/_styles.html), [`_scripts.html`](RecommendationSystems/templates/partials/_scripts.html)) with responsive desktop/mobile navigation and loading overlay.
  - Full MovieLens 100K catalog search & rating page ([`movies.html`](RecommendationSystems/templates/users/movies.html), `RecommendationService.search_movies`, `/movies/`) supporting keyword search, genre filtering, sorting, and `1–5` ratings.
  - Grounded item-level explanations derived strictly from MovieLens metadata, training counts/averages, matched liked seed titles, and component scores, alongside distinct Gemini LLM reranking indicators and fallback notices.
  - Per-user persisted `RecommendationHistory` model (`users/migrations/0004_recommendationhistory.py`), [`history.html`](RecommendationSystems/templates/users/history.html) management page, and `history_id`-aware user-isolated PDF export (`xhtml2pdf`).
  - Interactive public Research Evaluation Dashboard ([`research.html`](RecommendationSystems/templates/research.html), [`_charts_js.html`](RecommendationSystems/templates/partials/_charts_js.html), [`research_data.py`](RecommendationSystems/users/research_data.py)) and [`methodology.html`](RecommendationSystems/templates/methodology.html) rendering saved `experiments/results/` metrics and explicit `Experiment pending` indicators.
- **MLOps & Quality Engineering:**
  - Pinned runtime/dev dependency manifests ([`requirements-lock.txt`](requirements-lock.txt), [`requirements-dev.txt`](requirements-dev.txt)) and Python version/lint/coverage config ([`pyproject.toml`](pyproject.toml)).
  - Automated dataset setup/verification CLI ([`setup_dataset.py`](RecommendationSystems/scripts/setup_dataset.py)), reproducible training CLI ([`train_models.py`](RecommendationSystems/scripts/train_models.py)), and SHA-256 artifact versioning ([`artifact_versioning.py`](RecommendationSystems/recommendation/artifact_versioning.py) -> `model_manifest.json`).
  - Secret-redacting structured JSON logging ([`logging_utils.py`](RecommendationSystems/recommendation/logging_utils.py)) integrated into Django `LOGGING`, training CLIs, and benchmarks.
  - Cross-environment `pytest` Django bootstrap ([`conftest.py`](RecommendationSystems/conftest.py)), GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)), [`Dockerfile`](Dockerfile), [`docker-compose.yml`](docker-compose.yml), and MLOps test suite ([`test_mlops_reproducibility.py`](RecommendationSystems/tests/test_mlops_reproducibility.py)).
  - Portfolio documentation suite (`README.md`, [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md), [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md), `SECURITY.md`, `CHANGELOG.md`; superseded audit reports consolidated into [`FINAL_VERIFICATION_REPORT.md`](FINAL_VERIFICATION_REPORT.md)).

### Security & Fixes
- Replaced broken custom auth and plaintext/double-hashed passwords with `django.contrib.auth` (`User` + `UserRegistrationModel` 1-to-1 link, migration `0003` removing unnecessary PII).
- Removed hardcoded staff admin credentials, added `@staff_required`, enforced `@require_POST` + CSRF across state changes, added self/superuser modification guards, and introduced cache-backed rate limiting (`security.py`).
- Cleaned up 11 unused `F401` imports flagged during static lint checks.
- Removed leftover unrelated files (`RecommendationSystems/templates/users/generate.html` and root `login`).

---

## `67583b9` — Recommendation Core, Data Pipeline, Gemini Reranker & Evaluation Framework

### Changed
- Repaired syntax errors across `content_based.py`, `hybrid.py`, and `gemini_reranker.py`; implemented Surprise SVD collaborative filtering (`collaborative.py`), popularity baseline (`popularity.py`), normalized weighted hybrid ranking (`hybrid.py`), and MMR diversity reranking (`diversity.py`).
- Implemented deterministic chronological `70/15/15` splitting (`data_loader.py`), validation-only tuning & controlled cold-start evaluation (`benchmark_pipeline.py`), exact ranking/beyond-accuracy metrics (`evaluator.py`), and paired statistical tests with Holm-Bonferroni correction (`statistics.py`).
- Completed full non-LLM MovieLens 100K benchmark (`887` eligible test users, `100` cold-start users) saved under `RecommendationSystems/experiments/results/full_non_llm/`.
- Authored initial audit report, [`docs/DATASET.md`](docs/DATASET.md), [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md), [`docs/GEMINI_INTEGRATION.md`](docs/GEMINI_INTEGRATION.md), and `EXPERIMENT_RESULTS.md`.

---

## `7611c4e` / `df0d688` / `91770f8` — Early Project History

- Initial Django project scaffold, `google-generativeai` -> `google-genai` SDK migration with Pydantic schemas (`91770f8`), preliminary MovieLens 100K benchmark script (`df0d688`), and initial authentication/reranker iterations (`7611c4e`).
