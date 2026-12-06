# Changelog

All notable changes verified in git history and the workspace are recorded below.

---

## [Unreleased] — Django Security Hardening, Frontend & MLOps Reproducibility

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
  - Portfolio documentation suite (`README.md`, `REPRODUCIBILITY.md`, `LIMITATIONS.md`, `SECURITY.md`, `CHANGELOG.md`, updated `AUDIT_REPORT.md`).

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
- Authored initial `AUDIT_REPORT.md`, `DATASET.md`, `METHODOLOGY.md`, `GEMINI_INTEGRATION.md`, and `EXPERIMENT_RESULTS.md`.

---

## `7611c4e` / `df0d688` / `91770f8` — Early Project History

- Initial Django project scaffold, `google-generativeai` -> `google-genai` SDK migration with Pydantic schemas (`91770f8`), preliminary MovieLens 100K benchmark script (`df0d688`), and initial authentication/reranker iterations (`7611c4e`).
