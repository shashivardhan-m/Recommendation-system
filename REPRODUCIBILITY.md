# Reproducibility & Operations Guide

This guide documents the exact steps to reproduce dependency installation, MovieLens 100K dataset verification, deterministic model training, offline evaluation benchmarks, testing, security checks, and containerized deployment.

## 1. Supported Python Versions & Dependencies

- **Supported Python:** `>=3.12,<3.14` (required by `Django>=6.0.8,<6.1`; full CI verification executed on Python `3.12.9` isolated venv; CI matrix tests `3.12` and `3.13`).
- **Runtime manifest:** [requirements.txt](requirements.txt)
- **Pinned runtime lockfile:** [requirements-lock.txt](requirements-lock.txt)
- **Development, test, lint & vulnerability tools:** [requirements-dev.txt](requirements-dev.txt)
- **Project metadata & tool config:** [pyproject.toml](pyproject.toml)

## 2. Clean Installation

```bash
git clone https://github.com/shashivardhan-m/Recommendation-system.git
cd Recommendation-system
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip check
```

For production/locked installs without test/lint tooling:

```bash
pip install -r requirements-lock.txt
```

## 3. Environment Configuration

Copy `.env.example` to `.env` (never commit `.env`—it is excluded via `.gitignore` and `RecommendationSystems/.gitignore`):

```bash
cp .env.example .env
```

Key environment variables:

- `DJANGO_SECRET_KEY`: Production secret key (when unset and `DJANGO_REQUIRE_ENV_SECRET=False`, an ephemeral key is generated per process).
- `DJANGO_DEBUG`: `False` by default.
- `DJANGO_ALLOWED_HOSTS`: Comma-separated allowed hostnames (default: `127.0.0.1,localhost`).
- `ML_100K_PATH`: Override dataset directory (default: `RecommendationSystems/ml-100k`).
- `MODEL_SAVE_PATH`: Override artifact output directory (default: `RecommendationSystems/models`).
- `SVD_N_FACTORS`, `SVD_N_EPOCHS`, `SVD_LR_ALL`, `SVD_REG_ALL`, `SVD_RANDOM_STATE`: Reproducible SVD parameters (`seed=42` default).
- `HYBRID_ALPHA`, `HYBRID_WEIGHTING`, `MMR_LAMBDA`, `POSITIVE_RATING_THRESHOLD`: Ranking fusion & diversity parameters.
- `GEMINI_ENABLED`, `GOOGLE_API_KEY`, `GEMINI_MODEL`: Optional Google Gemini LLM reranking (`False` by default; offline serving, CI, and benchmarks run deterministically without credentials).
- `LOG_LEVEL`: Structured logging verbosity (`INFO` default; all secrets matching API key/bearer/password patterns are automatically redacted).

## 4. Automated Dataset Setup & Verification

Verify existing MovieLens 100K files, integrity bounds, and SHA-256 fingerprints:

```bash
python RecommendationSystems/scripts/setup_dataset.py --verify-only --json
```

If deploying without bundled dataset files, download from GroupLens over HTTPS and extract safely:

```bash
python RecommendationSystems/scripts/setup_dataset.py --download --json
```

Dataset SHA-256 fingerprints and chronological `70/15/15` split statistics are persisted to `RecommendationSystems/models/ml100k_split_metadata.json`.

## 5. Database Setup & Reproducible Model Training

```bash
cd RecommendationSystems
python manage.py check
python manage.py makemigrations --check --dry-run
python manage.py migrate --noinput
python manage.py createsuperuser  # Create staff admin user
python scripts/train_models.py --seed 42 --json
```

Training generates:
- `RecommendationSystems/models/svd_model.pkl`
- `RecommendationSystems/models/popularity_model.pkl`
- `RecommendationSystems/models/model_manifest.json` (containing `schema_version`, `model_version`, `trained_at_utc`, SHA-256 artifact checksums, dataset SHA-256 fingerprints, split stats, hyperparameters, Python version, package versions, and git commit).

Start the web application locally:

```bash
DJANGO_DEBUG=True python manage.py runserver
```

## 6. Reproducible Benchmarks

Run a fast smoke benchmark (offline, no Gemini key required):

```bash
cd RecommendationSystems
python experiments/run_benchmark.py \
  --seed 42 \
  --num-users 25 \
  --methods M1,M2,M3,M4,M5 \
  --cold-start-users 25 \
  --output-dir experiments/results/smoke
```

Run the full cohort evaluation (`887` eligible test users):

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

Each benchmark writes `summary_metrics.csv`, `per_user_metrics.csv`, `statistical_comparisons.csv`, `cold_start_results.csv`, `confidence_intervals.json`, `api_telemetry.json`, `config.json` (including `dataset_fingerprints` and runtime provenance), `benchmark.log`, and PNG charts under `charts/`.

## 7. Testing, Linting, Coverage & Security Verification

All tests run cleanly **without** `GOOGLE_API_KEY`:

```bash
python -m compileall -q .
ruff check .
pip check
pip-audit -r requirements-lock.txt
cd RecommendationSystems
DJANGO_DEBUG=False python manage.py check
DJANGO_DEBUG=False python manage.py check --deploy
python manage.py makemigrations --check --dry-run
python manage.py migrate --noinput
cd ..
pytest --cov --cov-report=term-missing
```

Verified on **2026-12-07** in a clean Python `3.12.9` virtual environment (`requirements-dev.txt`): **`78 passed, 1 warning`**, **`79%` statement coverage (`2,854 / 3,597` statements)**, **`0` `ruff` errors**, **`pip check` clean**, **`pip-audit -r requirements-lock.txt` clean (`0` CVEs)**, **`manage.py check` (`0` issues)**, **`manage.py check --deploy`** (`4` default dev-HTTP warnings `W004, W008, W012, W016`; `2` optional HSTS warnings `W005, W021` when TLS/HSTS env flags are set), and **`makemigrations --check --dry-run`** (`No changes detected`). *(In minimal environments lacking `pytest-django`, [`RecommendationSystems/conftest.py`](RecommendationSystems/conftest.py) automatically bootstraps Django and an in-memory SQLite DB.)*

For the stratified, validation-selected (`C = 100, λ = 0.50`) Gemini benchmark (`gemini_randomized_v2/`):

```bash
cd RecommendationSystems
python experiments/run_benchmark.py \
  --seed 42 \
  --num-users 100 \
  --user-sampling stratified_random \
  --sampling-strata 4 \
  --methods M4,M5,M6 \
  --candidate-pool-sizes 20,50,100,200 \
  --select-pool-on-validation \
  --skip-cold-start \
  --gemini-budget 100 \
  --max-api-cost 0.50 \
  --gemini-model gemini-3.5-flash-lite \
  --gemini-rpm 12 \
  --gemini-tpm 200000 \
  --gemini-max-retries 3 \
  --gemini-billing-tier free_tier \
  --output-dir experiments/results/gemini_randomized_v2
```

## 8. Continuous Integration & Container Execution

- **GitHub Actions CI:** Configured in [.github/workflows/ci.yml](.github/workflows/ci.yml) across Python `3.12` and `3.13`, plus `pip-audit` (`dependency-vulnerability-scan`) and `secret-scan`.
- **Docker:**

```bash
docker compose up --build
```

Or standalone build & benchmark check:

```bash
docker build -t movierec-lab .
docker run --rm -p 8000:8000 -e DJANGO_SECRET_KEY="$(openssl rand -hex 32)" movierec-lab
```
