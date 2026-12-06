# System & Methodological Limitations

**Project:** Evaluating LLM-Augmented Hybrid Recommendation Systems for Accuracy, Diversity and Cold-Start Performance

This document catalogs the verified data, algorithmic, evaluation, LLM, and deployment constraints of the current system so results are interpreted without overstatement.

---

## 1. Dataset Constraints (MovieLens 100K)

1. **Coarse 19-Genre Content Representation:**
   `u.item` provides only title, release date (`release_year`), empty `video_release_date`, IMDb URL, and 19 binary genre bits (`unknown` + 18 active genres). No plot synopses, user reviews, tags, cast, or director embeddings exist in the dataset. As a direct consequence, standalone Content-Based Filtering (`M3`) reaches only `NDCG@10 = 0.0208` (`12.51%` Hit Rate@10) in full-cohort testing (`N = 887`), well below Popularity (`NDCG@10 = 0.0443`) and SVD (`0.0439`).
2. **Activity Truncation & Survivorship Bias:**
   Per `ml-100k/README`, GroupLens filtered out users with fewer than `20` ratings prior to release. Every user in the dataset has `20` to `737` interactions (median `65.0`). True zero-activity users do not naturally exist in ML-100K; cold-start levels `k_obs ∈ {0, 1, 3, 5}` simulate cold-start sparsity by truncating historical users.
3. **Training-Split Catalog Gap (`108` Unseen Items):**
   After chronological `70/15/15` per-user splitting, `train_df` covers `1,574` of `1,682` items (`70,042` interactions), leaving `108` catalog movies with zero training interactions. Pure collaborative (`M2`) and popularity (`M1`) scorers cannot personalize these items from training signals alone.
4. **Missing-Not-At-Random (MNAR) Implicit Assumption:**
   Top-$K$ ranking metrics treat all unrated items in `test_df` as non-relevant negatives, even though missing interactions primarily reflect lack of user exposure rather than negative preference.
5. **Cross-User Temporal Overlap:**
   Chronological splitting enforces *within-user* temporal order ($t_{\text{train}}(u) \le t_{\text{val}}(u) \le t_{\text{test}}(u)$), not a single global wall-clock boundary. Across users, all three splits span `1997-09-20` to `1998-04-22` UTC; another user's later training interaction can influence shared SVD item factors or global popularity statistics when predicting an earlier user's test slate.

---

## 2. Algorithmic & Candidate-Pool Constraints

1. **Two-Stage Reranking Ceiling (`Candidate Recall@20 = 0.0763`):**
   Both `M5` (MMR) and `M6` (Gemini) rerank `M4`'s top-`20` hybrid candidate list (`experiments/results/full_non_llm/summary_metrics.csv`). Reranking cannot retrieve relevant movies omitted from those `20` candidates.
2. **Popularity Dominance in Head-Heavy Cold-Start Regimes:**
   In controlled cold-start evaluation (`k_obs ∈ {0, 1, 3, 5}`, `N = 100`), non-personalized `M1: Popularity` (`NDCG@10 = 0.0484–0.0486`) outperforms `M2` (`0.0320–0.0363`), `M4` (`0.0307–0.0363`), and `M5` (`0.0290–0.0445`). Personalization from `<= 5` ratings underperforms blockbuster popularity priors unless richer side information is available.
3. **Online Web-User SVD Approximation:**
   For newly registered Django users rating movies inside the web app, `RecommendationService._score_svd_fold_in()` infers a closed-form ridge user vector ($\lambda = 0.5$) over frozen `train_df` item factors (`Q`) rather than retraining matrix factorization end-to-end on each HTTP request.

---

## 3. Gemini LLM Evaluation Status

1. **Live Offline Benchmark Pending (`M6`):**
   Because `GOOGLE_API_KEY` / `GEMINI_API_KEY` is unset in the test and sandbox environment, live `M6` execution is explicitly recorded as **pending** (`api_telemetry.json`: `status="pending"`, `total_requests=0`). Mocked API and fallback validation tests pass cleanly (`test_gemini_reranker.py`), but **empirical claims comparing live Gemini quality vs. `M4`/`M5` are not made until live evaluation runs.**
2. **Per-Item vs. List-Level Explanations:**
   In live reranking, Gemini outputs one structured `rationale` summarizing its listwise reordering over candidate metadata, while card-level explanations in the web UI combine factual MovieLens training counts, SVD/content component scores, and matched liked titles/genres.

---

## 4. Operational & Deployment Constraints

1. **Single-Process Rate Limiting (`LocMemCache`):**
   Default cache-backed rate limiting (`RATE_LIMITS` in `settings.py`) uses in-memory per-process storage (`LocMemCache`). Multi-worker production deployments (e.g., Gunicorn with multiple workers) should switch `CACHES` to Redis or Memcached.
2. **TLS & Production Secrets Left Env-Gated:**
   `manage.py check --deploy` emits 4 expected warnings (`security.W004`, `W008`, `W012`, `W016`) when `DJANGO_SECURE_SSL_REDIRECT` and `DJANGO_SECURE_COOKIES` default to `False` for local HTTP development. Production HTTPS deployments must enable those flags and supply a persistent `DJANGO_SECRET_KEY`.
3. **Historical Git Commit Secret Exposure:**
   Prior repository commits (`git log --all -p`) before secret remediation contained hardcoded credential strings matching Google API key prefixes (`5` occurrences detected in history scan). Any previously committed credentials must remain revoked, and history rewriting (`git filter-repo`) is recommended if the repository remains public.
4. **Offline Local Dev-Tooling Constraints:**
   `ruff`, `pytest-cov`, and `pip-audit` are pinned in `requirements-dev.txt` and CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)), while local offline verification ran `pytest`, `flake8`, Python `compileall`, and stdlib `trace` statement coverage (`78.6%`).
