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
5. **Cross-User Temporal Overlap (Quantified via Supplementary Global Split):**
   Per-user chronological splitting enforces *within-user* temporal order ($t_{\text{train}}(u) \le t_{\text{val}}(u) \le t_{\text{test}}(u)$) while sharing global wall-clock bounds (`1997-09-20` to `1998-04-22` UTC). Under the supplementary strictly wall-clock-ordered `global_temporal` split (`train <= 1998-02-09`, `test >= 1998-03-27`), SVD explicit-rating error rises from `RMSE = 1.0049` (`MAE = 0.7986`) to `RMSE = 1.0411` (`MAE = 0.8335`), and `155 / 212` (`73.1%`) eligible test users have zero training history, elevating popularity baselines (`M1` `P@10 = 0.2000`) relative to warm personalization.

---

## 2. Algorithmic & Candidate-Pool Constraints

1. **Two-Stage Reranking Ceiling (`Candidate Recall@20 = 0.0763` -> Sensitivity up to `C = 200`):**
   Initial runs reranked `M4`'s top-`20` pool (`Candidate Recall@20 = 0.0763`), leaving >92% of relevant held-out test items (`mean 8.04` relevant items/user across `~1,592` unseen items) outside the reranker stage. Validation-only sensitivity analysis (`20, 50, 100, 200`) shows `Candidate Recall` grows from `0.0768` (`C=20`) to `0.2252` (`C=100`) and `0.3461` (`C=200`), yet reranking `C = 200` degrades validation `M5` `NDCG@10` (`0.0554 -> 0.0550`) due to tail noise while scaling LLM prompts to `~12,255` est. tokens/req (`~$2.05 / 887 users`). Freezing `C = 100, mmr_lambda = 0.50` improves test `Candidate Recall@100` to `0.2099` (`M5 NDCG@10 = 0.0557`, `per_user_v2/`).
2. **Adaptive Hybrid Cold-Start Bounds:**
   While `A3: Adaptive-Hybrid` beats `M2`/`M4` at $k_{\text{obs}} \in \{0, 3, 5\}$ and surpasses `M1` on `Precision@10` (`0.0410` vs `0.0320`), `Recall@10` (`0.0504` vs `0.0465`), and `Hit Rate@10` (`0.32` vs `0.27`) at $k_{\text{obs}}=5$ (`per_user_v2/`), three honest limitations remain:
   - At $k_{\text{obs}}=1$, non-personalized `M1: Popularity` still significantly outperforms `Adaptive-Hybrid` (`NDCG@10 = 0.0490` vs `0.0372`, `p_w_holm = 0.0134`) because 38.2% of users lack positive (`>= 4`) signals at step 1.
   - Across $k_{\text{obs}} \in \{3, 5\}$, accuracy differences vs. `M1: Popularity` are not statistically significant after Holm-Bonferroni correction (`p_w_holm >= 0.15`), and blending genre content lowers intra-list diversity (`ILD@10`: `0.5194–0.7057` vs `0.746–0.750` for `M1`) unless followed by MMR.
   - Controlled cold-start validation tuning draws from warm users truncated to $k_{\text{obs}}$; true first-time visitors cannot provide $5$ pre-existing ratings without an onboarding interaction step.
3. **Online Web-User SVD Approximation:**
   For newly registered Django users rating movies inside the web app, `RecommendationService._score_svd_fold_in()` calls shared `score_svd_fold_in()` (`reg = 0.5`) over frozen `train_df` item factors (`Q`).

---

## 3. Gemini LLM Evaluation Scope & Constraints

1. **Legacy `gemini_100` Sampling Skew & Pool Ceiling (`first_sorted`, `C = 20`):**
   Preserved [`experiments/results/gemini_100/`](RecommendationSystems/experiments/results/gemini_100/) evaluated `eval_users[:100]` (`user_id 1..104`, a higher-density slice with `M4 NDCG@10 = 0.0775` vs. `0.0486` on remaining `787` users) at legacy `C = 20` (`Candidate Recall@20 = 0.0976`), and calculated `$0.048142` using pre-correction defaults (`$0.15/$0.60` per 1M tokens) rather than verified `gemini-3.5-flash-lite` Paid Tier rates (`$0.30/$2.50` -> `$0.116826` Paid Tier equivalent / `$0.00` Free Tier). Horizontal comparisons from `gemini_100` against `full_non_llm` (`N = 887`) are invalid; only paired `M4` vs. `M5` vs. `M6` comparisons within `gemini_100` hold.
2. **Stratified `C = 100` Setup (`gemini_randomized_v2`) & API Credential/Budget Constraints:**
   The updated [`experiments/results/gemini_randomized_v2/`](RecommendationSystems/experiments/results/gemini_randomized_v2/) benchmark removes sampling skew (`4` observed training-history quantile strata, `N = 100`, `M4 NDCG@10 = 0.0524` vs. population `0.0519`) and freezes validation-selected `C = 100, mmr_lambda = 0.50` (`Candidate Recall@100 = 0.2011`). Under verified `gemini-3.5-flash-lite` Paid Tier rates (`$0.30/$2.50`), `C = 100` raises projected 100-user cost to `$0.3181` (4 chars/tok estimate; `~$0.39–$0.48` empirically calibrated) vs. `$0.0919` at `C = 20`, and `$2.8211` across `887` users (`C = 200` reaches `$0.6004 / 100u`, exceeding the `$0.50` cap). Live `M6` on `gemini_randomized_v2` remains **`pending`** until `GOOGLE_API_KEY` is configured in the environment.
3. **Free-Tier Rate-Limit Fallbacks (`14.0%`) & Legacy Model Deprecation:**
   Live API calls to `gemini-2.5-flash` and `gemini-2.5-flash-lite` returned `404 NOT_FOUND` on new Google AI Studio projects (`no longer available to new users`), requiring `gemini-3.5-flash-lite`. During `gemini_100` (before `QuotaAwareScheduler` pacing was added), `14 / 100` requests hit HTTP `429 RESOURCE_EXHAUSTED` beyond retries (`144` attempts) and fell back to `M4`, motivating both separate `E2E` vs. `live-success` reporting and `12 RPM / 200K TPM` scheduling.
4. **Per-Item vs. List-Level Explanations:**
   In live reranking, Gemini outputs one structured `rationale` summarizing its listwise reordering over candidate metadata, while card-level explanations in the web UI combine factual MovieLens training counts, SVD/content component scores, and matched liked titles/genres.

---

## 4. Operational & Deployment Constraints

1. **Single-Process Rate Limiting (`LocMemCache`):**
   Default cache-backed rate limiting (`RATE_LIMITS` in `settings.py`) uses in-memory per-process storage (`LocMemCache`). Multi-worker production deployments (e.g., Gunicorn with multiple workers) should switch `CACHES` to Redis or Memcached.
2. **TLS & Production Secrets Left Env-Gated:**
   `manage.py check --deploy` emits `4` default non-HTTPS warnings (`security.W004`, `W008`, `W012`, `W016`) when `DJANGO_SECURE_SSL_REDIRECT`, `DJANGO_SECURE_COOKIES`, and `DJANGO_SECURE_HSTS_SECONDS` remain unset (`W009` also triggers if a weak/short `DJANGO_SECRET_KEY` is supplied). With `DJANGO_SECRET_KEY`, `DJANGO_SECURE_SSL_REDIRECT=True`, `DJANGO_SECURE_COOKIES=True`, and `DJANGO_SECURE_HSTS_SECONDS=31536000` set, only `2` optional HSTS flags (`W005`, `W021`) remain unless enabled.
3. **Historical Git Commit Secret Exposure:**
   Prior repository commits (`git log --all -p`) before secret remediation contained hardcoded credential strings matching Google API key prefixes (`5` occurrences detected in history scan). Any previously committed credentials must remain revoked, and history rewriting (`git filter-repo`) is recommended if the repository remains public.
4. **Remote CI Status & Host Tooling Note (`2026-12-07`):**
   `ruff`, `pytest-cov`, and `pip-audit` passed cleanly in an isolated Python `3.12.9` venv (`78 passed, 1 warning`, `79%` statement coverage `2,854 / 3,597`, `0` `ruff` errors, `0` CVEs in `requirements-lock.txt`). On GitHub Actions run `47790694512` (`93ce032`), `dependency-vulnerability-scan`, `secret-scan`, `quality-and-tests (3.12)`, and `quality-and-tests (3.13)` all passed, while `quality-and-tests (3.11)` failed at `Install dependencies` because `Django>=6.0.8` requires Python `>=3.12`; `.github/workflows/ci.yml` and `pyproject.toml` have been updated to `>=3.12`, pending push approval.
