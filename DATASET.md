# MovieLens 100K Dataset & Evaluation Protocol

This document describes the provenance, licensing, integrity verification, preprocessing, chronological train/validation/test splitting, relevance definitions, candidate selection, controlled cold-start protocol, and methodological limitations of the MovieLens 100K pipeline in this repository.

---

## 1. Provenance, License, and Attribution

- **Dataset:** MovieLens 100K (`ml-100k`)
- **Source:** GroupLens Research Project, University of Minnesota (`https://grouplens.org/datasets/movielens/100k/`)
- **Collection Window:** September 20, 1997 (`874724710`) through April 22, 1998 (`893286638`) UTC (per `u.data` timestamps and [ml-100k/README](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/ml-100k/README))
- **License (Verified against `ml-100k/README`):**
  > GroupLens Research License (University of Minnesota): The dataset may be used for research purposes only under the conditions that users do not state or imply endorsement from the University of Minnesota or GroupLens Research Group, acknowledge use via the citation below, do not redistribute the dataset without separate permission, and do not use the dataset for commercial or revenue-bearing purposes without permission from a GroupLens faculty member (`grouplens-info@cs.umn.edu`).
  *(Note: An earlier repository configuration erroneously labeled this dataset as `CC BY-SA 4.0`; that error has been corrected in [config.py](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/config.py) and [data_loader.py](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/data_loader.py).)*
- **Required Citation:**
  > F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems (TiiS)* 5, 4, Article 19 (December 2015), 19 pages. DOI: `http://dx.doi.org/10.1145/2827872`

---

## 2. Canonical Storage & SHA-256 Fingerprints

Duplicate copies (`experiments/ml-100k/` and `RecommendationSystems/ml-100k.zip`) and the accidental nested `ml-100k/ml-100k/` folder were consolidated into a single canonical directory:

- **Canonical Path:** [`RecommendationSystems/ml-100k/`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/ml-100k/)
- **Configurability:** Override via environment variable `ML_100K_PATH` or `path` arguments to `load_ml100k(path=...)`, resolved dynamically via [`resolve_ml100k_dir()`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/config.py) and [`resolve_ml100k_file()`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/config.py).

| File | Size (Bytes) | SHA-256 |
|---|---:|---|
| `u.data` | 1,979,173 | `06416e597f82b7342361e41163890c81036900f418ad91315590814211dca490` |
| `u.item` | 236,344 | `553841ebc7de3a0fd0d6b62a204ea30c1e651aacfb2814c7a6584ac52f2c5701` |
| `u.genre` | 202 | `9757e0d3e6b298159a80dd48eaf938114690e911e39af97a76949ef1663610bb` |
| `u.user` | 22,628 | `f120e114da2e8cf314fd28f99417c94ae9ddf1cb6db8ce0e4b5995d40e90e62c` |
| `u.info` | 36 | `5b0a40b2e47a729ee6203063f6dcf8790c2e63f5a18663e6ee318a72c5f3c27b` |
| `u.occupation` | 193 | `cd5fbec9afe345d993a62fc7817df1a4a9079c4feb267b3118763b8fd942137d` |

---

## 3. Dataset Integrity & Preprocessing

### 3.1 Ratings (`u.data`)
Verified by [`verify_dataset_integrity()`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/data_loader.py):
- **Rows:** 100,000 ratings (`0` null values).
- **Users:** 943 distinct integer IDs (`1` to `943`); ratings per user range from `20` (min) to `737` (max), median `65.0`.
- **Movies:** 1,682 distinct integer IDs (`1` to `1682`), 100% matched to `u.item`.
- **Rating Values:** Discrete `{1, 2, 3, 4, 5}`; `55,375` positive ratings (`>= 4`, `55.38%`).
- **Duplicates:** `0` exact duplicate rows and `0` duplicate `(user_id, item_id)` pairs.
- **Timestamps:** Preserved as `int64` Unix epoch seconds (`874724710` to `893286638`).

### 3.2 Movie Metadata (`u.item` & `u.genre`)
Parsed by [`load_item_details()`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/content_based.py) using `latin-1` encoding across all 24 pipe-delimited fields:
- `item_id` (`int`), `title` (`str`), `release_date` (`str`), `release_year` (`Optional[int]` extracted from `release_date` or fallback from `(YYYY)` in `title`), `video_release_date` (`str`), `imdb_url` (`str`), and all **19 binary genre columns** (`unknown`, `Action`, `Adventure`, `Animation`, `Children's`, `Comedy`, `Crime`, `Documentary`, `Drama`, `Fantasy`, `Film-Noir`, `Horror`, `Musical`, `Mystery`, `Romance`, `Sci-Fi`, `Thriller`, `War`, `Western`).
- **Known Metadata Edge Cases:**
  - `video_release_date` is empty for all `1,682` items in ML-100K.
  - Item `267` (`unknown`) has empty `release_date` (`release_year=None`) and empty `imdb_url`, with genre `["unknown"]`.
  - Items `1358` (`The Deadly Cure (1996)`) and `1359` (`Boys in Venice (1996)`) have empty `imdb_url` (year `1996` parsed from `release_date`).
  - Every item has at least one active binary genre bit (`0` zero-genre items).

### 3.3 Raw vs. Internal ID Handling & User Separation
- **Surprise ID Conversion:** Surprise `Trainset` assigns 0-based internal user/item indices (`0..n-1`) distinct from MovieLens 1-based raw IDs (`1..943`, `1..1682`). All lookup and prediction code converts explicitly via `trainset.to_inner_uid` / `trainset.to_raw_uid` / `trainset.to_raw_iid`.
- **Benchmark vs. Application Users:** MovieLens benchmark user IDs (`1..943`) are strictly separated from Django `UserRegistrationModel` web user primary keys via [`validate_movielens_user_id()`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/data_loader.py), which rejects `user_source != "movielens"`.

---

## 4. Splitting, Tuning Isolation & Relevance Definitions

### 4.1 Deterministic Chronological 70 / 15 / 15 Split
Implemented in [`ML100KLoader.split_train_val_test()`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/data_loader.py):
- **Ordering:** Each user's ratings are stably sorted (`kind="mergesort"`) by `(timestamp, item_id)` ascending to ensure deterministic tie-breaking when timestamps match.
- **Allocation per eligible user (`n_total >= min_history`, default `5`):**
  - `n_val = max(1, round(n_total * 0.15))`
  - `n_test = max(1, round(n_total * 0.15))`
  - `n_train = n_total - n_val - n_test`
- **Insufficient-History Handling:** Any user with `n_total < min_history` (or `n_train < 1`) is routed **exclusively to `train_df`** with zero validation/test targets and recorded in `insufficient_history_users`. On ML-100K (where every user has `>= 20` ratings), `insufficient_history_user_count = 0`.
- **Actual Observed Split Statistics** (persisted in [`ml100k_split_metadata.json`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/models/ml100k_split_metadata.json)):

| Split | Ratings | Share | Users | Items | Positive (`>= 4`) | Positive Rate | Timestamp Range (UTC) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Train** | 70,042 | 70.04% | 943 | 1,574 | 40,832 | 58.30% | `1997-09-20T03:05:10Z` .. `1998-04-22T23:10:38Z` |
| **Validation** | 14,979 | 14.98% | 943 | 1,390 | 7,411 | 49.48% | `1997-09-20T19:34:55Z` .. `1998-04-22T23:10:38Z` |
| **Test** | 14,979 | 14.98% | 943 | 1,461 | 7,132 | 47.61% | `1997-09-20T20:46:28Z` .. `1998-04-22T23:10:38Z` |

- **Overlap Verification:** `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0` (asserted on `(user_id, item_id)`).

### 4.2 Relevance, Candidate Selection & Prompt Guard
- **Positive Relevance:** Defined uniformly as **`rating >= 4`** (`POSITIVE_RATING_THRESHOLD = 4.0`) for both ground-truth evaluation targets (`extract_relevant_targets`) and personalized user genre profiles (`build_user_profile`).
- **Candidate Selection:** All items already observed by the user in `train` (and `val` during final `test` evaluation) are excluded from candidate pools before ranking.
- **Tuning vs. Test Isolation:** [`tune_hyperparameters_on_validation()`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/benchmark_pipeline.py) trains exclusively on `train_df` and evaluates exclusively on `val_df`; `test_df` remains untouched until final reporting.
- **Prompt Leakage Guard:** [`build_safe_user_prompt_context()`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/data_loader.py) builds recommendation prompt histories strictly from `train_df` (`rating >= 4`) and raises `ValueError` if any validation, test, or future-timestamp (`> max_timestamp`) interaction is present.

---

## 5. Controlled Cold-Start Evaluation Protocol

Implemented in [`evaluate_controlled_cold_start()`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/benchmark_pipeline.py):
- **Cold-Start Levels:** `k_obs ∈ {0, 1, 3, 5}` earliest chronological training interactions per evaluation user.
- **Identical Evaluation Cohort & Held-Out Targets:** Selects users with `>= 5` training interactions and `>= 1` positive test target (`rating >= 4`), fixing the **exact same user set and held-out test targets** across all `k_obs ∈ {0, 1, 3, 5}` and across all compared models (`Popularity`, `SVD`, `Content-Profile`, `Hybrid`).
- **Leakage Prevention:** Evaluation users' `train[k_obs:]`, `val`, and `test` records are completely withheld from model training at level `k_obs`, and the `k_obs` observed items are excluded from recommendation candidates.

---

## 6. Known Limitations

1. **Cross-User Temporal Leakage:** Per-user chronological splitting guarantees *within-user* causality ($t_{\text{train}}(u) \le t_{\text{val}}(u) \le t_{\text{test}}(u)$), **not** a global wall-clock boundary. As shown in the split timestamps above, all three splits span `1997-09-20` to `1998-04-22` across the cohort: another user's training rating from April 1998 can influence global item popularity or SVD item factors used to score a target user's October 1997 test interaction.
2. **Survivorship / Activity Bias:** MovieLens 100K excludes all users with fewer than `20` total ratings; cold-start experiments (`k_obs ∈ {0, 1, 3, 5}`) simulate new-user sparsity by truncating active users rather than observing true low-activity users.
3. **Missing-Not-At-Random (MNAR) Exposure Bias:** Unrated items are treated as non-relevant during top-`K` ranking evaluation even though users simply may not have seen or rated them.
4. **Popularity & Catalog Skew:** Positive ratings (`58.30%` in train vs. `47.61%` in test) and interaction counts are heavily skewed toward blockbuster items, and `108` catalog items (`1,682 - 1,574`) do not appear in the chronological training split at all (only addressable via content features or metadata).
5. **Genre-Only Content Signal:** `u.item` provides only 19 coarse binary genres (and title/year); `video_release_date` is completely empty, and no plot summaries, cast, or directors are included.
