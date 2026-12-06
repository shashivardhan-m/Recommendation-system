# Technical Audit Report: Recommendation-system-main

**Audit Scope:** Complete static, architectural, ML/RecSys, Django, and security audit of `/Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main`.  
**Baseline Mode:** Read-only inspection and diagnostic checks only; no application logic was modified.

---

## 1. Executive Summary

The repository is currently **non-functional end-to-end**:
- **3 Python modules fail to parse** (`SyntaxError`) during compilation: [`content_based.py`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/content_based.py), [`hybrid.py`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/hybrid.py), and [`gemini_reranker.py`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/gemini_reranker.py).
- **The collaborative filtering module is completely empty** (0 bytes), causing `ImportError` on Django startup (`manage.py check`, `manage.py test`), hybrid training, and benchmarking.
- **Django URL routing, view names, authentication backends, and templates are severely desynchronized**, leaving user registration/login/recommendation/PDF routes broken and admin endpoints completely unauthenticated over HTTP `GET`.
- **RecSys methodology is broken** across content-based feature extraction (parsing only the last binary genre column), raw vs. internal Surprise ID mapping, uninitialized/placeholder hybrid fusion, temporal data leakage, and order-destroying evaluation metrics.
- **Documentation and UI claims** (GANs, VAEs, Transformers, synthetic interaction generation, `xhtml2pdf` export, Gemini 1.5/2.0, Django 5.2) are largely unimplemented or contradict the codebase.

### Issue Count by Severity

| Severity | Count | Summary |
|---|---:|---|
| **Critical** | 11 | Syntax errors, empty collaborative module, broken Django routes/views/templates, unauthenticated admin actions & hardcoded admin credentials, password re-hashing corruption, broken Gemini SDK imports/calls |
| **High** | 13 | Broken MovieLens genre parsing, incomplete hybrid logic, raw vs. internal ID bugs, Surprise API crashes, hardcoded/wrong dataset paths, temporal data leakage, incorrect evaluation metrics, XSS via `\|safe`, CSRF via GET, broken auth backend |
| **Medium** | 10 | Incomplete benchmark scripts, `validate_config()` inverted logic, `user_interactions` tuple/set bugs, mass-assignment in registration form, missing server-side validation, insecure Django defaults, unsupported docs/UI claims |
| **Low** | 6 | `SyntaxWarning` escape sequences, duplicate imports/blocks, unused/leftover files (`login`, `generate.html`, bloated `.gitignore`), inconsistent metric scaling |

---

## 2. Actual Command Output (Verification Baseline)

All commands were executed from `/Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main` unless noted otherwise (`Python 3.13.5`, `Django 6.0.3`).

### 2.1 Python Compilation Check (All Files)

```text
$ for f in $(find . -name '*.py' | sort); do python3 -m py_compile "$f" 2>&1 || true; done
  File "./RecommendationSystems/recommendation/content_based.py", line 130
    print(f"
          ^
SyntaxError: unterminated f-string literal (detected at line 130)
  File "./RecommendationSystems/recommendation/gemini_reranker.py", line 320
    "
    ^
SyntaxError: unterminated string literal (detected at line 320)
  File "./RecommendationSystems/recommendation/hybrid.py", line 128
    print("
          ^
SyntaxError: unterminated string literal (detected at line 128)
./RecommendationSystems/users/forms.py:8: SyntaxWarning: invalid escape sequence '\d'
  password = forms.CharField(widget=forms.PasswordInput(attrs={'pattern': '(?=.*\d)(?=.*[a-z])(?=.*[A-Z]).{8,}',
./RecommendationSystems/users/forms.py:13: SyntaxWarning: invalid escape sequence '\.'
  email = forms.CharField(widget=forms.TextInput(attrs={'pattern': '[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}$'}),
```

### 2.2 Django System Check

```text
$ cd RecommendationSystems && python3 manage.py check 2>&1 || true
Traceback (most recent call last):
  ...
  File "/Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/Recommendation_Systems/urls.py", line 24, in <module>
    from users import views as usr
  File "/Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py", line 30, in <module>
    from recommendation.collaborative import train_svd_model, predict_rating, get_top_n_predictions
ImportError: cannot import name 'train_svd_model' from 'recommendation.collaborative' (/Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/collaborative.py)
```

### 2.3 Django Test Suite

```text
$ cd RecommendationSystems && python3 manage.py test 2>&1 || true
Found 6 test(s).
Creating test database for alias 'default'...
Destroying test database for alias 'default'...
Traceback (most recent call last):
  ...
  File "/Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/Recommendation_Systems/urls.py", line 24, in <module>
    from users import views as usr
  File "/Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py", line 30, in <module>
    from recommendation.collaborative import train_svd_model, predict_rating, get_top_n_predictions
ImportError: cannot import name 'train_svd_model' from 'recommendation.collaborative' (/Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/collaborative.py)
```

### 2.4 `recommendation.config` Execution

```text
$ cd RecommendationSystems && python3 -m recommendation.config 2>&1 || true
Configuration valid: True
  SVD n_factors: 50
  Hybrid alpha: 0.5
  Gemini enabled: False
  Top-N: 10
  Dataset: MovieLens 100K from https://grouplens.org/datasets/movielens/
```

### 2.5 `recommendation.data_loader` Execution

```text
$ cd RecommendationSystems && python3 -c "from recommendation import data_loader; l = data_loader.load_ml100k(); print('type:', type(l.data))" 2>&1 || true
Error loading dataset: 'DatasetAutoFolds' object has no attribute 'n_ratings'
Dataset ml-100k could not be found. Do you want to download it? [Y/n] 
```
*(Hung waiting for interactive stdin; task had to be cancelled.)*

### 2.6 `recommendation.evaluator` Execution

```text
$ cd RecommendationSystems && python3 -m recommendation.evaluator 2>&1 || true
Evaluation results:
  precision_at_k: 0.8000
  recall_at_k: 0.8000
  ndcg_at_k: 0.8688
  catalog_coverage: 40.0000
  n_users: 2.0000
  n_recommendations: 0.0000
```

### 2.7 Benchmark Scripts Execution

```text
$ cd RecommendationSystems && python3 experiments/benchmark.py 2>&1 || true
Traceback (most recent call last):
  File "/Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/benchmark.py", line 11, in <module>
    from recommendation.data_loader import load_ml100k, get_dataset_info
ModuleNotFoundError: No module named 'recommendation'

$ cd RecommendationSystems && PYTHONPATH=. python3 experiments/benchmark.py 2>&1 || true
Traceback (most recent call last):
  File "/Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/benchmark.py", line 12, in <module>
    from recommendation.collaborative import train_svd_model, predict_rating, get_top_n_predictions
ImportError: cannot import name 'train_svd_model' from 'recommendation.collaborative' (/Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/collaborative.py)

$ python3 experiments/benchmark_hybrid.py 2>&1 || true
...
FutureWarning: All support for the `google.generativeai` package has ended...
Benchmark script initialized
Benchmark script initialized
MovieLens 100K already downloaded.
```

### 2.8 Surprise & `google-genai` API Probe

```text
$ python3 -c "..."  # Surprise Dataset/Trainset inspection
DatasetAutoFolds attrs: ['raw_ratings']
Trainset attrs: {'n_ratings': 2, 'n_users': 2, 'n_items': 2}
len(trainset) error: TypeError object of type 'Trainset' has no len()

$ python3 -c "..."  # google-genai v3.6.1 Client inspection
generate_content sig: (*, model: str, contents: ..., config: Union[google.genai.types.GenerateContentConfig, google.genai.types.GenerateContentConfigDict, NoneType] = None) -> google.genai.types.GenerateContentResponse
has interactions: True
interactions.create sig: (*, request: 'Any' = None, ..., **body: 'Any') -> ...
```

---

## 3. Verified Findings

### 3.1 Syntax Errors & Compiler Warnings

1. **[CRITICAL] Unterminated f-string literal in `content_based.py`**
   - **Location:** [`RecommendationSystems/recommendation/content_based.py#L130-L131`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/content_based.py#L130-L131)
   - **Root Cause:** Literal newline inside a single-quoted f-string (`print(f"\nContent-based...`) instead of `\n`.
   - **Recommended Fix:** Replace with `print("\nContent-based recommendations for item 1:")`.

2. **[CRITICAL] Unterminated string literal in `hybrid.py`**
   - **Location:** [`RecommendationSystems/recommendation/hybrid.py#L128-L129`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/hybrid.py#L128-L129)
   - **Root Cause:** Literal newline inside `print("` on line 128 continuing on line 129.
   - **Recommended Fix:** Replace with `print("\nGenerating hybrid recommendations...")`.

3. **[CRITICAL] Corrupted heredoc trailer and unterminated string in `gemini_reranker.py`**
   - **Location:** [`RecommendationSystems/recommendation/gemini_reranker.py#L315-L320`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/gemini_reranker.py#L315-L320)
   - **Root Cause:** Shell heredoc remnants (`PYEOF`, `with open(...)`, `PYEOF`, `"`) were appended to the Python file, leaving `PYEOF` (undefined name) and an unclosed `"` at line 320.
   - **Recommended Fix:** Remove lines 315–320 cleanly.

4. **[LOW] Invalid regex escape sequences in `users/forms.py`**
   - **Location:** [`RecommendationSystems/users/forms.py#L8`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/forms.py#L8), [`RecommendationSystems/users/forms.py#L13`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/forms.py#L13)
   - **Root Cause:** Non-raw string literals containing `\d` and `\.` emit `SyntaxWarning` in Python 3.13.
   - **Recommended Fix:** Use raw string literals (`r'(?=.*\d)...'`, `r'...+\.[a-z]{2,}$'`).

---

### 3.2 Missing Collaborative Filtering Implementation

5. **[CRITICAL] Empty `collaborative.py` breaks all callers and Django startup**
   - **Location:** [`RecommendationSystems/recommendation/collaborative.py`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/collaborative.py) (0 bytes); imported by [`users/views.py#L30`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L30), [`hybrid.py#L8`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/hybrid.py#L8), [`hybrid.py#L107`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/hybrid.py#L107), [`experiments/benchmark.py#L12`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/benchmark.py#L12).
   - **Root Cause:** `collaborative.py` is empty, yet callers expect `train_svd_model`, `predict_rating`, and `get_top_n_predictions`. Additionally, `RecommendationSystems/recommendation/__init__.py` does not exist.
   - **Recommended Fix:** Implement `train_svd_model`, `predict_rating`, and `get_top_n_predictions` using `surprise.SVD` (respecting train/test split and raw/internal ID conversion), and add `__init__.py` to `recommendation/`.

---

### 3.3 Incorrect MovieLens Genre Parsing

6. **[HIGH] `content_based.py` reads only the final binary indicator (`Western`) instead of the 19 genre fields**
   - **Location:** [`RecommendationSystems/recommendation/content_based.py#L31-L36`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/content_based.py#L31-L36), [`content_based.py#L59-L63`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/content_based.py#L59-L63)
   - **Root Cause:** ML-100K `u.item` has 24 pipe-delimited columns where columns `5..23` (`parts[5:24]`) are 19 `0`/`1` flags corresponding to `u.genre` (`unknown` through `Western`). `genres = parts[-1].strip()` discards the first 18 genres and stores only `'0'` or `'1'` for `Western`. Passing `'0'`/`'1'` strings to `TfidfVectorizer(stop_words='english')` (default `token_pattern=r'(?u)\b\w\w+\b'`) ignores single-character tokens and raises `ValueError: empty vocabulary`.
   - **Recommended Fix:** Load genre labels from `u.genre`, map the 19 binary flags (`parts[5:24]`) to genre names (or use the 19-dimensional binary/TF-IDF multi-hot genre vector directly) plus optionally movie title tokens, and compute cosine similarity over actual genre features.

7. **[HIGH] Identical genre parsing bug and 100k-row TF-IDF bug in `benchmark_hybrid.py`**
   - **Location:** [`experiments/benchmark_hybrid.py#L79-L95`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/experiments/benchmark_hybrid.py#L79-L95)
   - **Root Cause:** Same `parts[-1].strip()` bug on `u.item`, missing `TfidfVectorizer` import (`NameError`), and `build_tfidf` builds `genre_corpus` over `data.raw_ratings` (100,000 rating rows) instead of the 1,682 unique items.
   - **Recommended Fix:** Import `TfidfVectorizer`, parse `parts[5:24]` with `u.genre` names, and vectorize the unique item catalog (`u.item`) rather than `raw_ratings`.

8. **[MEDIUM] Unsafe self-exclusion slicing in `get_content_based_recommendations`**
   - **Location:** [`RecommendationSystems/recommendation/content_based.py#L96`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/content_based.py#L96)
   - **Root Cause:** `sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:n+1]` assumes index `0` is always the query item. If other items tie at similarity `1.0` (very common with genre-only vectors), the query item itself can be returned and another tied item dropped.
   - **Recommended Fix:** Explicitly filter `i != idx` before taking `[:n]`.

---

### 3.4 Incomplete Hybrid Ranking Logic

9. **[HIGH] `hybrid_recommendations()` produces empty results and contains placeholder code**
   - **Location:** [`RecommendationSystems/recommendation/hybrid.py#L12-L86`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/hybrid.py#L12-L86)
   - **Root Cause:**
     - Line 13: Default `weighting=' weighted_alpha'` has a leading space and matches none of `'alpha'`, `'ce'`, `'wrec'` (lines 69–82), leaving `hybrid_scores` empty.
     - Lines 42–47: Calls `get_top_n_predictions(None, None, n=n*2, user_ids=[user_id])` (passing `None` for `svd` and `trainset`), stores the result in unused `top_collab`, and then reads from empty `collab_scores` (`if user_id in collab_scores:`).
     - Lines 54–57: Content-based scoring is explicitly `content_scores = {}  # Placeholder` and `sim_matrix` cannot be indexed without `item_ids`.
     - Lines 69–82: Combines unnormalized SVD rating predictions (`1..5`) with cosine similarities (`0..1`) directly; `wrec` computes harmonic mean of scores rather than weighted reciprocal rank; `train_hybrid_system()` returns `svd`, `trainset`, `sim_matrix`, `item_ids`, `alpha` (lines 114–120), which `hybrid_recommendations()` does not accept.
   - **Recommended Fix:** Pass trained `svd`, `trainset`, `sim_matrix`, `item_ids`, and user history into `hybrid_recommendations()`, normalize both collaborative and content scores to `[0, 1]` (or use RRF/weighted rank fusion), compute content scores from the user's liked training items (excluding already-rated items), and validate `weighting`.

---

### 3.5 Hardcoded & Mismatched Dataset Paths

10. **[HIGH] Machine-specific hardcoded path in `data_loader.py`**
    - **Location:** [`RecommendationSystems/recommendation/data_loader.py#L16`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/data_loader.py#L16)
    - **Root Cause:** Hardcodes `/Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/ml-100k/ml-100k/u.data` instead of resolving relative to `config.DATASET_PATH` / environment variables.
    - **Recommended Fix:** Derive `u.data` path from `config.DATASET_PATH` (or `Path(__file__).resolve().parent.parent / 'ml-100k' / 'ml-100k'`).

11. **[HIGH] `config.py` and `content_based.py` point to wrong nested `ml-100k` folder**
    - **Location:** [`RecommendationSystems/recommendation/config.py#L12-L15`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/config.py#L12-L15), [`content_based.py#L23-L25`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/content_based.py#L23-L25), [`content_based.py#L106-L108`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/content_based.py#L106-L108)
    - **Root Cause:** Files are nested under `RecommendationSystems/ml-100k/ml-100k/`, whereas `config.py` and `content_based.py` look in `RecommendationSystems/ml-100k/`, causing `load_item_metadata()` and `get_item_title()` to hit `FileNotFoundError` and return `{}` / `f"Movie {item_id}"`.
    - **Recommended Fix:** Centralize dataset directory resolution in `config.py` pointing to `ml-100k/ml-100k` (or auto-detect nested `ml-100k/`).

12. **[MEDIUM] CWD-dependent relative paths & duplicate dataset copies**
    - **Location:** [`experiments/benchmark_hybrid.py#L19-L20`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/experiments/benchmark_hybrid.py#L19-L20), [`experiments/benchmark_hybrid.py#L75`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/experiments/benchmark_hybrid.py#L75), plus duplicate copies in `RecommendationSystems/ml-100k.zip`, `RecommendationSystems/ml-100k/ml-100k/`, and `experiments/ml-100k/`.
    - **Root Cause:** Uses `"experiments/ml-100k"` assuming CWD is repo root; breaks if executed from `experiments/`.
    - **Recommended Fix:** Resolve paths via `Path(__file__).resolve().parent` and consolidate to a single dataset location.

---

### 3.6 Raw vs. Internal User ID Inconsistencies & Surprise API Errors

13. **[HIGH] `ML100KLoader` crashes on Surprise `DatasetAutoFolds` / `Trainset` API**
    - **Location:** [`RecommendationSystems/recommendation/data_loader.py#L51-L58`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/data_loader.py#L51-L58), [`data_loader.py#L65`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/data_loader.py#L65), [`data_loader.py#L77-L82`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/data_loader.py#L77-L82)
    - **Root Cause:** `Dataset.load_from_df(...)` returns `DatasetAutoFolds`, which has no `n_ratings`, `n_users`, or `n_items` attributes (those exist on `Trainset`). Raising `AttributeError` triggers the `except` block, which attempts `SurpriseDataset.load_builtin("ml-100k")` (prompting interactively on stdin `[Y/n]`) and then crashes identically. `len(self.trainset)` on line 65 also raises `TypeError` (`Trainset` has no `__len__`).
    - **Recommended Fix:** Read counts from `ratings_df` or `build_full_trainset()` (`trainset.n_ratings`, `trainset.n_users`, `trainset.n_items`), and avoid interactive `load_builtin` fallback when a local path is configured.

14. **[HIGH] Raw user ID passed directly to Surprise internal `trainset.ur` dictionary**
    - **Location:** [`RecommendationSystems/recommendation/data_loader.py#L69-L74`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/data_loader.py#L69-L74)
    - **Root Cause:** `trainset.ur` is indexed by 0-based **inner** user ID (`0..942`), not **raw** `user_id` (`1..943`). `trainset.ur[user_id]` either returns a *different* user's ratings (`1..942`), skips inner user `0`, or raises `KeyError` for user `943`. Also, `build_full_trainset()` is rebuilt on every call.
    - **Recommended Fix:** Convert via `inner_uid = trainset.to_inner_uid(user_id)` (handling `ValueError` for unknown users), and map `trainset.to_raw_iid(iid)` cleanly.

15. **[HIGH] Inner vs. raw ID confusion in `benchmark_hybrid.py` warm/cold split**
    - **Location:** [`experiments/benchmark_hybrid.py#L57-L60`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/experiments/benchmark_hybrid.py#L57-L60), [`benchmark_hybrid.py#L102`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/experiments/benchmark_hybrid.py#L102), [`benchmark_hybrid.py#L132`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/experiments/benchmark_hybrid.py#L132)
    - **Root Cause:** `trainset.all_ratings()` yields **inner** `uid, iid, r`, so `warm_users` and `cold_users` contain inner UIDs, whereas `svd_model.predict(user_id, iid)` expects **raw** IDs.
    - **Recommended Fix:** Convert `trainset.to_raw_uid(uid)` when building `warm_users` and `cold_users`.

16. **[HIGH] Django `request.user.id` conflated with MovieLens `user_id` + tuple/set type errors in `users/views.py`**
    - **Location:** [`RecommendationSystems/users/views.py#L135-L136`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L135-L136), [`views.py#L174-L182`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L174-L182), [`views.py#L257`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L257), [`views.py#L281`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L281)
    - **Root Cause:** `request.user.id` is a Django auth primary key (not a MovieLens user ID, and `None` for anonymous users). Furthermore, `get_user_interactions()` returns `[(item_id, rating), ...]` tuples, which line 136 turns into a `set` of tuples, line 176 slices as `liked_items[:3]` (`TypeError: 'set' object is not subscriptable`), and line 177 passes as `item_id` into `get_content_based_recommendations()`.
    - **Recommended Fix:** Decouple web user IDs from MovieLens evaluation/demo user IDs (e.g., explicit MovieLens user selector or stored user preference profile), and extract item IDs properly as a list before slicing.

---

### 3.7 Data Leakage & Dataset Metadata Errors

17. **[HIGH] Temporal data leakage and false dataset metadata claims**
    - **Location:** [`RecommendationSystems/recommendation/data_loader.py#L28`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/data_loader.py#L28), [`data_loader.py#L41-L49`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/data_loader.py#L41-L49), [`data_loader.py#L60-L64`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/data_loader.py#L60-L64)
    - **Root Cause:** `u.data` includes Unix timestamps in column 4 (spanning Sept 19, 1997 to April 22, 1998 per [`ml-100k/ml-100k/README`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/ml-100k/ml-100k/README)), yet `DATASET_INFO['note']` falsely claims `"No temporal split provided; ratings span from 1996 to 2008"` and `usecols=[0, 1, 2]` discards timestamps before applying random `train_test_split`, leaking future user interactions into training.
    - **Recommended Fix:** Preserve column 4 (`timestamp`), support chronological per-user/global temporal splitting as well as ML-100K's standard `u1..u5`/`ua`/`ub` splits, and fix `DATASET_INFO`.

18. **[HIGH] Full-dataset training without excluding already-rated items in `users/views.py`**
    - **Location:** [`RecommendationSystems/users/views.py#L146-L154`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L146-L154), [`views.py#L159-L164`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L159-L164), [`views.py#L172-L182`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L172-L182), [`views.py#L190-L201`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L190-L201)
    - **Root Cause:** Every recommendation call retrains from scratch on the full dataset (`build_full_trainset()` / `raw_ratings`) and popularity/content-based paths do not exclude items the user has already rated (and `build_tfidf` in [`experiments/benchmark_hybrid.py#L72-L95`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/experiments/benchmark_hybrid.py#L72-L95) runs outside the split).
    - **Recommended Fix:** Train on training split only during evaluation, cache/persist trained artifacts instead of retraining per HTTP request, and filter seen items from candidate lists.

---

### 3.8 Incorrect Evaluation Metrics

19. **[HIGH] `precision_at_k` and `recall_at_k` destroy ranking order via `Set[int]`**
    - **Location:** [`RecommendationSystems/recommendation/evaluator.py#L12-L53`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/evaluator.py#L12-L53), [`evaluator.py#L159-L165`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/evaluator.py#L159-L165)
    - **Root Cause:** `precision_at_k` and `recall_at_k` accept `recommended: Set[int]` and slice `list(recommended)[:k]`, and `evaluate_recommendations` converts the ranked list via `set(recommendations[user_id])`. In Python, `set` iteration order is arbitrary (hash-based), so `@k` evaluates an arbitrary subset instead of the top-`k` ranked recommendations.
    - **Recommended Fix:** Change `recommended` parameter to `List[int]` (ordered), deduplicate preserving order, and slice `recommended[:k]` before converting to `set`.

20. **[HIGH] Flawed `IDCG` calculation in `benchmark_hybrid.py` inflates `NDCG@5`**
    - **Location:** [`experiments/benchmark_hybrid.py#L142-L149`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/experiments/benchmark_hybrid.py#L142-L149)
    - **Root Cause:** Computes `ideal_relevance = sorted(relevance, reverse=True)` from the *recommended* list's hits instead of `min(len(actual_set), TOP_N)` ideal hits. If 1 of 5 recommended items is relevant at rank 1 while the user had 10 relevant test items, `IDCG` only sums 1 hit instead of 5, giving `NDCG@5 = 1.0` instead of `~0.339`. Also `catalog_coverage` (line 152) is computed per user rather than across all users.
    - **Recommended Fix:** Compute `IDCG@K` from `min(len(actual_set), TOP_N)` and compute `catalog_coverage` over the union of recommendations across all evaluated users.

21. **[MEDIUM] Broken accounting and duplicate-item bug in `evaluator.py`**
    - **Location:** [`RecommendationSystems/recommendation/evaluator.py#L76-L91`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/evaluator.py#L76-L91), [`evaluator.py#L145`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/evaluator.py#L145), [`evaluator.py#L177`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/evaluator.py#L177), [`evaluator.py#L186-L193`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/evaluator.py#L186-L193)
    - **Root Cause:**
      - `ndcg_at_k` does not deduplicate `ranked_list[:k]` (repeated relevant IDs yield `NDCG > 1.0`), and line 83 needlessly sorts `relevant` (`sorted(relevant, reverse=True)[:k]`).
      - `metrics['n_recommendations']` is initialized to `0` (line 145) and never updated (observed `0.0000` in run output).
      - `metrics['n_users']` is incremented for evaluated users (line 177) and then overwritten by `len(user_interactions)` (line 193), misreporting when users are skipped.
      - `catalog_coverage` in `evaluate_recommendations` uses `recs` instead of `recs[:k]` (lines 188–190), and returns `0–100` percentage while `benchmark_hybrid.py` returns `0–1` ratio.
    - **Recommended Fix:** Deduplicate `ranked_list`, update `n_recommendations`, preserve evaluated `n_users` count, slice `recs[:k]` for coverage, and standardize metric scale.

---

### 3.9 Incomplete Benchmark Scripts

22. **[MEDIUM] `RecommendationSystems/experiments/benchmark.py` is a non-functional stub**
    - **Location:** [`RecommendationSystems/experiments/benchmark.py#L1-L36`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/experiments/benchmark.py#L1-L36)
    - **Root Cause:** Contains only imports, config variables, and 5 `print` statements; crashes at line 11 (`ModuleNotFoundError` without `PYTHONPATH`), line 12 (`ImportError` on `collaborative.py`), and line 32 (`get_dataset_info['name']` subscripts a function instead of calling `get_dataset_info()`).
    - **Recommended Fix:** Fix `sys.path` / package invocation, call `get_dataset_info()`, and implement the actual benchmark loop comparing popularity, SVD, content-based, hybrid, and Gemini reranker.

23. **[MEDIUM] `experiments/benchmark_hybrid.py` has duplicate header, missing imports, and empty `main()`**
    - **Location:** [`experiments/benchmark_hybrid.py#L1-L17`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/experiments/benchmark_hybrid.py#L1-L17), [`benchmark_hybrid.py#L21-L22`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/experiments/benchmark_hybrid.py#L21-L22), [`benchmark_hybrid.py#L42-L46`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/experiments/benchmark_hybrid.py#L42-L46), [`benchmark_hybrid.py#L117-L127`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/experiments/benchmark_hybrid.py#L117-L127), [`benchmark_hybrid.py#L159-L160`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/experiments/benchmark_hybrid.py#L159-L160)
    - **Root Cause:** Lines 1–9 are duplicated at 10–17; `main()` is `pass`; `client` and `TfidfVectorizer` are undefined; `client.interactions.create` is called with invalid `response_format` / `.output_text` instead of `client.models.generate_content`; `create_synthetic_data()` loads `ml-100k` and its return value is ignored; `COLD_THRESHOLD = 5` conflicts with `config.py` (`3`) and ML-100K's >=20 ratings/user constraint.
    - **Recommended Fix:** Consolidate into one working benchmark script using fixed `recommendation` modules.

---

### 3.10 Broken Django Routes, Views, and Templates

24. **[CRITICAL] `urls.py` references non-existent view functions and duplicates root `""`**
    - **Location:** [`RecommendationSystems/Recommendation_Systems/urls.py#L32`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/Recommendation_Systems/urls.py#L32), [`urls.py#L48-L53`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/Recommendation_Systems/urls.py#L48-L53) vs. [`RecommendationSystems/users/views.py`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py)
    - **Root Cause:**
      - Duplicate `path("", ...)` on line 32 (`mainView.index`, `name="index"`) and line 48 (`usr.base`, `name="base"`).
      - `urls.py` references `usr.base`, `usr.UserRegisterActions`, `usr.UserLoginCheck`, `usr.UserHome`, `usr.genai_recommender_view` — **none** of these exist in `users/views.py` (which defines `home`, `register`, `user_login`, `user_logout`, `recommend`, `export_pdf`).
      - `users/views.py` calls `redirect('users:login')`, `redirect('users:home')`, `redirect('users:recommend')` (lines 69, 87, 98, 311), but no `'users'` namespace or `'login'`/`'home'`/`'recommend'` URL names exist in `urls.py`.
      - [`RecommendationSystems/users/tests.py#L68`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/tests.py#L68) calls `reverse("UserLogout")` (not in `urls.py`) and line 87 requests `"/users/genai-recommender/"` (route is at `/genai-recommender/`).
    - **Recommended Fix:** Align `urls.py`, `users/views.py`, templates, and `users/tests.py` on consistent view names, route paths, and URL namespaces (`app_name = 'users'` or flat named routes).

25. **[CRITICAL] `users/views.py` references 5 missing templates and crashes with `UnboundLocalError` / `NameError`**
    - **Location:** [`RecommendationSystems/users/views.py#L52`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L52), [`views.py#L75`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L75), [`views.py#L91`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L91), [`views.py#L179-L182`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L179-L182), [`views.py#L217`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L217), [`views.py#L246`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L246), [`views.py#L263`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L263), [`views.py#L270`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L270), [`views.py#L278-L311`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L278-L311), [`views.py#L315-L325`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L315-L325)
    - **Root Cause:**
      - Missing templates: `'users/home.html'`, `'users/register.html'`, `'users/login.html'`, `'users/results.html'`, `'users/recommend_form.html'` do not exist in `RecommendationSystems/templates/` (actual templates are `UserLogin.html`, `UserRegistration.html`, `users/UserHome.html`, `users/genai_recommender.html`, `users/pdf.html`).
      - Line 179 (`content-based` branch): references uninitialized local `recommendations` -> `UnboundLocalError`.
      - Lines 217 & 246: references `GEMINI_AVAILABLE`, which is never imported -> `NameError`.
      - Lines 278–311 (`export_pdf`): returns `text/plain` `.txt` file instead of PDF via `xhtml2pdf`/`pdf.html`, ignores `pdf_content` POST field sent by templates, and calls `get_recommendations()` expecting `method`.
      - Lines 315–325: redefines `get_item_title` and `get_dataset_info`, shadowing the module-level imports from lines 29 & 31.
    - **Recommended Fix:** Map views to actual templates (or create/standardize templates), initialize `recommendations = []`, import `is_available()`, implement actual PDF generation with `xhtml2pdf` + `pdf.html` (with safe escaping), and remove duplicate helper definitions.

26. **[CRITICAL] Invalid template syntax (`TemplateSyntaxError`) in `genai_recommender.html` & block mismatches in `generate.html`/`pdf.html`**
    - **Location:** [`RecommendationSystems/templates/users/genai_recommender.html#L322`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/templates/users/genai_recommender.html#L322), [`genai_recommender.html#L365-L391`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/templates/users/genai_recommender.html#L365-L391); [`templates/users/generate.html#L1-L3`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/templates/users/generate.html#L1-L3); [`templates/users/pdf.html#L1-L3`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/templates/users/pdf.html#L1-L3); [`templates/users/Userbase.html#L1`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/templates/users/Userbase.html#L1)
    - **Root Cause:**
      - `genai_recommender.html` line 322 uses Jinja2 syntax `output.error is not defined` (invalid in Django templates), and lines 365–391 have unbalanced `{% if %}`/`{% else %}`/`{% endif %}` tags (extra `{% else %}` at line 386 and `{% endif %}` at line 391).
      - `Userbase.html` defines `{% block content %}` without extending `base.html` (missing `<html>`, `<head>`, `<body>` tags) and nests `{% block user_content %}`. `generate.html` and `pdf.html` extend `Userbase.html` and override `{% block content %}` instead of `user_content`, embedding full `<!DOCTYPE html>` inside nothing/clobbering the layout.
      - `AdminHome.html#L209`, `Userbase.html#L155-L156`, `UserHome.html#L236,L280` read `request.session.loggeduser`, which is never populated by any view; `AdminHome.html` stats (lines 218, 223, 228) are hardcoded `"—"`.
      - Logout links in `Adminbase.html#L298`, `AdminHome.html#L246`, `Userbase.html#L161`, and `UserHome.html#L268` navigate to `base`/`index` without clearing the session.
    - **Recommended Fix:** Fix Django template tags in `genai_recommender.html`, fix template inheritance (`Userbase.html` extending `base.html` or full HTML shell), pass user/stats context, and point logout links to an actual POST/session-clearing logout view.

27. **[LOW] Missing `static/` directory & redundant `settings.py` / `urls.py` statements**
    - **Location:** [`RecommendationSystems/Recommendation_Systems/settings.py#L12-L27`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/Recommendation_Systems/settings.py#L12-L27), [`settings.py#L135-L146`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/Recommendation_Systems/settings.py#L135-L146), [`urls.py#L55-L58`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/Recommendation_Systems/urls.py#L55-L58)
    - **Root Cause:** `STATICFILES_DIRS = [BASE_DIR / 'static']` references a missing directory; `BASE_DIR`, `Path`, `os`, `load_dotenv` are defined/imported twice in `settings.py`; `static(MEDIA_URL, ...)` is appended twice in `urls.py`.
    - **Recommended Fix:** Deduplicate imports/settings and remove or create `static/`.

---

### 3.11 Authentication and Authorization Vulnerabilities

28. **[CRITICAL] Complete absence of authentication & authorization on all admin views**
    - **Location:** [`RecommendationSystems/admins/views.py#L11-L68`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/admins/views.py#L11-L68)
    - **Root Cause:** `adminLoginCheck` sets no session variable or `django.contrib.auth` login on success; `adminHome`, `RegisterUsersView`, `activateUser`, `DeactivateUsers`, and `deleteUser` perform **zero** session or permission checks. Any anonymous caller can view all registered users' PII (names, mobile numbers, emails, addresses) and activate, deactivate, or delete any user.
    - **Recommended Fix:** Enforce Django staff/superuser authentication (`@staff_member_required` or custom verified session + decorator) on every admin view and set an authenticated admin session on login.

29. **[CRITICAL] Hardcoded admin credentials & plaintext password logging**
    - **Location:** [`RecommendationSystems/admins/views.py#L15-L18`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/admins/views.py#L15-L18)
    - **Root Cause:** Line 18 checks hardcoded static credentials (`admin` / `admin`) in plaintext, and lines 15–16 print submitted `usrid` and plaintext `pswd` to stdout/logs.
    - **Recommended Fix:** Remove hardcoded credentials and password `print()` statements; authenticate admins via Django's `User` model (`is_staff` / `is_superuser`) with PBKDF2/Argon2 password hashing.

30. **[CRITICAL] Password re-hashing corruption on every `UserRegistrationModel.save()`**
    - **Location:** [`RecommendationSystems/users/models.py#L31-L34`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/models.py#L31-L34)
    - **Root Cause:** `save()` checks `not self.password.startswith('django.contrib.auth.hashers.make_password')`. Django's `make_password()` produces hashes prefixed with algorithm names such as `pbkdf2_sha256$`, never `'django.contrib.auth.hashers.make_password'`. Any subsequent `.save()` call double-hashes the already-hashed password, permanently locking out the user.
    - **Recommended Fix:** Use Django's `AbstractUser`/`AbstractBaseUser` with `set_password()`, or check `identify_hasher(self.password)` / standard hash prefixes before hashing.

31. **[HIGH] State-changing admin actions (`activate`, `deactivate`, `delete`) exposed via HTTP `GET` (CSRF vulnerability)**
    - **Location:** [`RecommendationSystems/admins/views.py#L35-L68`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/admins/views.py#L35-L68), [`templates/admins/viewregister.html#L243-L253`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/templates/admins/viewregister.html#L243-L253)
    - **Root Cause:** Mutating endpoints execute database `update`/`delete` on `request.method == 'GET'`, bypassing `CsrfViewMiddleware` and allowing one-click CSRF attacks.
    - **Recommended Fix:** Require `POST` with `{% csrf_token %}` forms for activate, deactivate, and delete actions (`@require_POST`).

32. **[HIGH] Broken authentication architecture mismatch (`auth_user` vs. `UserRegistrationModel`)**
    - **Location:** [`RecommendationSystems/users/views.py#L83-L86`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L83-L86), [`views.py#L253`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L253), [`views.py#L277`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L277), [`users/models.py#L11-L37`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/models.py#L11-L37)
    - **Root Cause:** `users/views.py` calls `django.contrib.auth.authenticate()` and `@login_required` (which defaults to `/accounts/login/`, a 404 route), whereas `UserRegistrationModel` is a standalone `models.Model` without `AUTH_USER_MODEL` or a custom auth backend, and `user.status` (`waiting`/`activated`/`deactivated`) is never checked at login.
    - **Recommended Fix:** Either migrate `UserRegistrationModel` to `AbstractBaseUser`/`User` (`AUTH_USER_MODEL`) or implement a custom Django authentication backend + `LOGIN_URL` that verifies `status == 'activated'` and `check_password()`.

33. **[HIGH] Cross-Site Scripting (XSS) via `|safe` template filter**
    - **Location:** [`RecommendationSystems/templates/users/genai_recommender.html#L373`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/templates/users/genai_recommender.html#L373), [`genai_recommender.html#L377`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/templates/users/genai_recommender.html#L377), [`genai_recommender.html#L382`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/templates/users/genai_recommender.html#L382), [`templates/users/pdf.html#L49`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/templates/users/pdf.html#L49)
    - **Root Cause:** Rendering LLM/user-influenced strings with `|safe` disables Django autoescaping and allows script/HTML injection (including breaking out of `<input type="hidden" value="{{ output|safe }}">`).
    - **Recommended Fix:** Remove `|safe` (rely on Django autoescaping) and store PDF export state server-side or pass validated IDs rather than raw HTML in a hidden form field.

34. **[MEDIUM] Mass assignment (`fields = '__all__'`) & client-only validation in `UserRegistrationForm`**
    - **Location:** [`RecommendationSystems/users/forms.py#L5-L27`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/forms.py#L5-L27)
    - **Root Cause:** `fields = '__all__'` exposes `status` in the form; password/email/mobile regexes are only set via HTML5 `attrs={'pattern': ...}` and not enforced server-side (`EmailField`, Django password validators).
    - **Recommended Fix:** Exclude `status` from `UserRegistrationForm.Meta.fields`, use `forms.EmailField`, and enforce Django `validate_password()` server-side.

35. **[MEDIUM] Insecure Django settings fallback and unconfigured `ALLOWED_HOSTS` / cookie security**
    - **Location:** [`RecommendationSystems/Recommendation_Systems/settings.py#L35-L41`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/Recommendation_Systems/settings.py#L35-L41)
    - **Root Cause:** Hardcoded fallback `"django-insecure-dev-key-do-not-use-in-production"`, and `ALLOWED_HOSTS = []` with `DEBUG = False` causes Django to reject all requests (`400 Bad Request`) when env vars are unset; lacks `LOGIN_URL` and production cookie hardening (`SESSION_COOKIE_HTTPONLY`, `CSRF_COOKIE_SECURE`, etc.).
    - **Recommended Fix:** Fail closed or require `DJANGO_SECRET_KEY` when `DEBUG=False`, configure sensible dev defaults when `DEBUG=True`, and set `LOGIN_URL`.

---

### 3.12 Gemini Integration and Fallback Behavior

36. **[CRITICAL] Broken config import & wrong `google-genai` SDK kwargs in `gemini_reranker.py`**
    - **Location:** [`RecommendationSystems/recommendation/gemini_reranker.py#L23`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/gemini_reranker.py#L23), [`gemini_reranker.py#L183-L193`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/gemini_reranker.py#L183-L193)
    - **Root Cause:**
      - Imports `DEFAULT_MODEL` from `.config`, which defines `GEMINI_MODEL` (not `DEFAULT_MODEL`) -> `ImportError`.
      - Calls `client.models.generate_content(..., generation_config={...})`, whereas `google-genai` v3.6.1 expects `config=...` (`types.GenerateContentConfig`) -> `TypeError`.
      - Instantiates a fresh `google_genai.Client` on every request instead of reusing `_client`.
    - **Recommended Fix:** Import `GEMINI_MODEL`, pass `config=types.GenerateContentConfig(...)` (with `response_mime_type="application/json"`), and reuse `_client`.

37. **[MEDIUM] Inverted `validate_config()` logic & inconsistent availability checks**
    - **Location:** [`RecommendationSystems/recommendation/config.py#L89-L90`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/config.py#L89-L90), [`gemini_reranker.py#L30`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/gemini_reranker.py#L30)
    - **Root Cause:** `if not GEMINI_ENABLED and GEMINI_API_KEY:` logs `"Gemini enabled but no API key provided"` (exact opposite condition!) and allows `GEMINI_ENABLED=True` with `GEMINI_API_KEY=None` to pass validation. `gemini_reranker.py` also ignores `GEMINI_ENABLED`, treats empty string `""` as available, and checks `"your-google-api-key-here"` while `README.md` uses `"your_gemini_api_key_here"`.
    - **Recommended Fix:** Fix condition to `if GEMINI_ENABLED and not GEMINI_API_KEY:`, check `bool(GEMINI_API_KEY and GEMINI_API_KEY.strip())` and placeholder patterns consistently, and honor `GEMINI_ENABLED`.

38. **[MEDIUM] Fragile Gemini response parsing, score misalignment, and trivial fallback**
    - **Location:** [`RecommendationSystems/recommendation/gemini_reranker.py#L162-L165`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/gemini_reranker.py#L162-L165), [`gemini_reranker.py#L191`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/gemini_reranker.py#L191), [`gemini_reranker.py#L196`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/gemini_reranker.py#L196), [`gemini_reranker.py#L219-L225`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/gemini_reranker.py#L219-L225), [`gemini_reranker.py#L250-L294`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/gemini_reranker.py#L250-L294), [`users/views.py#L220`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/views.py#L220)
    - **Root Cause:**
      - If `valid_ids` removes any items from `candidate_ids`, `scores[i]` becomes misaligned with `cid` (or raises `IndexError`).
      - `users/views.py:220` passes `candidate_scores = [1.0] * len(recommendations)` and no movie titles/genres, giving Gemini zero meaningful ranking signal.
      - `max_output_tokens=100` risks truncating JSON (especially for thinking models like `gemini-2.5-flash`); `response.text.strip()` fails with `AttributeError` if `response.text is None`.
      - Parsed `reranked_ids` is not checked for `isinstance(..., list)` or deduplicated (e.g., `[1, 1, 1]`).
      - `fallback_rerank(method='popularity')` sorts by passed `scores` rather than actual item popularity, and is never invoked by `rerank_candidates` or `users/views.py`.
    - **Recommended Fix:** Pair `(cid, score)` before filtering, include item titles/genres in prompt, handle `None` response text, enforce `isinstance(..., list)` + deduplication, increase `max_output_tokens` (or disable thinking budget for pure JSON reranking), and wire real fallback behavior.

---

### 3.13 Unsupported Claims in Documentation & UI

39. **[MEDIUM] Documentation and UI claim unimplemented models, features, and versions**
    - **Locations:** [`README.md#L1-L111`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/README.md#L1-L111), [`templates/base.html#L7,L491,L506-L539`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/templates/base.html#L506-L539), [`templates/users/UserHome.html#L247-L289`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/templates/users/UserHome.html#L247-L289), [`templates/users/genai_recommender.html#L280-L303`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/templates/users/genai_recommender.html#L280-L303), [`templates/users/pdf.html#L54`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/templates/users/pdf.html#L54)
    - **Root Cause:**
      - `README.md` and templates advertise **GANs, VAEs, Transformers**, synthetic user-item interaction generation, cold-start solver UI, diversity enhancement UI, and RS architecture evaluation — none of these exist in Python code.
      - `README.md` states **Django 5.2** (installed & migration `0002` use **Django 6.0.3**), **Gemini 1.5 Flash** (`config.py` specifies `gemini-2.5-flash`; `pdf.html` says `Gemini 2.0 Model`), and **`xhtml2pdf` PDF export** (`views.py` outputs `text/plain`).
      - `README.md` install command (`pip install django google-generativeai xhtml2pdf python-dotenv`) omits `scikit-surprise`, `scikit-learn`, `pandas`, `numpy`, `pydantic`, `google-genai`, and `matplotlib`, while `README.md`'s project tree omits `recommendation/` and `experiments/`.
    - **Recommended Fix:** Update `README.md` (with a `requirements.txt`), templates, and model labels to reflect actual implemented behavior (Popularity, SVD Collaborative Filtering, Content-Based TF-IDF, Hybrid fusion, and optional Gemini 2.5 Flash reranking).

---

### 3.14 Exposed Credentials & Secret Handling (Redacted)

40. **[MEDIUM] Historical key exposure notice, fallback secret key, and runtime credential logging**
    - **Locations:** [`RecommendationSystems/Recommendation_Systems/settings.py#L33-L35`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/Recommendation_Systems/settings.py#L33-L35), [`RecommendationSystems/admins/views.py#L15-L18`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/admins/views.py#L15-L18)
    - **Findings (no secret values displayed):**
      - No `.env` file or live `AIza...` Google API key was found in the current working directory.
      - `settings.py` lines 33–34 explicitly document that a Gemini API key was previously exposed in `settings.py` and should be considered compromised/rotated.
      - `settings.py` line 35 falls back to an insecure hardcoded `DJANGO_SECRET_KEY`.
      - `admins/views.py` lines 15–18 contain hardcoded default admin credentials and print submitted passwords to stdout.
    - **Recommended Fix:** Ensure any previously committed key is revoked/rotated in Google Cloud Console, remove hardcoded admin credentials and password `print()` calls, and enforce environment-supplied secrets in production.

---

### 3.15 Code Hygiene & Leftover Artifacts

41. **[LOW] Leftover files, unused boilerplate, and duplicate code blocks**
    - **Locations:**
      - Empty 0-byte file [`login`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/login) at repository root.
      - Unrelated template [`RecommendationSystems/templates/users/generate.html`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/templates/users/generate.html) ("AI-Powered Code Assistant" for code debugging/translation/company review).
      - Boilerplate comments in [`settings.py#L2`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/Recommendation_Systems/settings.py#L2) and [`urls.py#L2`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/Recommendation_Systems/urls.py#L2) (`Generative_AI_for_Diagrams_as_Code_and_Code_as_Diagrams`).
      - Duplicate `from django.db import models` in [`users/models.py#L1,L6`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/models.py#L1-L6), duplicate imports in [`admins/views.py#L1-L9`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/admins/views.py#L1-L9), trailing boilerplate in [`users/tests.py#L89-L91`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/users/tests.py#L89-L91), and `""""` 4-quote docstring opener in [`data_loader.py#L1`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/data_loader.py#L1).
      - Corrupted/bloated [`RecommendationSystems/.gitignore`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/.gitignore) (675 lines with repeated irrelevant entries like `/emotion`, `/mood`, `/facebook`, `/twitter`).
    - **Recommended Fix:** Clean up unused files, deduplicate imports/docstrings, and replace `.gitignore` with a standard Python/Django `.gitignore`.

---

## 4. Unverified Findings & Execution Blockers

1. **Django Runtime, View, Form, and Template Behavior (Blocked):**
   - `manage.py check` and all 6 tests in `users/tests.py` failed before execution due to `ImportError: cannot import name 'train_svd_model' from 'recommendation.collaborative'`. Live HTTP routing, form submissions, session handling, and template rendering could not be exercised at runtime.
2. **Database Migrations (`db.sqlite3`) (Not Run):**
   - No `db.sqlite3` file exists in `RecommendationSystems/`. Migration `0002` vs. existing SQLite state and `migrate` execution were not tested against a persistent database.
3. **End-to-End Recommendation & Benchmark Execution (Blocked):**
   - `content_based.py`, `hybrid.py`, `gemini_reranker.py`, and `RecommendationSystems/experiments/benchmark.py` cannot execute due to syntax errors and missing `collaborative.py`.
   - `ML100KLoader` blocked on interactive stdin prompt (`Dataset ml-100k could not be found. Do you want to download it? [Y/n]`) after `AttributeError` on `DatasetAutoFolds.n_ratings`.
4. **Live Gemini API Reranking & Fallback Latency/Quality (Unverified):**
   - Could not be executed against the Gemini API because `GOOGLE_API_KEY` is not set in the environment, `gemini_reranker.py` has a syntax error + `DEFAULT_MODEL` `ImportError` + `generation_config` kwarg error, and outbound network access is disabled in the sandbox.
5. **Reference PDF (`BASEPAPER`) Content (Uninspected):**
   - [`BASEPAPER/A_Review_of_Generative_AI_in_Recommendation_Systems.pdf`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/BASEPAPER/A_Review_of_Generative_AI_in_Recommendation_Systems.pdf) was verified present (347 KB) but its PDF text was not extracted or cross-checked against README claims.
6. **Git Commit History (Unavailable in initial baseline directory):**
   - `git status` / `git log` failed in the initial unversioned snapshot (`fatal: not a git repository`), so prior commits were inspected only after restoring the Git repository (confirming 5 historical `AIza...`-patterned strings in pre-remediation commits).

---

## 5. Post-Audit Remediation & Verification Status

All 41 technical issues identified in Sections 1–3 above have since been remediated across subsequent engineering phases:

| Audit Category | Resolution Implemented | Current Status |
|---|---|---|
| **Syntax errors & empty modules (`#1–#4`)** | Repaired `content_based.py`, `hybrid.py`, `gemini_reranker.py`; implemented Surprise SVD `collaborative.py` and `popularity.py`; removed invalid regex escape warnings in `users/forms.py`. | **Resolved** (`compileall` & `flake8` pass cleanly) |
| **Genre parsing, IDs & paths (`#5–#15`)** | Parsed all 19 binary genres + release years cleanly (`u.item`), converted Surprise internal vs. raw IDs safely, consolidated duplicate ML-100K copies, removed hardcoded paths, and separated ML benchmark IDs (`1–943`) from Django user PKs. | **Resolved** (`test_recommendation.py`, `test_dataset_pipeline.py` pass) |
| **Leakage, evaluation & benchmarks (`#16–#24`)** | Implemented deterministic chronological `70/15/15` split (`0` overlaps), validation-only tuning, order-preserving metrics (`evaluator.py`), paired statistics (`statistics.py`), and `run_benchmark.py` (`N = 887` full non-LLM cohort). | **Resolved** (`M1`–`M5` complete; `M6` pending live API key) |
| **Django routes, auth & security (`#25–#38`)** | Replaced broken custom auth with `django.contrib.auth` PBKDF2 hashing, removed hardcoded admin credentials & password logs, enforced `@staff_required`, `@require_POST` + CSRF, rate limiting (`security.py`), XSS-safe rendering, real `xhtml2pdf` export, and user isolation. | **Resolved** (`users/tests.py`, `admins/tests.py`, `manage.py check` pass) |
| **Docs, secret hygiene & cleanup (`#39–#41`)** | Removed unsupported GAN/VAE/synthetic claims, deleted `login` & `generate.html`, replaced bloated `.gitignore`, added `SecretRedactingFilter` structured logging, pinned dependencies, CI workflow, and `REPRODUCIBILITY.md` / `SECURITY.md` / `LIMITATIONS.md`. | **Resolved** (Note: prior git commits retain pre-remediation key strings; rotation/history rewrite advised in [SECURITY.md](SECURITY.md)) |

### Current Verification Summary
- **`python3 -m compileall -q RecommendationSystems`:** Exited `0`
- **`python3 manage.py check` / `makemigrations --check --dry-run`:** `System check identified no issues (0 silenced).` / `No changes detected`
- **`pytest -v`:** **`69 passed, 1 warning`** (unit, integration, metric/statistics, leakage, mocked Gemini, MLOps reproducibility, Django security, and E2E tests)
- **Measured statement coverage (`trace`):** **`2520/3208` (`78.6%`)**
- **Live Gemini LLM benchmark (`M6`):** Remains explicitly **pending** until an active `GOOGLE_API_KEY` is provided in a networked environment.
