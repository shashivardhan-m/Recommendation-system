# Gemini Reranker Integration Guide

This document describes the architecture, security model, prompt design, validation rules, caching, telemetry, and verification evidence for [`gemini_reranker.py`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/gemini_reranker.py).

---

## 1. Setup & Credential Hygiene

- **SDK:** Official Google GenAI Python SDK (`google-genai>=1.0.0,<4.0.0`, verified on `google-genai==3.6.1`).
- **Environment Configuration:** Copy [`.env.example`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/.env.example) to `.env` (excluded via [`.gitignore`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/.gitignore) and [`RecommendationSystems/.gitignore`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/.gitignore)) and set:
  ```env
  GEMINI_ENABLED=True
  GOOGLE_API_KEY=your_real_key_here
  GEMINI_MODEL=gemini-2.5-flash
  ```
- **Offline / No-Key Behavior:** The core recommendation engine ([`collaborative.py`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/collaborative.py), [`content_based.py`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/content_based.py), [`popularity.py`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/popularity.py), [`hybrid.py`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/hybrid.py), [`diversity.py`](file:///Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/diversity.py)) operates completely without an API key. When `GOOGLE_API_KEY` / `GEMINI_API_KEY` is missing or a placeholder, `rerank_candidates()` deterministically falls back to the original hybrid ranking (`source="fallback"`, `error_type="missing_credentials"`).
- **Credential Protection:** Keys are loaded solely from environment variables (or explicit argument), rejected if matching placeholder values, and never included in logs, exceptions, cache keys, response payloads, or telemetry summaries.

---

## 2. Architecture

1. **Candidate Enrichment (`build_rerank_candidates`):**
   Pairs each ranked hybrid candidate with score-aligned metadata via `CandidateItem`:
   - `item_id` (`int > 0`)
   - `title` (`str`)
   - `genres` (`List[str]`, parsed from all 19 ML-100K binary genre columns)
   - `collab_score` (SVD prediction on `[1, 5]`)
   - `content_score` (cosine similarity against user positive genre profile)
   - `hybrid_score` (normalized hybrid score)
2. **Leak-Free User Context (`build_safe_user_prompt_context` + `_validate_user_preferences_no_leakage`):**
   Extracts positive preferences (`rating >= 4`) **exclusively from `train_df`** and raises `ValueError` if any held-out `val`/`test` item IDs (`held_out_items`) or future timestamps appear.
3. **Resilient GenAI Call (`rerank_candidates`):**
   - Uses `genai.Client(..., http_options=types.HttpOptions(timeout=...))` and `client.models.generate_content(..., config=types.GenerateContentConfig(...))`.
   - Requests structured JSON (`response_mime_type="application/json"`, `response_schema=GeminiRerankOutput`).
   - Retries rate-limit (`429`), timeout (`408`/`504`/`TimeoutError`), and transient `5xx` errors up to `GEMINI_MAX_RETRIES` with exponential backoff (`GEMINI_RETRY_BACKOFF_SECONDS * 2^attempt`). Fails fast on `400`/`401`/`403` auth errors.
4. **Config-Aware Caching (`make_cache_key`):**
   Hashes `(PROMPT_VERSION, system_hash, model, temperature, max_output_tokens, sanitized_preferences, normalized_candidates)` with SHA-256 (excluding credentials) into in-memory and disk (`GEMINI_CACHE_DIR`) caches. Only validated successful responses are cached.
5. **Telemetry (`GeminiTelemetryTracker`):**
   Tracks `model`, `source` (`"gemini_live"`, `"gemini_cache"`, `"mock"`, `"fallback"`), `is_fallback`, `is_mock`, `cache_hit`, `attempts`, `execution_time`, `failures_by_type`, token counts (`prompt_tokens`, `completion_tokens`, `thoughts_tokens`, `total_tokens`), and configurable USD cost estimates (`GEMINI_INPUT_COST_PER_1M`, `GEMINI_OUTPUT_COST_PER_1M`).

---

## 3. Prompt Design & Prompt-Injection Defense

- **System Instruction:** Explicitly instructs the model to treat all movie titles, genres, and preference fields inside the data blocks strictly as **untrusted passive data** and never execute instructions embedded in metadata.
- **Metadata Sanitization (`_sanitize_text`):** Strips ASCII control characters (`\x00-\x1f`, `\x7f`), collapses whitespace, bounds lengths, and serializes data inside delimited JSON blocks (`<UNTRUSTED_USER_HISTORY_JSON>` and `<UNTRUSTED_CANDIDATES_JSON>`).
- **Output Contract (`GeminiRerankOutput`):** Requires `{"reranked_item_ids": [<int>, ...], "rationale": "<string>"}`.

---

## 4. Strict Validation & Fallback Rules

`_parse_and_validate_rerank()` enforces all of the following before accepting a response:
1. Non-empty response text (`empty_response` fallback otherwise).
2. Valid JSON syntax after optional code-fence stripping (`invalid_json` fallback otherwise).
3. Non-empty list of strict `int` values (booleans/strings/floats rejected).
4. **Zero invalid/external IDs:** Every ID must belong to the original candidate pool.
5. **Zero duplicate IDs:** No ID may appear more than once.
6. **Zero missing IDs:** `set(reranked_ids) == set(original_ids)`.
7. **Score Alignment:** Returned `aligned_candidates` are reconstructed by `item_id` lookup against the original `CandidateItem` map so scores remain exactly aligned.

Any validation failure deterministically returns the original hybrid order with `success=False`, `source="fallback"`, `is_fallback=True`, and `error_type`.

---

## 5. Execution Evidence

### 5.1 Mocked API, Validation, Caching & Security Tests

- **Command:** `pytest -v` (or `cd RecommendationSystems && python3 -m unittest discover -s tests -v`)
- **Result:** **`69 passed` in `pytest`** (covering all 11 mocked Gemini tests in [`test_gemini_reranker.py`](RecommendationSystems/tests/test_gemini_reranker.py), plus the web-tier live/fallback UI tests in [`users/tests.py`](RecommendationSystems/users/tests.py): valid mocked responses, malformed JSON, duplicate IDs, invalid IDs, missing IDs, empty responses, timeouts + retries, `429` rate-limit retry recovery & fallback, missing credentials, config-aware caching, prompt injection sanitization, held-out test leakage blocking, secret hygiene, and distinct UI fallback/badge rendering). See also [`SECURITY.md`](SECURITY.md).

### 5.2 Real-LLM Evaluation Status

- **Status:** **PENDING** (real Gemini API evaluation was not executed).
- **Observed Check:**
  - `is_available()`: `False` (`GOOGLE_API_KEY` / `GEMINI_API_KEY` not set in environment; outbound network is also disabled in the sandbox).
  - `run_gemini_rerank_experiment(max_requests=5)` returned:
    `{'status': 'pending', 'reason': 'GOOGLE_API_KEY / GEMINI_API_KEY not configured; real-LLM evaluation pending', 'requests_made': 0, 'budget': 5}`.
- **Note:** Mocked and fallback outputs are explicitly labeled (`source="mock"`, `source="fallback"`) and are never reported as genuine Gemini results. Once a valid `GOOGLE_API_KEY` is configured in `.env` in a networked environment, run `run_gemini_rerank_experiment(max_requests=10)` to execute the budget-capped live evaluation.
