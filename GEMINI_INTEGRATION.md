# Gemini Reranker Integration Guide

This document describes the architecture, security model, prompt design, validation rules, caching, telemetry, and verification evidence for [`gemini_reranker.py`](RecommendationSystems/recommendation/gemini_reranker.py).

---

## 1. Setup & Credential Hygiene

- **SDK:** Official Google GenAI Python SDK (`google-genai>=1.0.0,<4.0.0`, locked at `google-genai==3.7.0` in [`requirements-lock.txt`](requirements-lock.txt)).
- **Environment Configuration:** Copy [`.env.example`](.env.example) to `.env` (excluded via [`.gitignore`](.gitignore) and [`RecommendationSystems/.gitignore`](RecommendationSystems/.gitignore)) and set:
  ```env
  GEMINI_ENABLED=True
  GOOGLE_API_KEY=your_real_key_here
  GEMINI_MODEL=gemini-3.5-flash-lite
  ```
- **Model Compatibility Note:** Live verification showed that Google AI Studio rejects legacy `gemini-2.5-flash` and `gemini-2.5-flash-lite` on new API projects (`404 NOT_FOUND`), directing callers to `models/gemini-3.5-flash-lite`. Furthermore, `gemini-3.5-flash` consumes substantial output-token budget on internal thinking before emitting JSON, whereas `gemini-3.5-flash-lite` produces deterministic schema-valid JSON with `thoughts_tokens=0`.
- **Offline / No-Key Behavior:** The core recommendation engine ([`collaborative.py`](RecommendationSystems/recommendation/collaborative.py), [`content_based.py`](RecommendationSystems/recommendation/content_based.py), [`popularity.py`](RecommendationSystems/recommendation/popularity.py), [`hybrid.py`](RecommendationSystems/recommendation/hybrid.py), [`diversity.py`](RecommendationSystems/recommendation/diversity.py)) operates completely without an API key. When `GOOGLE_API_KEY` / `GEMINI_API_KEY` is missing or a placeholder, `rerank_candidates()` deterministically falls back to the original hybrid ranking (`source="fallback"`, `error_type="missing_credentials"`).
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
   Hashes `(PROMPT_VERSION, system_hash, model, temperature, effective_max_output_tokens, sanitized_preferences, normalized_candidates)` with SHA-256 (excluding credentials) into in-memory and disk (`GEMINI_CACHE_DIR`) caches. Only validated successful responses are cached. When `len(candidates) > 25` at default `max_output_tokens = 512`, `_resolve_effective_max_output_tokens` scales output tokens (`min(4096, 18 * C + 256) = 2056` for `C = 100`) to avoid mid-JSON truncation.
5. **Quota-Aware Scheduling & Verified Cost Telemetry (`QuotaAwareScheduler`, `GeminiTelemetryTracker`):**
   - `QuotaAwareScheduler` tracks a sliding 60-second window over `(timestamp, tokens)` to pace `RPM` (`--gemini-rpm`) and `TPM` (`--gemini-tpm`) limits before issuing requests, and retry logic parses server retry-delay hints on `429` responses.
   - `GeminiTelemetryTracker` records `requested_model` and SDK `actual_model` (`model_version`), `source` (`"gemini_live"`, `"gemini_cache"`, `"mock"`, `"fallback"`), `scheduled_wait_seconds`, token counts, failures, and **model-specific verified pricing** from [`config.py`](RecommendationSystems/recommendation/config.py) (`GEMINI_MODEL_PRICING`, sourced from [`ai.google.dev/gemini-api/docs/pricing`](https://ai.google.dev/gemini-api/docs/pricing), verified `2026-12-07`):
     - `gemini-3.5-flash-lite`: **`$0.30` / 1M input**, **`$2.50` / 1M output** (incl. thinking); Paid Tier equivalent estimate vs. Free Tier `actual_billed_cost_usd = $0.00` (or `null` unverified against Cloud Billing on Paid Tier).
     - `gemini-3.1-flash-lite`: `$0.25` / `$1.50` per 1M tokens.
     - `gemini-2.5-flash-lite`: `$0.10` / `$0.40` per 1M tokens.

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
- **Result:** **`78 passed` in `pytest`** (covering all 13 Gemini unit tests in [`test_gemini_reranker.py`](RecommendationSystems/tests/test_gemini_reranker.py) including model-specific pricing/billed-vs-estimated separation and `QuotaAwareScheduler` RPM/TPM pacing, `AQ.`/`AIza` redaction & telemetry checks, global split / stratified sampling / cold-start hidden-interaction isolation checks, plus the web-tier live/fallback UI tests in [`users/tests.py`](RecommendationSystems/users/tests.py): valid mocked responses, malformed JSON, duplicate IDs, invalid IDs, missing IDs, empty responses, timeouts + retries, `429` rate-limit retry recovery & fallback, missing credentials, config-aware caching, prompt injection sanitization, held-out test leakage blocking, secret hygiene, and distinct UI fallback/badge rendering). See also [`SECURITY.md`](SECURITY.md).

### 5.2 Real-LLM Live Evaluation Results (`gemini-3.5-flash-lite`)

Two budget-capped live API evaluations were executed against `models/gemini-3.5-flash-lite` (while preserving non-LLM baselines in `experiments/results/full_non_llm/` untouched):

1. **5-User Smoke Run ([`results/gemini_smoke_5/`](RecommendationSystems/experiments/results/gemini_smoke_5/)):**
   - Command: `cd RecommendationSystems && python3 experiments/run_benchmark.py --seed 42 --num-users 5 --methods M4,M5,M6 --gemini-budget 5 --gemini-model gemini-3.5-flash-lite --max-api-cost 0.15 --skip-cold-start --output-dir experiments/results/gemini_smoke_5`
   - Outcome: **`5 / 5` (`100%`) live successes**, `0` fallbacks, `0` cache hits, `0` schema/ID violations (`15,392` tokens, `$0.002714` legacy pre-correction estimate / **`$0.006600` verified Paid Tier equivalent** at `$0.30/$2.50` / `$0.00` Free Tier billed, mean API latency `1.7281 s`). All 5 responses returned exact 20-item candidate permutations.
2. **100-User Controlled Legacy Run ([`results/gemini_100/`](RecommendationSystems/experiments/results/gemini_100/), `first_sorted`, `C = 20`):**
   - Command: `cd RecommendationSystems && python3 experiments/run_benchmark.py --seed 42 --num-users 100 --methods M4,M5,M6 --gemini-budget 100 --gemini-model gemini-3.5-flash-lite --max-api-cost 0.50 --skip-cold-start --output-dir experiments/results/gemini_100`
   - Telemetry (preserved): `status="completed"`, **`86 / 100` (`86.0%`) live successes**, **`14 / 100` (`14.0%`) fallbacks** (`failures_by_type: {"rate_limit": 14}` from `429 RESOURCE_EXHAUSTED`, across `144` total retry/call attempts), `273,546` total tokens (`257,745` prompt, `15,801` completion, `0` thinking), legacy pre-correction estimate **`$0.048142`** (computed at `$0.15/$0.60`), **verified Paid Tier equivalent `$0.116826`** (at `$0.30/$2.50` per 1M tokens) / **`$0.00` actual Free Tier billed cost**, mean API latency **`2.7414 s`**.
   - Empirical Impact (see [`EXPERIMENT_RESULTS.md`](EXPERIMENT_RESULTS.md)): `M6` did **not** improve ranking accuracy over `M4` or `M5` (`NDCG@10` E2E: `0.0739` vs. `0.0775` / `0.0801`; live-only `N=86`: `0.0773` vs. `0.0815` / `0.0840`, all Holm $p > 0.17$), while modestly increasing `ILD@10` over `M4` (`+0.0598` E2E, `p_t_holm = 7.46e-11`) without matching `M5: Hybrid+MMR` (`0.5378`, `2.93 ms`, `$0`).
3. **100-User Stratified Validation-Pool Run ([`results/gemini_randomized_v2/`](RecommendationSystems/experiments/results/gemini_randomized_v2/), `stratified_random`, `C = 100`, `λ = 0.50`):**
   - Command: `cd RecommendationSystems && python3 experiments/run_benchmark.py --seed 42 --num-users 100 --user-sampling stratified_random --sampling-strata 4 --methods M4,M5,M6 --candidate-pool-sizes 20,50,100,200 --select-pool-on-validation --skip-cold-start --gemini-budget 100 --max-api-cost 0.50 --gemini-model gemini-3.5-flash-lite --gemini-rpm 12 --gemini-tpm 200000 --gemini-max-retries 3 --gemini-billing-tier free_tier --output-dir experiments/results/gemini_randomized_v2`
   - Outcome: Validation sensitivity froze `C = 100, mmr_lambda = 0.50` (`Candidate Recall@100 = 0.2011`); `M4`, `M5`, and live `M6` completed over all `100` stratified users (`839,589` total tokens: `793,132` prompt + `46,457` completion, `0` thoughts; **`$0.354082` verified Paid Tier equivalent** at `$0.30/$2.50` / **`$0.00` Free Tier billed**). Telemetry recorded **`72` validated successes (`70` fresh `gemini_live` + `2` matched `gemini_cache`, `26/72` reordered)** and **`28` deterministic fallbacks** (`14` transient `503` `server_error`s + `14` `validation_error` out-of-pool hallucinations/missing IDs caught safely), with `M6` showing zero statistically significant accuracy gain over `M4` or `M5` (`NDCG@10` E2E `0.0508` vs `0.0524`/`0.0452`, `p_Holm >= 0.21`) and trailing `M5` on `ILD@10` (`0.4293` vs `0.6262`).
- **Note:** Mocked and fallback outputs are explicitly labeled (`source="mock"`, `source="fallback"`) and are strictly segregated from `live_successes` in all reports.
