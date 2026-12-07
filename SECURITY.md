# Security Architecture & Hardening Policy

**Project:** Evaluating LLM-Augmented Hybrid Recommendation Systems for Accuracy, Diversity and Cold-Start Performance

This document details the security controls, authentication boundaries, LLM prompt safeguards, secret handling, and known operational caveats verified across the codebase.

---

## 1. Authentication, Authorization & Session Security

- **Django Built-In Auth Backend:** Replaced legacy custom password columns with `django.contrib.auth.models.User` linked 1-to-1 to [`UserRegistrationModel`](RecommendationSystems/users/models.py). Passwords use Django's PBKDF2-SHA256 hasher and server-side `AUTH_PASSWORD_VALIDATORS` (`MinimumLengthValidator >= 8`, similarity, common password, numeric validators).
- **Minimal PII Collection:** Removed unnecessary personal fields (`mobile`, `locality`, `address`, `city`, `state`) during migration `0003`; accounts capture only display `name`, `loginid`, `email`, and approval `status` (`waiting`, `activated`, `deactivated`).
- **Mass-Assignment Prevention:** [`UserRegistrationForm`](RecommendationSystems/users/forms.py) excludes `status`, `is_active`, `is_staff`, and `is_superuser`; all new registrations enter `waiting` (`is_active=False`) until approved by staff.
- **Staff Authorization & Self-Protection ([`admins/views.py`](RecommendationSystems/admins/views.py), [`security.py`](RecommendationSystems/Recommendation_Systems/security.py)):**
  - Removed hardcoded admin credentials and password `print()` debugging.
  - `@staff_required` checks `@login_required` plus `request.user.is_staff` (returning `403 Forbidden` to non-staff users).
  - Staff accounts cannot activate/deactivate/delete themselves or modify superusers.
- **CSRF & State-Changing POST Enforcement:** Account activation, deactivation, deletion, user/admin logout, onboarding updates, movie rating saves, recommendation requests, history deletions, and PDF exports require `POST` with valid Django CSRF tokens.
- **Strict User Data Isolation:** `UserGenrePreference`, `UserMovieRating`, `RecommendationHistory`, `session["last_recommendations"]`, and `export_pdf` scope every query strictly to `request.user`. Cross-user access tests verify `User B` cannot view, delete, or export `User A`'s recommendations or ratings.
- **Cookie & Header Hardening ([`settings.py`](RecommendationSystems/Recommendation_Systems/settings.py)):** `DEBUG` defaults to `False`; `ALLOWED_HOSTS` rejects wildcard `"*"` and defaults to `127.0.0.1,localhost`; sets `SESSION_COOKIE_HTTPONLY = True`, `CSRF_COOKIE_HTTPONLY = True`, `SameSite = "Lax"`, `SECURE_CONTENT_TYPE_NOSNIFF = True`, `X_FRAME_OPTIONS = "DENY"`, and env-gated HTTPS flags (`DJANGO_SECURE_SSL_REDIRECT`, `DJANGO_SECURE_COOKIES`).

---

## 2. Rate Limiting

Cache-backed sliding-window rate limiting (`is_rate_limited`, `rate_limit_response` returning HTTP `429` with `Retry-After: 60`) protects:
- `user_login` (`10 / 60s`)
- `admin_login` (`10 / 60s`)
- `register` (`10 / 300s`)
- `recommend` (`30 / 60s`)

*(Production note: configure a shared Redis backend for multi-worker Gunicorn/uWSGI deployments.)*

---

## 3. Secret Management & Secret-Redacting Logging

- **Environment-Only Credentials:** `DJANGO_SECRET_KEY` and `GOOGLE_API_KEY` / `GEMINI_API_KEY` load solely from environment variables / `.env` (excluded via `.gitignore` and `RecommendationSystems/.gitignore`; placeholders only in `.env.example`).
- **Log Redaction ([`logging_utils.py`](RecommendationSystems/recommendation/logging_utils.py)):** `SecretRedactingFilter` automatically masks `AIza...` keys, `Bearer ...` tokens, `GOOGLE_API_KEY=...`, `GEMINI_API_KEY=...`, `DJANGO_SECRET_KEY=...`, and `password=...` values across Django root logging, training CLIs, and benchmark logs before emission.
- **Cache-Key Hygiene:** `gemini_reranker.make_cache_key()` hashes prompt metadata with SHA-256 while excluding API credentials.

---

## 4. LLM Prompt-Injection & Data-Leakage Defenses

Implemented in [`gemini_reranker.py`](RecommendationSystems/recommendation/gemini_reranker.py) and [`data_loader.py`](RecommendationSystems/recommendation/data_loader.py):
- **Control-Character Stripping & Delimited Data Blocks:** `_sanitize_text()` removes control characters (`\x00-\x1f`, `\x7f`); candidate titles, genres, and user history are placed inside `<UNTRUSTED_USER_HISTORY_JSON>` and `<UNTRUSTED_CANDIDATES_JSON>` blocks with explicit system instructions treating metadata strictly as passive data.
- **Strict Structural Output Validation:** Responses must parse cleanly against `GeminiRerankOutput` and match a 1-to-1 permutation of original candidate `item_id`s—duplicate, missing, or external/invented IDs fail validation and fall back deterministically to the verified hybrid ranking.
- **Zero Future-Data Leakage:** `_validate_user_preferences_no_leakage()` raises `ValueError` if any held-out validation/test IDs or future timestamps appear in prompt context.

- **Model Artifact Integrity Verification ([`artifact_versioning.py`](RecommendationSystems/recommendation/artifact_versioning.py), [`collaborative.py`](RecommendationSystems/recommendation/collaborative.py), [`users/services.py`](RecommendationSystems/users/services.py)):** `verify_artifact_checksum()` validates filename and SHA-256 digests against `model_manifest.json` before `pickle.load()` runs for `svd_model.pkl` and `popularity_model.pkl`, rejecting tampered artifacts cleanly (`ValueError`).
- **Docker Context Exclusion ([`.dockerignore`](.dockerignore)):** Excludes `.env`, `**/.env`, `.env.*`, and `**/.env.*` recursively so local secrets are never copied into image layers (`test ! -f /app/.env && test ! -f /app/RecommendationSystems/.env` verified inside container).

---

## 5. Historical Repository Advisory

- Working tree scans detect **zero live secrets** in any tracked file (`test_gemini_reranker.py` contains only a benign mock placeholder string, and `docker-compose.yml` uses a placeholder default for `DJANGO_SECRET_KEY`).
- Scanning git commit history (`git rev-list --all`) confirms that pre-remediation commits **`91770f8`** (`Migrate google-generativeai to google-genai SDK with Pydantic schemas`) and **`df0d688`** each retain **2** exposed real Google `AIza...` API key occurrences in [`RecommendationSystems/users/views.py`](RecommendationSystems/users/views.py). Any previously exposed API keys must be revoked/rotated in Google AI Studio / Google Cloud, and repository history should be rewritten (e.g., via `git filter-repo` with explicit owner approval) before public release.

---

## 6. Automated Security Verification

Security properties are verified continuously in [`users/tests.py`](RecommendationSystems/users/tests.py), [`admins/tests.py`](RecommendationSystems/admins/tests.py), [`test_gemini_reranker.py`](RecommendationSystems/tests/test_gemini_reranker.py), and [`test_mlops_reproducibility.py`](RecommendationSystems/tests/test_mlops_reproducibility.py), covering:
- PBKDF2 hashing and server-side registration validation (including mass-assignment resistance)
- Inactive/pending account blocking and POST-only logout
- Staff-only authorization, self-modification blocks, and rejection of removed hardcoded admin credentials
- CSRF enforcement (`enforce_csrf_checks=True`) on mutations
- HTTP `429` login rate limiting
- Cross-user isolation across ratings, history, and PDF export (plus sanitized `Content-Disposition` export filenames)
- Prompt injection defense, held-out leakage rejection, `AIza`/`AQ.` secret redaction in logs, and SHA-256 artifact tamper rejection (`75 passed` in `pytest -v`)
