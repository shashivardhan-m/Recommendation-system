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
- **Cookie, HSTS & Header Hardening ([`settings.py`](RecommendationSystems/Recommendation_Systems/settings.py)):** `DEBUG` defaults to `False`; `ALLOWED_HOSTS` rejects wildcard `"*"` and defaults to `127.0.0.1,localhost`; sets `SESSION_COOKIE_HTTPONLY = True`, `CSRF_COOKIE_HTTPONLY = True`, `SameSite = "Lax"`, `SECURE_CONTENT_TYPE_NOSNIFF = True`, `X_FRAME_OPTIONS = "DENY"`, env-gated HTTPS flags (`DJANGO_SECURE_SSL_REDIRECT`, `DJANGO_SECURE_COOKIES`), env-gated HSTS (`DJANGO_SECURE_HSTS_SECONDS`, `DJANGO_SECURE_HSTS_INCLUDE_SUBDOMAINS`, `DJANGO_SECURE_HSTS_PRELOAD`), and proxy TLS header support (`DJANGO_TRUST_X_FORWARDED_PROTO`).
- **Production WSGI Container ([`Dockerfile`](Dockerfile), [`wsgi.py`](RecommendationSystems/Recommendation_Systems/wsgi.py)):** Runs as non-root `appuser` serving `Recommendation_Systems.wsgi:application` through `gunicorn` (`25.3.0`, 2 workers / 4 threads) after `collectstatic`, replacing Django's development `runserver`.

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

- **Environment-Only Credentials & Git Exclusions:** `DJANGO_SECRET_KEY` and `GOOGLE_API_KEY` / `GEMINI_API_KEY` load solely from environment variables / `.env` (excluded via [`.gitignore`](.gitignore) alongside `.env.*`, `local_settings.py`, `*.pem`, `*.key`, `secrets.*`, `*.sqlite3`, `*.db`, `*.log`, and `*.pkl`; placeholders only in [`.env.example`](.env.example)).
- **CI Automated Secret Scanning ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):** Dedicated `secret-scan` job enforces zero tracked `.env*` files, scans tracked text files for API/token/private-key patterns, and runs `gitleaks/gitleaks-action@v2` on incoming commits.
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

## 5. Historical Repository Advisory & Safe `git-filter-repo` Procedure

- **Working Tree & Full History Scan (`git rev-list --all`):** Following owner-authorized history cleanup via `git-filter-repo --replace-text`, direct inspection across the working tree, `HEAD`, and all commits in Git history (`55810d9..HEAD`) detected **zero real secrets** (`test_gemini_reranker.py` contains only a benign synthetic `'NotARealSecret'` test string, `.env` is strictly excluded via `.gitignore` / `.dockerignore`, and GitHub Actions `secret-scan` passes).
- **Pre-Scrub Historical Exposure (`91770f8` / `df0d688`) — Scrubbed & Confirmed Deleted (`2026-12-07`):** Prior to history rewriting, pre-remediation commit `91770f8` introduced 2 occurrences of an `AIza...` Google API key literal into [`RecommendationSystems/users/views.py`](RecommendationSystems/users/views.py) (inherited in `df0d688` and deleted from `HEAD` in `7611c4e`). Those literals were replaced (`REDACTED_REVOKED_GOOGLE_API_KEY`) across the entire rewritten Git history via `git-filter-repo` and force-pushed cleanly (`0` secret hits remain in `git rev-list --all`), and **the repository owner confirmed deletion of the exposed key on `2026-12-07`**.
- **Owner Action — Credential Revocation First:** Immediately revoke/delete all previously exposed Google API keys in Google AI Studio / Google Cloud Console (`APIs & Services -> Credentials`).
- **Safe `git-filter-repo` Cleanup Procedure (Run ONLY With Explicit Owner Approval):**
  1. Create a fresh mirror clone and backup before any rewrite:
     ```bash
     git clone --mirror https://github.com/shashivardhan-m/Recommendation-system.git recsys-mirror.git
     cd recsys-mirror.git
     ```
  2. Install `git-filter-repo` (`pip install git-filter-repo`) and prepare a temporary `expressions.txt` file containing `literal:<EXPOSED_KEY>==>REDACTED_REVOKED_KEY` (never commit `expressions.txt` and delete it immediately after).
  3. Rewrite history safely:
     ```bash
     git filter-repo --replace-text expressions.txt --force
     ```
  4. Verify zero historical occurrences remain:
     ```bash
     git log --all -p -S "<PREFIX_OR_MATCH>"
     ```
  5. Coordinate with all collaborators, then push only with explicit owner approval (`git push --force --all && git push --force --tags`) and purge any cached PR/fork references via GitHub Support if needed.

---

## 6. Dependency Audit (`pip-audit`) & Automated Verification

- **Dependency Vulnerability Remediation (`pip-audit`):**
  - Auditing legacy pinned `requirements-lock.txt` (`django==6.0.3`, `python-dotenv==1.1.0`) in an isolated Python venv flagged **`37` vulnerability entries across `2` packages**: **`django==6.0.3`** (`18` distinct `PYSEC-2026-*` advisories, fixed in `>=6.0.8`) and **`python-dotenv==1.1.0`** (`PYSEC-2026-2270` cross-device symlink overwrite, fixed in `>=1.2.2`).
  - Upgraded minimum bounds in [`requirements.txt`](requirements.txt) (`Django>=6.0.8,<6.1`, `gunicorn>=23.0.0,<26.0.0`, `python-dotenv>=1.2.2,<2.0.0`) and refreshed [`requirements-lock.txt`](requirements-lock.txt) (`Django==6.0.11`, `python-dotenv==1.2.4`, `gunicorn==25.3.0`). Re-running `pip-audit -r requirements-lock.txt` returned **`No known vulnerabilities found`** (`exit 0`) on `2026-12-07`.
  - **Temporary Transitive Waiver (`2026-12-22`):** Upstream advisory `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`, Moderate) affecting transitive `pillow <= 13.0.0` (`PIL.ImageMath`) was published on `2026-12-22` before a patched Pillow version (`> 13.0.0`) existed on PyPI. Because the codebase has zero `PIL` / `ImageMath` imports, CI temporarily scopes `--ignore-vuln CVE-2026-137940` in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) until a patched release is published.
- **Automated Security & Deployment Verification:**
  - `pytest --cov` (verified `2026-12-07` in isolated Python `3.12.9` venv): **`78 passed, 1 warning`** (`0` failed, `0` skipped; **`79%` statement coverage = `2,852 / 3,597` statements**) covering PBKDF2 auth, pending-user blocks, staff-only authorization, self-protection, CSRF enforcement, HTTP `429` rate limiting, cross-user isolation + sanitized PDF export filenames, prompt-injection defense, leakage blocks, `AIza`/`AQ.` log redaction, and SHA-256 artifact tamper rejection.
  - `python -m compileall -q RecommendationSystems`, `ruff check .` (`0` errors), `pip check`, `pip-audit -r requirements-lock.txt` (`0` CVEs), `manage.py check` (`0` issues), `manage.py check --deploy` (`4` default dev-HTTP warnings `W004, W008, W012, W016`; `2` optional HSTS flags `W005, W021` when `DJANGO_SECRET_KEY`, `DJANGO_SECURE_SSL_REDIRECT=True`, `DJANGO_SECURE_COOKIES=True`, and `DJANGO_SECURE_HSTS_SECONDS=31536000` are enabled).
  - Gunicorn Docker container (`python:3.12-slim`, non-root `appuser`): `pip check` clean, `collectstatic` + `migrate` + `train_models.py` clean, `/app/.env` absent, auth + recommendations + deterministic Gemini fallback verified in-container, and HTTP `200` served via `gunicorn 25.3.0`.
