"""
Pytest configuration and Django test database bootstrap.

Ensures `pytest` executes all recommendation unit/integration tests AND all
Django security/end-to-end tests whether or not `pytest-django` is installed,
while isolating generated model artifacts and requiring zero live API keys.
"""

import atexit
import importlib.util
import os
import shutil
import sys
import tempfile
import pytest

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

_TEST_MODEL_DIR = tempfile.mkdtemp(prefix="recsys_pytest_models_")
atexit.register(shutil.rmtree, _TEST_MODEL_DIR, True)

os.environ.setdefault("MODEL_SAVE_PATH", _TEST_MODEL_DIR)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "Recommendation_Systems.settings")
os.environ.setdefault("DJANGO_SECRET_KEY", "ci-test-ephemeral-secret-key-not-for-prod")
os.environ.setdefault("GEMINI_ENABLED", "False")

_HAS_PYTEST_DJANGO = importlib.util.find_spec("pytest_django") is not None

if not _HAS_PYTEST_DJANGO:
    import django
    from django.test.utils import (
        setup_databases,
        setup_test_environment,
        teardown_databases,
        teardown_test_environment,
    )

    django.setup()

    @pytest.fixture(scope="session", autouse=True)
    def _django_test_db_fallback():
        setup_test_environment()
        old_config = setup_databases(verbosity=0, interactive=False)
        try:
            yield
        finally:
            teardown_databases(old_config, verbosity=0)
            teardown_test_environment()
