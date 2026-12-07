"""
Configuration Module for Hybrid Recommendation System.

Contains model parameters, portable dataset paths, license/citation metadata,
and system configuration. All values can be overridden via environment variables.
"""

import os
from typing import Any, Dict, Optional, Tuple


def _default_dataset_dir() -> str:
    """Resolve the default MovieLens 100K directory relative to this project."""
    base_ml_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'ml-100k')
    )
    nested_dir = os.path.join(base_ml_dir, 'ml-100k')
    if os.path.isfile(os.path.join(nested_dir, 'u.data')):
        return nested_dir
    return base_ml_dir


_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def resolve_ml100k_dir(path: Optional[str] = None) -> str:
    """Resolve a MovieLens 100K directory from an explicit path, file path, or config."""
    candidate = path or DATASET_PATH
    if os.path.isfile(candidate):
        return os.path.dirname(os.path.abspath(candidate))
    if os.path.isfile(os.path.join(candidate, 'u.data')):
        return os.path.abspath(candidate)
    nested = os.path.join(candidate, 'ml-100k')
    if os.path.isdir(nested) and os.path.isfile(os.path.join(nested, 'u.data')):
        return os.path.abspath(nested)
    # Handle relative paths specified from repository root (e.g. .env ML_100K_PATH=RecommendationSystems/ml-100k)
    if not os.path.isabs(candidate):
        repo_rel = os.path.abspath(os.path.join(_REPO_ROOT, candidate))
        if os.path.isfile(repo_rel):
            return os.path.dirname(repo_rel)
        if os.path.isfile(os.path.join(repo_rel, 'u.data')):
            return repo_rel
    return os.path.abspath(candidate)


def resolve_ml100k_file(filename: str, path: Optional[str] = None) -> str:
    """Resolve a specific file (e.g., u.data, u.item, u.genre) in MovieLens 100K."""
    if path is not None and os.path.isfile(path):
        if os.path.basename(path) == filename:
            return os.path.abspath(path)
        return os.path.join(os.path.dirname(os.path.abspath(path)), filename)
    return os.path.join(resolve_ml100k_dir(path), filename)


# Dataset configuration (verified against ml-100k/README)
DATASET_PATH = os.getenv('ML_100K_PATH', _default_dataset_dir())

DATASET_NAME = os.getenv('ML_DATASET_NAME', 'MovieLens 100K')
DATASET_SOURCE = os.getenv(
    'ML_DATASET_SOURCE',
    'https://grouplens.org/datasets/movielens/100k/'
)
DATASET_LICENSE = os.getenv(
    'ML_DATASET_LICENSE',
    'GroupLens Research License (University of Minnesota; research use only, no redistribution or commercial use without permission)'
)
DATASET_CITATION = (
    'F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: '
    'History and Context. ACM Transactions on Interactive Intelligent Systems '
    '(TiiS) 5, 4, Article 19 (December 2015), 19 pages. '
    'DOI=http://dx.doi.org/10.1145/2827872'
)

# Model parameters
SVD_N_FACTORS = int(os.getenv('SVD_N_FACTORS', '50'))
SVD_N_EPOCHS = int(os.getenv('SVD_N_EPOCHS', '20'))
SVD_LR_ALL = float(os.getenv('SVD_LR_ALL', '0.005'))
SVD_REG_ALL = float(os.getenv('SVD_REG_ALL', '0.02'))
SVD_RANDOM_STATE = int(os.getenv('SVD_RANDOM_STATE', '42'))

# Hybrid weighting
VALID_WEIGHTING_STRATEGIES = ('alpha', 'ce', 'wrec')
HYBRID_ALPHA = float(os.getenv('HYBRID_ALPHA', '0.5'))  # 0=content-only, 1=collab-only
HYBRID_WEIGHTING_STRATEGY = os.getenv(
    'HYBRID_WEIGHTING', 'alpha'
).strip()

# Relevance, splitting, cold-start & diversity parameters
POSITIVE_RATING_THRESHOLD = float(os.getenv('POSITIVE_RATING_THRESHOLD', '4.0'))
SPLIT_RATIOS: Tuple[float, float, float] = (0.70, 0.15, 0.15)
MIN_HISTORY_FOR_SPLIT = int(os.getenv('MIN_HISTORY_FOR_SPLIT', '5'))
COLD_START_LEVELS: Tuple[int, ...] = (0, 1, 3, 5)
MMR_LAMBDA = float(os.getenv('MMR_LAMBDA', '0.5'))

# Gemini configuration
GEMINI_MODEL = os.getenv('GEMINI_MODEL', 'gemini-3.5-flash-lite')
GEMINI_ENABLED = os.getenv('GEMINI_ENABLED', 'False').lower() in ('true', '1', 'yes')
GEMINI_API_KEY = os.getenv('GOOGLE_API_KEY') or os.getenv('GEMINI_API_KEY')
GEMINI_TIMEOUT_SECONDS = float(os.getenv('GEMINI_TIMEOUT_SECONDS', '20.0'))
GEMINI_MAX_RETRIES = int(os.getenv('GEMINI_MAX_RETRIES', '3'))
GEMINI_RETRY_BACKOFF_SECONDS = float(os.getenv('GEMINI_RETRY_BACKOFF_SECONDS', '2.0'))
GEMINI_TEMPERATURE = float(os.getenv('GEMINI_TEMPERATURE', '0.2'))
GEMINI_MAX_OUTPUT_TOKENS = int(os.getenv('GEMINI_MAX_OUTPUT_TOKENS', '512'))
GEMINI_BILLING_TIER = os.getenv('GEMINI_BILLING_TIER', 'free_tier').strip().lower()
GEMINI_RPM_LIMIT = int(os.getenv('GEMINI_RPM_LIMIT', '12'))
GEMINI_TPM_LIMIT = int(os.getenv('GEMINI_TPM_LIMIT', '200000'))

GEMINI_PRICING_SOURCE_URL = 'https://ai.google.dev/gemini-api/docs/pricing'
GEMINI_PRICING_VERIFIED_DATE = '2026-12-07'

# Verified Google AI Studio Gemini Developer API standard paid-tier rates (USD per 1M tokens)
GEMINI_MODEL_PRICING: Dict[str, Dict[str, Any]] = {
    'gemini-3.5-flash-lite': {
        'input_per_1m': 0.30,
        'output_per_1m': 2.50,
        'cached_input_per_1m': 0.03,
        'free_tier_available': True,
        'source': GEMINI_PRICING_SOURCE_URL,
        'verified_date': GEMINI_PRICING_VERIFIED_DATE,
    },
    'gemini-3.1-flash-lite': {
        'input_per_1m': 0.25,
        'output_per_1m': 1.50,
        'cached_input_per_1m': 0.025,
        'free_tier_available': True,
        'source': GEMINI_PRICING_SOURCE_URL,
        'verified_date': GEMINI_PRICING_VERIFIED_DATE,
    },
    'gemini-2.5-flash-lite': {
        'input_per_1m': 0.10,
        'output_per_1m': 0.40,
        'cached_input_per_1m': 0.01,
        'free_tier_available': True,
        'source': GEMINI_PRICING_SOURCE_URL,
        'verified_date': GEMINI_PRICING_VERIFIED_DATE,
    },
    'gemini-2.5-flash': {
        'input_per_1m': 0.30,
        'output_per_1m': 2.50,
        'cached_input_per_1m': 0.03,
        'free_tier_available': True,
        'source': GEMINI_PRICING_SOURCE_URL,
        'verified_date': GEMINI_PRICING_VERIFIED_DATE,
    },
}

_DEFAULT_PRICING = GEMINI_MODEL_PRICING.get(
    GEMINI_MODEL.replace('models/', '').strip(),
    GEMINI_MODEL_PRICING['gemini-3.5-flash-lite'],
)
GEMINI_INPUT_COST_PER_1M = float(
    os.getenv('GEMINI_INPUT_COST_PER_1M', str(_DEFAULT_PRICING['input_per_1m']))
)
GEMINI_OUTPUT_COST_PER_1M = float(
    os.getenv('GEMINI_OUTPUT_COST_PER_1M', str(_DEFAULT_PRICING['output_per_1m']))
)


def normalize_gemini_model_id(model_name: Optional[str]) -> str:
    """Normalize a Gemini model name by stripping an optional 'models/' prefix."""
    cleaned = (model_name or GEMINI_MODEL or '').strip()
    if cleaned.startswith('models/'):
        cleaned = cleaned[len('models/'):]
    return cleaned


def get_model_pricing(
    model_name: Optional[str] = None,
    billing_tier: Optional[str] = None,
) -> Dict[str, Any]:
    """Return verified model-specific token pricing and cost-basis metadata.

    Explicit ``GEMINI_INPUT_COST_PER_1M`` / ``GEMINI_OUTPUT_COST_PER_1M``
    environment overrides take precedence when configured; otherwise verified
    per-model rates from ``GEMINI_MODEL_PRICING`` are returned.
    """
    norm_model = normalize_gemini_model_id(model_name)
    tier = (billing_tier or os.getenv('GEMINI_BILLING_TIER', GEMINI_BILLING_TIER)).strip().lower()
    env_override = ('GEMINI_INPUT_COST_PER_1M' in os.environ) or ('GEMINI_OUTPUT_COST_PER_1M' in os.environ)

    matched_key = None
    if norm_model in GEMINI_MODEL_PRICING:
        matched_key = norm_model
    else:
        for known in sorted(GEMINI_MODEL_PRICING.keys(), key=len, reverse=True):
            if norm_model.startswith(known):
                matched_key = known
                break

    if env_override:
        in_rate = float(os.getenv('GEMINI_INPUT_COST_PER_1M', str(GEMINI_INPUT_COST_PER_1M)))
        out_rate = float(os.getenv('GEMINI_OUTPUT_COST_PER_1M', str(GEMINI_OUTPUT_COST_PER_1M)))
        cached_rate = round(in_rate * 0.1, 6)
        source = 'env_override'
    elif matched_key is not None:
        spec = GEMINI_MODEL_PRICING[matched_key]
        in_rate = float(spec['input_per_1m'])
        out_rate = float(spec['output_per_1m'])
        cached_rate = float(spec['cached_input_per_1m'])
        source = str(spec['source'])
    else:
        in_rate = float(GEMINI_INPUT_COST_PER_1M)
        out_rate = float(GEMINI_OUTPUT_COST_PER_1M)
        cached_rate = round(in_rate * 0.1, 6)
        source = 'fallback_default'

    return {
        'requested_model': model_name or GEMINI_MODEL,
        'normalized_model': norm_model,
        'matched_pricing_model': matched_key or 'fallback_default',
        'billing_tier': tier,
        'input_per_1m_usd': in_rate,
        'output_per_1m_usd': out_rate,
        'cached_input_per_1m_usd': cached_rate,
        'pricing_source': source,
        'pricing_verified_date': GEMINI_PRICING_VERIFIED_DATE,
    }


# Recommendation parameters
TOP_N = int(os.getenv('RECOMMENDATIONS_TOP_N', '10'))
COLD_START_THRESHOLD = int(os.getenv('COLD_START_THRESHOLD', '3'))

# Evaluation parameters
EVALUATION_K = int(os.getenv('EVAL_K', '10'))

# Model and metadata paths
MODEL_SAVE_PATH = os.path.abspath(
    os.getenv(
        'MODEL_SAVE_PATH',
        os.path.join(os.path.dirname(__file__), '..', 'models')
    )
)
GEMINI_CACHE_DIR = os.path.abspath(
    os.getenv('GEMINI_CACHE_DIR', os.path.join(MODEL_SAVE_PATH, 'gemini_cache'))
)
SPLIT_METADATA_PATH = os.path.join(MODEL_SAVE_PATH, 'ml100k_split_metadata.json')

# Ensure model directory exists
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)

# Configuration dictionary for easy access
CONFIG: Dict[str, Any] = {
    'dataset_path': DATASET_PATH,
    'dataset_name': DATASET_NAME,
    'dataset_source': DATASET_SOURCE,
    'dataset_license': DATASET_LICENSE,
    'dataset_citation': DATASET_CITATION,
    'svd_n_factors': SVD_N_FACTORS,
    'svd_n_epochs': SVD_N_EPOCHS,
    'svd_lr_all': SVD_LR_ALL,
    'svd_reg_all': SVD_REG_ALL,
    'svd_random_state': SVD_RANDOM_STATE,
    'hybrid_alpha': HYBRID_ALPHA,
    'hybrid_weighting': HYBRID_WEIGHTING_STRATEGY,
    'positive_rating_threshold': POSITIVE_RATING_THRESHOLD,
    'split_ratios': SPLIT_RATIOS,
    'min_history_for_split': MIN_HISTORY_FOR_SPLIT,
    'cold_start_levels': COLD_START_LEVELS,
    'mmr_lambda': MMR_LAMBDA,
    'gemini_model': GEMINI_MODEL,
    'gemini_enabled': GEMINI_ENABLED,
    'gemini_api_key': GEMINI_API_KEY,
    'gemini_timeout_seconds': GEMINI_TIMEOUT_SECONDS,
    'gemini_max_retries': GEMINI_MAX_RETRIES,
    'gemini_retry_backoff_seconds': GEMINI_RETRY_BACKOFF_SECONDS,
    'gemini_temperature': GEMINI_TEMPERATURE,
    'gemini_max_output_tokens': GEMINI_MAX_OUTPUT_TOKENS,
    'gemini_input_cost_per_1m': GEMINI_INPUT_COST_PER_1M,
    'gemini_output_cost_per_1m': GEMINI_OUTPUT_COST_PER_1M,
    'gemini_cache_dir': GEMINI_CACHE_DIR,
    'top_n': TOP_N,
    'cold_start_threshold': COLD_START_THRESHOLD,
    'eval_k': EVALUATION_K,
    'model_save_path': MODEL_SAVE_PATH,
    'split_metadata_path': SPLIT_METADATA_PATH,
}


def validate_config(config: Optional[Dict[str, Any]] = None) -> bool:
    """Validate configuration parameters."""
    cfg = config or CONFIG
    issues = []

    if cfg.get('svd_n_factors', 0) <= 0:
        issues.append("SVD n_factors must be positive")

    if cfg.get('svd_n_epochs', 0) <= 0:
        issues.append("SVD n_epochs must be positive")

    if cfg.get('svd_lr_all', 0) <= 0:
        issues.append("SVD lr_all must be positive")

    if cfg.get('svd_reg_all', -1) < 0:
        issues.append("SVD reg_all must be non-negative")

    alpha = cfg.get('hybrid_alpha', -1)
    if not (0.0 <= alpha <= 1.0):
        issues.append("Hybrid alpha must be between 0 and 1")

    weighting = cfg.get('hybrid_weighting', '')
    if weighting not in VALID_WEIGHTING_STRATEGIES:
        issues.append(
            f"Hybrid weighting must be one of {VALID_WEIGHTING_STRATEGIES}"
        )

    mmr_lambda = cfg.get('mmr_lambda', -1)
    if not (0.0 <= mmr_lambda <= 1.0):
        issues.append("MMR lambda must be between 0 and 1")

    if cfg.get('top_n', 0) <= 0:
        issues.append("top_n must be positive")

    if cfg.get('eval_k', 0) <= 0:
        issues.append("eval_k must be positive")

    if cfg.get('cold_start_threshold', -1) < 0:
        issues.append("cold_start_threshold must be non-negative")

    if cfg.get('gemini_enabled') and not cfg.get('gemini_api_key'):
        issues.append("Gemini enabled but no API key provided")

    if issues:
        print("Configuration issues:")
        for issue in issues:
            print(f"  - {issue}")

    return len(issues) == 0


if __name__ == '__main__':
    valid = validate_config()
    print(f"Configuration valid: {valid}")
    print(f"  SVD n_factors: {SVD_N_FACTORS}")
    print(f"  Hybrid alpha: {HYBRID_ALPHA} ({HYBRID_WEIGHTING_STRATEGY})")
    print(f"  Positive rating threshold: {POSITIVE_RATING_THRESHOLD}")
    print(f"  Gemini enabled: {GEMINI_ENABLED}")
    print(f"  Top-N: {TOP_N}")
    print(f"  Dataset: {DATASET_NAME} at {DATASET_PATH}")
