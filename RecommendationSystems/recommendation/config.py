"""
Configuration Module for Hybrid Recommendation System.

Contains model parameters, dataset paths, and system configuration.
All values can be overridden via environment variables or command-line arguments.
"""

import os
from typing import Dict, Any, Optional

# Dataset configuration
DATASET_PATH = os.getenv(
    'ML_100K_PATH', 
    os.path.join(os.path.dirname(__file__), '..', 'ml-100k')
)

DATASET_NAME = os.getenv('ML_DATASET_NAME', 'MovieLens 100K')
DATASET_SOURCE = os.getenv(
    'ML_DATASET_SOURCE', 
    'https://grouplens.org/datasets/movielens/'
)
DATASET_LICENSE = os.getenv('ML_DATASET_LICENSE', 'CC BY-SA 4.0')

# Model parameters
SVD_N_FACTORS = int(os.getenv('SVD_N_FACTORS', '50'))
SVD_N_EPOCHS = int(os.getenv('SVD_N_EPOCHS', '20'))
SVD_LR_ALL = float(os.getenv('SVD_LR_ALL', '0.005'))
SVD_REG_ALL = float(os.getenv('SVD_REG_ALL', '0.02'))

# Hybrid weighting
HYBRID_ALPHA = float(os.getenv('HYBRID_ALPHA', '0.5'))  # 0=content-only, 1=collab-only
HYBRID_WEIGHTING_STRATEGY = os.getenv(
    'HYBRID_WEIGHTING', 'alpha'
)  # alpha, ce, wrec

# Gemini configuration
GEMINI_MODEL = os.getenv('GEMINI_MODEL', 'gemini-2.5-flash')
GEMINI_ENABLED = os.getenv('GEMINI_ENABLED', 'False').lower() in ('true', '1', 'yes')
GEMINI_API_KEY = os.getenv('GOOGLE_API_KEY')

# Recommendation parameters
TOP_N = int(os.getenv('RECOMMENDATIONS_TOP_N', '10'))
COLD_START_THRESHOLD = int(os.getenv('COLD_START_THRESHOLD', '3'))  # interactions for "warm" user

# Evaluation parameters
EVALUATION_K = int(os.getenv('EVAL_K', '10'))

# Model paths
MODEL_SAVE_PATH = os.getenv(
    'MODEL_SAVE_PATH', 
    os.path.join(os.path.dirname(__file__), '..', 'models')
)

# Ensure model directory exists
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)

# Configuration dictionary for easy access
CONFIG = {
    'dataset_path': DATASET_PATH,
    'dataset_name': DATASET_NAME,
    'dataset_source': DATASET_SOURCE,
    'dataset_license': DATASET_LICENSE,
    'svd_n_factors': SVD_N_FACTORS,
    'svd_n_epochs': SVD_N_EPOCHS,
    'svd_lr_all': SVD_LR_ALL,
    'svd_reg_all': SVD_REG_ALL,
    'hybrid_alpha': HYBRID_ALPHA,
    'hybrid_weighting': HYBRID_WEIGHTING_STRATEGY,
    'gemini_model': GEMINI_MODEL,
    'gemini_enabled': GEMINI_ENABLED,
    'gemini_api_key': GEMINI_API_KEY,
    'top_n': TOP_N,
    'cold_start_threshold': COLD_START_THRESHOLD,
    'eval_k': EVALUATION_K,
    'model_save_path': MODEL_SAVE_PATH,
}

# Validate configuration
def validate_config():
    """Validate configuration parameters."""
    issues = []
    
    if SVD_N_FACTORS <= 0:
        issues.append("SVD n_factors must be positive")
    
    if not 0 <= HYBRID_ALPHA <= 1:
        issues.append("Hybrid alpha must be between 0 and 1")
    
    if not GEMINI_ENABLED and GEMINI_API_KEY:
        issues.append("Gemini enabled but no API key provided")
    
    if issues:
        print("Configuration issues:")
        for issue in issues:
            print(f"  - {issue}")
    
    return len(issues) == 0

# Default config validation
if __name__ == '__main__':
    valid = validate_config()
    print(f"Configuration valid: {valid}")
    print(f"  SVD n_factors: {SVD_N_FACTORS}")
    print(f"  Hybrid alpha: {HYBRID_ALPHA}")
    print(f"  Gemini enabled: {GEMINI_ENABLED}")
    print(f"  Top-N: {TOP_N}")
    print(f"  Dataset: {DATASET_NAME} from {DATASET_SOURCE}")
