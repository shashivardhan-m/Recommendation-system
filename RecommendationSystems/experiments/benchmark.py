import json
import os
import random
import numpy as np
import pandas as pd
from collections import defaultdict
from datetime import datetime

from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split as sts
from recommendation.data_loader import load_ml100k, get_dataset_info
from recommendation.collaborative import train_svd_model, predict_rating, get_top_n_predictions
from recommendation.content_based import load_item_metadata, compute_content_similarity, get_content_based_recommendations
from recommendation.hybrid import train_hybrid_system, hybrid_recommendations
from recommendation.gemini_reranker import is_available, fallback_rerank, GeminiResponse
from recommendation.evaluator import precision_at_k, recall_at_k, ndcg_at_k, catalog_coverage, evaluate_recommendations
from recommendation.config import CONFIG, validate_config

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

import logging
logging.basicConfig(level=logging.WARNING, format='%(levelname)s: %(message)s')

DATASET_PATH = CONFIG['dataset_path']
EVAL_K = CONFIG['eval_k']
TOP_N = CONFIG['top_n']
COLD_START_THRESHOLD = CONFIG['cold_start_threshold']

print("MovieLens 100K Benchmark Suite")
print(f"Dataset: {get_dataset_info['name']} ({get_dataset_info['n_users']} users, {get_dataset_info['n_items']} items)")
print(f"K cutoff: {EVAL_K}")
print(f"Hybrid alpha: {CONFIG['hybrid_alpha']}")
print(f"Gemini available: {is_available()}")
print()
