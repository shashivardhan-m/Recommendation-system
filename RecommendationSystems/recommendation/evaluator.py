"""
Evaluation Module for Recommendation System.

Computes standard recommendation metrics: Precision@K, Recall@K, 
NDCG@K, and Catalog Coverage.
"""

import numpy as np
from typing import List, Set, Dict, Tuple


def precision_at_k(relevant: Set[int], recommended: Set[int], k: int) -> float:
    """Compute Precision@K.
    
    Parameters:
    -----------
    relevant : set
        Set of relevant (relevant-to-user) item IDs
    recommended : set
        Set of recommended item IDs
    k : int
        Cutoff position
    
    Returns:
    --------
    float: Precision@K score
    """
    recommended_k = set(list(recommended)[:k])
    if not relevant:
        return 0.0
    return len(relevant & recommended_k) / k


def recall_at_k(relevant: Set[int], recommended: Set[int], k: int) -> float:
    """Compute Recall@K.
    
    Parameters:
    -----------
    relevant : set
        Set of relevant item IDs
    recommended : set
        Set of recommended item IDs
    k : int
        Cutoff position
    
    Returns:
    --------
    float: Recall@K score
    """
    if not relevant:
        return 0.0
    recommended_k = set(list(recommended)[:k])
    return len(relevant & recommended_k) / len(relevant)


def ndcg_at_k(relevant: Set[int], ranked_list: List[int], k: int) -> float:
    """Compute NDCG@K.
    
    Parameters:
    -----------
    relevant : set
        Set of relevant item IDs
    ranked_list : list
        Ranked list of item IDs (ordered by relevance score)
    k : int
        Cutoff position
    
    Returns:
    --------
    float: NDCG@K score
    """
    if not relevant:
        return 0.0
    
    # Compute DCG@K
    dcg = 0.0
    for i, item_id in enumerate(ranked_list[:k]):
        if item_id in relevant:
            # Assume binary relevance
            dcg += 1.0 / np.log2(i + 2)
    
    # Compute IDCG@K (ideal DCG)
    ideal_ranked = sorted(relevant, reverse=True)[:k]
    idcg = 0.0
    for i, item_id in enumerate(ideal_ranked):
        idcg += 1.0 / np.log2(i + 2)
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg


def catalog_coverage(recommended_items: List[int], 
                     all_items: Set[int]) -> float:
    """Compute catalog coverage percentage.
    
    Parameters:
    -----------
    recommended_items : list
        All recommended item IDs across all users
    all_items : set
        Set of all item IDs in the catalog
    
    Returns:
    --------
    float: Catalog coverage as percentage
    """
    if not recommended_items or not all_items:
        return 0.0
    
    recommended_set = set(recommended_items)
    return len(recommended_set & all_items) / len(all_items) * 100


def evaluate_recommendations(
    user_interactions: Dict[int, Set[int]],  # user_id -> set of relevant item IDs
    recommendations: Dict[int, List[int]],  # user_id -> list of recommended item IDs
    k: int = 10,
    all_items: Set[int] = None
) -> Dict[str, float]:
    """Evaluate recommendation quality for multiple users.
    
    Parameters:
    -----------
    user_interactions : dict
        user_id -> set of item IDs the user interacted with (relevant items)
    recommendations : dict
        user_id -> list of recommended item IDs (ranked)
    k : int
        Cutoff position for Precision/Recall/NDCG
    all_items : set, optional
        Set of all item IDs in the catalog
    
    Returns:
    --------
    dict: Evaluation metrics
    """
    metrics = {
        'precision_at_k': 0.0,
        'recall_at_k': 0.0,
        'ndcg_at_k': 0.0,
        'catalog_coverage': 0.0,
        'n_users': 0,
        'n_recommendations': 0
    }
    
    precisions = []
    recalls = []
    ndcgs = []
    
    for user_id in user_interactions:
        if user_id not in recommendations:
            continue
        
        user_metrics = {
            'precision': precision_at_k(
                user_interactions[user_id],
                set(recommendations[user_id]),
                k
            ),
            'recall': recall_at_k(
                user_interactions[user_id],
                set(recommendations[user_id]),
                k
            ),
            'ndcg': ndcg_at_k(
                user_interactions[user_id],
                recommendations[user_id],
                k
            )
        }
        
        precisions.append(user_metrics['precision'])
        recalls.append(user_metrics['recall'])
        ndcgs.append(user_metrics['ndcg'])
        metrics['n_users'] += 1
    
    if precisions:
        metrics['precision_at_k'] = np.mean(precisions)
    if recalls:
        metrics['recall_at_k'] = np.mean(recalls)
    if ndcgs:
        metrics['ndcg_at_k'] = np.mean(ndcgs)
    
    if all_items:
        # Collect all recommended items across users
        all_rec_items = []
        for recs in recommendations.values():
            all_rec_items.extend(recs)
        metrics['catalog_coverage'] = catalog_coverage(all_rec_items, all_items)
    
    metrics['n_users'] = len(user_interactions)
    
    return metrics


# Example usage
if __name__ == '__main__':
    # Example evaluation
    user_interactions = {
        1: {1, 2, 3, 4, 5},  # User 1 liked items 1-5
        2: {3, 4, 5, 6, 7},  # User 2 liked items 3-7
    }
    
    recommendations = {
        1: [1, 2, 3, 5, 7],  # User 1 recommendations
        2: [3, 4, 5, 6, 8],  # User 2 recommendations
    }
    
    all_items = set(range(1, 21))  # 20 items in catalog
    
    results = evaluate_recommendations(user_interactions, recommendations, k=5, all_items=all_items)
    print("Evaluation results:")
    for metric, value in results.items():
        print(f"  {metric}: {value:.4f}")
