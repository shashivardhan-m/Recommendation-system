"""Hybrid Recommendation Module combining collaborative and content-based signals.

Implements weighted hybrid ranking with configurable parameters.
"""

import numpy as np
import pandas as pd
from .collaborative import get_top_n_predictions, predict_rating
from .content_based import get_content_based_recommendations, load_item_metadata, compute_content_similarity


def hybrid_recommendations(user_id, item_id, sim_matrix=None, 
                          weighting=' weighted_alpha',
                          alpha=0.5, n=10):
    """Generate hybrid recommendations combining collaborative and content-based signals.
    
    Parameters:
    -----------
    user_id : int
        User ID
    item_id : int
        Target item ID (for content-based) or None for pure collaborative
    sim_matrix : numpy array, optional
        Precomputed content-based similarity matrix
    weighting : str
        Hybrid weighting strategy:
        - 'alpha': Weighted average with parameter alpha
        - 'ce': Clever move (prediction + similarity)
        - 'wrec': Weighted reciprocal
    alpha : float
        Weight for collaborative signal (0=content-only, 1=collaborative-only, default: 0.5)
    n : int
        Number of recommendations
    
    Returns:
    --------
    list: [(item_id, hybrid_score), ...] sorted by hybrid score
    """
    # Get collaborative predictions
    collab_scores = {}
    try:
        top_collab = get_top_n_predictions(
            None, None, n=n*2, user_ids=[user_id]
        )
        if user_id in collab_scores:
            for item_id_, score in collab_scores[user_id]:
                collab_scores[item_id_] = score
    except Exception as e:
        print(f"Collaborative filtering error: {e}")
    
    # Get content-based scores
    content_scores = {}
    try:
        if sim_matrix is not None and item_id is not None:
            # For a target item, get similar items' content scores
            # This is a simplified approach
            content_scores = {}  # Placeholder
    except Exception as e:
        print(f"Content-based error: {e}")
    
    # Combine scores using specified weighting strategy
    all_items = set(list(collab_scores.keys()) + list(content_scores.keys()))
    
    hybrid_scores = {}
    for item in all_items:
        c_score = collab_scores.get(item, 0)
        cont_score = content_scores.get(item, 0)
        
        if weighting == 'alpha':
            # Weighted average: alpha * collaborative + (1-alpha) * content
            hybrid_scores[item] = alpha * c_score + (1 - alpha) * cont_score
        elif weighting == 'ce':
            # Clever move: prediction + similarity-weighted
            hybrid_scores[item] = c_score + cont_score
        elif weighting == 'wrec':
            # Weighted reciprocal: 1/(alpha/c + (1-alpha)/cont)
            if c_score > 0 and cont_score > 0:
                hybrid_scores[item] = 1 / (alpha / c_score + (1 - alpha) / cont_score)
            elif c_score > 0:
                hybrid_scores[item] = c_score
            elif cont_score > 0:
                hybrid_scores[item] = cont_score
    
    # Sort by hybrid score and return top n
    sorted_items = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_items[:n]


def train_hybrid_system(alpha=0.5, n_factors=50, n_epochs=20, **kwargs):
    """Train hybrid system components.
    
    Parameters:
    -----------
    alpha : float
        Collaborative weight (0-1)
    n_factors : int
        SVD n_factors
    n_epochs : int
        SVD n_epochs
    **kwargs : additional arguments
    
    Returns:
    --------
    dict: Trained hybrid system components
    """
    # Train SVD model
    from .collaborative import train_svd_model, get_top_n_predictions
    svd, trainset = train_svd_model(n_factors=n_factors, n_epochs=n_epochs)
    
    # Compute content-based similarity
    from .content_based import compute_content_similarity
    sim_matrix, item_ids = compute_content_similarity()
    
    return {
        'svd': svd,
        'trainset': trainset,
        'sim_matrix': sim_matrix,
        'item_ids': item_ids,
        'alpha': alpha
    }


# Example usage
if __name__ == '__main__':
    print("Training hybrid system with alpha=0.5...")
    hybrid_system = train_hybrid_system(alpha=0.5)
    
    print("
Generating hybrid recommendations...")
    recs = hybrid_recommendations(
        user_id=1, 
        item_id=None, 
        sim_matrix=hybrid_system['sim_matrix'],
        alpha=hybrid_system['alpha'],
        n=5
    )
    
    print(f"Top-5 hybrid recommendations for user 1:")
    for item_id, score in recs[:5]:
        print(f"  Item {item_id}: hybrid score {score:.4f}")
