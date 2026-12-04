"""
Content-Based Recommendation Module using Movie Metadata.

Uses movie genres and other metadata from the ML-100K u.item file
to compute content-based similarity between items.
"""

import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_item_metadata(path=None):
    """Load movie metadata from u.item file.
    
    Returns:
    --------
    dict: {item_id: genre_string}
    """
    if path is None:
        path = os.path.join(
            os.path.dirname(__file__), '..', 'ml-100k', 'u.item'
        )
    
    item_genres = {}
    try:
        with open(path, 'r', encoding='latin-1') as f:
            for line in f:
                parts = line.split('|')
                if len(parts) >= 5:
                    item_id = int(parts[0])
                    # Genres are in the last field, join them
                    genres = parts[-1].strip()
                    item_genres[item_id] = genres
    except FileNotFoundError:
        print(f"Warning: Metadata file not found at {path}")
        return {}
    
    return item_genres


def compute_content_similarity(path=None):
    """Compute content-based similarity matrix between items.
    
    Returns:
    --------
    tuple: (similarity_matrix, item_ids)
    """
    item_genres = load_item_metadata(path)
    if not item_genres:
        return None, None
    
    item_ids = sorted(item_genres.keys())
    n_items = len(item_ids)
    
    # Create genre strings for TF-IDF
    genre_strings = [item_genres[iid] for iid in item_ids]
    
    # Compute TF-IDF matrix
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(genre_strings)
    
    # Compute cosine similarity
    sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    return sim_matrix, item_ids


def get_content_based_recommendations(item_id, sim_matrix, item_ids, n=10):
    """Get content-based recommendations for a specific item.
    
    Parameters:
    -----------
    item_id : int
        Target item ID
    sim_matrix : numpy array
        Precomputed similarity matrix
    item_ids : list
        List of item IDs corresponding to matrix rows/columns
    n : int
        Number of recommendations
    
    Returns:
    --------
    list: [(item_id, similarity_score), ...] sorted by similarity
    """
    if item_id not in item_ids:
        return []
    
    idx = item_ids.index(item_id)
    # Get similarity scores for this item
    sim_scores = list(enumerate(sim_matrix[idx]))
    # Sort by similarity score (descending), excluding the item itself
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:n+1]
    
    # Return item IDs and scores
    recommendations = [(item_ids[i], score) for i, score in sim_scores]
    return recommendations


def get_item_title(item_id, path=None):
    """Get movie title from u.item file."""
    if path is None:
        path = os.path.join(
            os.path.dirname(__file__), '..', 'ml-100k', 'u.item'
        )
    
    try:
        with open(path, 'r', encoding='latin-1') as f:
            for line in f:
                parts = line.split('|')
                if len(parts) >= 2 and int(parts[0]) == item_id:
                    return parts[1]
    except FileNotFoundError:
        return f"Movie {item_id}"
    return f"Movie {item_id}"


# Example usage
if __name__ == '__main__':
    print("Computing content-based similarity...")
    sim_matrix, item_ids = compute_content_similarity()
    if sim_matrix is not None:
        print(f"Similarity matrix shape: {sim_matrix.shape}")
        print(f"Number of items: {len(item_ids)}")
        # Get recommendations for item 1
        recs = get_content_based_recommendations(1, sim_matrix, item_ids, n=5)
        print(f"
Content-based recommendations for item 1:")
        for item_id, score in recs:
            title = get_item_title(item_id)
            print(f"  Item {item_id} ({title}): similarity {score:.4f}")
