#!/usr/bin/env python3
"""Benchmark: SVD vs Gemini 2.5 Flash hybrid reranker on MovieLens 100K"""
import os, sys, json, time, urllib.request, zipfile, io
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from surprise import Dataset, SVD, model_selection
import google.generativeai as genai
from google import genai as google_genai

print("Benchmark script initialized")
#!/usr/bin/env python3
"""Benchmark: SVD vs Gemini 2.5 Flash hybrid reranker on MovieLens 100K"""
import os, sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
from surprise import Dataset, SVD, model_selection
import google.generativeai as genai
from google import genai as google_genai

print("Benchmark script initialized")
# Configuration
DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "RecommendationSystems", "ml-100k")
RESULT_PATH = "experiments/benchmark_results.png"
WARM_THRESHOLD = 50
COLD_THRESHOLD = 5
TOP_N = 5

# Download MovieLens 100K
def download_ml100k():
    if not os.path.exists(DATA_PATH):
        print("Downloading MovieLens 100K...")
        url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
        try:
            resp = urllib.request.urlopen(url)
            data = resp.read()
            z = zipfile.ZipFile(io.BytesIO(data))
            z.extractall("experiments")
            print(f"Extracted to {DATA_PATH}")
        except Exception as e:
            print(f"Download failed: {e}")
            create_synthetic_data()
    else:
        print("MovieLens 100K already downloaded.")

def create_synthetic_data():
    print("Creating synthetic data fallback...")
    from surprise import Dataset, Reader
    data = Dataset.load_builtin("ml-100k")
    return data

download_ml100k()

# Split warm and cold users
def split_warm_cold(data, warm_threshold=WARM_THRESHOLD, cold_threshold=COLD_THRESHOLD):
    from surprise import model_selection
    trainset, testset = model_selection.train_test_split(
        data, test_size=0.2, random_state=42
    )
    user_interactions = {}
    for uid, iid, r in trainset.all_ratings():
        user_interactions[uid] = user_interactions.get(uid, 0) + 1
    warm_users = [uid for uid, count in user_interactions.items() if count >= warm_threshold]
    cold_users = [uid for uid, count in user_interactions.items() if count < cold_threshold]
    print(f"Warm users: {len(warm_users)}, Cold users: {len(cold_users)}")
    return warm_users, cold_users, trainset, testset

# Train SVD
def train_svd(trainset):
    print("Training SVD model...")
    svd = SVD(n_factors=50, n_epochs=20, lr_all=0.005, reg_all=0.02, random_state=42)
    svd.fit(trainset)
    return svd

# Build TF-IDF
def build_tfidf(data):
    print("Building TF-IDF vectorizer...")
    item_data = {}
    item_file = os.path.join(DATA_PATH, "u.item")
    if os.path.exists(item_file):
        with open(item_file, "r", encoding="latin-1") as f:
            for line in f:
                parts = line.split("|")
                if len(parts) >= 5:
                    mid = parts[0]
                    genres = parts[-1].strip()
                    item_data[mid] = genres
    
    genre_corpus = []
    for uid, iid, rating, ts in data.raw_ratings:
        mid = str(iid)
        if mid in item_data:
            genre_corpus.append(item_data[mid])
        else:
            genre_corpus.append("unknown")
    
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(genre_corpus)
    return tfidf, tfidf_matrix

# Gemini reranker
def gemini_rerank(user_id, candidate_items, svd_model, tfidf_vectorizer, tfidf_matrix, top_n=TOP_N):
    try:
        item_contexts = []
        for idx, iid in enumerate(candidate_items[:20]):
            svd_pred = svd_model.predict(user_id, iid).est if iid else 0
            item_contexts.append(f"Item {iid}: SVD score={svd_pred:.2f}")
        
        prompt = f"""
        You are a recommendation system expert. Given the user's past preferences and the following candidate items with their SVD-generated relevance scores, 
        rerank the top {top_n} items that best match the user's interests and provide diversity.
        
        User ID: {user_id}
        Candidate items with SVD scores:
        {''.join(item_contexts)}
        
        Return ONLY a JSON array of the top {top_n} item IDs in order of preference, e.g., [123, 456, 789, ...].
        """
        
        model = "gemini-2.5-flash"
        interaction = client.interactions.create(
            model=model,
            input=prompt,
            response_format={
                "type": "json",
                "mime_type": "application/json",
            },
        )
        
        response_text = interaction.output_text
        reranked = json.loads(response_text)
        return reranked[:top_n]
        
    except Exception as e:
        print(f"Gemini error for user {user_id}: {e}")
        predictions = [svd_model.predict(user_id, iid) for iid in candidate_items]
        predictions.sort(key=lambda x: x.est, reverse=True)
        return [p.iid for p in predictions[:top_n]]

# Compute metrics
def compute_metrics(actual_items, recommended_items, all_item_ids):
    rec_set = set(recommended_items)
    actual_set = set(actual_items)
    precision = len(rec_set & actual_set) / TOP_N if TOP_N > 0 else 0
    
    relevance = [1 if item in actual_set else 0 for item in recommended_items]
    if len(relevance) > 0 and any(relevance):
        ideal_relevance = sorted(relevance, reverse=True)
        dcg = sum([relevance[i] / np.log2(i + 2) for i in range(len(relevance))])
        idcg = sum([ideal_relevance[i] / np.log2(i + 2) for i in range(len(ideal_relevance))])
        ndcg = dcg / idcg if idcg > 0 else 0
    else:
        ndcg = 0.0
    
    recommended_set = set(recommended_items)
    catalog_coverage = len(recommended_set) / len(all_item_ids) if len(all_item_ids) > 0 else 0
    
    return {
        "precision@5": precision,
        "ndcg@5": ndcg,
        "catalog_coverage": catalog_coverage,
    }
def main():
    pass  # Main function placeholder
if __name__ == "__main__":
    main()
