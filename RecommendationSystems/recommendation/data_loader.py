""""
Data Loader Module for MovieLens 100K Dataset

Handles loading, preprocessing, and splitting of the ML-100K dataset.
Dataset source: https://grouplens.org/datasets/movielens/
License: CC BY-SA 4.0
"""

import os
import pandas as pd
import numpy as np
from surprise import Dataset, Reader
from surprise.model_selection import cross_validate, train_test_split

# Dataset path
DATASET_PATH = "/Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/ml-100k/ml-100k/u.data"

# ML-100K dataset information
DATASET_INFO = {
    "name": "MovieLens 100K",
    "source": "https://grouplens.org/datasets/movielens/",
    "license": "CC BY-SA 4.0",
    "description": "100,000 ratings from 943 users on 1,682 movies",
    "n_users": 943,
    "n_items": 1682,
    "n_ratings": 100000,
    "rating_scale": (1, 5),
    "note": "No temporal split provided; ratings span from 1996 to 2008"
}

class ML100KLoader:
    def __init__(self, path=DATASET_PATH):
        self.path = path
        self.data = None
        self.trainset = None
        self.testset = None
        self._load_data()

    def _load_data(self):
        try:
            # u.data format: user_id item_id rating timestamp (4 columns)
            # Surprise Reader expects 3 columns: user_id, item_id, rating
            # We use usecols to take only the first 3 columns
            ratings_df = pd.read_csv(
                self.path,
                sep="\t",
                names=["user_id", "item_id", "rating"],
                usecols=[0, 1, 2]
            )
            self.data = Dataset.load_from_df(ratings_df, Reader(rating_scale=(1, 5)))
            print(f"Loaded ML-100K dataset: {self.data.n_ratings} ratings, "
                  f"{self.data.n_users} users, {self.data.n_items} items")
        except Exception as e:
            print(f"Error loading dataset: {e}")
            from surprise import Dataset as SurpriseDataset
            self.data = SurpriseDataset.load_builtin("ml-100k")
            print(f"Using built-in dataset: {self.data.n_ratings} ratings, "
                  f"{self.data.n_users} users, {self.data.n_items} items")
    
    def split_data(self, test_size=0.25, random_state=42):
        if self.data is not None:
            self.trainset, self.testset = train_test_split(
                self.data, test_size=test_size, random_state=random_state
            )
            print(f"Split data: {len(self.trainset)} training, {len(self.testset)} testing")
        else:
            print("No data loaded")
    
    def get_user_interactions(self, user_id):
        if self.data is not None:
            trainset = self.data.build_full_trainset()
            user_ratings = trainset.ur[user_id]
            return [(trainset.to_iid(iid), rating) for iid, rating in user_ratings]
        return []
    
    @property
    def n_users(self):
        return self.data.n_users if self.data else 0
    
    @property
    def n_items(self):
        return self.data.n_items if self.data else 0


def load_ml100k():
    return ML100KLoader()


def get_dataset_info():
    return DATASET_INFO.copy()
