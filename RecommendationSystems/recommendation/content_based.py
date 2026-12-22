"""
Content-Based Recommendation Module using MovieLens 100K Genre Metadata.

Parses movie IDs, titles, release information, IMDb URLs, and all 19 binary
genre columns from ML-100K u.item, constructs multi-hot genre vectors,
computes cosine similarity, and builds personalized user preference profiles
from positive training interactions (rating >= 4).
"""

import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .config import POSITIVE_RATING_THRESHOLD, resolve_ml100k_file

ML100K_GENRES: Tuple[str, ...] = (
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
)

_YEAR_RE = re.compile(r"(19\d{2}|20\d{2})")


def _parse_release_year(release_date: str, title: str) -> Optional[int]:
    """Extract 4-digit release year from release_date (DD-Mon-YYYY) or title."""
    if release_date:
        match = _YEAR_RE.search(release_date)
        if match:
            return int(match.group(1))
    if title:
        matches = _YEAR_RE.findall(title)
        if matches:
            return int(matches[-1])
    return None


def load_genre_names(path: Optional[str] = None) -> List[str]:
    """Load the ordered 19 ML-100K genre names from u.genre (with canonical fallback)."""
    genre_path = resolve_ml100k_file("u.genre", path)
    if os.path.isfile(genre_path):
        genres_by_idx: Dict[int, str] = {}
        with open(genre_path, "r", encoding="latin-1") as f:
            for line in f:
                line = line.strip()
                if not line or "|" not in line:
                    continue
                name, idx_str = line.split("|", 1)
                try:
                    genres_by_idx[int(idx_str)] = name.strip()
                except ValueError:
                    continue
        if len(genres_by_idx) == len(ML100K_GENRES):
            return [genres_by_idx[i] for i in range(len(ML100K_GENRES))]
    return list(ML100K_GENRES)


def load_item_details(
    path: Optional[str] = None,
    genre_names: Optional[Sequence[str]] = None,
) -> Dict[int, Dict[str, Any]]:
    """Parse complete movie metadata from u.item.

    Fields per line:
    movie id | movie title | release date | video release date | IMDb URL | <19 binary genres>
    """
    item_path = resolve_ml100k_file("u.item", path)
    resolved_genres = list(genre_names) if genre_names is not None else load_genre_names(item_path)
    n_genres = len(resolved_genres)
    details: Dict[int, Dict[str, Any]] = {}

    if not os.path.isfile(item_path):
        return details

    with open(item_path, "r", encoding="latin-1") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("|")
            if len(parts) != 5 + n_genres:
                continue
            try:
                item_id = int(parts[0])
                genre_bits = [float(int(bit)) for bit in parts[5 : 5 + n_genres]]
            except ValueError:
                continue
            if any(b not in (0.0, 1.0) for b in genre_bits):
                continue

            title = parts[1].strip()
            release_date = parts[2].strip()
            video_release_date = parts[3].strip()
            imdb_url = parts[4].strip()
            active_genres = [
                resolved_genres[idx] for idx, val in enumerate(genre_bits) if val > 0.0
            ]

            details[item_id] = {
                "item_id": item_id,
                "title": title,
                "release_date": release_date,
                "release_year": _parse_release_year(release_date, title),
                "video_release_date": video_release_date,
                "imdb_url": imdb_url,
                "genres": active_genres,
                "genre_vector": np.array(genre_bits, dtype=np.float64),
            }

    return details


def load_item_catalog(
    path: Optional[str] = None,
) -> Tuple[np.ndarray, List[int], List[str], Dict[int, str]]:
    """Parse u.item into multi-hot genre vectors, sorted item IDs, genre names, and titles."""
    item_path = resolve_ml100k_file("u.item", path)
    genre_names = load_genre_names(item_path)
    n_genres = len(genre_names)

    details = load_item_details(item_path, genre_names=genre_names)
    item_ids = sorted(details.keys())
    if not item_ids:
        return np.zeros((0, n_genres), dtype=np.float64), [], genre_names, {}

    genre_matrix = np.array(
        [details[iid]["genre_vector"] for iid in item_ids], dtype=np.float64
    )
    titles = {iid: details[iid]["title"] for iid in item_ids}
    return genre_matrix, item_ids, genre_names, titles


def load_item_metadata(path: Optional[str] = None) -> Dict[int, str]:
    """Load movie genre descriptions from u.item."""
    details = load_item_details(path)
    return {
        iid: (" ".join(info["genres"]) if info["genres"] else "unknown")
        for iid, info in sorted(details.items())
    }


def compute_content_features(
    path: Optional[str] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[List[int]], Dict[int, str], List[str]]:
    """Compute multi-hot genre matrix and item-item cosine similarity matrix."""
    genre_matrix, item_ids, genre_names, titles = load_item_catalog(path)
    if not item_ids:
        return None, None, None, {}, genre_names
    sim_matrix = cosine_similarity(genre_matrix, genre_matrix)
    return genre_matrix, sim_matrix, item_ids, titles, genre_names


def compute_content_similarity(
    path: Optional[str] = None,
) -> Tuple[Optional[np.ndarray], Optional[List[int]]]:
    """Compute item-item cosine similarity matrix from 19-D multi-hot genre vectors."""
    _, sim_matrix, item_ids, _, _ = compute_content_features(path)
    return sim_matrix, item_ids


def get_content_based_recommendations(
    item_id: int,
    sim_matrix: Optional[np.ndarray],
    item_ids: Optional[Sequence[int]],
    n: int = 10,
    exclude_items: Optional[Iterable[int]] = None,
) -> List[Tuple[int, float]]:
    """Get top-N content-based recommendations for a target item ID."""
    if sim_matrix is None or not item_ids or n <= 0:
        return []

    try:
        target_id = int(item_id)
    except (TypeError, ValueError):
        return []

    id_to_idx = {int(iid): idx for idx, iid in enumerate(item_ids)}
    if target_id not in id_to_idx:
        return []

    excluded: Set[int] = {target_id}
    if exclude_items is not None:
        for ex in exclude_items:
            try:
                excluded.add(int(ex))
            except (TypeError, ValueError):
                continue

    target_idx = id_to_idx[target_id]
    row = sim_matrix[target_idx]

    candidates: List[Tuple[int, float]] = []
    seen: Set[int] = set()
    for idx, score in enumerate(row):
        cand_id = int(item_ids[idx])
        if cand_id in excluded or cand_id in seen:
            continue
        seen.add(cand_id)
        candidates.append((cand_id, float(score)))

    candidates.sort(key=lambda pair: (-pair[1], pair[0]))
    return candidates[:n]


def build_user_profile(
    user_interactions: Iterable[Tuple[int, float]],
    genre_matrix: Optional[np.ndarray],
    item_ids: Optional[Sequence[int]],
    positive_threshold: float = POSITIVE_RATING_THRESHOLD,
) -> Optional[np.ndarray]:
    """Construct an L2-normalized user genre preference vector from positive ratings (>= 4)."""
    if genre_matrix is None or not item_ids or genre_matrix.shape[0] == 0:
        return None

    id_to_idx = {int(iid): idx for idx, iid in enumerate(item_ids)}
    profile = np.zeros(genre_matrix.shape[1], dtype=np.float64)
    has_positive = False

    for raw_iid, rating in user_interactions:
        try:
            iid = int(raw_iid)
            r_val = float(rating)
        except (TypeError, ValueError):
            continue
        if iid not in id_to_idx or r_val < positive_threshold:
            continue
        weight = r_val - positive_threshold + 1.0
        profile += weight * genre_matrix[id_to_idx[iid]]
        has_positive = True

    if not has_positive:
        return None

    norm = float(np.linalg.norm(profile))
    if norm <= 0.0:
        return None
    return profile / norm


def score_user_profile(
    profile: Optional[np.ndarray],
    genre_matrix: Optional[np.ndarray],
    item_ids: Optional[Sequence[int]],
    excluded_items: Optional[Iterable[int]] = None,
    candidate_items: Optional[Iterable[int]] = None,
) -> List[Tuple[int, float]]:
    """Score candidate items by cosine similarity to a normalized genre preference vector."""
    if profile is None or genre_matrix is None or not item_ids:
        return []

    excluded_set: Set[int] = set()
    if excluded_items is not None:
        for raw_iid in excluded_items:
            try:
                excluded_set.add(int(raw_iid))
            except (TypeError, ValueError):
                continue

    allowed_items: Optional[Set[int]] = None
    if candidate_items is not None:
        allowed_items = set()
        for raw_iid in candidate_items:
            try:
                allowed_items.add(int(raw_iid))
            except (TypeError, ValueError):
                continue

    sims = cosine_similarity(profile.reshape(1, -1), genre_matrix)[0]

    scored: List[Tuple[int, float]] = []
    seen: Set[int] = set()
    for idx, score in enumerate(sims):
        cand_id = int(item_ids[idx])
        if cand_id in seen or cand_id in excluded_set:
            continue
        if allowed_items is not None and cand_id not in allowed_items:
            continue
        seen.add(cand_id)
        scored.append((cand_id, float(score)))

    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored


def get_user_content_recommendations(
    user_interactions: Iterable[Tuple[int, float]],
    genre_matrix: Optional[np.ndarray],
    item_ids: Optional[Sequence[int]],
    n: int = 10,
    positive_threshold: float = POSITIVE_RATING_THRESHOLD,
    exclude_rated: bool = True,
    candidate_items: Optional[Iterable[int]] = None,
) -> List[Tuple[int, float]]:
    """Recommend unseen items matching a user's positive genre preference profile."""
    if n <= 0 or genre_matrix is None or not item_ids:
        return []

    interactions = list(user_interactions)
    profile = build_user_profile(
        interactions,
        genre_matrix,
        item_ids,
        positive_threshold=positive_threshold,
    )
    if profile is None:
        return []

    rated_items = [raw_iid for raw_iid, _ in interactions] if exclude_rated else None
    scored = score_user_profile(
        profile,
        genre_matrix,
        item_ids,
        excluded_items=rated_items,
        candidate_items=candidate_items,
    )
    return scored[:n]


def get_item_title(item_id: int, path: Optional[str] = None) -> str:
    """Get movie title from u.item file."""
    try:
        target_id = int(item_id)
    except (TypeError, ValueError):
        return f"Movie {item_id}"

    item_path = resolve_ml100k_file("u.item", path)
    if not os.path.isfile(item_path):
        return f"Movie {target_id}"

    with open(item_path, "r", encoding="latin-1") as f:
        for line in f:
            parts = line.split("|")
            if len(parts) >= 2:
                try:
                    if int(parts[0]) == target_id:
                        return parts[1].strip()
                except ValueError:
                    continue
    return f"Movie {target_id}"


if __name__ == "__main__":
    print("Computing content-based similarity...")
    sim_matrix, item_ids = compute_content_similarity()
    if sim_matrix is not None and item_ids is not None:
        print(f"Similarity matrix shape: {sim_matrix.shape}")
        print(f"Number of items: {len(item_ids)}")
        recs = get_content_based_recommendations(1, sim_matrix, item_ids, n=5)
        print("\nContent-based recommendations for item 1:")
        for iid, score in recs:
            title = get_item_title(iid)
            print(f"  Item {iid} ({title}): similarity {score:.4f}")
