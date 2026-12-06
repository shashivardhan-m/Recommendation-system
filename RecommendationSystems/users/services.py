"""
Lazy-loaded recommendation serving layer for Django views.

Separates Django application users (UserMovieRating / UserGenrePreference)
from MovieLens benchmark demo users (1-943), loads pretrained SVD/popularity
artifacts without import-time dataset loading, handles cold-start gracefully,
and exposes explicit fallback/status metadata.
"""

import os
import pickle
import threading
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from recommendation.artifact_versioning import write_model_manifest
from recommendation.collaborative import (
    get_top_n_predictions,
    load_svd_model,
    predict_rating,
    save_svd_model,
    train_svd_model,
)
from recommendation.config import (
    CONFIG,
    MODEL_SAVE_PATH,
    POSITIVE_RATING_THRESHOLD,
)
from recommendation.content_based import (
    build_user_profile,
    compute_content_features,
    get_user_content_recommendations,
)
from recommendation.data_loader import (
    build_safe_user_prompt_context,
    load_ml100k,
    validate_movielens_user_id,
)
from recommendation.diversity import mmr_rerank
from recommendation.gemini_reranker import (
    CandidateItem,
    build_rerank_candidates,
    is_available as is_gemini_available,
    rerank_candidates,
)
from recommendation.hybrid import hybrid_recommendations, validate_hybrid_params
from recommendation.popularity import fit_popularity_baseline, get_popularity_recommendations


class RecommendationService:
    """Thread-safe lazy singleton holding pretrained recommendation artifacts."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._initialized = False
        self.loader = None
        self.trainset = None
        self.svd = None
        self.popularity_model = None
        self.genre_matrix = None
        self.sim_matrix = None
        self.item_ids: List[int] = []
        self.item_details: Dict[int, Dict[str, Any]] = {}
        self.train_item_stats: Dict[int, Dict[str, Any]] = {}
        self.genre_names: List[str] = []
        self.known_ml_users: Set[int] = set()

    def ensure_loaded(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return

            loader = load_ml100k(verify=True)
            trainset, _, _ = loader.split_train_val_test()

            genre_matrix, sim_matrix, item_ids, _, genre_names = compute_content_features()

            svd_path = os.path.join(MODEL_SAVE_PATH, "svd_model.pkl")
            pop_path = os.path.join(MODEL_SAVE_PATH, "popularity_model.pkl")

            svd = None
            if os.path.isfile(svd_path):
                try:
                    svd, loaded_ts = load_svd_model(svd_path)
                    if loaded_ts is not None:
                        trainset = loaded_ts
                except Exception:
                    svd = None

            rebuilt_artifact = False
            if svd is None:
                svd, trainset = train_svd_model(
                    trainset=trainset,
                    n_factors=CONFIG["svd_n_factors"],
                    n_epochs=CONFIG["svd_n_epochs"],
                    lr_all=CONFIG["svd_lr_all"],
                    reg_all=CONFIG["svd_reg_all"],
                    random_state=CONFIG["svd_random_state"],
                )
                save_svd_model(svd, trainset, svd_path)
                rebuilt_artifact = True

            pop_model = None
            if os.path.isfile(pop_path):
                try:
                    with open(pop_path, "rb") as f:
                        pop_model = pickle.load(f)
                except Exception:
                    pop_model = None

            if pop_model is None:
                pop_model = fit_popularity_baseline(trainset=trainset)
                os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
                with open(pop_path, "wb") as f:
                    pickle.dump(pop_model, f, protocol=pickle.HIGHEST_PROTOCOL)
                rebuilt_artifact = True

            if rebuilt_artifact or not os.path.isfile(os.path.join(MODEL_SAVE_PATH, "model_manifest.json")):
                if os.path.isfile(svd_path) and os.path.isfile(pop_path):
                    write_model_manifest(
                        artifacts={"svd": svd_path, "popularity": pop_path},
                        hyperparameters={
                            "svd_n_factors": CONFIG["svd_n_factors"],
                            "svd_n_epochs": CONFIG["svd_n_epochs"],
                            "svd_lr_all": CONFIG["svd_lr_all"],
                            "svd_reg_all": CONFIG["svd_reg_all"],
                            "svd_random_state": CONFIG["svd_random_state"],
                        },
                        split_stats=loader.split_stats,
                        output_dir=MODEL_SAVE_PATH,
                    )

            self.loader = loader
            self.trainset = trainset
            self.svd = svd
            self.popularity_model = pop_model
            self.genre_matrix = genre_matrix
            self.sim_matrix = sim_matrix
            self.item_ids = list(item_ids or [])
            self.item_details = loader.item_details
            self.genre_names = list(genre_names or [])
            self.known_ml_users = loader.get_all_user_ids()

            # Compute per-movie count & mean rating strictly from train_df (zero val/test leakage)
            train_stats: Dict[int, Dict[str, Any]] = {}
            if loader.train_df is not None and not loader.train_df.empty:
                grouped = loader.train_df.groupby("item_id")["rating"].agg(["count", "mean"])
                for raw_iid, row in grouped.iterrows():
                    train_stats[int(raw_iid)] = {
                        "count": int(row["count"]),
                        "avg_rating": round(float(row["mean"]), 2),
                    }
            self.train_item_stats = train_stats
            self._initialized = True

    def get_onboarding_movies(self, limit: int = 12) -> List[Dict[str, Any]]:
        """Return a diverse selection of well-known ML-100K movies for onboarding."""
        self.ensure_loaded()
        ranked = self.popularity_model.get("ranked_counts", [])
        seen_primary_genres: Set[str] = set()
        selected: List[Dict[str, Any]] = []

        for iid, count in ranked[:120]:
            info = self.item_details.get(int(iid))
            if not info:
                continue
            genres = info.get("genres", [])
            primary = genres[0] if genres else "unknown"
            if primary not in seen_primary_genres or len(selected) < limit:
                if len(selected) >= limit:
                    break
                if primary not in seen_primary_genres or len(seen_primary_genres) >= 8:
                    seen_primary_genres.add(primary)
                    selected.append(
                        {
                            "item_id": int(iid),
                            "title": info["title"],
                            "release_year": info.get("release_year"),
                            "genres": genres,
                            "rating_count": int(count),
                        }
                    )
        return selected[:limit]

    def search_movies(
        self,
        query: str = "",
        genre: str = "",
        sort: str = "popular",
        page: int = 1,
        page_size: int = 24,
        user_ratings_map: Optional[Dict[int, int]] = None,
    ) -> Dict[str, Any]:
        """Search and paginate across the verified MovieLens 100K movie catalog."""
        self.ensure_loaded()
        q = (query or "").strip().lower()
        g_filter = (genre or "").strip().lower()
        ratings_map = user_ratings_map or {}

        matches: List[Dict[str, Any]] = []
        for iid in self.item_ids:
            meta = self.item_details.get(int(iid))
            if not meta:
                continue
            title = meta.get("title", f"Movie {iid}")
            genres = meta.get("genres", [])
            release_year = meta.get("release_year")

            if q:
                title_hit = q in title.lower()
                year_hit = bool(release_year and q in str(release_year))
                genre_hit = any(q in g.lower() for g in genres)
                if not (title_hit or year_hit or genre_hit):
                    continue

            if g_filter and g_filter != "all":
                if not any(g.lower() == g_filter for g in genres):
                    continue

            stats = self.train_item_stats.get(int(iid), {"count": 0, "avg_rating": None})
            matches.append(
                {
                    "item_id": int(iid),
                    "title": title,
                    "release_year": release_year,
                    "genres": genres,
                    "rating_count": stats["count"],
                    "avg_rating": stats["avg_rating"],
                    "user_rating": ratings_map.get(int(iid), ""),
                }
            )

        if sort == "rating":
            matches.sort(
                key=lambda m: (
                    -(m["avg_rating"] or 0.0),
                    -m["rating_count"],
                    m["title"],
                )
            )
        elif sort == "title":
            matches.sort(key=lambda m: (m["title"].lower(), m["item_id"]))
        elif sort == "newest":
            matches.sort(
                key=lambda m: (
                    -(m["release_year"] or 0),
                    -m["rating_count"],
                    m["title"],
                )
            )
        else:  # "popular"
            matches.sort(key=lambda m: (-m["rating_count"], -(m["avg_rating"] or 0.0), m["item_id"]))

        total = len(matches)
        page_size = max(1, min(int(page_size), 60))
        total_pages = max(1, (total + page_size - 1) // page_size)
        page = max(1, min(int(page), total_pages))
        start = (page - 1) * page_size
        end = start + page_size

        return {
            "movies": matches[start:end],
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "has_prev": page > 1,
            "has_next": page < total_pages,
            "genres": [g for g in self.genre_names if g != "unknown"],
        }

    def _build_genre_preference_vector(self, preferred_genres: Sequence[str]) -> Optional[np.ndarray]:
        """Convert explicit genre names into an L2-normalized multi-hot vector."""
        if not preferred_genres or not self.genre_names:
            return None
        genre_to_idx = {g.lower(): idx for idx, g in enumerate(self.genre_names)}
        vec = np.zeros(len(self.genre_names), dtype=np.float64)
        for g in preferred_genres:
            idx = genre_to_idx.get(str(g).strip().lower())
            if idx is not None:
                vec[idx] = 1.0
        norm = float(np.linalg.norm(vec))
        return (vec / norm) if norm > 0.0 else None

    def _score_svd_fold_in(
        self,
        user_ratings: Sequence[Tuple[int, float]],
        candidate_pool: Sequence[int],
    ) -> Dict[int, float]:
        """Infer latent user vector p_u via ridge regression on pretrained SVD item factors."""
        if not user_ratings or self.svd is None or self.trainset is None:
            return {}

        qi_rows = []
        residuals = []
        reg = 0.5
        mu = float(self.trainset.global_mean)

        for raw_iid, rating in user_ratings:
            try:
                inner_iid = self.trainset.to_inner_iid(int(raw_iid))
            except ValueError:
                continue
            qi_rows.append(self.svd.qi[inner_iid])
            residuals.append(float(rating) - mu - float(self.svd.bi[inner_iid]))

        if not qi_rows:
            return {}

        Q = np.vstack(qi_rows)
        r = np.asarray(residuals, dtype=np.float64)
        n_factors = Q.shape[1]
        p_u = np.linalg.solve(Q.T @ Q + reg * np.eye(n_factors), Q.T @ r)

        scores: Dict[int, float] = {}
        for raw_iid in candidate_pool:
            try:
                inner_iid = self.trainset.to_inner_iid(int(raw_iid))
                est = mu + float(self.svd.bi[inner_iid]) + float(self.svd.qi[inner_iid] @ p_u)
            except ValueError:
                est = mu
            scores[int(raw_iid)] = float(max(1.0, min(5.0, est)))
        return scores

    def _score_real_user_content(
        self,
        user_ratings: Sequence[Tuple[int, float]],
        preferred_genres: Sequence[str],
        candidate_pool: Sequence[int],
    ) -> Dict[int, float]:
        """Score unseen candidates using positive movie ratings or explicit genre preferences."""
        profile = None
        if user_ratings:
            profile = build_user_profile(
                user_ratings,
                self.genre_matrix,
                self.item_ids,
                positive_threshold=POSITIVE_RATING_THRESHOLD,
            )
            if profile is None:
                # If user only rated < 4 so far, combine with preferred genres if provided
                profile = self._build_genre_preference_vector(preferred_genres)
        elif preferred_genres:
            profile = self._build_genre_preference_vector(preferred_genres)

        if profile is None or self.genre_matrix is None:
            return {}

        sims = cosine_similarity(profile.reshape(1, -1), self.genre_matrix)[0]
        id_to_idx = {int(iid): idx for idx, iid in enumerate(self.item_ids)}
        return {
            int(iid): float(sims[id_to_idx[int(iid)]])
            for iid in candidate_pool
            if int(iid) in id_to_idx
        }

    @staticmethod
    def _normalize_scores(score_dict: Dict[int, float]) -> Dict[int, float]:
        if not score_dict:
            return {}
        vals = list(score_dict.values())
        min_v, max_v = min(vals), max(vals)
        if max_v == min_v:
            fill = 1.0 if max_v > 0.0 else 0.0
            return {k: fill for k in score_dict}
        span = max_v - min_v
        return {k: (v - min_v) / span for k, v in score_dict.items()}

    def _format_recommendations(
        self,
        ranked_pairs: Sequence[Tuple[int, float]],
        *,
        method: str = "hybrid",
        user_ratings: Sequence[Tuple[int, float]] = (),
        preferred_genres: Sequence[str] = (),
        collab_scores: Optional[Dict[int, float]] = None,
        content_scores: Optional[Dict[int, float]] = None,
        alpha: float = 0.75,
        mmr_lambda: float = 0.3,
        fallback_used: bool = False,
        gemini_used: bool = False,
    ) -> List[Dict[str, Any]]:
        liked_items = [
            (int(iid), float(r))
            for iid, r in user_ratings
            if float(r) >= POSITIVE_RATING_THRESHOLD
        ]
        liked_items.sort(key=lambda pair: (-pair[1], pair[0]))

        pref_genre_lower: Set[str] = {str(g).strip().lower() for g in preferred_genres if g}
        liked_details: List[Tuple[str, Set[str]]] = []
        for l_iid, _ in liked_items:
            l_meta = self.item_details.get(l_iid, {})
            l_genres = {g.lower() for g in l_meta.get("genres", []) if g != "unknown"}
            pref_genre_lower |= l_genres
            if l_meta.get("title"):
                liked_details.append((l_meta["title"], l_genres))

        results = []
        for rank, (iid, score) in enumerate(ranked_pairs, start=1):
            int_iid = int(iid)
            meta = self.item_details.get(int_iid, {})
            genres = list(meta.get("genres", []))
            stats = self.train_item_stats.get(int_iid, {"count": 0, "avg_rating": None})

            matching_genres = [g for g in genres if g.lower() in pref_genre_lower]
            item_genre_lower = {g.lower() for g in genres}
            similar_liked = [
                title
                for title, l_genres in liked_details
                if item_genre_lower & l_genres
            ][:2]

            c_val = collab_scores.get(int_iid) if collab_scores else None
            cont_val = content_scores.get(int_iid) if content_scores else None

            if (method == "popularity") or (fallback_used and c_val is None and cont_val is None and not matching_genres):
                parts = [f"Top training-split popularity rank (#{rank})"]
            elif method == "collaborative" and not fallback_used:
                parts = [f"SVD collaborative filtering prediction ({float(score):.2f}/5.0 est.)"]
            elif method == "content-based" and not fallback_used:
                parts = [f"19-genre cosine similarity ({float(score):.2f})"]
            else:
                signal_bits = []
                if c_val is not None:
                    signal_bits.append(f"SVD {float(c_val):.2f}/5.0")
                if cont_val is not None:
                    signal_bits.append(f"Content {float(cont_val):.2f}")
                if method == "mmr":
                    prefix = f"Hybrid (alpha={alpha:.2f}) + MMR diversity (lambda={mmr_lambda:.2f})"
                elif gemini_used:
                    prefix = f"Gemini reranked over Hybrid candidate pool (alpha={alpha:.2f})"
                else:
                    prefix = f"Hybrid fusion (alpha={alpha:.2f})"
                parts = [f"{prefix} [{', '.join(signal_bits)}]" if signal_bits else prefix]

            if matching_genres:
                parts.append(f"Matches preferred genres: {', '.join(matching_genres[:3])}")
            if similar_liked:
                parts.append(f"Related to your liked title(s): {', '.join(similar_liked)}")
            if stats["count"] > 0 and stats["avg_rating"] is not None:
                parts.append(f"MovieLens train: {stats['count']} ratings, avg {stats['avg_rating']:.2f}/5.0")

            results.append(
                {
                    "rank": rank,
                    "item_id": int_iid,
                    "title": meta.get("title", f"Movie {int_iid}"),
                    "release_year": meta.get("release_year"),
                    "genres": genres,
                    "score": round(float(score), 4),
                    "collab_score": round(float(c_val), 3) if c_val is not None else None,
                    "content_score": round(float(cont_val), 3) if cont_val is not None else None,
                    "train_rating_count": stats["count"],
                    "train_avg_rating": stats["avg_rating"],
                    "matching_genres": matching_genres,
                    "similar_liked_titles": similar_liked,
                    "explanation": ". ".join(parts) + ".",
                    "gemini_reranked": bool(gemini_used),
                }
            )
        return results

    def generate_real_user_recommendations(
        self,
        app_user,
        user_ratings: Sequence[Tuple[int, float]],
        preferred_genres: Sequence[str],
        method: str = "hybrid",
        top_n: int = 10,
        alpha: float = 0.75,
        mmr_lambda: float = 0.3,
    ) -> Dict[str, Any]:
        """Generate recommendations strictly for an authenticated Django web user."""
        self.ensure_loaded()
        validate_hybrid_params(alpha, "alpha")
        if not (0.0 <= float(mmr_lambda) <= 1.0):
            raise ValueError("mmr_lambda must be between 0.0 and 1.0")

        rated_set = {int(iid) for iid, _ in user_ratings}
        pool = [iid for iid in self.item_ids if iid not in rated_set]
        has_ratings = len(user_ratings) > 0
        has_genres = len(preferred_genres) > 0
        is_cold_start = (not has_ratings) and (not has_genres)

        fallback_used = False
        fallback_reason = None
        gemini_meta: Dict[str, Any] = {
            "used": False,
            "source": "none",
            "is_fallback": False,
            "error_type": None,
            "explanation": None,
        }

        def pop_pairs(limit: int) -> List[Tuple[int, float]]:
            return get_popularity_recommendations(
                self.popularity_model,
                n=limit,
                exclude_rated=False,
                candidate_items=pool,
            )

        def hybrid_pairs(limit: int) -> Tuple[List[Tuple[int, float]], Dict[int, float], Dict[int, float]]:
            collab_scores = self._score_svd_fold_in(user_ratings, pool)
            content_scores = self._score_real_user_content(user_ratings, preferred_genres, pool)

            if not collab_scores and not content_scores:
                return pop_pairs(limit), {}, {}

            c_norm = self._normalize_scores(collab_scores)
            cont_norm = self._normalize_scores(content_scores)
            combined: Dict[int, float] = {}

            if collab_scores and content_scores:
                for iid in pool:
                    combined[iid] = alpha * c_norm.get(iid, 0.0) + (1.0 - alpha) * cont_norm.get(iid, 0.0)
            elif collab_scores:
                combined = c_norm
            else:
                combined = cont_norm

            ranked = sorted(combined.items(), key=lambda p: (-p[1], p[0]))[:limit]
            return ranked, collab_scores, content_scores

        c_scores: Dict[int, float] = {}
        cont_scores: Dict[int, float] = {}
        if method == "popularity":
            selected = pop_pairs(top_n)
        elif method == "collaborative":
            c_scores = self._score_svd_fold_in(user_ratings, pool)
            if c_scores:
                selected = sorted(c_scores.items(), key=lambda p: (-p[1], p[0]))[:top_n]
            else:
                fallback_used = True
                fallback_reason = "No movie ratings recorded yet; using popularity baseline for cold-start."
                selected = pop_pairs(top_n)
        elif method == "content-based":
            cont_scores = self._score_real_user_content(user_ratings, preferred_genres, pool)
            if cont_scores:
                selected = sorted(cont_scores.items(), key=lambda p: (-p[1], p[0]))[:top_n]
            else:
                fallback_used = True
                fallback_reason = "No positive movie ratings (>= 4) or genre preferences yet; using popularity baseline."
                selected = pop_pairs(top_n)
        elif method == "hybrid":
            selected, c_scores, cont_scores = hybrid_pairs(top_n)
            if not c_scores and not cont_scores:
                fallback_used = True
                fallback_reason = "Cold-start profile: falling back to popularity baseline until you rate movies or select genres."
        elif method == "mmr":
            pool_size = max(top_n * 3, 20)
            base_pool, c_scores, cont_scores = hybrid_pairs(pool_size)
            if not c_scores and not cont_scores:
                fallback_used = True
                fallback_reason = "Cold-start profile: applying MMR diversity over popularity baseline."
            selected = mmr_rerank(
                base_pool,
                sim_matrix=self.sim_matrix,
                item_ids=self.item_ids,
                n=top_n,
                lambda_param=mmr_lambda,
                known_item_ids=self.item_ids,
            )
        elif method == "gemini":
            pool_size = max(top_n * 2, 15)
            base_pool, c_scores, cont_scores = hybrid_pairs(pool_size)
            if not c_scores and not cont_scores:
                fallback_used = True
                fallback_reason = "Cold-start profile seeded via popularity; "
            enriched = [
                CandidateItem(
                    item_id=iid,
                    title=self.item_details[iid]["title"],
                    genres=self.item_details[iid]["genres"],
                    collab_score=c_scores.get(iid),
                    content_score=cont_scores.get(iid),
                    hybrid_score=h_score,
                )
                for iid, h_score in base_pool
                if iid in self.item_details
            ]
            pos_hist = [
                {
                    "item_id": int(iid),
                    "title": self.item_details.get(int(iid), {}).get("title", f"Movie {iid}"),
                    "genres": self.item_details.get(int(iid), {}).get("genres", []),
                    "rating": float(r),
                }
                for iid, r in user_ratings
                if float(r) >= POSITIVE_RATING_THRESHOLD
            ][:10]
            user_prefs = {
                "favorite_genres": list(preferred_genres),
                "positive_history": pos_hist,
                "excluded_item_ids": sorted(rated_set),
            }
            gem_res = rerank_candidates(
                candidates=enriched,
                user_preferences=user_prefs,
            )
            score_map = {iid: h_score for iid, h_score in base_pool}
            selected = [(iid, score_map.get(iid, 0.0)) for iid in gem_res.reranked_ranking[:top_n]]
            gemini_meta = {
                "used": gem_res.success and not gem_res.is_fallback,
                "source": gem_res.source,
                "is_fallback": gem_res.is_fallback,
                "error_type": gem_res.error_type,
                "explanation": gem_res.explanation,
            }
            if gem_res.is_fallback:
                fallback_used = True
                fallback_reason = (fallback_reason or "") + (gem_res.explanation or "Gemini unavailable; returned hybrid ranking.")
        else:
            raise ValueError(f"Unsupported recommendation method: {method!r}")

        return {
            "app_user_id": app_user.id,
            "username": app_user.username,
            "mode": "real_user",
            "mode_label": f"Real User Profile ({app_user.username})",
            "method": method,
            "top_n": top_n,
            "alpha": float(alpha),
            "mmr_lambda": float(mmr_lambda),
            "is_cold_start": is_cold_start,
            "n_user_ratings": len(user_ratings),
            "preferred_genres": list(preferred_genres),
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "gemini": gemini_meta,
            "gemini_available": is_gemini_available(),
            "recommendations": self._format_recommendations(
                selected,
                method=method,
                user_ratings=user_ratings,
                preferred_genres=preferred_genres,
                collab_scores=c_scores,
                content_scores=cont_scores,
                alpha=alpha,
                mmr_lambda=mmr_lambda,
                fallback_used=fallback_used,
                gemini_used=gemini_meta["used"],
            ),
        }

    def generate_demo_user_recommendations(
        self,
        app_user,
        demo_user_id: int,
        method: str = "hybrid",
        top_n: int = 10,
        alpha: float = 0.75,
        mmr_lambda: float = 0.3,
    ) -> Dict[str, Any]:
        """Generate recommendations for a validated MovieLens benchmark user (1-943)."""
        self.ensure_loaded()
        ml_uid = validate_movielens_user_id(
            demo_user_id,
            known_users=self.known_ml_users,
            user_source="movielens",
        )
        validate_hybrid_params(alpha, "alpha")
        if not (0.0 <= float(mmr_lambda) <= 1.0):
            raise ValueError("mmr_lambda must be between 0.0 and 1.0")

        train_hist = self.loader.get_user_interactions(ml_uid, trainset=self.trainset)
        observed = {iid for iid, _ in train_hist}
        pool = [iid for iid in self.item_ids if iid not in observed]

        fallback_used = False
        fallback_reason = None
        gemini_meta: Dict[str, Any] = {
            "used": False,
            "source": "none",
            "is_fallback": False,
            "error_type": None,
            "explanation": None,
        }

        if method == "popularity":
            selected = get_popularity_recommendations(
                self.popularity_model,
                user_id=ml_uid,
                trainset=self.trainset,
                n=top_n,
                candidate_items=pool,
            )
        elif method == "collaborative":
            selected = get_top_n_predictions(
                self.svd,
                self.trainset,
                n=top_n,
                user_ids=[ml_uid],
                candidate_items=pool,
            )[ml_uid]
        elif method == "content-based":
            selected = get_user_content_recommendations(
                train_hist,
                self.genre_matrix,
                self.item_ids,
                n=top_n,
                positive_threshold=POSITIVE_RATING_THRESHOLD,
                candidate_items=pool,
            )
            if not selected:
                fallback_used = True
                fallback_reason = "Demo user has no positive training ratings (>= 4); using popularity baseline."
                selected = get_popularity_recommendations(
                    self.popularity_model, user_id=ml_uid, trainset=self.trainset, n=top_n, candidate_items=pool
                )
        elif method == "hybrid":
            selected = hybrid_recommendations(
                user_id=ml_uid,
                svd=self.svd,
                trainset=self.trainset,
                genre_matrix=self.genre_matrix,
                sim_matrix=self.sim_matrix,
                item_ids=self.item_ids,
                user_interactions=train_hist,
                popularity_model=self.popularity_model,
                positive_threshold=POSITIVE_RATING_THRESHOLD,
                alpha=alpha,
                weighting="alpha",
                candidate_items=pool,
                n=top_n,
            )
        elif method == "mmr":
            selected = hybrid_recommendations(
                user_id=ml_uid,
                svd=self.svd,
                trainset=self.trainset,
                genre_matrix=self.genre_matrix,
                sim_matrix=self.sim_matrix,
                item_ids=self.item_ids,
                user_interactions=train_hist,
                popularity_model=self.popularity_model,
                positive_threshold=POSITIVE_RATING_THRESHOLD,
                alpha=alpha,
                weighting="alpha",
                mmr_lambda=mmr_lambda,
                candidate_items=pool,
                n=top_n,
            )
        elif method == "gemini":
            hyb_pool = hybrid_recommendations(
                user_id=ml_uid,
                svd=self.svd,
                trainset=self.trainset,
                genre_matrix=self.genre_matrix,
                sim_matrix=self.sim_matrix,
                item_ids=self.item_ids,
                user_interactions=train_hist,
                popularity_model=self.popularity_model,
                positive_threshold=POSITIVE_RATING_THRESHOLD,
                alpha=alpha,
                weighting="alpha",
                candidate_items=pool,
                n=max(top_n * 2, 15),
            )
            enriched = build_rerank_candidates(
                hyb_pool,
                user_id=ml_uid,
                svd=self.svd,
                trainset=self.trainset,
                genre_matrix=self.genre_matrix,
                item_ids=self.item_ids,
                item_details=self.item_details,
                user_interactions=train_hist,
            )
            prefs = build_safe_user_prompt_context(
                user_id=ml_uid,
                train_df=self.loader.train_df,
                item_details=self.item_details,
                val_df=self.loader.val_df,
                test_df=self.loader.test_df,
            )
            held_out = set(self.loader.val_df[self.loader.val_df["user_id"] == ml_uid]["item_id"]) | set(
                self.loader.test_df[self.loader.test_df["user_id"] == ml_uid]["item_id"]
            )
            gem_res = rerank_candidates(
                candidates=enriched,
                user_preferences=prefs,
                held_out_items=held_out,
            )
            score_map = {iid: sc for iid, sc in hyb_pool}
            selected = [(iid, score_map.get(iid, 0.0)) for iid in gem_res.reranked_ranking[:top_n]]
            gemini_meta = {
                "used": gem_res.success and not gem_res.is_fallback,
                "source": gem_res.source,
                "is_fallback": gem_res.is_fallback,
                "error_type": gem_res.error_type,
                "explanation": gem_res.explanation,
            }
            if gem_res.is_fallback:
                fallback_used = True
                fallback_reason = gem_res.explanation or "Gemini unavailable; returned hybrid ranking."
        else:
            raise ValueError(f"Unsupported recommendation method: {method!r}")

        demo_c_scores: Dict[int, float] = {}
        demo_cont_scores: Dict[int, float] = {}
        if method in ("hybrid", "mmr"):
            demo_c_scores = {
                iid: predict_rating(self.svd, self.trainset, ml_uid, iid)
                for iid, _ in selected
            }
            demo_cont_scores = self._score_real_user_content(train_hist, (), [iid for iid, _ in selected])
        elif method == "collaborative":
            demo_c_scores = {int(iid): float(sc) for iid, sc in selected}
        elif method == "content-based" and not fallback_used:
            demo_cont_scores = {int(iid): float(sc) for iid, sc in selected}
        elif method == "gemini":
            demo_c_scores = {
                item.item_id: item.collab_score
                for item in enriched
                if item.collab_score is not None
            }
            demo_cont_scores = {
                item.item_id: item.content_score
                for item in enriched
                if item.content_score is not None
            }

        return {
            "app_user_id": app_user.id,
            "username": app_user.username,
            "mode": "benchmark_demo",
            "mode_label": f"Benchmark Demo Mode (MovieLens User #{ml_uid})",
            "demo_user_id": ml_uid,
            "method": method,
            "top_n": top_n,
            "alpha": float(alpha),
            "mmr_lambda": float(mmr_lambda),
            "is_cold_start": False,
            "n_user_ratings": len(train_hist),
            "preferred_genres": [],
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "gemini": gemini_meta,
            "gemini_available": is_gemini_available(),
            "recommendations": self._format_recommendations(
                selected,
                method=method,
                user_ratings=train_hist,
                preferred_genres=(),
                collab_scores=demo_c_scores,
                content_scores=demo_cont_scores,
                alpha=alpha,
                mmr_lambda=mmr_lambda,
                fallback_used=fallback_used,
                gemini_used=gemini_meta["used"],
            ),
        }


_SERVICE = RecommendationService()


def get_recommendation_service() -> RecommendationService:
    """Return the singleton lazy-loaded RecommendationService."""
    return _SERVICE
