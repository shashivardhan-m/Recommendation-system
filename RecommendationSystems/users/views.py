"""
Django views for the Hybrid Movie Recommendation System.

Provides request handling for:
- User registration and authentication
- Recommendation generation (popularity, collaborative, content-based, hybrid)
- Gemini reranking (optional layer)
- PDF export of recommendations

Keep views focused on request/response flow; business logic in separate modules.
"""

import json
import logging
from typing import Dict, List, Any, Optional

from django.shortcuts import render, redirect
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse, HttpResponse
from django.views.decorators.csrf import csrf_protect
from django.contrib.auth import authenticate, login, logout
from django.core.exceptions import ValidationError

from .forms import UserRegistrationForm
from .models import UserRegistrationModel

# Import recommendation modules
from recommendation.data_loader import load_ml100k, get_dataset_info
from recommendation.collaborative import train_svd_model, predict_rating, get_top_n_predictions
from recommendation.content_based import load_item_metadata, compute_content_similarity, get_content_based_recommendations, get_item_title
from recommendation.hybrid import hybrid_recommendations, train_hybrid_system
from recommendation.gemini_reranker import (
    is_available, rerank_candidates, fallback_rerank, GeminiResponse
)
from recommendation.evaluator import evaluate_recommendations
from recommendation.config import CONFIG, validate_config

logger = logging.getLogger(__name__)


# Initialize dataset loader on import
dataset_loader = load_ml100k()
dataset_info = get_dataset_info()

# Validate configuration
config_valid = validate_config()


def home(request):
    """Home page showing system info and login link."""
    return render(request, 'users/home.html', {
        'dataset_info': dataset_info,
        'config_valid': config_valid,
        'gemini_available': is_gemini_available(),
    })


def register(request):
    """User registration view with password hashing."""
    if request.method == 'POST':
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            user = form.save(commit=False)
            # Password is already hashed by the form's save method
            user.status = "waiting"
            user.save()
            messages.success(request, 'Registration successful! Please log in.')
            return redirect('users:login')
        else:
            messages.error(request, 'Please correct the errors below.')
    else:
        form = UserRegistrationForm()
    
    return render(request, 'users/register.html', {'form': form})


def user_login(request):
    """User login view using Django's authentication system."""
    if request.method == 'POST':
        username = request.POST.get('loginid')
        password = request.POST.get('password')
        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            messages.success(request, f'Welcome back, {user.name}!')
            return redirect('users:home')
        else:
            messages.error(request, 'Invalid login ID or password.')
    
    return render(request, 'users/login.html')


def user_logout(request):
    """User logout view."""
    logout(request)
    messages.success(request, 'You have been successfully logged out.')
    return redirect('users:home')


def is_gemini_available() -> bool:
    """Check if Gemini API is available for reranking."""
    from recommendation.gemini_reranker import is_available
    return is_available()


def get_recommendations(
    request, 
    user_id: int, 
    method: str = 'hybrid',
    use_gemini: bool = None
) -> Dict[str, Any]:
    """Generate recommendations for a user.
    
    Parameters:
    -----------
    request : HttpRequest
        Django request object
    user_id : int
        User ID
    method : str
        Recommendation method:
        - 'popularity': Popularity-based
        - 'collaborative': SVD collaborative filtering
        - 'content-based': Content-based using movie metadata
        - 'hybrid': Hybrid collaborative + content-based
    use_gemini : bool, optional
        Whether to use Gemini reranking (auto-detect if None)
    
    Returns:
    --------
    dict: Recommendation results
    """
    # Get user's rated items
    user_interactions = dataset_loader.get_user_interactions(user_id)
    relevant_items = set(user_interactions) if user_interactions else set()
    
    # Determine if Gemini should be used
    if use_gemini is None:
        use_gemini = is_gemini_available() and CONFIG['gemini_enabled']
    
    # Generate base recommendations based on method
    if method == 'popularity':
        # Popularity-based: items with highest global ratings
        from surprise import Dataset, Reader
        data = load_ml100k().data
        trainset = data.build_full_trainset()
        # Get item popularity (rating count)
        item_rating_counts = {}
        for uid, iid, rating, _ in data.raw_ratings:
            item_rating_counts[iid] = item_rating_counts.get(iid, 0) + 1
        # Sort by count and return top N
        sorted_items = sorted(item_rating_counts.items(), key=lambda x: x[1], reverse=True)
        recommendations = [item_id for item_id, _ in sorted_items[:CONFIG['top_n']]]
        
    elif method == 'collaborative':
        # SVD collaborative filtering
        try:
            svd, trainset = train_svd_model(
                n_factors=CONFIG['svd_n_factors'],
                n_epochs=CONFIG['svd_n_epochs'],
            )
            top_preds = get_top_n_predictions(svd, trainset, n=CONFIG['top_n']*2, user_ids=[user_id])
            recommendations = [item_id for item_id, _ in top_preds.get(user_id, [])[:CONFIG['top_n']]]
        except Exception as e:
            logger.error(f"Collaborative filtering error: {e}")
            recommendations = []
    
    elif method == 'content-based':
        # Content-based using movie metadata
        try:
            sim_matrix, item_ids = compute_content_similarity()
            # For simplicity, get recommendations based on user's liked items
            liked_items = relevant_items if relevant_items else [1, 2, 3]
            all_recs = []
            for liked_item in liked_items[:3]:
                item_recs = get_content_based_recommendations(liked_item, sim_matrix, item_ids, n=3)
                for item_id, score in item_recs:
                    if item_id not in [r for r in recommendations]:
                        recommendations.append(item_id)
            # Limit to top N
            recommendations = recommendations[:CONFIG['top_n']] if 'recommendations' in dir() else []
        except Exception as e:
            logger.error(f"Content-based error: {e}")
            recommendations = []
    
    elif method == 'hybrid':
        # Hybrid collaborative + content-based
        try:
            hybrid_system = train_hybrid_system(
                alpha=CONFIG['hybrid_alpha'],
                n_factors=CONFIG['svd_n_factors'],
                n_epochs=CONFIG['svd_n_epochs'],
            )
            recs = hybrid_recommendations(
                user_id=user_id,
                sim_matrix=hybrid_system['sim_matrix'],
                alpha=CONFIG['hybrid_alpha'],
                n=CONFIG['top_n'],
            )
            recommendations = [item_id for item_id, _ in recs]
        except Exception as e:
            logger.error(f"Hybrid filtering error: {e}")
            # Fallback to collaborative
            try:
                svd, trainset = train_svd_model(
                    n_factors=CONFIG['svd_n_factors'],
                    n_epochs=CONFIG['svd_n_epochs'],
                )
                top_preds = get_top_n_predictions(svd, None, n=CONFIG['top_n'], user_ids=[user_id])
                recommendations = [item_id for item_id, _ in top_preds.get(user_id, [])[:CONFIG['top_n']]]
            except Exception as e2:
                logger.error(f"Fallback collaborative error: {e2}")
                recommendations = []
    
    # Gemini reranking (optional layer)
    if use_gemini and recommendations and GEMINI_AVAILABLE:
        try:
            # Get original scores for candidates (use 1.0 as default since we only have item IDs)
            candidate_scores = [1.0] * len(recommendations)
            candidate_ids = recommendations[:]
            
            # Get known item IDs from dataset
            known_ids = list(range(1, 1683))  # ML-100K has 1682 items
            
            reresult = rerank_candidates(
                candidate_ids=candidate_ids,
                scores=candidate_scores,
                known_item_ids=known_ids,
            )
            
            if reresult.success:
                recommendations = reresult.reranked_ranking[:CONFIG['top_n']]
            else:
                # Fallback to original
                recommendations = candidate_ids[:CONFIG['top_n']]
        except Exception as e:
            logger.error(f"Gemini reranking error: {e}")
            # Fallback to original rankings
            recommendations = candidate_ids[:CONFIG['top_n']]
    
    return {
        'user_id': user_id,
        'recommendations': recommendations,
        'method': method,
        'gemini_used': use_gemini and GEMINI_AVAILABLE,
        'relevant_items': list(relevant_items),
        'dataset_info': dataset_info,
        'config_valid': config_valid,
    }


@login_required
def recommend(request):
    """Django view for generating recommendations."""
    if request.method == 'POST':
        user_id = request.user.id
        method = request.POST.get('method', 'hybrid')
        use_gemini = request.POST.get('use_gemini') == 'on'
        
        result = get_recommendations(request, user_id, method, use_gemini)
        
        return render(request, 'users/results.html', {
            'result': result,
            'methods': ['popularity', 'collaborative', 'content-based', 'hybrid'],
            'gemini_available': is_gemini_available(),
        })
    
    # GET request: show recommendation form
    return render(request, 'users/recommend_form.html', {
        'methods': ['popularity', 'collaborative', 'content-based', 'hybrid'],
        'gemini_available': is_gemini_available(),
        'current_method': request.GET.get('method', 'hybrid'),
    })


@login_required
def export_pdf(request):
    """PDF export of recommendations."""
    if request.method == 'POST':
        user_id = request.user.id
        method = request.POST.get('method', 'hybrid')
        
        result = get_recommendations(request, user_id, method)
        
        # Simple PDF text generation
        lines = [
            f"Movie Recommendation System Report",
            f"User: {request.user.name}",
            f"Method: {result['method']}",
            f"Gemini reranking: {'Yes' if result['gemini_used'] else 'No'}",
            "",
            "Top Recommendations:",
        ]
        
        for i, item_id in enumerate(result['recommendations'][:10], 1):
            title = get_item_title(item_id) if 'get_item_title' in dir() else f"Movie {item_id}"
            lines.append(f"{i}. Item {item_id}: {title}")
        
        lines.append("")
        lines.append(f"Relevant items: {', '.join(map(str, result['relevant_items'][:5]))}")
        lines.append(
            f"Dataset: {CONFIG['dataset_name']} ({CONFIG['dataset_license']})"
        )
        
        response = HttpResponse(content_type='text/plain')
        response['Content-Disposition'] = f'attachment; filename="recommendations_{user_id}.txt"'
        response.content = '\n'.join(lines)
        return response
    
    return redirect('users:recommend')


# Module-level helpers
def get_item_title(item_id: int) -> str:
    """Get movie title from u.item file."""
    from recommendation.content_based import get_item_title as _get_title
    return _get_title(item_id)


# Module-level dataset info
def get_dataset_info() -> dict:
    """Get dataset metadata."""
    from recommendation.data_loader import get_dataset_info as _get_info
    return _get_info()


# Module-level config validation
def is_config_valid() -> bool:
    """Check if configuration is valid."""
    return config_valid
