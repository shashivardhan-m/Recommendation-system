"""Django views for user registration, authentication, onboarding, recommendations, and PDF export."""

from io import BytesIO
import logging
import re

from django.contrib import messages
from django.contrib.auth import authenticate, get_user_model, login, logout
from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.http import HttpResponse
from django.shortcuts import redirect, render
from django.template.loader import render_to_string
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.http import require_POST
from urllib.parse import urlencode
from xhtml2pdf import pisa

from Recommendation_Systems.security import is_rate_limited, rate_limit_response
from recommendation.gemini_reranker import is_available as is_gemini_available
from .forms import (
    GenrePreferenceForm,
    RecommendationRequestForm,
    UserLoginForm,
    UserRegistrationForm,
)
from .models import (
    RecommendationHistory,
    UserGenrePreference,
    UserMovieRating,
    UserRegistrationModel,
)
from .services import get_recommendation_service

logger = logging.getLogger(__name__)
User = get_user_model()


def register(request):
    """Register a new user account pending administrator activation."""
    if request.method == "POST":
        if is_rate_limited(request, "register"):
            return rate_limit_response("Too many registration attempts. Please try again later.")
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            with transaction.atomic():
                user = User.objects.create_user(
                    username=form.cleaned_data["loginid"],
                    email=form.cleaned_data["email"],
                    password=form.cleaned_data["password"],
                    first_name=form.cleaned_data["name"],
                    is_active=False,
                    is_staff=False,
                )
                UserRegistrationModel.objects.create(
                    user=user,
                    name=form.cleaned_data["name"],
                    loginid=form.cleaned_data["loginid"],
                    email=form.cleaned_data["email"],
                    status="waiting",
                )
            messages.success(
                request,
                "Registration successful! Your account is pending administrator approval.",
            )
            return redirect("UserLogin")
        messages.error(request, "Please correct the highlighted errors.")
    else:
        form = UserRegistrationForm()

    return render(request, "UserRegistration.html", {"form": form})


def user_login(request):
    """Authenticate an active user via Django's built-in authentication backend."""
    if request.method == "POST":
        if is_rate_limited(request, "user_login"):
            return rate_limit_response("Too many login attempts. Please wait before retrying.")
        form = UserLoginForm(request.POST)
        if form.is_valid():
            username = form.cleaned_data["loginid"]
            password = form.cleaned_data["password"]

            # Check pending/deactivated status cleanly without leaking passwords
            candidate_user = User.objects.filter(username=username).first()
            if candidate_user is not None and not candidate_user.is_active:
                if candidate_user.check_password(password):
                    messages.error(
                        request,
                        "Your account is awaiting administrator activation or has been deactivated.",
                    )
                    return render(request, "UserLogin.html", {"form": form})

            user = authenticate(request, username=username, password=password)
            if user is not None and user.is_active:
                login(request, user)
                messages.success(request, f"Welcome back, {user.first_name or user.username}!")
                return redirect("UserHome")

        messages.error(request, "Invalid login ID or password.")
    else:
        form = UserLoginForm()

    return render(request, "UserLogin.html", {"form": form})


@require_POST
def user_logout(request):
    """Log out the current user cleanly via POST."""
    logout(request)
    messages.success(request, "You have been logged out.")
    return redirect("index")


@login_required
def user_home(request):
    """Authenticated user dashboard showing profile onboarding status, ratings summary, and history."""
    service = get_recommendation_service()
    ratings_qs = UserMovieRating.objects.filter(user=request.user)
    genres_qs = UserGenrePreference.objects.filter(user=request.user)
    history_qs = RecommendationHistory.objects.filter(user=request.user)

    rating_count = ratings_qs.count()
    genre_count = genres_qs.count()
    history_count = history_qs.count()

    recent_ratings = []
    if rating_count > 0:
        service.ensure_loaded()
        for r in ratings_qs[:6]:
            meta = service.item_details.get(int(r.item_id), {})
            recent_ratings.append(
                {
                    "item_id": r.item_id,
                    "rating": r.rating,
                    "title": meta.get("title", f"Movie #{r.item_id}"),
                    "genres": meta.get("genres", []),
                    "updated_at": r.updated_at,
                }
            )

    return render(
        request,
        "users/UserHome.html",
        {
            "rating_count": rating_count,
            "genre_count": genre_count,
            "history_count": history_count,
            "preferred_genres": list(genres_qs.values_list("genre", flat=True)),
            "recent_ratings": recent_ratings,
            "recent_history": list(history_qs[:5]),
            "is_cold_start": rating_count == 0 and genre_count == 0,
            "gemini_available": is_gemini_available(),
        },
    )


@login_required
def movie_catalog(request):
    """Search, browse, and rate movies from the verified MovieLens 100K catalog."""
    service = get_recommendation_service()
    service.ensure_loaded()
    valid_movie_ids = set(service.item_details.keys())

    if request.method == "POST":
        raw_item_id = request.POST.get("item_id", "").strip()
        raw_rating = request.POST.get("rating", "").strip()
        try:
            item_id = int(raw_item_id)
        except ValueError:
            messages.error(request, "Invalid movie ID.")
            item_id = None

        if item_id is not None and item_id in valid_movie_ids:
            title = service.item_details[item_id].get("title", f"Movie #{item_id}")
            if raw_rating == "" or raw_rating == "clear":
                deleted, _ = UserMovieRating.objects.filter(user=request.user, item_id=item_id).delete()
                if deleted:
                    messages.info(request, f"Removed your rating for {title}.")
            else:
                try:
                    rating_val = int(raw_rating)
                except ValueError:
                    rating_val = 0
                if 1 <= rating_val <= 5:
                    UserMovieRating.objects.update_or_create(
                        user=request.user,
                        item_id=item_id,
                        defaults={"rating": rating_val},
                    )
                    messages.success(request, f"Saved {rating_val}/5 rating for {title}.")
                else:
                    messages.error(request, "Rating must be an integer between 1 and 5.")
        elif item_id is not None:
            messages.error(request, "Selected movie was not found in the catalog.")

        preserved = {}
        for key in ("q", "genre", "sort", "page"):
            val = request.POST.get(f"redirect_{key}", "").strip()
            if val:
                preserved[key] = val
        target = reverse("movie_catalog")
        if preserved:
            target = f"{target}?{urlencode(preserved)}"
        return redirect(target)

    query = request.GET.get("q", "").strip()
    genre = request.GET.get("genre", "").strip()
    sort = request.GET.get("sort", "popular").strip()
    if sort not in ("popular", "rating", "title", "newest"):
        sort = "popular"
    try:
        page = int(request.GET.get("page", "1"))
    except ValueError:
        page = 1

    user_ratings_map = {
        r.item_id: r.rating
        for r in UserMovieRating.objects.filter(user=request.user)
    }
    catalog = service.search_movies(
        query=query,
        genre=genre,
        sort=sort,
        page=page,
        page_size=24,
        user_ratings_map=user_ratings_map,
    )

    rated_movies_summary = [
        {
            "item_id": iid,
            "rating": rating,
            "title": service.item_details.get(int(iid), {}).get("title", f"Movie #{iid}"),
            "genres": service.item_details.get(int(iid), {}).get("genres", []),
        }
        for iid, rating in sorted(user_ratings_map.items(), key=lambda p: (-p[1], p[0]))
    ]

    return render(
        request,
        "users/movies.html",
        {
            "catalog": catalog,
            "query": query,
            "selected_genre": genre,
            "selected_sort": sort,
            "user_rating_count": len(user_ratings_map),
            "rated_movies_summary": rated_movies_summary[:12],
        },
    )


@login_required
def onboarding(request):
    """Real-user onboarding through movie ratings and explicit genre preferences."""
    service = get_recommendation_service()
    sample_movies = service.get_onboarding_movies(limit=12)
    valid_movie_ids = {m["item_id"] for m in sample_movies} | set(service.item_details.keys())

    existing_genres = list(
        UserGenrePreference.objects.filter(user=request.user).values_list("genre", flat=True)
    )
    existing_ratings = {
        r.item_id: r.rating
        for r in UserMovieRating.objects.filter(user=request.user)
    }

    if request.method == "POST":
        genre_form = GenrePreferenceForm(request.POST)
        if genre_form.is_valid():
            selected_genres = genre_form.cleaned_data["genres"]
            with transaction.atomic():
                UserGenrePreference.objects.filter(user=request.user).delete()
                for g in selected_genres:
                    UserGenrePreference.objects.create(user=request.user, genre=g)

                for key, raw_val in request.POST.items():
                    if not key.startswith("rating_"):
                        continue
                    try:
                        item_id = int(key.split("_", 1)[1])
                    except ValueError:
                        continue
                    if item_id not in valid_movie_ids:
                        continue
                    raw_val = raw_val.strip()
                    if not raw_val:
                        UserMovieRating.objects.filter(user=request.user, item_id=item_id).delete()
                        continue
                    try:
                        rating_val = int(raw_val)
                    except ValueError:
                        messages.error(request, f"Invalid rating value for movie {item_id}.")
                        continue
                    if not (1 <= rating_val <= 5):
                        messages.error(request, f"Rating for movie {item_id} must be between 1 and 5.")
                        continue
                    UserMovieRating.objects.update_or_create(
                        user=request.user,
                        item_id=item_id,
                        defaults={"rating": rating_val},
                    )

            messages.success(request, "Your movie ratings and genre preferences have been saved.")
            return redirect("genai_recommender")
        messages.error(request, "Invalid genre selection.")
    else:
        genre_form = GenrePreferenceForm(initial={"genres": existing_genres})

    for movie in sample_movies:
        movie["existing_rating"] = existing_ratings.get(movie["item_id"], "")

    return render(
        request,
        "users/onboarding.html",
        {
            "genre_form": genre_form,
            "sample_movies": sample_movies,
            "existing_ratings": existing_ratings,
            "existing_genres": existing_genres,
        },
    )


@login_required
def recommender_view(request):
    """Protected recommendation workspace supporting all 6 methods & both modes."""
    service = get_recommendation_service()
    result = None

    if request.method == "POST":
        if is_rate_limited(request, "recommend"):
            return rate_limit_response("Rate limit exceeded for recommendation generation.")

        form = RecommendationRequestForm(request.POST)
        if form.is_valid():
            mode = form.cleaned_data["mode"]
            method = form.cleaned_data["method"]
            top_n = form.cleaned_data.get("top_n") or 10
            alpha = form.cleaned_data.get("alpha")
            if alpha is None:
                alpha = 0.75
            mmr_lambda = form.cleaned_data.get("mmr_lambda")
            if mmr_lambda is None:
                mmr_lambda = 0.3

            try:
                if mode == "benchmark_demo":
                    demo_uid = form.cleaned_data["demo_user_id"]
                    result = service.generate_demo_user_recommendations(
                        app_user=request.user,
                        demo_user_id=demo_uid,
                        method=method,
                        top_n=top_n,
                        alpha=alpha,
                        mmr_lambda=mmr_lambda,
                    )
                else:
                    user_ratings = list(
                        UserMovieRating.objects.filter(user=request.user).values_list("item_id", "rating")
                    )
                    preferred_genres = list(
                        UserGenrePreference.objects.filter(user=request.user).values_list("genre", flat=True)
                    )
                    result = service.generate_real_user_recommendations(
                        app_user=request.user,
                        user_ratings=user_ratings,
                        preferred_genres=preferred_genres,
                        method=method,
                        top_n=top_n,
                        alpha=alpha,
                        mmr_lambda=mmr_lambda,
                    )

                request.session["last_recommendations"] = result
                RecommendationHistory.objects.create(
                    user=request.user,
                    mode=result.get("mode", mode),
                    mode_label=result.get("mode_label", ""),
                    demo_user_id=result.get("demo_user_id"),
                    method=result.get("method", method),
                    top_n=int(result.get("top_n", top_n)),
                    alpha=float(result.get("alpha", alpha)),
                    mmr_lambda=float(result.get("mmr_lambda", mmr_lambda)),
                    is_cold_start=bool(result.get("is_cold_start", False)),
                    fallback_used=bool(result.get("fallback_used", False)),
                    fallback_reason=result.get("fallback_reason") or "",
                    gemini_used=bool(result.get("gemini", {}).get("used", False)),
                    gemini_source=result.get("gemini", {}).get("source", "none"),
                    gemini_explanation=result.get("gemini", {}).get("explanation") or "",
                    results_json=result.get("recommendations", []),
                )
            except ValueError as exc:
                messages.error(request, str(exc))
        else:
            messages.error(request, "Invalid recommendation parameters. Please check your inputs.")
    else:
        initial_mode = request.GET.get("mode", "real_user")
        if initial_mode not in ("real_user", "benchmark_demo"):
            initial_mode = "real_user"
        form = RecommendationRequestForm(initial={"mode": initial_mode})
        cached_result = request.session.get("last_recommendations")
        if cached_result and cached_result.get("app_user_id") == request.user.id:
            result = cached_result

    user_rating_count = UserMovieRating.objects.filter(user=request.user).count()
    user_genre_count = UserGenrePreference.objects.filter(user=request.user).count()
    recent_history = list(RecommendationHistory.objects.filter(user=request.user)[:5])

    return render(
        request,
        "users/genai_recommender.html",
        {
            "form": form,
            "result": result,
            "gemini_available": is_gemini_available(),
            "user_rating_count": user_rating_count,
            "user_genre_count": user_genre_count,
            "profile_is_cold_start": user_rating_count == 0 and user_genre_count == 0,
            "recent_history": recent_history,
        },
    )


@login_required
def recommendation_history(request):
    """Display and manage the logged-in user's recommendation run history."""
    if request.method == "POST":
        action = request.POST.get("action", "").strip()
        try:
            history_id = int(request.POST.get("history_id", ""))
        except ValueError:
            history_id = None

        entry = (
            RecommendationHistory.objects.filter(id=history_id, user=request.user).first()
            if history_id is not None
            else None
        )
        if entry is None:
            messages.error(request, "History entry not found.")
            return redirect("recommendation_history")

        if action == "delete":
            entry.delete()
            messages.success(request, "Removed recommendation run from history.")
            return redirect("recommendation_history")
        if action == "load":
            request.session["last_recommendations"] = {
                "app_user_id": request.user.id,
                "username": request.user.username,
                "mode": entry.mode,
                "mode_label": entry.mode_label,
                "demo_user_id": entry.demo_user_id,
                "method": entry.method,
                "top_n": entry.top_n,
                "alpha": entry.alpha,
                "mmr_lambda": entry.mmr_lambda,
                "is_cold_start": entry.is_cold_start,
                "n_user_ratings": 0,
                "preferred_genres": [],
                "fallback_used": entry.fallback_used,
                "fallback_reason": entry.fallback_reason or None,
                "gemini": {
                    "used": entry.gemini_used,
                    "source": entry.gemini_source,
                    "is_fallback": entry.fallback_used and entry.method == "gemini",
                    "error_type": None,
                    "explanation": entry.gemini_explanation or None,
                },
                "gemini_available": is_gemini_available(),
                "recommendations": entry.results_json,
            }
            messages.success(request, "Loaded historical recommendation run into workspace.")
            return redirect("genai_recommender")

    entries = list(RecommendationHistory.objects.filter(user=request.user)[:30])
    return render(
        request,
        "users/history.html",
        {
            "history_entries": entries,
        },
    )


@login_required
@require_POST
def export_pdf(request):
    """Export the authenticated user's own session or selected history recommendation report as PDF."""
    result = None
    raw_history_id = request.POST.get("history_id", "").strip()
    if raw_history_id:
        try:
            history_id = int(raw_history_id)
        except ValueError:
            history_id = None
        if history_id is not None:
            entry = RecommendationHistory.objects.filter(id=history_id, user=request.user).first()
            if entry is not None:
                result = {
                    "app_user_id": request.user.id,
                    "username": request.user.username,
                    "mode": entry.mode,
                    "mode_label": entry.mode_label,
                    "method": entry.method,
                    "top_n": entry.top_n,
                    "is_cold_start": entry.is_cold_start,
                    "fallback_used": entry.fallback_used,
                    "fallback_reason": entry.fallback_reason,
                    "gemini": {
                        "used": entry.gemini_used,
                        "source": entry.gemini_source,
                        "explanation": entry.gemini_explanation,
                    },
                    "recommendations": entry.results_json,
                }

    if result is None:
        result = request.session.get("last_recommendations")
    if not result or result.get("app_user_id") != request.user.id:
        messages.error(request, "No recommendations available to export. Generate recommendations first.")
        return redirect("genai_recommender")

    html = render_to_string(
        "users/pdf.html",
        {
            "result": result,
            "user": request.user,
            "generated_at": timezone.now(),
        },
    )
    pdf_buffer = BytesIO()
    pisa_status = pisa.CreatePDF(html, dest=pdf_buffer, encoding="utf-8")
    if pisa_status.err:
        logger.error("PDF generation failed for user %s", request.user.username)
        return HttpResponse("Failed to generate PDF report.", status=500, content_type="text/plain")

    safe_username = re.sub(r"[^A-Za-z0-9._-]", "_", request.user.username) or "user"
    response = HttpResponse(pdf_buffer.getvalue(), content_type="application/pdf")
    response["Content-Disposition"] = (
        f'attachment; filename="recommendations_{safe_username}.pdf"'
    )
    return response
