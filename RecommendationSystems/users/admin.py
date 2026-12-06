from django.contrib import admin
from .models import (
    RecommendationHistory,
    UserGenrePreference,
    UserMovieRating,
    UserRegistrationModel,
)


@admin.register(UserRegistrationModel)
class UserRegistrationAdmin(admin.ModelAdmin):
    list_display = ("loginid", "name", "email", "status", "created_at")
    list_filter = ("status",)
    search_fields = ("loginid", "name", "email")


@admin.register(UserGenrePreference)
class UserGenrePreferenceAdmin(admin.ModelAdmin):
    list_display = ("user", "genre")
    list_filter = ("genre",)


@admin.register(UserMovieRating)
class UserMovieRatingAdmin(admin.ModelAdmin):
    list_display = ("user", "item_id", "rating", "updated_at")


@admin.register(RecommendationHistory)
class RecommendationHistoryAdmin(admin.ModelAdmin):
    list_display = ("user", "mode", "method", "top_n", "is_cold_start", "fallback_used", "gemini_used", "created_at")
    list_filter = ("mode", "method", "is_cold_start", "fallback_used", "gemini_used")
