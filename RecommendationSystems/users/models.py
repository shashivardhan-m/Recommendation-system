"""User models linked to Django's built-in authentication and real-user preferences."""

from django.conf import settings
from django.db import models


class UserRegistrationModel(models.Model):
    """Minimal account approval profile linked 1-to-1 with Django's auth User."""

    STATUS_CHOICES = [
        ("waiting", "Waiting"),
        ("activated", "Activated"),
        ("deactivated", "Deactivated"),
    ]

    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="registration_profile",
        null=True,
        blank=True,
    )
    name = models.CharField(max_length=100)
    loginid = models.CharField(unique=True, max_length=100, help_text="Username for login")
    email = models.EmailField(unique=True, max_length=254)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="waiting")
    created_at = models.DateTimeField(auto_now_add=True, null=True)

    def __str__(self):
        return self.loginid

    class Meta:
        db_table = "UserRegistrations"


class UserGenrePreference(models.Model):
    """Explicit genre preference selected during real-user onboarding."""

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="genre_preferences",
    )
    genre = models.CharField(max_length=50)

    class Meta:
        unique_together = ("user", "genre")
        ordering = ["genre"]

    def __str__(self):
        return f"{self.user.username}: {self.genre}"


class UserMovieRating(models.Model):
    """Explicit movie rating (1-5) submitted by a real web user during onboarding."""

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="movie_ratings",
    )
    item_id = models.PositiveIntegerField()
    rating = models.PositiveSmallIntegerField()
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ("user", "item_id")
        ordering = ["-updated_at", "item_id"]

    def __str__(self):
        return f"{self.user.username} -> item {self.item_id}: {self.rating}"


class RecommendationHistory(models.Model):
    """Persisted recommendation generation history scoped strictly to the requesting user."""

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="recommendation_history",
    )
    mode = models.CharField(max_length=32, default="real_user")
    mode_label = models.CharField(max_length=120, default="")
    demo_user_id = models.PositiveIntegerField(null=True, blank=True)
    method = models.CharField(max_length=32)
    top_n = models.PositiveSmallIntegerField(default=10)
    alpha = models.FloatField(default=0.75)
    mmr_lambda = models.FloatField(default=0.3)
    is_cold_start = models.BooleanField(default=False)
    fallback_used = models.BooleanField(default=False)
    fallback_reason = models.TextField(blank=True, default="")
    gemini_used = models.BooleanField(default=False)
    gemini_source = models.CharField(max_length=32, default="none")
    gemini_explanation = models.TextField(blank=True, default="")
    results_json = models.JSONField(default=list)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-id"]

    def __str__(self):
        return f"{self.user.username} [{self.mode}/{self.method}] @ {self.created_at}"
