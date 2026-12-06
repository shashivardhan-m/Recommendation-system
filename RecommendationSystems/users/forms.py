"""Server-side validated forms for registration, login, onboarding, and recommendations."""

from django import forms
from django.contrib.auth import get_user_model
from django.contrib.auth.password_validation import validate_password

from recommendation.content_based import ML100K_GENRES
from .models import UserRegistrationModel

User = get_user_model()


class UserRegistrationForm(forms.Form):
    """Registration form enforcing server-side validation and minimal PII."""

    name = forms.CharField(
        required=True,
        max_length=100,
        min_length=2,
        strip=True,
        widget=forms.TextInput(attrs={"placeholder": "Your full or display name"}),
    )
    loginid = forms.RegexField(
        regex=r"^[a-zA-Z0-9_]{3,30}$",
        required=True,
        max_length=30,
        error_messages={
            "invalid": "Login ID must be 3-30 characters using letters, numbers, or underscores."
        },
        widget=forms.TextInput(attrs={"placeholder": "Choose a username (3-30 chars)"}),
    )
    email = forms.EmailField(
        required=True,
        max_length=254,
        widget=forms.EmailInput(attrs={"placeholder": "you@example.com"}),
    )
    password = forms.CharField(
        required=True,
        min_length=8,
        max_length=128,
        widget=forms.PasswordInput(attrs={"placeholder": "Minimum 8 characters"}),
    )
    confirm_password = forms.CharField(
        required=True,
        min_length=8,
        max_length=128,
        widget=forms.PasswordInput(attrs={"placeholder": "Re-enter password"}),
    )

    def clean_loginid(self):
        loginid = self.cleaned_data["loginid"].strip()
        if (
            User.objects.filter(username__iexact=loginid).exists()
            or UserRegistrationModel.objects.filter(loginid__iexact=loginid).exists()
        ):
            raise forms.ValidationError("This Login ID is already registered.")
        return loginid

    def clean_email(self):
        email = self.cleaned_data["email"].strip().lower()
        if (
            User.objects.filter(email__iexact=email).exists()
            or UserRegistrationModel.objects.filter(email__iexact=email).exists()
        ):
            raise forms.ValidationError("This email address is already registered.")
        return email

    def clean(self):
        cleaned = super().clean()
        password = cleaned.get("password")
        confirm = cleaned.get("confirm_password")
        if password and confirm and password != confirm:
            self.add_error("confirm_password", "Passwords do not match.")
        if password:
            temp_user = User(
                username=cleaned.get("loginid", ""),
                email=cleaned.get("email", ""),
                first_name=cleaned.get("name", ""),
            )
            validate_password(password, user=temp_user)
        return cleaned


class UserLoginForm(forms.Form):
    """Login form with server-side non-empty credential validation."""

    loginid = forms.CharField(required=True, max_length=100, strip=True)
    password = forms.CharField(required=True, max_length=128, widget=forms.PasswordInput)


class GenrePreferenceForm(forms.Form):
    """Genre selection form for real-user cold-start onboarding."""

    genres = forms.MultipleChoiceField(
        choices=[(g, g) for g in ML100K_GENRES if g != "unknown"],
        required=False,
        widget=forms.CheckboxSelectMultiple,
    )


class RecommendationRequestForm(forms.Form):
    """Validated request parameters for recommendation generation."""

    MODE_CHOICES = [
        ("real_user", "My Account Profile (Real User)"),
        ("benchmark_demo", "Benchmark Demo Mode (MovieLens User 1–943)"),
    ]
    METHOD_CHOICES = [
        ("popularity", "M1: Popularity Baseline"),
        ("collaborative", "M2: SVD Collaborative Filtering"),
        ("content-based", "M3: Content-Based Filtering"),
        ("hybrid", "M4: SVD + Content Hybrid"),
        ("mmr", "M5: Hybrid + MMR Diversity Reranking"),
        ("gemini", "M6: Hybrid + Gemini LLM Reranking"),
    ]

    mode = forms.ChoiceField(choices=MODE_CHOICES, initial="real_user")
    demo_user_id = forms.IntegerField(
        required=False,
        min_value=1,
        max_value=943,
        widget=forms.NumberInput(attrs={"placeholder": "1 - 943 (Demo Mode only)"}),
    )
    method = forms.ChoiceField(choices=METHOD_CHOICES, initial="hybrid")
    top_n = forms.IntegerField(required=False, min_value=1, max_value=25, initial=10)
    alpha = forms.FloatField(required=False, min_value=0.0, max_value=1.0, initial=0.75)
    mmr_lambda = forms.FloatField(required=False, min_value=0.0, max_value=1.0, initial=0.3)

    def clean(self):
        cleaned = super().clean()
        if cleaned.get("mode") == "benchmark_demo" and not cleaned.get("demo_user_id"):
            self.add_error(
                "demo_user_id",
                "Please enter a MovieLens benchmark user ID between 1 and 943 for Demo Mode.",
            )
        return cleaned
