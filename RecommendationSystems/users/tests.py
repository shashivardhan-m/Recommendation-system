"""Comprehensive Django web, security, onboarding, and recommendation serving tests."""

import json
import os
from unittest.mock import patch
from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.test import Client, TestCase
from django.urls import reverse

from users.models import (
    RecommendationHistory,
    UserGenrePreference,
    UserMovieRating,
    UserRegistrationModel,
)

User = get_user_model()


class BaseDjangoTestMixin:
    @staticmethod
    def create_activated_user(username="alice", password="StrongPassword123!", email="alice@example.com", is_staff=False):
        user = User.objects.create_user(
            username=username,
            email=email,
            password=password,
            first_name=username.capitalize(),
            is_active=True,
            is_staff=is_staff,
        )
        profile = UserRegistrationModel.objects.create(
            user=user,
            name=username.capitalize(),
            loginid=username,
            email=email,
            status="activated",
        )
        return user, profile


class RegistrationAndAuthTests(TestCase, BaseDjangoTestMixin):
    def setUp(self):
        cache.clear()
        self.client = Client()

    def test_registration_validation_and_password_hashing(self):
        # Weak password rejected server-side
        bad_resp = self.client.post(
            reverse("register"),
            {
                "name": "Bob",
                "loginid": "bob_user",
                "email": "bob@example.com",
                "password": "weak",
                "confirm_password": "weak",
            },
        )
        self.assertEqual(bad_resp.status_code, 200)
        self.assertFalse(User.objects.filter(username="bob_user").exists())

        # Mismatched passwords rejected
        mismatch_resp = self.client.post(
            reverse("register"),
            {
                "name": "Bob",
                "loginid": "bob_user",
                "email": "bob@example.com",
                "password": "StrongPassword123!",
                "confirm_password": "DifferentPassword123!",
            },
        )
        self.assertEqual(mismatch_resp.status_code, 200)
        self.assertFalse(User.objects.filter(username="bob_user").exists())

        # Valid registration (attempting mass-assignment of status/is_staff is ignored)
        ok_resp = self.client.post(
            reverse("register"),
            {
                "name": "Bob Builder",
                "loginid": "bob_user",
                "email": "BOB@Example.COM",
                "password": "StrongPassword123!",
                "confirm_password": "StrongPassword123!",
                "status": "activated",
                "is_staff": "true",
            },
        )
        self.assertEqual(ok_resp.status_code, 302)
        user = User.objects.get(username="bob_user")
        profile = UserRegistrationModel.objects.get(loginid="bob_user")

        self.assertFalse(user.is_active)
        self.assertFalse(user.is_staff)
        self.assertEqual(profile.status, "waiting")
        self.assertEqual(user.email, "bob@example.com")
        self.assertTrue(user.password.startswith("pbkdf2_sha256$"))
        self.assertTrue(user.check_password("StrongPassword123!"))
        self.assertFalse(user.check_password("WrongPassword"))

        # Resaving profile or user must not corrupt password hash
        profile.name = "Bob Updated"
        profile.save()
        user.refresh_from_db()
        self.assertTrue(user.check_password("StrongPassword123!"))

    def test_pending_user_cannot_login_and_active_user_can_login_and_logout(self):
        self.client.post(
            reverse("register"),
            {
                "name": "Pending User",
                "loginid": "pending1",
                "email": "pending1@example.com",
                "password": "StrongPassword123!",
                "confirm_password": "StrongPassword123!",
            },
        )
        pending_login = self.client.post(
            reverse("UserLoginCheck"),
            {"loginid": "pending1", "password": "StrongPassword123!"},
        )
        self.assertEqual(pending_login.status_code, 200)
        self.assertContains(pending_login, "awaiting administrator activation")

        # Activate and verify login + POST-only logout
        user, _ = self.create_activated_user("active1", "StrongPassword123!", "active1@example.com")
        wrong_pw = self.client.post(
            reverse("UserLoginCheck"),
            {"loginid": "active1", "password": "WrongPassword!"},
        )
        self.assertEqual(wrong_pw.status_code, 200)
        self.assertContains(wrong_pw, "Invalid login ID or password")

        ok_login = self.client.post(
            reverse("UserLoginCheck"),
            {"loginid": "active1", "password": "StrongPassword123!"},
        )
        self.assertRedirects(ok_login, reverse("UserHome"))

        # GET logout rejected (405)
        get_logout = self.client.get(reverse("UserLogout"))
        self.assertEqual(get_logout.status_code, 405)

        # POST logout succeeds
        post_logout = self.client.post(reverse("UserLogout"))
        self.assertRedirects(post_logout, reverse("index"))
        self.assertEqual(self.client.get(reverse("UserHome")).status_code, 302)

    def test_login_rate_limiting(self):
        self.create_activated_user("rluser", "StrongPassword123!", "rl@example.com")
        for _ in range(10):
            self.client.post(
                reverse("UserLoginCheck"),
                {"loginid": "rluser", "password": "WrongPassword!"},
            )
        blocked = self.client.post(
            reverse("UserLoginCheck"),
            {"loginid": "rluser", "password": "WrongPassword!"},
        )
        self.assertEqual(blocked.status_code, 429)


class AccessControlAndCSRFTests(TestCase, BaseDjangoTestMixin):
    def setUp(self):
        cache.clear()
        self.client = Client()

    def test_unauthenticated_access_denied(self):
        for name in ("UserHome", "onboarding", "genai_recommender", "AdminHome", "RegisterUsersView"):
            resp = self.client.get(reverse(name))
            self.assertEqual(resp.status_code, 302, f"Expected redirect for {name}")

        for name in ("export_pdf", "ActivaUsers", "deactivate_user", "delete_user", "UserLogout"):
            resp = self.client.post(reverse(name))
            self.assertEqual(resp.status_code, 302, f"Expected redirect on POST for {name}")

    def test_csrf_protection_enforced_on_mutations(self):
        self.create_activated_user("csrfuser", "StrongPassword123!", "csrf@example.com")
        csrf_client = Client(enforce_csrf_checks=True)

        # POST without CSRF token must return 403
        self.assertEqual(
            csrf_client.post(
                reverse("UserLoginCheck"),
                {"loginid": "csrfuser", "password": "StrongPassword123!"},
            ).status_code,
            403,
        )
        self.assertEqual(csrf_client.post(reverse("UserLogout")).status_code, 403)
        self.assertEqual(csrf_client.post(reverse("ActivaUsers"), {"uid": 1}).status_code, 403)
        self.assertEqual(csrf_client.post(reverse("delete_user"), {"uid": 1}).status_code, 403)

    def test_user_isolation_ratings_preferences_and_pdf_export(self):
        user_a, _ = self.create_activated_user("user_a", "StrongPassword123!", "a@example.com")
        user_b, _ = self.create_activated_user("user_b", "StrongPassword123!", "b@example.com")

        client_a = Client()
        client_b = Client()
        client_a.force_login(user_a)
        client_b.force_login(user_b)

        # User A rates Toy Story (1)=5 and selects Animation
        client_a.post(
            reverse("onboarding"),
            {"genres": ["Animation"], "rating_1": "5"},
        )
        self.assertEqual(UserMovieRating.objects.filter(user=user_a).count(), 1)
        self.assertEqual(UserMovieRating.objects.filter(user=user_b).count(), 0)
        self.assertEqual(UserGenrePreference.objects.filter(user=user_b).count(), 0)

        # User A generates recommendations and exports PDF
        client_a.post(
            reverse("genai_recommender"),
            {"mode": "real_user", "method": "hybrid", "top_n": "5", "alpha": "0.5", "mmr_lambda": "0.3"},
        )
        pdf_a = client_a.post(reverse("export_pdf"))
        self.assertEqual(pdf_a.status_code, 200)
        self.assertEqual(pdf_a["Content-Type"], "application/pdf")
        self.assertTrue(pdf_a.content.startswith(b"%PDF-"))

        # User B has not generated recommendations; export_pdf must NOT expose User A's report
        pdf_b = client_b.post(reverse("export_pdf"))
        self.assertRedirects(pdf_b, reverse("genai_recommender"))


class RecommendationFlowAndColdStartTests(TestCase, BaseDjangoTestMixin):
    def setUp(self):
        cache.clear()
        self.user, _ = self.create_activated_user("recuser", "StrongPassword123!", "rec@example.com")
        self.client = Client()
        self.client.force_login(self.user)

    def test_lazy_service_does_not_load_on_import(self):
        import users.views  # noqa: F401
        from users.services import RecommendationService
        fresh = RecommendationService()
        self.assertFalse(fresh._initialized)

    def test_cold_start_real_user_all_methods_without_api_key(self):
        prev_google = os.environ.pop("GOOGLE_API_KEY", None)
        prev_gemini = os.environ.pop("GEMINI_API_KEY", None)
        try:
            for method in ("popularity", "collaborative", "content-based", "hybrid", "mmr", "gemini"):
                resp = self.client.post(
                    reverse("genai_recommender"),
                    {
                        "mode": "real_user",
                        "method": method,
                        "top_n": "5",
                        "alpha": "0.75",
                        "mmr_lambda": "0.3",
                    },
                )
                self.assertEqual(resp.status_code, 200)
                result = resp.context["result"]
                self.assertIsNotNone(result)
                self.assertTrue(result["is_cold_start"])
                self.assertEqual(len(result["recommendations"]), 5)
                ids = [r["item_id"] for r in result["recommendations"]]
                self.assertEqual(len(ids), len(set(ids)))

                if method == "gemini":
                    self.assertTrue(result["fallback_used"])
                    self.assertEqual(result["gemini"]["source"], "fallback")
                    self.assertEqual(result["gemini"]["error_type"], "missing_credentials")
                    self.assertContains(resp, "Fallback Notice")
        finally:
            if prev_google is not None:
                os.environ["GOOGLE_API_KEY"] = prev_google
            if prev_gemini is not None:
                os.environ["GEMINI_API_KEY"] = prev_gemini

    def test_real_user_onboarding_ratings_and_genres_personalized(self):
        resp_onboard = self.client.post(
            reverse("onboarding"),
            {"genres": ["Sci-Fi", "Action"], "rating_50": "5", "rating_1": "2"},
        )
        self.assertRedirects(resp_onboard, reverse("genai_recommender"))

        for method in ("popularity", "collaborative", "content-based", "hybrid", "mmr", "gemini"):
            resp = self.client.post(
                reverse("genai_recommender"),
                {
                    "mode": "real_user",
                    "method": method,
                    "top_n": "5",
                    "alpha": "0.75",
                    "mmr_lambda": "0.3",
                },
            )
            self.assertEqual(resp.status_code, 200)
            result = resp.context["result"]
            self.assertFalse(result["is_cold_start"])
            self.assertEqual(result["n_user_ratings"], 2)
            rec_ids = {r["item_id"] for r in result["recommendations"]}
            # Already rated items (50, 1) must be excluded
            self.assertNotIn(50, rec_ids)
            self.assertNotIn(1, rec_ids)

    def test_benchmark_demo_mode_separates_ids_and_validates_inputs(self):
        # Benchmark Demo Mode for MovieLens user 1 (distinct from Django self.user.id)
        resp = self.client.post(
            reverse("genai_recommender"),
            {
                "mode": "benchmark_demo",
                "demo_user_id": "1",
                "method": "hybrid",
                "top_n": "5",
                "alpha": "0.75",
                "mmr_lambda": "0.3",
            },
        )
        self.assertEqual(resp.status_code, 200)
        result = resp.context["result"]
        self.assertEqual(result["mode"], "benchmark_demo")
        self.assertEqual(result["demo_user_id"], 1)
        self.assertIn("Benchmark Demo Mode (MovieLens User #1)", result["mode_label"])
        self.assertEqual(len(result["recommendations"]), 5)

        # Invalid inputs: out-of-range demo_user_id, invalid method, missing demo_user_id, bad alpha
        for bad_payload in (
            {"mode": "benchmark_demo", "demo_user_id": "9999", "method": "hybrid", "top_n": "5"},
            {"mode": "benchmark_demo", "method": "hybrid", "top_n": "5"},
            {"mode": "real_user", "method": "fake_method", "top_n": "5"},
            {"mode": "real_user", "method": "hybrid", "top_n": "5", "alpha": "2.5"},
        ):
            bad_resp = self.client.post(reverse("genai_recommender"), bad_payload)
            self.assertEqual(bad_resp.status_code, 200)
            self.assertIsNone(bad_resp.context["result"])

        # Direct service call rejecting non-movielens source in validate_movielens_user_id
        from recommendation.data_loader import validate_movielens_user_id
        with self.assertRaises(ValueError):
            validate_movielens_user_id(self.user.id, user_source="django_app")


class FrontendPagesAndResearchTests(TestCase, BaseDjangoTestMixin):
    def setUp(self):
        cache.clear()
        self.client = Client()

    def test_public_landing_research_and_methodology_load_real_results(self):
        landing = self.client.get(reverse("index"))
        self.assertEqual(landing.status_code, 200)
        self.assertContains(landing, "MovieRec Lab")
        self.assertContains(landing, "70 / 15 / 15")
        self.assertContains(landing, "Experiment pending")

        research = self.client.get(reverse("research_dashboard"))
        self.assertEqual(research.status_code, 200)
        self.assertContains(research, "Research Evaluation Dashboard")
        self.assertContains(research, "Experiment pending")
        self.assertContains(research, 'id="research-chart-data"')
        self.assertContains(research, "887")
        self.assertContains(research, "chart-accuracy")
        self.assertContains(research, "chart-diversity")
        self.assertContains(research, "chart-cold-start")
        self.assertContains(research, "chart-latency")

        # Validate embedded JSON script parses and contains real M1-M5 methods
        html = research.content.decode("utf-8")
        marker = 'id="research-chart-data" type="application/json">'
        idx = html.find(marker)
        self.assertNotEqual(idx, -1)
        end_idx = html.find("</script>", idx)
        payload = json.loads(html[idx + len(marker):end_idx])
        self.assertTrue(payload["available"])
        self.assertTrue(payload["gemini_pending"])
        codes = [row["method_code"] for row in payload["summary_metrics"]]
        self.assertEqual(codes, ["M1", "M2", "M3", "M4", "M5"])

        # Smoke run switching also loads cleanly
        smoke_resp = self.client.get(reverse("research_dashboard") + "?run=smoke")
        self.assertEqual(smoke_resp.status_code, 200)
        self.assertContains(smoke_resp, "25")

        methodology = self.client.get(reverse("methodology"))
        self.assertEqual(methodology.status_code, 200)
        self.assertContains(methodology, "70% Train / 15% Val / 15% Test")
        self.assertContains(methodology, "70042")

    def test_missing_experiment_results_displays_pending(self):
        with patch("Recommendation_Systems.views.load_experiment_results") as mock_load:
            mock_load.return_value = {
                "available": False,
                "run_name": None,
                "available_runs": [],
                "config": {},
                "summary_metrics": [],
                "confidence_intervals": {},
                "cold_start": [],
                "statistical_comparisons": [],
                "api_telemetry": {},
                "gemini_pending": True,
                "gemini_reason": "No saved experimental runs found.",
                "dataset_info": {"users": 943, "items": 1682, "ratings": 100000, "license": "GroupLens"},
                "chart_payload": {"available": False},
            }
            resp = self.client.get(reverse("research_dashboard"))
            self.assertEqual(resp.status_code, 200)
            self.assertContains(resp, "Experiment pending.")

    def test_movie_catalog_and_history_require_authentication(self):
        for route in ("movie_catalog", "recommendation_history"):
            resp = self.client.get(reverse(route))
            self.assertEqual(resp.status_code, 302)

    def test_end_to_end_search_rate_explanations_history_and_gemini_label(self):
        user_a, _ = self.create_activated_user("e2e_a", "StrongPassword123!", "e2ea@example.com")
        user_b, _ = self.create_activated_user("e2e_b", "StrongPassword123!", "e2eb@example.com")

        client_a = Client()
        client_a.force_login(user_a)

        # 1. Cold-start dashboard check
        home_resp = client_a.get(reverse("UserHome"))
        self.assertEqual(home_resp.status_code, 200)
        self.assertContains(home_resp, "Cold-Start Profile Detected")

        # 2. Search movie catalog & save rating for Star Wars (item 50)
        search_resp = client_a.get(reverse("movie_catalog"), {"q": "Star Wars", "genre": "Sci-Fi"})
        self.assertEqual(search_resp.status_code, 200)
        self.assertContains(search_resp, "Star Wars")

        rate_resp = client_a.post(
            reverse("movie_catalog"),
            {"item_id": "50", "rating": "5", "redirect_q": "Star Wars"},
            follow=True,
        )
        self.assertEqual(rate_resp.status_code, 200)
        self.assertEqual(UserMovieRating.objects.get(user=user_a, item_id=50).rating, 5)

        # Save onboarding genre preference
        client_a.post(reverse("onboarding"), {"genres": ["Sci-Fi", "Action"], "rating_50": "5"})

        # 3. Generate hybrid recommendations & check grounded explanation + history save
        rec_resp = client_a.post(
            reverse("genai_recommender"),
            {"mode": "real_user", "method": "hybrid", "top_n": "5", "alpha": "0.75", "mmr_lambda": "0.3"},
        )
        self.assertEqual(rec_resp.status_code, 200)
        self.assertContains(rec_resp, "Matches preferred genres")
        self.assertContains(rec_resp, "Star Wars")
        self.assertEqual(RecommendationHistory.objects.filter(user=user_a).count(), 1)
        hist_entry = RecommendationHistory.objects.get(user=user_a)

        # 4. Simulated live Gemini reranking shows Gemini explanation banner & card badge
        from recommendation.gemini_reranker import GeminiResponse
        with patch("users.services.rerank_candidates") as mock_rerank:
            def _fake_rerank(candidates, user_preferences, held_out_items=None):
                ids = [c.item_id for c in candidates]
                return GeminiResponse(
                    success=True,
                    source="gemini_live",
                    is_fallback=False,
                    original_ranking=ids,
                    reranked_ranking=list(reversed(ids)),
                    explanation="Prioritized sci-fi adventures balancing popularity and genre variety.",
                )

            mock_rerank.side_effect = _fake_rerank
            gem_resp = client_a.post(
                reverse("genai_recommender"),
                {"mode": "real_user", "method": "gemini", "top_n": "5", "alpha": "0.75", "mmr_lambda": "0.3"},
            )
            self.assertEqual(gem_resp.status_code, 200)
            self.assertContains(gem_resp, "Gemini Reranked")
            self.assertContains(gem_resp, "Prioritized sci-fi adventures balancing popularity and genre variety.")

        # 5. History view, PDF export by history_id, and strict user isolation
        hist_page = client_a.get(reverse("recommendation_history"))
        self.assertEqual(hist_page.status_code, 200)
        self.assertContains(hist_page, "hybrid")

        pdf_resp = client_a.post(reverse("export_pdf"), {"history_id": str(hist_entry.id)})
        self.assertEqual(pdf_resp.status_code, 200)
        self.assertEqual(pdf_resp["Content-Type"], "application/pdf")

        # User B cannot view, load, delete, or export User A's history
        client_b = Client()
        client_b.force_login(user_b)
        b_hist = client_b.get(reverse("recommendation_history"))
        self.assertContains(b_hist, "No recommendation history yet")
        b_del = client_b.post(reverse("recommendation_history"), {"history_id": str(hist_entry.id), "action": "delete"})
        self.assertRedirects(b_del, reverse("recommendation_history"))
        self.assertTrue(RecommendationHistory.objects.filter(id=hist_entry.id).exists())
