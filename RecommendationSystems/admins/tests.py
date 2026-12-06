"""Security, staff authorization, CSRF, and admin moderation tests."""

from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.test import Client, TestCase
from django.urls import reverse

from users.models import UserRegistrationModel

User = get_user_model()


class AdminSecurityAndModerationTests(TestCase):
    def setUp(self):
        cache.clear()
        self.staff_user = User.objects.create_user(
            username="staff_admin",
            email="staff@example.com",
            password="StaffPassword123!",
            is_active=True,
            is_staff=True,
        )
        self.staff_profile = UserRegistrationModel.objects.create(
            user=self.staff_user,
            name="Staff Admin",
            loginid="staff_admin",
            email="staff@example.com",
            status="activated",
        )

        self.regular_user = User.objects.create_user(
            username="regular1",
            email="reg1@example.com",
            password="UserPassword123!",
            is_active=False,
            is_staff=False,
        )
        self.regular_profile = UserRegistrationModel.objects.create(
            user=self.regular_user,
            name="Regular One",
            loginid="regular1",
            email="reg1@example.com",
            status="waiting",
        )

    def test_hardcoded_admin_credentials_rejected(self):
        client = Client()
        resp = client.post(reverse("AdminLoginCheck"), {"loginid": "admin", "password": "admin"})
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Invalid administrator credentials")

    def test_non_staff_user_cannot_access_admin_pages_or_actions(self):
        active_non_staff = User.objects.create_user(
            username="normal_active",
            email="norm@example.com",
            password="UserPassword123!",
            is_active=True,
            is_staff=False,
        )
        client = Client()
        # Admin login page rejects non-staff user
        login_resp = client.post(
            reverse("AdminLoginCheck"),
            {"loginid": "normal_active", "password": "UserPassword123!"},
        )
        self.assertEqual(login_resp.status_code, 200)
        self.assertContains(login_resp, "Invalid administrator credentials")

        # Even if logged in as regular user, admin views must return 403 Forbidden
        client.force_login(active_non_staff)
        self.assertEqual(client.get(reverse("AdminHome")).status_code, 403)
        self.assertEqual(client.get(reverse("RegisterUsersView")).status_code, 403)
        self.assertEqual(
            client.post(reverse("ActivaUsers"), {"uid": self.regular_profile.id}).status_code,
            403,
        )
        self.assertEqual(
            client.post(reverse("deactivate_user"), {"uid": self.regular_profile.id}).status_code,
            403,
        )
        self.assertEqual(
            client.post(reverse("delete_user"), {"uid": self.regular_profile.id}).status_code,
            403,
        )

        # Regular user remains unactivated
        self.regular_profile.refresh_from_db()
        self.assertEqual(self.regular_profile.status, "waiting")

    def test_staff_can_activate_deactivate_delete_via_post_only_and_cannot_modify_self(self):
        client = Client()
        login_resp = client.post(
            reverse("AdminLoginCheck"),
            {"loginid": "staff_admin", "password": "StaffPassword123!"},
        )
        self.assertRedirects(login_resp, reverse("AdminHome"))

        # GET mutating endpoints must return 405 Method Not Allowed
        self.assertEqual(client.get(reverse("ActivaUsers") + f"?uid={self.regular_profile.id}").status_code, 405)
        self.assertEqual(client.get(reverse("deactivate_user") + f"?uid={self.regular_profile.id}").status_code, 405)
        self.assertEqual(client.get(reverse("delete_user") + f"?uid={self.regular_profile.id}").status_code, 405)

        # POST activate
        act_resp = client.post(reverse("ActivaUsers"), {"uid": self.regular_profile.id})
        self.assertRedirects(act_resp, reverse("RegisterUsersView"))
        self.regular_profile.refresh_from_db()
        self.regular_user.refresh_from_db()
        self.assertEqual(self.regular_profile.status, "activated")
        self.assertTrue(self.regular_user.is_active)

        # POST deactivate
        deact_resp = client.post(reverse("deactivate_user"), {"uid": self.regular_profile.id})
        self.assertRedirects(deact_resp, reverse("RegisterUsersView"))
        self.regular_profile.refresh_from_db()
        self.regular_user.refresh_from_db()
        self.assertEqual(self.regular_profile.status, "deactivated")
        self.assertFalse(self.regular_user.is_active)

        # Staff cannot deactivate or delete themselves (403)
        self.assertEqual(
            client.post(reverse("deactivate_user"), {"uid": self.staff_profile.id}).status_code,
            403,
        )
        self.assertEqual(
            client.post(reverse("delete_user"), {"uid": self.staff_profile.id}).status_code,
            403,
        )

        # POST delete non-staff user
        del_resp = client.post(reverse("delete_user"), {"uid": self.regular_profile.id})
        self.assertRedirects(del_resp, reverse("RegisterUsersView"))
        self.assertFalse(UserRegistrationModel.objects.filter(id=self.regular_profile.id).exists())
        self.assertFalse(User.objects.filter(id=self.regular_user.id).exists())

        # Malformed non-numeric UID returns 400 Bad Request cleanly instead of 500
        self.assertEqual(client.post(reverse("ActivaUsers"), {"uid": "not-an-int"}).status_code, 400)
        self.assertEqual(client.post(reverse("deactivate_user"), {"uid": "-5"}).status_code, 400)
        self.assertEqual(client.post(reverse("delete_user"), {"uid": ""}).status_code, 400)
