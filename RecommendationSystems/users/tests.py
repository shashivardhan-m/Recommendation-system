from django.test import TestCase, Client
from django.urls import reverse
from django.contrib.auth.hashers import check_password
from .models import UserRegistrationModel


class UserRegistrationTest(TestCase):
    def setUp(self):
        self.client = Client()
        self.registration_url = reverse("register")

    def test_password_hashing(self):
        response = self.client.post(
            self.registration_url,
            {"name": "Test User", "loginid": "testuser", "password": "StrongPassword123",
             "mobile": "1234567890", "email": "test@example.com",
             "locality": "Test Locality", "address": "Test Address",
             "city": "Test City", "state": "TS"},
        )
        self.assertEqual(response.status_code, 302)
        user = UserRegistrationModel.objects.get(loginid="testuser")
        self.assertTrue(user.check_password("StrongPassword123"))
        self.assertNotEqual(user.password, "StrongPassword123")

    def test_registration_with_weak_password(self):
        response = self.client.post(
            self.registration_url,
            {"name": "Test User", "loginid": "testuser", "password": "weak",
             "mobile": "1234567890", "email": "test@example.com",
             "locality": "Test Locality", "address": "Test Address",
             "city": "Test City", "state": "TS"},
        )
        self.assertIn(response.status_code, [200, 302])


class UserLoginTest(TestCase):
    def setUp(self):
        self.client = Client()
        self.login_url = reverse("UserLoginCheck")
        self.user = UserRegistrationModel.objects.create(
            name="Test User", loginid="testuser",
            password="TestPassword123", mobile="1234567890",
            email="test@example.com", locality="Test Locality",
            address="Test Address", city="Test City", state="TS", status="activated",
        )

    def test_login_success(self):
        response = self.client.post(self.login_url, {"loginid": "testuser", "password": "TestPassword123"})
        self.assertEqual(response.status_code, 302)
        self.assertIn("sessionid", self.client.session)

    def test_login_failure(self):
        response = self.client.post(self.login_url, {"loginid": "testuser", "password": "WrongPassword"})
        self.assertContains(response, "Invalid Login ID or Password")


class UserLogoutTest(TestCase):
    def setUp(self):
        self.client = Client()
        self.login_url = reverse("UserLoginCheck")
        self.user = UserRegistrationModel.objects.create(
            name="Test User", loginid="testuser2",
            password="TestPassword123", mobile="1234567890",
            email="test2@example.com", locality="Test Locality",
            address="Test Address", city="Test City", state="TS", status="activated",
        )
        self.client.post(self.login_url, {"loginid": "testuser2", "password": "TestPassword123"})
        self.logout_url = reverse("UserLogout")

    def test_logout(self):
        response = self.client.get(self.logout_url)
        self.assertEqual(response.status_code, 302)
        self.assertNotIn("sessionid", self.client.session)


class AccessControlTest(TestCase):
    def setUp(self):
        self.client = Client()
        UserRegistrationModel.objects.create(
            name="Test User", loginid="testuser3",
            password="TestPassword123", mobile="1234567890",
            email="test3@example.com", locality="Test Locality",
            address="Test Address", city="Test City", state="TS", status="activated",
        )

    def test_unauthenticated_access_denied(self):
        response = self.client.get("/users/genai-recommender/")
        self.assertEqual(response.status_code, 302)
from django.test import TestCase

# Create your tests here.
