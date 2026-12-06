"""URL configuration for Recommendation_Systems project."""

from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.urls import path

from admins import views as admins
from users import views as usr
from . import views as mainView

urlpatterns = [
    path("admin/", admin.site.urls),
    # Public landing & research documentation
    path("", mainView.index, name="index"),
    path("research/", mainView.research_dashboard, name="research_dashboard"),
    path("methodology/", mainView.methodology, name="methodology"),
    # User auth & workspace
    path("UserRegister/", usr.register, name="UserRegister"),
    path("register/", usr.register, name="register"),
    path("UserLogin/", usr.user_login, name="UserLogin"),
    path("UserLoginCheck/", usr.user_login, name="UserLoginCheck"),
    path("logout/", usr.user_logout, name="UserLogout"),
    path("UserHome/", usr.user_home, name="UserHome"),
    path("onboarding/", usr.onboarding, name="onboarding"),
    path("movies/", usr.movie_catalog, name="movie_catalog"),
    path("genai-recommender/", usr.recommender_view, name="genai_recommender"),
    path("history/", usr.recommendation_history, name="recommendation_history"),
    path("export_pdf/", usr.export_pdf, name="export_pdf"),
    # Admin auth & moderation
    path("AdminLogin/", admins.admin_login, name="AdminLogin"),
    path("adminlogin/", admins.admin_login, name="AdminLoginCheck"),
    path("AdminLogout/", admins.admin_logout, name="AdminLogout"),
    path("AdminHome/", admins.admin_home, name="AdminHome"),
    path("RegisterUsersView/", admins.register_users_view, name="RegisterUsersView"),
    path("ActivaUsers/", admins.activate_user, name="ActivaUsers"),
    path("deactivate_user/", admins.deactivate_user, name="deactivate_user"),
    path("delete_user/", admins.delete_user, name="delete_user"),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
