"""Administrator views secured with Django auth, staff permissions, and CSRF POST actions."""

from django.contrib import messages
from django.contrib.auth import authenticate, get_user_model, login, logout
from django.db import transaction
from django.http import HttpResponseBadRequest, HttpResponseForbidden
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from Recommendation_Systems.security import is_rate_limited, rate_limit_response, staff_required
from users.forms import UserLoginForm
from users.models import UserRegistrationModel

User = get_user_model()


def admin_login(request):
    """Authenticate an active staff user using Django's auth backend."""
    if request.user.is_authenticated and request.user.is_staff:
        return redirect("AdminHome")

    if request.method == "POST":
        if is_rate_limited(request, "admin_login"):
            return rate_limit_response("Too many admin login attempts. Please try again later.")
        form = UserLoginForm(request.POST)
        if form.is_valid():
            username = form.cleaned_data["loginid"]
            password = form.cleaned_data["password"]
            user = authenticate(request, username=username, password=password)
            if user is not None and user.is_active and user.is_staff:
                login(request, user)
                return redirect("AdminHome")
        messages.error(request, "Invalid administrator credentials or insufficient permissions.")
    else:
        form = UserLoginForm()

    return render(request, "AdminLogin.html", {"form": form})


@require_POST
@staff_required()
def admin_logout(request):
    """Log out administrator via POST."""
    logout(request)
    messages.success(request, "Administrator logged out.")
    return redirect("AdminLogin")


@staff_required()
def admin_home(request):
    """Administrator dashboard displaying live account statistics."""
    total_users = UserRegistrationModel.objects.count()
    active_users = UserRegistrationModel.objects.filter(status="activated").count()
    pending_users = UserRegistrationModel.objects.filter(status="waiting").count()
    return render(
        request,
        "admins/AdminHome.html",
        {
            "total_users": total_users,
            "active_users": active_users,
            "pending_users": pending_users,
        },
    )


@staff_required()
def register_users_view(request):
    """List registered user accounts for staff moderation."""
    data = UserRegistrationModel.objects.select_related("user").order_by("id")
    return render(request, "admins/viewregister.html", {"data": data})


def _get_profile_or_error(raw_uid):
    """Parse integer profile ID safely before database lookup."""
    try:
        uid_int = int(str(raw_uid).strip())
    except (TypeError, ValueError):
        return None, HttpResponseBadRequest("Invalid user profile ID.")
    if uid_int <= 0:
        return None, HttpResponseBadRequest("Invalid user profile ID.")
    return get_object_or_404(UserRegistrationModel, id=uid_int), None


@require_POST
@staff_required()
def activate_user(request):
    """Activate a pending or deactivated user account via POST."""
    profile, err = _get_profile_or_error(request.POST.get("uid"))
    if err is not None:
        return err
    if profile.user_id == request.user.id:
        return HttpResponseForbidden("Administrators cannot modify their own account status here.")

    with transaction.atomic():
        profile.status = "activated"
        profile.save(update_fields=["status"])
        if profile.user is not None:
            profile.user.is_active = True
            profile.user.save(update_fields=["is_active"])

    messages.success(request, f"Activated user '{profile.loginid}'.")
    return redirect("RegisterUsersView")


@require_POST
@staff_required()
def deactivate_user(request):
    """Deactivate an active non-self user account via POST."""
    profile, err = _get_profile_or_error(request.POST.get("uid"))
    if err is not None:
        return err
    if profile.user_id == request.user.id:
        return HttpResponseForbidden("Administrators cannot deactivate their own account.")
    if profile.user and profile.user.is_superuser:
        return HttpResponseForbidden("Superuser accounts cannot be deactivated here.")

    with transaction.atomic():
        profile.status = "deactivated"
        profile.save(update_fields=["status"])
        if profile.user is not None:
            profile.user.is_active = False
            profile.user.save(update_fields=["is_active"])

    messages.success(request, f"Deactivated user '{profile.loginid}'.")
    return redirect("RegisterUsersView")


@require_POST
@staff_required()
def delete_user(request):
    """Delete a non-self, non-superuser account via POST."""
    profile, err = _get_profile_or_error(request.POST.get("uid"))
    if err is not None:
        return err
    if profile.user_id == request.user.id:
        return HttpResponseForbidden("Administrators cannot delete their own account.")
    if profile.user and profile.user.is_superuser:
        return HttpResponseForbidden("Superuser accounts cannot be deleted here.")

    loginid = profile.loginid
    with transaction.atomic():
        linked_user = profile.user
        profile.delete()
        if linked_user is not None:
            linked_user.delete()

    messages.success(request, f"Deleted user '{loginid}'.")
    return redirect("RegisterUsersView")
