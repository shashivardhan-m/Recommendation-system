"""Security helpers: cache-backed rate limiting and staff authorization decorators."""

from functools import wraps
from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.core.cache import cache
from django.http import HttpResponseForbidden, HttpResponse


def get_client_ip(request) -> str:
    """Extract client IP address without trusting arbitrary spoofed headers by default."""
    return request.META.get("REMOTE_ADDR", "unknown")


def is_rate_limited(request, scope: str) -> bool:
    """Increment sliding-window counter and return True if rate limit is exceeded."""
    limits = getattr(settings, "RATE_LIMITS", {})
    max_requests, window_seconds = limits.get(scope, (30, 60))
    client_id = (
        f"user:{request.user.pk}"
        if getattr(request, "user", None) and request.user.is_authenticated
        else f"ip:{get_client_ip(request)}"
    )
    key = f"rl:{scope}:{client_id}"
    added = cache.add(key, 1, timeout=window_seconds)
    if added:
        return False
    try:
        count = cache.incr(key)
    except ValueError:
        cache.set(key, 1, timeout=window_seconds)
        return False
    return count > max_requests


def rate_limit_response(message: str = "Too many requests. Please try again later.") -> HttpResponse:
    """Return a clean HTTP 429 Too Many Requests response."""
    resp = HttpResponse(message, status=429, content_type="text/plain")
    resp["Retry-After"] = "60"
    return resp


def staff_required(login_url: str = "AdminLogin"):
    """Require authenticated staff privileges; return 403 for non-staff users."""

    def decorator(view_func):
        @login_required(login_url=login_url)
        @wraps(view_func)
        def _wrapped(request, *args, **kwargs):
            if not (request.user.is_active and request.user.is_staff):
                return HttpResponseForbidden("Staff privileges are required for this action.")
            return view_func(request, *args, **kwargs)

        return _wrapped

    return decorator
