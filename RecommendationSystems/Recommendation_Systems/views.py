"""Top-level informational and research evaluation views."""

from django.shortcuts import render

from recommendation.gemini_reranker import is_available as is_gemini_available
from users.research_data import load_experiment_results


def index(request):
    """Public landing page explaining system architecture, methods, and verified evaluation status."""
    research = load_experiment_results()
    return render(
        request,
        "index.html",
        {
            "research": research,
            "gemini_available": is_gemini_available(),
        },
    )


def research_dashboard(request):
    """Public research evaluation dashboard loading actual saved experiment artifacts."""
    run_param = request.GET.get("run")
    research = load_experiment_results(run_name=run_param)
    return render(
        request,
        "research.html",
        {
            "research": research,
            "gemini_available": is_gemini_available(),
        },
    )


def methodology(request):
    """Public methodology, split protocol, tuning, and documented limitations page."""
    run_param = request.GET.get("run")
    research = load_experiment_results(run_name=run_param)
    return render(
        request,
        "methodology.html",
        {
            "research": research,
            "gemini_available": is_gemini_available(),
        },
    )
