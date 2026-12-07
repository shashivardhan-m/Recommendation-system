FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DJANGO_DEBUG=False \
    DJANGO_ALLOWED_HOSTS=127.0.0.1,localhost \
    HOME=/home/appuser \
    SURPRISE_DATA_FOLDER=/home/appuser/.surprise_data \
    MPLCONFIGDIR=/tmp/mpl_recsys_cache

WORKDIR /app

# Build dependencies required for scikit-surprise Cython extension
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip check

COPY . /app

WORKDIR /app/RecommendationSystems

RUN python scripts/setup_dataset.py --verify-only && \
    python manage.py check && \
    python manage.py migrate --noinput && \
    python manage.py collectstatic --noinput && \
    python scripts/train_models.py --seed 42 && \
    addgroup --system appgroup && \
    adduser --system --ingroup appgroup --home /home/appuser appuser && \
    mkdir -p /home/appuser/.surprise_data /tmp/mpl_recsys_cache && \
    chown -R appuser:appgroup /home/appuser /tmp/mpl_recsys_cache /app/RecommendationSystems

USER appuser

EXPOSE 8000

CMD ["gunicorn", "Recommendation_Systems.wsgi:application", "--bind", "0.0.0.0:8000", "--workers", "2", "--threads", "4", "--timeout", "120", "--no-control-socket", "--access-logfile", "-", "--error-logfile", "-"]
