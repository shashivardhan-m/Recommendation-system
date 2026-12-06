FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DJANGO_DEBUG=False \
    DJANGO_ALLOWED_HOSTS=127.0.0.1,localhost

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
    python scripts/train_models.py --seed 42

EXPOSE 8000

CMD ["python", "manage.py", "runserver", "0.0.0.0:8000"]
