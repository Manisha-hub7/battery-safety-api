# Battery Safety Prediction API
# Build:  docker build -t battery-safety-api .
# Run:    docker run -p 8000:8000 battery-safety-api
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies first so Docker can cache this layer
# and skip it when only the code changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY ml ./ml
COPY app ./app

# Train the model at build time, so every image ships with a model
# that matches its code exactly.
RUN python -m ml.train

# Don't run as root inside the container.
RUN useradd --create-home --uid 1000 appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
