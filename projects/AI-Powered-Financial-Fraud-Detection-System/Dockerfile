FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FRAUD_ARTIFACT_DIR=/app/artifacts \
    FRAUD_HOST=0.0.0.0 \
    FRAUD_PORT=8000

WORKDIR /app
RUN useradd --create-home --uid 10001 appuser

COPY requirements.txt requirements-dev.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt 'fastapi>=0.110,<1' 'uvicorn>=0.29,<1'

COPY fraud_detection.py monitoring.py api.py ./
RUN mkdir -p /app/artifacts && chown -R appuser:appuser /app

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"

CMD ["python", "api.py"]
