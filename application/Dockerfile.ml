# CardiacSeg ML API (FastAPI + PyTorch)
FROM python:3.11-slim-bookworm

RUN apt-get update -qq && \
    apt-get install -y --no-install-recommends \
      curl \
      libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY ml/requirements.txt /app/ml/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/ml/requirements.txt

COPY ml /app/ml

ENV PYTHONPATH=/app/ml
ENV PYTHONUNBUFFERED=1

WORKDIR /app/ml
EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD curl -fsS http://127.0.0.1:5000/health || exit 1

CMD ["python3", "-m", "uvicorn", "inference.api:app", "--host", "0.0.0.0", "--port", "5000"]
