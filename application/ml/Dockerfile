# CardiacSeg ML API (FastAPI + PyTorch CPU)
FROM python:3.11-slim-bookworm

RUN apt-get update -qq && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/ml
ENV PYTHONPATH=/app/ml
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY ml/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY ml/ ./

EXPOSE 5000

HEALTHCHECK --interval=20s --timeout=5s --start-period=90s --retries=5 \
    CMD curl -fsS http://127.0.0.1:5000/health || exit 1

CMD ["python", "-m", "uvicorn", "inference.api:app", "--host", "0.0.0.0", "--port", "5000"]
