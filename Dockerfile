FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt
RUN useradd --create-home --uid 10001 app
COPY --chown=app:app service service
COPY --chown=app:app migrations migrations
COPY --chown=app:app alembic.ini .
COPY --chown=app:app artifacts/hdfs1-v1 artifacts/hdfs1-v1
COPY --chown=app:app reports/ml/metrics.jsonl reports/ml/metrics.jsonl
USER app
EXPOSE 8000
CMD ["sh", "-c", "python -m alembic upgrade head && python -m service.bootstrap && python -m uvicorn service.main:create_app --factory --host 0.0.0.0 --port 8000"]
