FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HEART_DB=/app/var/monitor.db

# libgomp is needed by xgboost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# Train inside the image so the saved model always matches the installed libraries.
RUN python -m heart.train \
    && useradd --create-home app && mkdir -p var && chown app var
USER app

EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "8000"]
