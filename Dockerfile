FROM python:3.13.2-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md SUBMISSION.md Makefile ./
COPY src/ ./src/
COPY tests/ ./tests/

CMD ["python", "-m", "src.cli", "run"]
