# GraphShield AI — API server image.
#
# NOTE: this image has not been built here (Docker is not installed on the
# development machine); see README "Running with Docker" for requirements.

FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first for better layer caching. The graph extra pulls
# torch + torch-geometric, which the inference service needs to load the
# trained HeteroSAGE model.
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --upgrade pip && pip install ".[graph]"

# Application code (FastAPI backend).
COPY app/ app/

EXPOSE 8000

# Dataset and artifacts are expected to be mounted (see docker-compose.yml);
# configure locations through the GRAPHSHEILD_* environment variables.
CMD ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]