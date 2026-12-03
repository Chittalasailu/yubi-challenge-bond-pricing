# Reproducible build: pinned base image, fully pinned dependency
# set (--no-deps + pip check), deterministic Python hashing.
FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-deps -r requirements.txt && pip check

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests
COPY data ./data
COPY scripts ./scripts

# The image only builds if every invariant test passes.
RUN python -m pytest

RUN useradd --create-home --uid 10001 engine && mkdir -p /app/out && chown engine /app/out
USER engine

EXPOSE 8080
# Default: price the sample book end to end, then run the throughput benchmark.
CMD ["python", "-m", "bondengine", "run", "--data", "data/sample", "--out", "/app/out", "--bench-n", "10000"]
