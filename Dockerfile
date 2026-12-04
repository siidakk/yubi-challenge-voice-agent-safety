# tag for humans, digest for reproducibility: the tag can be re-pushed, the digest cannot
FROM python:3.11.9-slim-bookworm@sha256:8fb099199b9f2d70342674bd9dbccd3ed03a258f26bbd1d556822c6dfc60c317

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# dependencies first so code edits don't bust the pip layer
COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements-dev.txt

COPY pyproject.toml ./
COPY policies ./policies
COPY data ./data
COPY src ./src
COPY tests ./tests

RUN useradd --create-home auditor && mkdir -p /app/out && chown -R auditor /app
USER auditor

# test suite first (invariants must hold before any report is trusted), then the full demo
CMD ["sh", "-c", "python -m pytest && python -m callaudit demo --out out"]
