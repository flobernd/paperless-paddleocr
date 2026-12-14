# Builder image: produces the paperless-paddleocr wheel.
#
# The image holds the wheel in /dist, from where section B of README.md
# copies it for the bootstrap script setup.sh.
#
# Build context is the repo root.
FROM python:3.12-slim

WORKDIR /src

# Build inputs: the package sources plus the files pyproject.toml's metadata
# references (readme + license). Copied explicitly so unrelated repo content
# does not invalidate the layer cache.
COPY pyproject.toml README.md LICENSE ./
COPY paperless_paddleocr ./paperless_paddleocr

# Produce the wheel under /dist.
RUN pip install --no-cache-dir build \
 && python -m build --wheel --outdir /dist
