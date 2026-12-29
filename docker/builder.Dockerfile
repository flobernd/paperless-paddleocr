# Builder image: produces the paperless-paddleocr wheel.
#
# The README of the releases 0.3.0 and 0.3.1 builds this file from the branch
# master and copies the wheel out of /dist for the bootstrap script setup.sh.
#
# Build context is the repo root.
FROM python:3.12-slim

WORKDIR /src

# Build inputs: the package sources plus the files pyproject.toml's metadata
# references (readme + license). Copied explicitly so unrelated repo content
# does not invalidate the layer cache.
COPY pyproject.toml README.md LICENSE ./
COPY paperless_paddleocr ./paperless_paddleocr

RUN pip install --no-cache-dir build \
 && python -m build --wheel --outdir /dist
