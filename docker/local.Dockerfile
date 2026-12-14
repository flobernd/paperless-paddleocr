# syntax=docker/dockerfile:1.7
#
# paperless-ngx + paperless-paddleocr from the local checkout, for local
# verification, such as a run of tests/smoke_paperless.py against a change
# before it is pushed. It follows examples/Dockerfile, which fetches the
# plugin from GitHub.
#
# Build from the repository root:
#   docker build -f docker/local.Dockerfile -t paperless-paddleocr:local .
#
# PAPERLESS_TAG - paperless-ngx base image tag.

ARG PAPERLESS_TAG=latest

# --- Stage 1: build the plugin wheel from the local sources ----------------
FROM python:3.13-slim AS plugin
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY paperless_paddleocr ./paperless_paddleocr
RUN pip install --no-cache-dir build \
 && python -m build --wheel --outdir /dist

# --- Stage 2: install the plugin onto paperless-ngx -----------------------
FROM ghcr.io/paperless-ngx/paperless-ngx:${PAPERLESS_TAG}

# The plugin goes into the interpreter that runs paperless. The image holds
# the dependencies of the plugin, so pip adds the plugin alone.
COPY --from=plugin /dist/*.whl /tmp/plugin/
RUN PY=$([ -x /usr/src/paperless/.venv/bin/python ] && echo /usr/src/paperless/.venv/bin/python || command -v python3) \
 && "$PY" -m pip install --no-cache-dir /tmp/plugin/*.whl \
 && rm -rf /tmp/plugin
