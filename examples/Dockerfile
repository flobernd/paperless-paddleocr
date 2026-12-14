# syntax=docker/dockerfile:1.7
#
# paperless-ngx + paperless-paddleocr, built from a Git ref of the plugin.
#
# Build:
#   docker build \
#     --build-arg PLUGIN_REF=master \
#     -f examples/Dockerfile \
#     -t paperless-paddleocr .
#
# PLUGIN_REF - any tag, branch, or SHA from the plugin repo.
# PAPERLESS_TAG - paperless-ngx base image tag.

ARG PLUGIN_REF=master
ARG PAPERLESS_TAG=latest

# --- Stage 1: build the plugin wheel from source --------------------------
FROM python:3.13-slim AS plugin
ARG PLUGIN_REF
ADD https://github.com/flobernd/paperless-paddleocr.git#${PLUGIN_REF} /src
WORKDIR /src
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
