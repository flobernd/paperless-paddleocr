# syntax=docker/dockerfile:1.7
#
# paperless-ngx + paperless-paddleocr, built from a Git ref or from a checkout
# of the plugin.
#
# Build from a Git ref:
#   docker build \
#     --build-arg PLUGIN_REF=master \
#     -f examples/Dockerfile \
#     -t paperless-paddleocr .
#
# Build from a checkout, in its top folder:
#   docker build \
#     --build-arg PLUGIN_SRC=. \
#     -f examples/Dockerfile \
#     -t paperless-paddleocr:local .
#
# With --target plugin, the build ends at an image with the wheel in /dist.
#
# PAPERLESS_TAG - paperless-ngx base image tag.
# PLUGIN_REF - any tag, branch, or SHA from the plugin repo.
# PLUGIN_SRC - source of the plugin, by default the plugin repo at PLUGIN_REF.
#   A dot names the build context.

ARG PAPERLESS_TAG=latest
ARG PLUGIN_REF=master
ARG PLUGIN_SRC=https://github.com/flobernd/paperless-paddleocr.git#${PLUGIN_REF}

# --- Stage 1: build the plugin wheel from source --------------------------
FROM python:3.13-slim AS plugin
ARG PLUGIN_SRC
ADD ${PLUGIN_SRC} /src
WORKDIR /src
RUN pip install --no-cache-dir build \
 && python -m build --wheel --outdir /dist

# --- Stage 2: install the plugin onto paperless-ngx -----------------------
FROM ghcr.io/paperless-ngx/paperless-ngx:${PAPERLESS_TAG}

# The plugin goes into python3, the interpreter that runs paperless. The
# image holds the dependencies of the plugin, so pip adds the plugin alone.
COPY --from=plugin /dist/*.whl /tmp/plugin/
RUN python3 -m pip install --no-cache-dir /tmp/plugin/*.whl \
 && rm -rf /tmp/plugin
