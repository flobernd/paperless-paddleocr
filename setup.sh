#!/bin/bash
# Bootstrap paperless-paddleocr inside a paperless-ngx Docker container.
#
# Layout under /custom-cont-init.d/, which the paperless-ngx base image
# runs before starting paperless itself:
#
#   setup.sh
#   paperless-paddleocr/
#     paperless_paddleocr-*.whl
#
# The image runs every file at the top of that directory with bash and skips
# directories, so the wheel goes into the subdirectory.
#
# This script installs the plugin into python3, the interpreter that runs
# paperless. The paperless-ngx image holds the dependencies of the plugin, so
# pip adds the plugin alone.
#
# A pre-built wheel is REQUIRED in the subdirectory - paperless-paddleocr is
# not published to PyPI. The script takes a wheel of any version, and the first
# match wins.
#
# Obtain a wheel with either of:
#   pip wheel --no-deps "git+https://github.com/flobernd/paperless-paddleocr.git@master"
#   docker build -f examples/Dockerfile --target plugin --build-arg PLUGIN_REF=master \
#       -t paddleocr-plugin-builder "https://github.com/flobernd/paperless-paddleocr.git#master"
# The second leaves the wheel in /dist of the image paddleocr-plugin-builder.
#
# An installed plugin is kept, so a restart of the container skips the
# install.

set -euo pipefail

PACKAGE_NAME="paperless-paddleocr"
WHEEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/${PACKAGE_NAME}"
# nullglob drops an unmatched pattern instead of keeping it as a literal.
shopt -s nullglob
WHEELS=("${WHEEL_DIR}"/paperless_paddleocr-*.whl)

if python3 -m pip show "${PACKAGE_NAME}" >/dev/null 2>&1; then
    echo "${PACKAGE_NAME} already installed - skipping pip install"
elif [ ${#WHEELS[@]} -gt 0 ]; then
    echo "=== Installing ${PACKAGE_NAME} from ${WHEELS[0]} ==="
    python3 -m pip install --no-cache-dir "${WHEELS[0]}"
else
    echo "ERROR: no paperless-paddleocr wheel found." >&2
    echo "       Put paperless_paddleocr-*.whl into ${WHEEL_DIR}/." >&2
    echo "       See the section on the bootstrap script in README.md for how to build one." >&2
    exit 1
fi

echo "=== paperless-paddleocr bootstrap complete ==="
