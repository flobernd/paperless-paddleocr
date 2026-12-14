#!/bin/bash
# Bootstrap paperless-paddleocr inside a paperless-ngx Docker container.
#
# Layout under /custom-cont-init.d/, which the paperless-ngx base image
# runs before starting paperless itself:
#
#   setup.sh
#   paperless-paddleocr/
#     paperless-paddleocr.tar.gz or paperless_paddleocr-*.whl
#
# The image runs every file at the top of that directory with bash and skips
# directories, so the artifact goes into the subdirectory.
#
# This script installs the plugin into the interpreter that runs paperless.
# The paperless-ngx image holds the dependencies of the plugin, so pip adds
# the plugin alone.
#
# A pre-built artifact is REQUIRED in the subdirectory - paperless-paddleocr
# is not published to PyPI. The script supports both shapes:
#   * paperless-paddleocr.tar.gz   (sdist)
#   * paperless_paddleocr-*.whl    (wheel - any version, first match wins)
#
# Obtain a wheel with either of:
#   pip wheel --no-deps "git+https://github.com/flobernd/paperless-paddleocr.git@master"
#   docker build -f docker/builder.Dockerfile -t paddleocr-plugin-builder \
#       "https://github.com/flobernd/paperless-paddleocr.git#master"
# The second leaves the wheel in /dist of the image paddleocr-plugin-builder.
#
# An installed plugin is kept, so a restart of the container skips the
# install.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARTIFACT_DIR="${SCRIPT_DIR}/paperless-paddleocr"
# The sdist before the first wheel, and the subdirectory before the
# script's own directory, where earlier releases put the artifact. nullglob
# drops an unmatched wheel pattern instead of keeping it as a literal.
ARTIFACTS=()
shopt -s nullglob
for dir in "${ARTIFACT_DIR}" "${SCRIPT_DIR}"; do
    if [ -f "${dir}/paperless-paddleocr.tar.gz" ]; then
        ARTIFACTS+=("${dir}/paperless-paddleocr.tar.gz")
    fi
    ARTIFACTS+=("${dir}"/paperless_paddleocr-*.whl)
done
shopt -u nullglob

# shellcheck disable=SC2015 # echo does not fail, so command -v runs only without the venv
PY=$([ -x /usr/src/paperless/.venv/bin/python ] && echo /usr/src/paperless/.venv/bin/python || command -v python3)

PACKAGE_NAME="paperless-paddleocr"

if "${PY}" -m pip show "${PACKAGE_NAME}" >/dev/null 2>&1; then
    echo "${PACKAGE_NAME} already installed - skipping pip install"
elif [ ${#ARTIFACTS[@]} -gt 0 ]; then
    echo "=== Installing ${PACKAGE_NAME} from ${ARTIFACTS[0]} ==="
    "${PY}" -m pip install --no-cache-dir "${ARTIFACTS[0]}"
else
    echo "ERROR: no paperless-paddleocr artifact found." >&2
    echo "       Put paperless-paddleocr.tar.gz or paperless_paddleocr-*.whl into ${ARTIFACT_DIR}/." >&2
    echo "       See the section on the bootstrap script in README.md for how to build one." >&2
    exit 1
fi

echo "=== paperless-paddleocr bootstrap complete ==="
