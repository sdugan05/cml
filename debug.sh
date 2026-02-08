#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${BUILD_DIR:-build-debug}"
ENABLE_ASAN=ON
ENABLE_UBSAN=OFF
RUN_BINARY=1
PROGRAM_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-only)
      RUN_BINARY=0
      ;;
    --ubsan)
      ENABLE_UBSAN=ON
      ;;
    --no-asan)
      ENABLE_ASAN=OFF
      ;;
    --build-dir)
      BUILD_DIR="$2"
      shift
      ;;
    --)
      shift
      PROGRAM_ARGS+=("$@")
      break
      ;;
    *)
      PROGRAM_ARGS+=("$1")
      ;;
  esac
  shift
done

cmake -S . -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Debug \
  -DENABLE_ASAN="${ENABLE_ASAN}" \
  -DENABLE_UBSAN="${ENABLE_UBSAN}"

cmake --build "${BUILD_DIR}"

if [[ "${RUN_BINARY}" -eq 1 ]]; then
  "${BUILD_DIR}/tensor" "${PROGRAM_ARGS[@]}"
fi
