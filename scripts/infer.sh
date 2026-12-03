#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

GPU="${1:-0}"
CHECKPOINT="${2:?Usage: scripts/infer.sh GPU CHECKPOINT TEST_DATA_ROOT [OUTPUT]}"
TEST_DATA_ROOT="${3:?Usage: scripts/infer.sh GPU CHECKPOINT TEST_DATA_ROOT [OUTPUT]}"
OUTPUT="${4:-outputs/inference}"
PYTHON_BIN="${PYTHON_BIN:-python}"

CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" infer.py \
  --config config/stage2.yaml \
  --checkpoint "${CHECKPOINT}" \
  --data-root "${TEST_DATA_ROOT}" \
  --output "${OUTPUT}"
