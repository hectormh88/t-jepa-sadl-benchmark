#!/usr/bin/env bash
set -euo pipefail

# Downloads the official T-JEPA 6-dataset bundle into t-jepa/datasets/
# and verifies the fixed leak-free splits in data_splits/.
#
# Third-party datasets retain their original licenses and are NOT redistributed
# or relicensed by this repository.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASETS_DIR="${ROOT_DIR}/t-jepa/datasets"
TMP_DIR="$(mktemp -d)"

cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

mkdir -p "${DATASETS_DIR}"

echo "[1/3] Downloading official T-JEPA dataset archive via gdown..."
uv run --project "${ROOT_DIR}" gdown 16ZyP1Mvjbu9iNesxXH7zomjnEFM7u4mw -O "${TMP_DIR}/dataset.zip"

echo "[2/3] Extracting datasets into ${DATASETS_DIR}..."
python3 - "${TMP_DIR}/dataset.zip" "${TMP_DIR}/extracted" <<'PY'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1], "r") as zf:
    zf.extractall(sys.argv[2])
PY

REQUIRED_FILES=("adult.csv" "aloi.csv" "helena.arff" "higgs.csv" "housing.csv" "jannis.arff")
for fname in "${REQUIRED_FILES[@]}"; do
    found="$(find "${TMP_DIR}/extracted" -type f -name "${fname}" | head -n 1)"
    if [[ -z "${found}" ]]; then
        echo "ERROR: Expected file '${fname}' not found inside dataset.zip." >&2
        exit 1
    fi
    cp "${found}" "${DATASETS_DIR}/${fname}"
done

echo "[3/3] Verifying fixed 80/10/10 splits (existing data_splits/*.npz are preserved)..."
uv run --project "${ROOT_DIR}" python "${ROOT_DIR}/experiments/prepare_splits.py"

echo "Done! All 6 official T-JEPA datasets are ready in ${DATASETS_DIR}."
