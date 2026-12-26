#!/bin/bash

set -euo pipefail

ROOT_DIR="$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")"
PYTHON="${PYTHON:-python}"

PROFILE_NAME="profile_14"
ADAS_CONFIG="$ROOT_DIR/configs/custom_adas_config.json"
VR_CONFIG="$ROOT_DIR/configs/custom_vr_config.json"
AR_CONFIG="$ROOT_DIR/configs/custom_ar_config.json"

# Profile all scenarios and schedulers using the selected workload configs.
"$PYTHON" "$ROOT_DIR/run_profile.py" \
    --output-dir "$PROFILE_NAME" \
    --workload-adas-config "$ADAS_CONFIG" \
    --workload-vr-config "$VR_CONFIG" \
    --workload-ar-config "$AR_CONFIG"

# Generate figures only after profiling completes successfully.
"$PYTHON" "$ROOT_DIR/visualize.py" \
    --profile-dir "$ROOT_DIR/.cache/$PROFILE_NAME"
