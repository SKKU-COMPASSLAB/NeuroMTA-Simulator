#!/bin/bash

set -euo pipefail

ROOT_DIR="$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")"
PYTHON="${PYTHON:-python}"

# # CCG 512GOPS / 1 DRAM Ch per DMA / ICNT Speedup 4x
# PROFILE_NAME="profile_512_dma_1_icnt_4"
# ADAS_CONFIG="$ROOT_DIR/configs/custom/adas_512_dma_1_icnt_4.json"
# AR_CONFIG="$ROOT_DIR/configs/custom/ar_512_dma_1_icnt_4.json"
# VR_CONFIG="$ROOT_DIR/configs/custom/vr_config.json"

# # CCG 512GOPS / 2 DRAM Ch per DMA / ICNT Speedup 4x
# PROFILE_NAME="profile_512_dma_2_icnt_4"
# ADAS_CONFIG="$ROOT_DIR/configs/custom/adas_512_dma_2_icnt_4.json"
# AR_CONFIG="$ROOT_DIR/configs/custom/ar_512_dma_2_icnt_4.json"
# VR_CONFIG="$ROOT_DIR/configs/custom/vr_config.json"

# # CCG 512GOPS / 4 DRAM Ch per DMA / ICNT Speedup 4x
# PROFILE_NAME="profile_512_dma_4_icnt_4"
# ADAS_CONFIG="$ROOT_DIR/configs/custom/adas_512_dma_4_icnt_4.json"
# AR_CONFIG="$ROOT_DIR/configs/custom/ar_512_dma_4_icnt_4.json"
# VR_CONFIG="$ROOT_DIR/configs/custom/vr_config.json"

# # CCG 512GOPS / 2 DRAM Ch per DMA / ICNT Speedup 2x
# PROFILE_NAME="profile_512_dma_2_icnt_2"
# ADAS_CONFIG="$ROOT_DIR/configs/custom/adas_512_dma_2_icnt_2.json"
# AR_CONFIG="$ROOT_DIR/configs/custom/ar_512_dma_2_icnt_2.json"
# VR_CONFIG="$ROOT_DIR/configs/custom/vr_config.json"


# Profile all scenarios and schedulers using the selected workload configs.
"$PYTHON" "$ROOT_DIR/run_profile.py" \
    --output-dir "$PROFILE_NAME" \
    --workload-adas-config "$ADAS_CONFIG" \
    --workload-vr-config "$VR_CONFIG" \
    --workload-ar-config "$AR_CONFIG" \
    --prefetch-cache-reserve-ratio 0.25

# Generate figures only after profiling completes successfully.
"$PYTHON" "$ROOT_DIR/visualize_profile.py" \
    --profile-dir "$ROOT_DIR/.cache/$PROFILE_NAME"
