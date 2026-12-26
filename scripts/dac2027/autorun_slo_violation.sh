#!/bin/bash

set -euo pipefail

ROOT_DIR="$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")"
PYTHON="${PYTHON:-python}"

# # DMA 1
# PROFILE_NAME="${PROFILE_NAME:-profile_slo_1000ms_dma_1}"
# DURATION_MS="${DURATION_MS:-1000}"
# MAX_PARALLEL="${MAX_PARALLEL:-32}"
# ADAS_CONFIG="${ADAS_CONFIG:-$ROOT_DIR/configs/custom/adas_512_dma_1_icnt_4.json}"
# VR_CONFIG="${VR_CONFIG:-$ROOT_DIR/configs/custom/vr_config.json}"
# AR_CONFIG="${AR_CONFIG:-$ROOT_DIR/configs/custom/ar_512_dma_1_icnt_4.json}"

# # DMA 2
# PROFILE_NAME="${PROFILE_NAME:-profile_slo_1000ms_dma_2}"
# DURATION_MS="${DURATION_MS:-1000}"
# MAX_PARALLEL="${MAX_PARALLEL:-32}"
# ADAS_CONFIG="${ADAS_CONFIG:-$ROOT_DIR/configs/custom/adas_512_dma_2_icnt_4.json}"
# VR_CONFIG="${VR_CONFIG:-$ROOT_DIR/configs/custom/vr_config.json}"
# AR_CONFIG="${AR_CONFIG:-$ROOT_DIR/configs/custom/ar_512_dma_2_icnt_4.json}"

# # DMA 4
# PROFILE_NAME="${PROFILE_NAME:-profile_slo_1000ms_dma_4}"
# DURATION_MS="${DURATION_MS:-1000}"
# MAX_PARALLEL="${MAX_PARALLEL:-32}"
# ADAS_CONFIG="${ADAS_CONFIG:-$ROOT_DIR/configs/custom/adas_512_dma_4_icnt_4.json}"
# VR_CONFIG="${VR_CONFIG:-$ROOT_DIR/configs/custom/vr_config.json}"
# AR_CONFIG="${AR_CONFIG:-$ROOT_DIR/configs/custom/ar_512_dma_4_icnt_4.json}"

# # DMA 2 ICNT 2
# PROFILE_NAME="${PROFILE_NAME:-profile_slo_1000ms_dma_2_icnt_2}"
# DURATION_MS="${DURATION_MS:-1000}"
# MAX_PARALLEL="${MAX_PARALLEL:-32}"
# ADAS_CONFIG="${ADAS_CONFIG:-$ROOT_DIR/configs/custom/adas_512_dma_2_icnt_2.json}"
# AR_CONFIG="${AR_CONFIG:-$ROOT_DIR/configs/custom/ar_512_dma_2_icnt_2.json}"

# DMA 2 ICNT 2 CORE 128GOPS
PROFILE_NAME="${PROFILE_NAME:-profile_slo_1000ms_128_dma_2_icnt_4}"
DURATION_MS="${DURATION_MS:-1000}"
MAX_PARALLEL="${MAX_PARALLEL:-32}"
ADAS_CONFIG="${ADAS_CONFIG:-$ROOT_DIR/configs/custom/adas_128_dma_2_icnt_4.json}"
AR_CONFIG="${AR_CONFIG:-$ROOT_DIR/configs/custom/ar_128_dma_2_icnt_4.json}"
VR_CONFIG="${VR_CONFIG:-$ROOT_DIR/configs/custom/vr_config.json}"

# Profile repeated requests for all scenarios and schedulers before drawing figures.
"$PYTHON" "$ROOT_DIR/run_slo_violation.py" \
    --output-dir "$PROFILE_NAME" \
    --duration-ms "$DURATION_MS" \
    --max-parallel "$MAX_PARALLEL" \
    --workload-adas-config "$ADAS_CONFIG" \
    --workload-vr-config "$VR_CONFIG" \
    --workload-ar-config "$AR_CONFIG" \
    --prefetch-cache-reserve-ratio 0.25 \
    --disable-scenario vr

# Failed profiling stops the script before visualization.
"$PYTHON" "$ROOT_DIR/visualize_slo_violation.py" \
    --profile-dir "$ROOT_DIR/.cache/$PROFILE_NAME"
