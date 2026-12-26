#!/bin/bash

set -euo pipefail

ROOT_DIR="$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")"
REPO_DIR="$(realpath -- "$ROOT_DIR/../..")"
PYTHON="${PYTHON:-python}"
DURATION_MS="${DURATION_MS:-1000}"
# This limit applies to the four scheduler processes within each config experiment.
MAX_PARALLEL="${MAX_PARALLEL:-4}"
CONFIG_DIR="$ROOT_DIR/configs/explore"
OUTPUT_DIR="$ROOT_DIR/.cache/explore"
PID_TABLE="$OUTPUT_DIR/pid_table.csv"

shopt -s nullglob
configs=("$CONFIG_DIR"/*.json)
if (( ${#configs[@]} == 0 )); then
    printf 'No JSON configs found in %s\n' "$CONFIG_DIR" >&2
    exit 1
fi
command -v "$PYTHON" > /dev/null

# Check every destination before launching so an existing run is never overwritten.
mkdir -p -- "$OUTPUT_DIR"
for config in "${configs[@]}"; do
    name="${config##*/}"
    name="${name%.json}"
    if [[ -e "$OUTPUT_DIR/$name" || -e "$OUTPUT_DIR/$name.log" ]]; then
        printf 'Existing result or log for %s; move it before rerunning.\n' "$name" >&2
        exit 1
    fi
done
if [[ ! -s "$PID_TABLE" ]]; then
    printf 'config,pid,profile_dir,log_file\n' > "$PID_TABLE"
fi

# Reuse the SLO CLI parser and runner with a custom cache root; -o remains a basename.
launcher='
import sys
from pathlib import Path
repo_dir = Path(sys.argv.pop(1))
cache_dir = Path(sys.argv.pop(1))
sys.path[:0] = [str(repo_dir), str(repo_dir / "srcs")]
from scripts.dac2027.common.cli import parse_slo_arguments
from scripts.dac2027.common.experiment import run_slo_profile
run_slo_profile(parse_slo_arguments(), cache_dir=cache_dir)
'

for config in "${configs[@]}"; do
    name="${config##*/}"
    name="${name%.json}"
    profile_dir="$OUTPUT_DIR/$name"
    log_file="$OUTPUT_DIR/$name.log"

    nohup "$PYTHON" -u -c "$launcher" "$REPO_DIR" "$OUTPUT_DIR" \
        --output-dir "$name" \
        --duration-ms "$DURATION_MS" \
        --max-parallel "$MAX_PARALLEL" \
        --workload-ar-config "$config" \
        --disable-scenario adas vr \
        --disable-scheduler spatial spatial_resizing spatial_pressure \
        --prefetch-cache-reserve-ratio 0.25 \
        > "$log_file" 2>&1 < /dev/null &
    pid=$!
    printf '"%s",%s,"%s","%s"\n' "${config//\"/\"\"}" "$pid" \
        "${profile_dir//\"/\"\"}" "${log_file//\"/\"\"}" >> "$PID_TABLE"
    printf 'Started %s: PID=%s, log=%s\n' "$name" "$pid" "$log_file"
done

printf 'Launched %s experiments. PID table: %s\n' "${#configs[@]}" "$PID_TABLE"
