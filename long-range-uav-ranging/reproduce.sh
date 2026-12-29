#!/usr/bin/env bash
# Run from an activated Python environment with requirements.txt installed.
set -euo pipefail
cd -- "$(dirname -- "$0")"
cache="${UAVRANGE_CACHE:-.cache}"
out="${1:-data/long-xyz}"
if [[ -e "$out" ]]; then
    echo "Output exists. Use python -m uavrange verify '$out' or supply a fresh directory." >&2
    exit 2
fi
python -m uavrange prepare --cache "$cache" --out "$out" \
    --band long --per-cell 20 --val-group train_seq_0006 --val-group train_seq_0022
python -m uavrange verify "$out"
UAVRANGE_CACHE="$cache" UAVRANGE_LIVE_CACHE="$cache/anti" python -m unittest discover -s tests -v
