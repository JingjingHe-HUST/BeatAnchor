#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${BA_PYTHON:-python}"
CONFIG="${BA_CONFIG:-$PWD/configs/pretrain/BeatAnchor.yaml}"
OUTPUT="${BA_OUTPUT:-$PWD/outputs/seed0}"
COMMAND="${1:-pretrain}"

case "$COMMAND" in
  prepare)
    exec "$PYTHON" -m scripts.prepare_data --data "${BA_DUMP:?Set BA_DUMP}" \
      --peaks "${BA_PEAKS:?Set BA_PEAKS}" --out "$OUTPUT"
    ;;
  export)
    exec "$PYTHON" -m scripts.export_model --out "$OUTPUT" --destination "$OUTPUT/encoder.pt"
    ;;
  pretrain|stage1|stage2)
    STAGE=all
    [[ "$COMMAND" == stage1 ]] && STAGE=1
    [[ "$COMMAND" == stage2 ]] && STAGE=2
    ARGS=(--config "$CONFIG" --out "$OUTPUT" --stage "$STAGE")
    if [[ -n "${BA_DUMP:-}" || -n "${BA_PEAKS:-}" ]]; then
      ARGS+=(--data "${BA_DUMP:?Set BA_DUMP}" --peaks "${BA_PEAKS:?Set BA_PEAKS}")
    fi
    exec "$PYTHON" -m pretrain "${ARGS[@]}"
    ;;
  *) echo "Usage: bash scripts/run.sh <prepare|pretrain|stage1|stage2|export>" >&2; exit 2 ;;
esac
