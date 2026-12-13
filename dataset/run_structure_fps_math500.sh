#!/usr/bin/env bash
set -Eeuo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$project_dir"
export REPEAT_SFT_ROOT=${REPEAT_SFT_ROOT:-/data/repeat_sft}
if [[ -L /data && "$REPEAT_SFT_ROOT" == /data/* ]]; then
    REPEAT_SFT_ROOT=$(realpath -e -- "$REPEAT_SFT_ROOT")
fi
python_bin=${VLLM_PYTHON_BIN:-"$REPEAT_SFT_ROOT/venvs/vllm-0.11.0/bin/python"}
if [[ ! -x "$python_bin" ]]; then
    echo "Missing vLLM environment: $python_bin; follow VLLM_EVALUATION.md" >&2
    exit 1
fi
exec "$python_bin" -B -u "$project_dir/dataset/evaluate_structure_fps.py" "$@"
