#!/usr/bin/env bash
set -Eeuo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$project_dir"
export REPEAT_SFT_ROOT=${REPEAT_SFT_ROOT:-/data/repeat_sft}
python_bin=${EMBEDDING_PYTHON_BIN:-${ACTION_PYTHON_BIN:-"$project_dir/.venv/bin/python"}}
[[ -x "$python_bin" ]] || { echo "Missing embedding GPU environment: $python_bin" >&2; exit 1; }
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
exec "$python_bin" -B -u "$project_dir/dataset/embed_sample_views.py" "$@"
