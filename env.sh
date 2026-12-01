# Activate the project's isolated environment for THIS terminal only.
# Usage (from anywhere):   source ~/unlearning/env.sh
# Nothing here is persisted: no ~/.bashrc edits, no global environment changes.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_ROOT
export HF_HOME="$PROJECT_ROOT/cache/huggingface"     # models, datasets, HF login token
export ARTIFACT_DIR="$PROJECT_ROOT/artifacts"         # activations, directions, LoRA adapters
export PIP_CACHE_DIR="$PROJECT_ROOT/cache/pip"
export TORCH_HOME="$PROJECT_ROOT/cache/torch"
export MPLCONFIGDIR="$PROJECT_ROOT/cache/matplotlib"
export XDG_CACHE_HOME="$PROJECT_ROOT/cache/xdg"       # catch-all for tools that use ~/.cache
export PYTHONUNBUFFERED=1                             # live progress in logs

mkdir -p "$HF_HOME" "$ARTIFACT_DIR" "$PIP_CACHE_DIR" "$TORCH_HOME" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$PROJECT_ROOT/logs"

if [ ! -f "$PROJECT_ROOT/.venv/bin/activate" ]; then
    echo "No .venv found in $PROJECT_ROOT - create it first:  python3 -m venv $PROJECT_ROOT/.venv" >&2
    return 1 2>/dev/null || exit 1
fi
source "$PROJECT_ROOT/.venv/bin/activate"

# follow [name]  - live view of logs/<name>.log, or of the newest log if no name is given (Ctrl+C to stop)
follow() {
    local f
    if [ -n "$1" ]; then f="$PROJECT_ROOT/logs/${1%.log}.log"; else f="$(ls -t "$PROJECT_ROOT"/logs/*.log 2>/dev/null | head -1)"; fi
    [ -f "$f" ] || { echo "no such log: ${f:-logs/ is empty}" >&2; return 1; }
    echo "== following $f  (Ctrl+C to stop) =="
    tail -n 40 -F "$f"
}

echo "Project env active: $PROJECT_ROOT"
echo "  python       = $(command -v python)"
echo "  HF_HOME      = $HF_HOME"
echo "  ARTIFACT_DIR = $ARTIFACT_DIR"
