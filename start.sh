#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -d "$SCRIPT_DIR/.venv" ]; then
    echo "⚠️  尚未初始化运行环境 (.venv)，正在自动执行 ./setup.sh ..."
    exec "$SCRIPT_DIR/setup.sh"
fi

# Auto-load local .env if present (e.g. HF_TOKEN, WHISPER_WEBUI_LLM_API_KEY, HSA_OVERRIDE_GFX_VERSION)
if [ -f "$SCRIPT_DIR/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/.env"
    set +a
fi

# Expose uv-managed CUDA 12 / cuDNN 9 shared libraries for CTranslate2 / faster-whisper (NVIDIA)
NVIDIA_LIBS=""
for dir in "$SCRIPT_DIR"/.venv/lib/python*/site-packages/nvidia/*/lib; do
    if [ -d "$dir" ]; then
        NVIDIA_LIBS="${NVIDIA_LIBS:+$NVIDIA_LIBS:}$dir"
    fi
done

if [ -n "$NVIDIA_LIBS" ]; then
    export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# Auto-apply ROCm GFX override for AMD RDNA 3 (gfx1101) if unset
if [ -z "${HSA_OVERRIDE_GFX_VERSION:-}" ] && [ -e /dev/kfd ] && command -v rocminfo >/dev/null 2>&1; then
    if rocminfo 2>/dev/null | grep -q "gfx1101"; then
        export HSA_OVERRIDE_GFX_VERSION="11.0.0"
    fi
fi

exec uv run --no-sync app.py "$@"
