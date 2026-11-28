#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

FORCE_BACKEND=""
RECONFIGURE_ONLY=0
SKIP_SYNC=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend)
            FORCE_BACKEND="${2:-}"
            shift 2
            ;;
        --reconfigure)
            RECONFIGURE_ONLY=1
            SKIP_SYNC=1
            shift
            ;;
        --help|-h)
            cat <<'EOF'
Whisper WebUI 一键自动检测与部署脚本 (Linux / WSL2 / macOS)

用法:
  ./setup.sh                      # 自动检测硬件(NVIDIA/AMD ROCm/CPU)并完成依赖安装与优化配置
  ./setup.sh --backend rocm62     # 强制安装 AMD ROCm 6.2 GPU 版 (Linux / WSL2)
  ./setup.sh --backend cu124      # 强制安装 NVIDIA CUDA 12.4 GPU 版
  ./setup.sh --backend cpu        # 强制安装 CPU 版
  ./setup.sh --reconfigure        # 仅重新检测硬件并刷新 config.local.json5，不重装依赖
EOF
            exit 0
            ;;
        *)
            echo "未知参数: $1 (使用 --help 查看用法)" >&2
            exit 1
            ;;
    esac
done

echo "============================================================"
echo "  🐻 📊 Bear Whisper — 自动硬件检测与一键部署"
echo "============================================================"

# 1. Check ffmpeg
if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "⚠️  未检测到 ffmpeg！请先安装 ffmpeg："
    echo "   - Arch Linux : sudo pacman -S ffmpeg"
    echo "   - Ubuntu/WSL : sudo apt update && sudo apt install -y ffmpeg"
    echo "   - Fedora     : sudo dnf install -y ffmpeg"
    echo "   - macOS      : brew install ffmpeg"
    exit 1
fi

# 2. Check / auto-install uv
if ! command -v uv >/dev/null 2>&1; then
    if [ -x "$HOME/.local/bin/uv" ]; then
        export PATH="$HOME/.local/bin:$PATH"
    else
        echo "📦 未检测到 uv，正在自动安装 uv..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    fi
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "❌ uv 安装失败或未在 PATH 中，请手动安装：https://docs.astral.sh/uv/" >&2
    exit 1
fi

# 3. Pick Python 3 for pre-install hardware detection
PYTHON_BIN=""
if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
fi

# 4. Determine backend (cu124 / rocm62 / cpu)
if [ -n "$FORCE_BACKEND" ]; then
    DETECTED_BACKEND="$FORCE_BACKEND"
elif [ -n "$PYTHON_BIN" ]; then
    DETECTED_BACKEND="$("$PYTHON_BIN" "$SCRIPT_DIR/scripts/auto_configure.py" --no-python-probe --print-backend)"
else
    if command -v nvidia-smi >/dev/null 2>&1; then
        DETECTED_BACKEND="cu124"
    elif [ -e /dev/kfd ] || command -v rocminfo >/dev/null 2>&1; then
        DETECTED_BACKEND="rocm62"
    else
        DETECTED_BACKEND="cpu"
    fi
fi

echo "🔍 选定计算后端: $DETECTED_BACKEND"

# 5. Install Python 3.11 + dependencies via uv
if [ "$SKIP_SYNC" -eq 0 ]; then
    # Check whether pyproject.toml defines portable extras (cu124/rocm62/cpu)
    if grep -qE '^\[project\.optional-dependencies\]' "$SCRIPT_DIR/pyproject.toml" && grep -qE "^${DETECTED_BACKEND}\s*=" "$SCRIPT_DIR/pyproject.toml"; then
        echo "📦 正在使用 uv sync --extra ${DETECTED_BACKEND} 同步运行环境..."
        uv sync --python 3.11 --extra "$DETECTED_BACKEND"
    else
        echo "📦 正在使用 uv sync 同步运行环境..."
        uv sync --python 3.11
    fi
fi

# 6. Load existing .env if present (so auto_configure detects HF_TOKEN)
if [ -f "$SCRIPT_DIR/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/.env"
    set +a
elif [ -f "$SCRIPT_DIR/.env.example" ]; then
    cp "$SCRIPT_DIR/.env.example" "$SCRIPT_DIR/.env"
    chmod 600 "$SCRIPT_DIR/.env"
    echo "📝 已生成 .env 配置文件（请按需填入 HF_TOKEN 或 LLM API 密钥）"
fi

# 7. Export ROCm GFX override if needed before probing PyTorch runtime
ENV_HINTS="$(uv run --no-sync python "$SCRIPT_DIR/scripts/auto_configure.py" --no-python-probe ${FORCE_BACKEND:+--backend "$FORCE_BACKEND"} --print-env || true)"
if [ -n "$ENV_HINTS" ]; then
    while IFS= read -r kv; do
        [ -z "$kv" ] && continue
        key="${kv%%=*}"
        val="${kv#*=}"
        if [ -z "${!key:-}" ]; then
            export "$key=$val"
        fi
        # Persist ROCm env hint into .env if not already configured
        if [ -f "$SCRIPT_DIR/.env" ] && ! grep -qE "^[[:space:]]*${key}=" "$SCRIPT_DIR/.env"; then
            printf '\n# Auto-configured for detected AMD GPU\n%s=%s\n' "$key" "$val" >> "$SCRIPT_DIR/.env"
            echo "📝 已将 ${key}=${val} 写入 .env"
        fi
    done <<< "$ENV_HINTS"
fi

# 8. Probe full runtime (PyTorch CUDA/ROCm + CTranslate2) and generate config.local.json5
if [ -n "$FORCE_BACKEND" ]; then
    uv run --no-sync python "$SCRIPT_DIR/scripts/auto_configure.py" --backend "$FORCE_BACKEND" --write-local
else
    uv run --no-sync python "$SCRIPT_DIR/scripts/auto_configure.py" --write-local
fi

echo ""
echo "✅ 部署完成！运行以下命令启动中文 WebUI："
echo "   ./start.sh"
echo ""
echo "💡 如需命令行批量转写："
echo "   ./cli.sh 视频文件.mp4"
