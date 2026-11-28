param(
    [ValidateSet("", "cu124", "cpu")]
    [string]$Backend = "",
    [switch]$Reconfigure
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "============================================================"
Write-Host "  🐻 📊 Bear Whisper — Windows 自动硬件检测与一键部署"
Write-Host "============================================================"

# 1. Check ffmpeg
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Warning "未检测到 ffmpeg！请先安装 ffmpeg（推荐运行: winget install Gyan.FFmpeg），安装后重开终端再执行本脚本。"
    exit 1
}

# 2. Check / install uv
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    $LocalUv = Join-Path $env:USERPROFILE ".local\bin"
    if (Test-Path (Join-Path $LocalUv "uv.exe")) {
        $env:PATH = "$LocalUv;$env:PATH"
    } else {
        Write-Host "📦 未检测到 uv，正在自动安装 uv..."
        powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
        $env:PATH = "$LocalUv;$env:USERPROFILE\.cargo\bin;$env:PATH"
    }
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Error "uv 安装失败或未加入 PATH，请重启终端后重试。"
    exit 1
}

# 3. Detect GPU backend on Windows
$SelectedBackend = $Backend
if (-not $SelectedBackend) {
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $SelectedBackend = "cu124"
    } else {
        $SelectedBackend = "cpu"
        $Gpus = Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name
        if ($Gpus -match "AMD|Radeon") {
            Write-Host ""
            Write-Warning "检测到 Windows 下的 AMD Radeon 显卡 ($($Gpus -join ', '))。"
            Write-Host "💡 提示：原生 Windows 下将以 CPU 高速模式部署（faster-whisper int8 + Parakeet ONNX）。"
            Write-Host "   若想启用 AMD GPU 硬件加速，建议在 Windows 11 中使用 WSL2 (Ubuntu) + ROCm 运行 ./setup.sh（详见 DEPLOY.md）。"
            Write-Host ""
        }
    }
}

Write-Host "🔍 选定计算后端: $SelectedBackend"

# 4. Sync environment with uv
if (-not $Reconfigure) {
    $PyprojectText = Get-Content (Join-Path $ScriptDir "pyproject.toml") -Raw
    if ($PyprojectText -match "\[project\.optional-dependencies\]" -and $PyprojectText -match "(?m)^$SelectedBackend\s*=") {
        Write-Host "📦 正在运行 uv sync --python 3.11 --extra $SelectedBackend ..."
        uv sync --python 3.11 --extra $SelectedBackend
    } else {
        Write-Host "📦 正在运行 uv sync --python 3.11 ..."
        uv sync --python 3.11
    }
}

# 5. Prepare .env
$EnvPath = Join-Path $ScriptDir ".env"
$EnvExample = Join-Path $ScriptDir ".env.example"
if (-not (Test-Path $EnvPath) -and (Test-Path $EnvExample)) {
    Copy-Item $EnvExample $EnvPath
    Write-Host "📝 已生成 .env 配置文件（请按需填入 HF_TOKEN 或 LLM API 密钥）"
}

# 6. Auto-detect runtime hardware & generate config.local.json5
if ($Backend) {
    uv run --no-sync python scripts/auto_configure.py --backend $Backend --write-local
} else {
    uv run --no-sync python scripts/auto_configure.py --write-local
}

Write-Host ""
Write-Host "✅ 部署完成！运行以下命令启动中文 WebUI："
Write-Host "   .\start.ps1"
Write-Host ""
Write-Host "💡 如需命令行批量转写："
Write-Host "   .\cli.ps1 视频文件.mp4"
