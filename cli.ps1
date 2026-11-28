$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

if (-not (Test-Path (Join-Path $ScriptDir ".venv"))) {
    Write-Host "⚠️  尚未初始化运行环境 (.venv)，请先运行 .\setup.ps1"
    exit 1
}

# Load .env
$EnvPath = Join-Path $ScriptDir ".env"
if (Test-Path $EnvPath) {
    Get-Content $EnvPath | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $parts = $line.Split("=", 2)
            $key = $parts[0].Trim()
            $val = $parts[1].Trim().Trim('"').Trim("'")
            if ($key) {
                [System.Environment]::SetEnvironmentVariable($key, $val, "Process")
            }
        }
    }
}

# Expose uv-managed NVIDIA CUDA/cuDNN DLL directories if installed
$NvidiaBinDirs = Get-ChildItem -Path (Join-Path $ScriptDir ".venv\Lib\site-packages\nvidia\*\bin") -Directory -ErrorAction SilentlyContinue | Select-Object -ExpandProperty FullName
if ($NvidiaBinDirs) {
    $env:PATH = ($NvidiaBinDirs -join ";") + ";" + $env:PATH
}

& uv run --no-sync cli.py @args
