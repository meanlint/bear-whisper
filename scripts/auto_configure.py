#!/usr/bin/env python3
"""
Hardware auto-detection and optimal configuration CLI for Whisper WebUI.

Can run with plain system Python 3 (before `uv sync`) OR inside `.venv`:
  python3 scripts/auto_configure.py --print-backend
  python3 scripts/auto_configure.py --print-env
  python3 scripts/auto_configure.py --write-local
  python3 scripts/auto_configure.py --dry-run
"""

import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.hardware import detect_hardware, profile_to_dict, recommend_config, write_local_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect hardware and configure Whisper WebUI automatically.")
    parser.add_argument("--backend", type=str, default=None, help="Force backend: cu124, rocm62, or cpu")
    parser.add_argument("--no-python-probe", action="store_true", help="Skip importing torch/ctranslate2 (for pre-install shell checks)")
    parser.add_argument("--print-backend", action="store_true", help="Print only the selected uv extra (cu124 / rocm62 / cpu)")
    parser.add_argument("--print-env", action="store_true", help="Print KEY=VALUE environment hints (e.g. HSA_OVERRIDE_GFX_VERSION)")
    parser.add_argument("--json", action="store_true", help="Print full hardware profile & recommendation as JSON")
    parser.add_argument("--write-local", action="store_true", help="Write optimal overrides to config.local.json5")
    parser.add_argument("--output", type=str, default=os.path.join(PROJECT_ROOT, "config.local.json5"), help="Target path for --write-local")
    parser.add_argument("--dry-run", action="store_true", help="Show recommended settings without writing files")
    args = parser.parse_args()

    profile = detect_hardware(probe_python_libs=not args.no_python_probe)
    rec = recommend_config(profile, force_backend=args.backend)

    if args.print_backend:
        print(rec["uv_extra"])
        return 0

    if args.print_env:
        for k, v in rec["env_hints"].items():
            print(f"{k}={v}")
        return 0

    if args.json:
        print(json.dumps({"profile": profile_to_dict(profile), "recommendation": rec}, indent=2, ensure_ascii=False))
        return 0

    gpu_str = (
        f"{profile.primary_gpu.name} ({profile.primary_gpu.vram_gb:.1f} GB, arch={profile.primary_gpu.arch or 'unknown'})"
        if profile.primary_gpu is not None
        else "无独立 GPU（CPU 模式）"
    )
    print("============================================================")
    print("  🐻 📊 Bear Whisper 硬件自动检测报告")
    print("============================================================")
    print(f"  系统平台 : {profile.os_name} / {profile.arch}" + (" (WSL2)" if profile.is_wsl else ""))
    print(f"  处理器   : {profile.cpu_model} ({profile.physical_cores} 核 / {profile.logical_cores} 线程)")
    print(f"  内存     : {profile.ram_gb:.1f} GB")
    print(f"  主显卡   : {gpu_str}")
    print(f"  加速方案 : {rec['accelerator']}  (uv extra: --extra {rec['uv_extra']})")
    if profile.torch_available:
        print(
            f"  PyTorch  : cuda_available={profile.torch_cuda_available}, "
            f"hip={profile.torch_hip_version}, ctranslate2_cuda={profile.ctranslate2_cuda_count}"
        )
    print("------------------------------------------------------------")
    print("  推荐配置 (config.local.json5):")
    for k, v in rec["config_overrides"].items():
        print(f"    {k}: {v}")
    if rec["env_hints"]:
        print("  推荐环境变量:")
        for k, v in rec["env_hints"].items():
            print(f"    export {k}={v}")
    for note in rec["notes"]:
        print(f"  * {note}")
    print("============================================================")

    if args.write_local and not args.dry_run:
        out_path = write_local_config(args.output, rec, profile)
        print(f"已写入本机优化配置: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
