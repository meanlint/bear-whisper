"""
Cross-platform hardware detection & optimal configuration recommender for Whisper WebUI.

Zero third-party dependencies so it can run BEFORE `uv sync` (using system Python) to select
the right PyTorch backend (`cu124`, `rocm62`, or `cpu`), and AGAIN inside `.venv` to inspect
exact PyTorch / CUDA / ROCm / CTranslate2 capabilities and generate `config.local.json5`.
"""

from dataclasses import asdict, dataclass, field
import json
import os
import platform
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class GpuDeviceInfo:
    vendor: str  # "nvidia", "amd", "apple", "intel", "unknown"
    name: str
    vram_gb: float = 0.0
    arch: str = ""  # e.g. "sm_89", "gfx1101"


@dataclass
class HardwareProfile:
    os_name: str  # "linux", "windows", "darwin"
    arch: str  # "x86_64", "arm64", ...
    is_wsl: bool = False
    cpu_model: str = "Unknown CPU"
    logical_cores: int = 4
    physical_cores: int = 2
    ram_gb: float = 8.0
    gpus: List[GpuDeviceInfo] = field(default_factory=list)
    torch_available: bool = False
    torch_cuda_available: bool = False
    torch_hip_version: Optional[str] = None
    torch_mps_available: bool = False
    ctranslate2_cuda_count: int = 0
    rocm_runtime_detected: bool = False
    has_hf_token: bool = False

    @property
    def primary_gpu(self) -> Optional[GpuDeviceInfo]:
        for vendor in ("nvidia", "amd", "apple"):
            matches = [g for g in self.gpus if g.vendor == vendor]
            if matches:
                return max(matches, key=lambda g: g.vram_gb)
        return self.gpus[0] if self.gpus else None


def _run_cmd(cmd: List[str], timeout: float = 4.0) -> str:
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.stdout or ""
    except Exception:
        return ""


def _detect_is_wsl(os_name: str) -> bool:
    if os_name != "linux":
        return False
    try:
        with open("/proc/version", "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read().lower()
            return "microsoft" in txt or "wsl" in txt
    except OSError:
        return False


def _detect_cpu_and_ram(os_name: str) -> Tuple[str, int, int, float]:
    logical = os.cpu_count() or 4
    physical = max(1, logical // 2)
    cpu_model = platform.processor() or "Unknown CPU"
    ram_gb = 8.0

    if os_name == "linux":
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                core_ids = set()
                phys_id = "0"
                for line in f:
                    if line.startswith("model name") and ":" in line:
                        cpu_model = line.split(":", 1)[1].strip()
                    elif line.startswith("physical id") and ":" in line:
                        phys_id = line.split(":", 1)[1].strip()
                    elif line.startswith("core id") and ":" in line:
                        core_ids.add((phys_id, line.split(":", 1)[1].strip()))
                if core_ids:
                    physical = len(core_ids)
        except OSError:
            pass
        try:
            with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        ram_gb = round(kb / (1024 * 1024), 1)
                        break
        except (OSError, ValueError):
            pass

    elif os_name == "darwin":
        out = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
        if out:
            cpu_model = out
        phys_out = _run_cmd(["sysctl", "-n", "hw.physicalcpu"]).strip()
        if phys_out.isdigit():
            physical = int(phys_out)
        mem_out = _run_cmd(["sysctl", "-n", "hw.memsize"]).strip()
        if mem_out.isdigit():
            ram_gb = round(int(mem_out) / (1024 ** 3), 1)

    elif os_name == "windows":
        ps_out = _run_cmd(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores | ConvertTo-Json -Compress)",
            ],
            timeout=6.0,
        ).strip()
        if ps_out:
            try:
                info = json.loads(ps_out)
                if info.get("Name"):
                    cpu_model = str(info["Name"]).strip()
                if info.get("NumberOfCores"):
                    physical = int(info["NumberOfCores"])
            except Exception:
                pass
        mem_out = _run_cmd(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
            ],
            timeout=6.0,
        ).strip()
        if mem_out.isdigit():
            ram_gb = round(int(mem_out) / (1024 ** 3), 1)

    return cpu_model, logical, max(1, physical), ram_gb


def _detect_nvidia_gpus() -> List[GpuDeviceInfo]:
    if not shutil.which("nvidia-smi"):
        return []
    out = _run_cmd(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        timeout=5.0,
    )
    gpus: List[GpuDeviceInfo] = []
    for line in out.splitlines():
        line = line.strip()
        if not line or "," not in line:
            continue
        name, mem_str = [p.strip() for p in line.split(",", 1)]
        try:
            vram_gb = round(float(mem_str) / 1024.0, 1)
        except ValueError:
            vram_gb = 0.0
        gpus.append(GpuDeviceInfo(vendor="nvidia", name=name, vram_gb=vram_gb))
    return gpus


def _infer_amd_gfx_from_name(name: str) -> str:
    low = (name or "").lower()
    if any(k in low for k in ("7800 xt", "7700 xt", "navi 32", "rx 7800", "rx 7700")):
        return "gfx1101"
    if any(k in low for k in ("7900", "navi 31")):
        return "gfx1100"
    if any(k in low for k in ("7600", "navi 33")):
        return "gfx1102"
    if any(k in low for k in ("6950", "6900", "6800", "navi 21")):
        return "gfx1030"
    if any(k in low for k in ("6750", "6700", "navi 22")):
        return "gfx1031"
    if any(k in low for k in ("6650", "6600", "navi 23")):
        return "gfx1032"
    return ""


def _detect_amd_gpus_linux() -> Tuple[List[GpuDeviceInfo], bool]:
    gpus: List[GpuDeviceInfo] = []
    rocm_detected = os.path.exists("/dev/kfd") or os.path.isdir("/opt/rocm") or bool(shutil.which("rocminfo"))

    # 1. Try rocminfo first (reports exact gfx architecture like gfx1101 and marketing name)
    if shutil.which("rocminfo"):
        out = _run_cmd(["rocminfo"], timeout=5.0)
        blocks = re.split(r"Agent\s+\d+", out)
        for blk in blocks:
            if "Device Type:" not in blk or "GPU" not in blk:
                continue
            arch_m = re.search(r"Name:\s*(gfx\w+)", blk)
            mkt_m = re.search(r"Marketing Name:\s*(.+)", blk)
            arch = arch_m.group(1).strip() if arch_m else ""
            mkt = mkt_m.group(1).strip() if mkt_m else (arch or "AMD Radeon GPU")
            # Skip tiny integrated graphics if a discrete card exists (still collect with VRAM)
            vram_gb = 0.0
            pool_matches = re.findall(r"Size:\s*(\d+)\s*\(0x[0-9a-fA-F]+\)\s*KB", blk)
            if pool_matches:
                # Largest pool is usually VRAM
                vram_kb = max(int(x) for x in pool_matches)
                vram_gb = round(vram_kb / (1024 * 1024), 1)
            gpus.append(GpuDeviceInfo(vendor="amd", name=mkt, vram_gb=vram_gb, arch=arch))
            rocm_detected = True

    # 2. Supplement VRAM / discrete GPU detection from /sys/class/drm + lspci
    if not gpus or all(g.vram_gb <= 0 for g in gpus):
        drm_vrams: List[float] = []
        drm_root = "/sys/class/drm"
        if os.path.isdir(drm_root):
            for entry in sorted(os.listdir(drm_root)):
                if not re.fullmatch(r"card\d+", entry):
                    continue
                vendor_file = os.path.join(drm_root, entry, "device", "vendor")
                vram_file = os.path.join(drm_root, entry, "device", "mem_info_vram_total")
                try:
                    with open(vendor_file, "r", encoding="utf-8") as vf:
                        if vf.read().strip().lower() != "0x1002":
                            continue
                    if os.path.isfile(vram_file):
                        with open(vram_file, "r", encoding="utf-8") as mf:
                            vram_bytes = int(mf.read().strip())
                            drm_vrams.append(round(vram_bytes / (1024 ** 3), 1))
                except (OSError, ValueError):
                    continue

        if gpus and drm_vrams:
            # Fill missing VRAM from sysfs
            for gpu, vram in zip(gpus, sorted(drm_vrams, reverse=True)):
                if gpu.vram_gb <= 0:
                    gpu.vram_gb = vram
        elif not gpus:
            lspci_out = _run_cmd(["lspci"], timeout=4.0)
            amd_lines = [
                ln for ln in lspci_out.splitlines()
                if ("vga" in ln.lower() or "3d" in ln.lower() or "display" in ln.lower())
                and ("amd" in ln.lower() or "ati" in ln.lower() or "radeon" in ln.lower())
            ]
            for idx, ln in enumerate(amd_lines):
                name = ln.split(":", 2)[-1].strip() if ":" in ln else ln.strip()
                vram = drm_vrams[idx] if idx < len(drm_vrams) else 0.0
                # Default heuristic for known cards if sysfs unreadable (e.g. WSL2)
                if vram <= 0 and "7800 xt" in name.lower():
                    vram = 16.0
                gpus.append(
                    GpuDeviceInfo(
                        vendor="amd",
                        name=name,
                        vram_gb=vram,
                        arch=_infer_amd_gfx_from_name(name),
                    )
                )

    # Filter out small integrated GPUs (<=2 GB) if a discrete AMD GPU (>=4 GB) is present
    discrete = [g for g in gpus if g.vram_gb >= 4.0]
    if discrete:
        gpus = discrete

    return gpus, rocm_detected


def _detect_gpus_windows() -> List[GpuDeviceInfo]:
    ps_out = _run_cmd(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Json -Compress",
        ],
        timeout=6.0,
    ).strip()
    if not ps_out:
        return []
    try:
        parsed = json.loads(ps_out)
        if isinstance(parsed, dict):
            parsed = [parsed]
    except Exception:
        return []

    gpus: List[GpuDeviceInfo] = []
    for item in parsed:
        name = str(item.get("Name") or "").strip()
        if not name:
            continue
        low = name.lower()
        if "nvidia" in low:
            vendor = "nvidia"
        elif "amd" in low or "radeon" in low:
            vendor = "amd"
        elif "intel" in low:
            vendor = "intel"
        else:
            vendor = "unknown"
        # Note: Win32_VideoController AdapterRAM overflows at 4 GB (uint32); keep heuristic fallback
        raw_ram = item.get("AdapterRAM") or 0
        vram_gb = round(float(raw_ram) / (1024 ** 3), 1) if raw_ram else 0.0
        if vendor == "amd" and "7800 xt" in low and vram_gb < 15.0:
            vram_gb = 16.0
        elif vendor == "amd" and "7900 xtx" in low and vram_gb < 20.0:
            vram_gb = 24.0
        elif vendor == "amd" and "7900 xt" in low and vram_gb < 18.0:
            vram_gb = 20.0
        gpus.append(GpuDeviceInfo(vendor=vendor, name=name, vram_gb=vram_gb, arch=_infer_amd_gfx_from_name(name)))
    return gpus


def detect_hardware(probe_python_libs: bool = True) -> HardwareProfile:
    sys_name = platform.system().lower()
    os_name = "darwin" if sys_name == "darwin" else ("windows" if sys_name == "windows" else "linux")
    arch = platform.machine().lower()
    is_wsl = _detect_is_wsl(os_name)
    cpu_model, logical_cores, physical_cores, ram_gb = _detect_cpu_and_ram(os_name)

    gpus: List[GpuDeviceInfo] = []
    rocm_detected = False

    # OS-level GPU probing
    nvidia_gpus = _detect_nvidia_gpus()
    gpus.extend(nvidia_gpus)

    if os_name == "linux":
        amd_gpus, rocm_detected = _detect_amd_gpus_linux()
        gpus.extend(amd_gpus)
    elif os_name == "windows":
        win_gpus = _detect_gpus_windows()
        for wg in win_gpus:
            if wg.vendor == "nvidia" and nvidia_gpus:
                continue
            gpus.append(wg)
    elif os_name == "darwin" and ("arm" in arch or "aarch64" in arch):
        gpus.append(GpuDeviceInfo(vendor="apple", name=cpu_model or "Apple Silicon GPU", vram_gb=ram_gb))

    torch_available = False
    torch_cuda_available = False
    torch_hip_version: Optional[str] = None
    torch_mps_available = False
    ct2_cuda_count = 0

    if probe_python_libs:
        try:
            import torch

            torch_available = True
            torch_hip_version = getattr(torch.version, "hip", None)
            torch_cuda_available = bool(torch.cuda.is_available())
            if hasattr(torch.backends, "mps"):
                torch_mps_available = bool(torch.backends.mps.is_available())

            if torch_cuda_available:
                torch_gpus: List[GpuDeviceInfo] = []
                for idx in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(idx)
                    vram_gb = round(props.total_memory / (1024 ** 3), 1)
                    vendor = "amd" if torch_hip_version else "nvidia"
                    gcn_arch = getattr(props, "gcnArchName", "") or ""
                    gfx = gcn_arch.split(":")[0] if gcn_arch else _infer_amd_gfx_from_name(props.name)
                    if vendor == "nvidia":
                        gfx = f"sm_{props.major}{props.minor}"
                    torch_gpus.append(GpuDeviceInfo(vendor=vendor, name=props.name, vram_gb=vram_gb, arch=gfx))
                if torch_gpus:
                    # Prefer exact PyTorch runtime GPU info
                    gpus = torch_gpus
                    if torch_hip_version:
                        rocm_detected = True
        except Exception:
            pass

        try:
            import ctranslate2

            ct2_cuda_count = int(ctranslate2.get_cuda_device_count())
        except Exception:
            ct2_cuda_count = 0

    has_hf_token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HK_ACCESS_TOKEN"))
    if not has_hf_token and probe_python_libs:
        try:
            from huggingface_hub import get_token

            has_hf_token = bool(get_token())
        except Exception:
            pass

    return HardwareProfile(
        os_name=os_name,
        arch=arch,
        is_wsl=is_wsl,
        cpu_model=cpu_model,
        logical_cores=logical_cores,
        physical_cores=physical_cores,
        ram_gb=ram_gb,
        gpus=gpus,
        torch_available=torch_available,
        torch_cuda_available=torch_cuda_available,
        torch_hip_version=torch_hip_version,
        torch_mps_available=torch_mps_available,
        ctranslate2_cuda_count=ct2_cuda_count,
        rocm_runtime_detected=rocm_detected,
        has_hf_token=has_hf_token,
    )


def select_uv_extra(profile: HardwareProfile, force_backend: Optional[str] = None) -> str:
    """
    Choose which `uv sync --extra <name>` dependency group to install:
    - 'cu124': NVIDIA CUDA 12.4 GPU (Linux / Windows / WSL2)
    - 'rocm62': AMD ROCm 6.2 GPU (Linux / WSL2 with ROCm)
    - 'cpu': CPU-only / macOS / Windows AMD native
    """
    if force_backend:
        fb = force_backend.strip().lower()
        if fb in ("cu124", "cuda", "nvidia"):
            return "cu124"
        if fb in ("rocm62", "rocm", "amd"):
            return "rocm62"
        if fb in ("cpu", "mps"):
            return "cpu"
        raise ValueError(f"Unsupported backend '{force_backend}'. Expected: cu124, rocm62, or cpu.")

    gpu = profile.primary_gpu
    if gpu is not None:
        if gpu.vendor == "nvidia":
            return "cu124"
        if gpu.vendor == "amd" and profile.os_name == "linux":
            return "rocm62"
    return "cpu"


def recommend_config(
    profile: HardwareProfile,
    force_backend: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute the optimal `config.local.json5` overrides and environment hints for `profile`.
    Returns:
      {
        "uv_extra": "cu124" | "rocm62" | "cpu",
        "accelerator": "nvidia-cuda" | "amd-rocm" | "apple-silicon" | "cpu",
        "config_overrides": { ... },
        "env_hints": { ... },
        "notes": [ ... ],
      }
    """
    uv_extra = select_uv_extra(profile, force_backend=force_backend)
    gpu = profile.primary_gpu
    vad_cores = max(1, min(profile.physical_cores, 8))
    env_hints: Dict[str, str] = {}
    notes: List[str] = []

    diarization_backend = "pyannote-3.1" if profile.has_hf_token else "sherpa-onnx"

    # Case 1: NVIDIA CUDA GPU
    nvidia_gpus = [g for g in profile.gpus if g.vendor == "nvidia"]
    if uv_extra == "cu124" and (nvidia_gpus or profile.ctranslate2_cuda_count > 0 or force_backend in ("cu124", "cuda", "nvidia")):
        vram = nvidia_gpus[0].vram_gb if nvidia_gpus else 8.0
        gpu_count = max(1, len(nvidia_gpus), profile.ctranslate2_cuda_count)
        parallel_devices = ",".join(str(i) for i in range(gpu_count))

        if vram >= 10.0:
            compute_type = "float16"
            default_model = "large-v3"
            notes.append(f"NVIDIA GPU ({vram:.0f} GB VRAM) 显存充裕：启用 faster-whisper float16 + large-v3。")
        elif vram >= 5.0:
            compute_type = "int8_float16"
            default_model = "large-v3"
            notes.append(f"NVIDIA GPU ({vram:.0f} GB VRAM)：启用 faster-whisper int8_float16，兼顾精度与显存。")
        else:
            compute_type = "int8"
            default_model = "large-v3-turbo"
            notes.append(f"NVIDIA GPU ({vram:.0f} GB VRAM) 显存较小：启用 faster-whisper int8 + large-v3-turbo。")

        overrides = {
            "whisper_implementation": "faster-whisper",
            "default_model_name": default_model,
            "default_vad": "ten-vad-skip-gaps",
            "device": "cuda",
            "fp16": True,
            "compute_type": compute_type,
            "vad_cpu_cores": vad_cores,
            "vad_parallel_devices": parallel_devices,
            "diarization_backend": diarization_backend,
            "include_speaker_in_subtitles": False,
        }
        return {
            "uv_extra": "cu124",
            "accelerator": "nvidia-cuda",
            "config_overrides": overrides,
            "env_hints": env_hints,
            "notes": notes,
        }

    # Case 2: AMD ROCm GPU (Linux / WSL2)
    amd_gpus = [g for g in profile.gpus if g.vendor == "amd"]
    if uv_extra == "rocm62" and profile.os_name == "linux":
        primary_amd = amd_gpus[0] if amd_gpus else GpuDeviceInfo("amd", "AMD Radeon GPU", 16.0, "gfx1101")
        vram = primary_amd.vram_gb if primary_amd.vram_gb > 0 else 16.0
        gfx = (primary_amd.arch or _infer_amd_gfx_from_name(primary_amd.name)).lower()

        # Navi 32 (gfx1101) benefits from HSA_OVERRIDE_GFX_VERSION=11.0.0 on ROCm 6.2
        if gfx == "gfx1101":
            env_hints["HSA_OVERRIDE_GFX_VERSION"] = "11.0.0"
            notes.append(
                "检测到 AMD RDNA 3 (gfx1101)：已自动配置 HSA_OVERRIDE_GFX_VERSION=11.0.0 以确保 ROCm 6.2 算子稳定运行。"
            )
        elif gfx in ("gfx1031", "gfx1032"):
            env_hints["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
            notes.append(f"检测到 AMD RDNA 2 ({gfx})：已配置 HSA_OVERRIDE_GFX_VERSION=10.3.0。")

        # CTranslate2 lacks AMD ROCm GPU support -> use PyTorch `whisper` (ROCm GPU fp16) + Qwen3-ASR (ROCm bf16)!
        default_model = "large-v3" if vram >= 10.0 else "large-v3-turbo"
        gpu_count = max(1, len(amd_gpus))
        parallel_devices = ",".join(str(i) for i in range(gpu_count))

        notes.append(
            f"AMD ROCm GPU ({primary_amd.name}, {vram:.0f} GB VRAM)：由于 faster-whisper (CTranslate2) 仅支持 NVIDIA CUDA，"
            "已自动切换 Whisper 引擎为 PyTorch 原生 `whisper` (ROCm GPU FP16)，同时 Qwen3-ASR-1.7B (BF16)、RoFormer 人声分离、MMS-FA 对齐与 pyannote-3.1 均可全速运行在 AMD GPU 上！"
        )
        if vram >= 12.0:
            notes.append(f"{vram:.0f} GB 大显存可轻松驾驭 qwen3-asr-1.7b、large-v3、BS-RoFormer 与 pyannote-3.1 全套 GPU 加速。")

        overrides = {
            "whisper_implementation": "whisper",
            "default_model_name": default_model,
            "default_vad": "ten-vad-skip-gaps",
            "device": "cuda",
            "fp16": True,
            "compute_type": "float16",
            "vad_cpu_cores": min(vad_cores, 6),
            "vad_parallel_devices": parallel_devices,
            "diarization_backend": diarization_backend,
            "include_speaker_in_subtitles": False,
        }
        return {
            "uv_extra": "rocm62",
            "accelerator": "amd-rocm",
            "config_overrides": overrides,
            "env_hints": env_hints,
            "notes": notes,
        }

    # Case 3: Apple Silicon (macOS)
    if profile.os_name == "darwin" and gpu is not None and gpu.vendor == "apple":
        overrides = {
            "whisper_implementation": "faster-whisper",
            "default_model_name": "large-v3-turbo",
            "default_vad": "ten-vad-skip-gaps",
            "device": "cpu",
            "fp16": False,
            "compute_type": "int8",
            "vad_cpu_cores": vad_cores,
            "vad_parallel_devices": "",
            "diarization_backend": "sherpa-onnx",
            "include_speaker_in_subtitles": False,
        }
        notes.append("Apple Silicon：默认启用 faster-whisper int8 + large-v3-turbo（稳定高速，避免 MPS 稀疏算子兼容问题）。")
        return {
            "uv_extra": "cpu",
            "accelerator": "apple-silicon",
            "config_overrides": overrides,
            "env_hints": env_hints,
            "notes": notes,
        }

    # Case 4: CPU-only (including native Windows without CUDA)
    if profile.physical_cores >= 6 and profile.ram_gb >= 12.0:
        default_model = "large-v3-turbo"
    elif profile.ram_gb >= 8.0:
        default_model = "medium"
    else:
        default_model = "small"

    if profile.os_name == "windows" and amd_gpus:
        notes.append(
            f"检测到 Windows 下的 AMD GPU ({amd_gpus[0].name})：当前原生 Windows 采用 CPU 高速模式（faster-whisper int8 + Parakeet / SenseVoice ONNX）。"
            "如需启用 AMD GPU 硬件加速，建议在 Windows 11 上使用 WSL2 (Ubuntu) + AMD ROCm 运行本项目。"
        )
    else:
        notes.append(
            f"CPU 模式 ({profile.cpu_model}, {profile.physical_cores}C/{profile.logical_cores}T, {profile.ram_gb:.0f} GB RAM)："
            f"启用 faster-whisper int8 + {default_model}，英文视频推荐切换 parakeet-tdt-0.6b-v2 (ONNX CPU 极速)。"
        )

    overrides = {
        "whisper_implementation": "faster-whisper",
        "default_model_name": default_model,
        "default_vad": "ten-vad-skip-gaps",
        "device": "cpu",
        "fp16": False,
        "compute_type": "int8",
        "vad_cpu_cores": min(vad_cores, 6),
        "vad_parallel_devices": "",
        "diarization_backend": "sherpa-onnx",
        "include_speaker_in_subtitles": False,
    }
    return {
        "uv_extra": "cpu",
        "accelerator": "cpu",
        "config_overrides": overrides,
        "env_hints": env_hints,
        "notes": notes,
    }


def write_local_config(
    output_path: str,
    recommendation: Dict[str, Any],
    profile: HardwareProfile,
) -> str:
    """
    Write machine-specific auto-detected overrides to `config.local.json5`.
    `ApplicationConfig.create_default()` automatically overlays this file on top of `config.json5`.
    """
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    gpu_summary = (
        f"{profile.primary_gpu.name} ({profile.primary_gpu.vram_gb:.1f} GB)"
        if profile.primary_gpu is not None
        else "None (CPU only)"
    )
    header_lines = [
        "// Auto-generated by scripts/auto_configure.py for this machine.",
        f"// Hardware: {profile.os_name}/{profile.arch} | CPU: {profile.cpu_model} ({profile.physical_cores}C/{profile.logical_cores}T) | RAM: {profile.ram_gb:.1f} GB | GPU: {gpu_summary}",
        f"// Backend: {recommendation['accelerator']} (uv extra: {recommendation['uv_extra']})",
        "// Feel free to edit, or delete and re-run `python scripts/auto_configure.py --write-local`.",
    ]
    body = json.dumps(recommendation["config_overrides"], indent=4, ensure_ascii=False)
    content = "\n".join(header_lines) + "\n" + body + "\n"

    tmp_path = output_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp_path, output_path)
    return output_path


def profile_to_dict(profile: HardwareProfile) -> Dict[str, Any]:
    return asdict(profile)
