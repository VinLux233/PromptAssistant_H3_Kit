from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_MANIFEST_PATH = REPO_ROOT / "setup" / "models_manifest.json"


def load_models_manifest(path: Path | None = None) -> dict[str, Any]:
    target = path or MODELS_MANIFEST_PATH
    return json.loads(target.read_text(encoding="utf-8"))


def _probe_ram_and_pagefile_gb() -> tuple[float, float | str]:
    """Read-only probe of total system RAM (GB) and Windows pagefile size (GB or 'unknown')."""
    system = platform.system().lower()
    if system == "windows":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                ram_gb = round(stat.ullTotalPhys / (1024 ** 3), 2)
                # ullTotalPageFile = physical RAM + pagefile commit limit
                pf_bytes = max(0, stat.ullTotalPageFile - stat.ullTotalPhys)
                pf_gb = round(pf_bytes / (1024 ** 3), 2)
                return ram_gb, pf_gb
        except Exception:
            return 0.0, "unknown"

    if system == "linux":
        try:
            mem_kb = 0
            swap_kb = 0
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    mem_kb = int(line.split()[1])
                elif line.startswith("SwapTotal:"):
                    swap_kb = int(line.split()[1])
            return round(mem_kb / (1024 ** 2), 2), round(swap_kb / (1024 ** 2), 2)
        except Exception:
            return 0.0, "unknown"

    if system == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=5).strip()
            return round(int(out) / (1024 ** 3), 2), "unknown"
        except Exception:
            return 0.0, "unknown"

    return 0.0, "unknown"


def _probe_nvidia_gpu() -> dict[str, Any]:
    """Read-only probe of NVIDIA GPU name, VRAM (GiB), and driver via nvidia-smi."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"has_nvidia_gpu": False, "gpu_name": None, "vram_total_gb": 0.0, "gpu_driver": None}

    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"has_nvidia_gpu": False, "gpu_name": None, "vram_total_gb": 0.0, "gpu_driver": None}

        # Pick GPU with largest VRAM if multiple exist
        best = None
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            name, mem_mib_str, driver = parts[0], parts[1], parts[2]
            try:
                vram_gb = round(float(mem_mib_str) / 1024.0, 2)
            except ValueError:
                continue
            if best is None or vram_gb > best["vram_total_gb"]:
                best = {
                    "has_nvidia_gpu": True,
                    "gpu_name": name,
                    "vram_total_gb": vram_gb,
                    "gpu_driver": driver,
                }
        if best:
            return best
    except Exception:
        pass

    return {"has_nvidia_gpu": False, "gpu_name": None, "vram_total_gb": 0.0, "gpu_driver": None}


def probe_hardware() -> dict[str, Any]:
    """Read-only probe of OS, CPU, RAM, NVIDIA GPU, and pagefile."""
    ram_gb, pagefile_gb = _probe_ram_and_pagefile_gb()
    gpu = _probe_nvidia_gpu()
    return {
        "os": f"{platform.system()} {platform.release()}".strip(),
        "cpu": platform.processor() or platform.machine() or "unknown",
        "cpu_cores": os.cpu_count() or 0,
        "ram_total_gb": ram_gb,
        "has_nvidia_gpu": gpu["has_nvidia_gpu"],
        "gpu_name": gpu["gpu_name"],
        "vram_total_gb": gpu["vram_total_gb"],
        "gpu_driver": gpu["gpu_driver"],
        "pagefile_gb": pagefile_gb,
    }


def probe_free_disk_gb(target_path: Path) -> float:
    """Return free disk space in GB for the nearest existing parent of target_path."""
    probe_dir = target_path.resolve()
    while not probe_dir.exists() and probe_dir.parent != probe_dir:
        probe_dir = probe_dir.parent
    usage = shutil.disk_usage(probe_dir)
    return round(usage.free / (1024 ** 3), 2)


def determine_hardware_tier(
    vram_gb: float,
    ram_gb: float,
    has_nvidia: bool = True,
) -> dict[str, Any]:
    """Pure auto-tiering classifier returning recommended tier, constraints, and blocking reasons."""
    blocking_reasons: list[str] = []
    constraints: list[str] = []
    pagefile_recommended_gb: list[int] | None = None

    if not has_nvidia:
        blocking_reasons.append("未检测到 NVIDIA GPU（MiniMax-H3 需要支持 CUDA 的 NVIDIA 显卡）。")
    if ram_gb < 16.0:
        blocking_reasons.append(f"系统内存不足（当前 {ram_gb:.1f} GB，最低需 >= 16 GB，8GB 显存档需 >= 24 GB）。")
    if has_nvidia and vram_gb < 7.5:
        blocking_reasons.append(f"显存不足（当前 {vram_gb:.1f} GiB，最低需 >= 7.5 GiB）。")

    if blocking_reasons:
        return {
            "recommended_tier": "unsupported",
            "constraints": [],
            "pagefile_recommended_gb": None,
            "blocking_reasons": blocking_reasons,
        }

    if vram_gb >= 20.0:
        return {
            "recommended_tier": "flagship_24g",
            "constraints": [
                "视觉参考上限 <= 9 张，推荐 1152x640 @ 124f。",
                "支持 INT8 权重全驻留显存与 pdd_8step / turbo_4step 加速。",
            ],
            "pagefile_recommended_gb": None,
            "blocking_reasons": [],
        }

    if vram_gb >= 14.0:
        return {
            "recommended_tier": "balanced_16g",
            "constraints": [
                "视觉参考上限 <= 9 张，推荐 896x512 @ 107f。",
                "推荐启用 pdd_8step 与块卸载，生图可选 FLUX.1-schnell 或 Z-Image-Turbo。",
            ],
            "pagefile_recommended_gb": None,
            "blocking_reasons": [],
        }

    # 7.5 <= vram_gb < 14.0 -> entry_8g requires RAM >= 24 GB
    if ram_gb < 24.0:
        return {
            "recommended_tier": "unsupported",
            "constraints": [],
            "pagefile_recommended_gb": [32, 48],
            "blocking_reasons": [
                f"8GB 显存档（entry_8g）需要至少 24 GB 系统内存用于权重卸载（当前仅 {ram_gb:.1f} GB）。"
            ],
        }

    pagefile_recommended_gb = [32, 48]
    constraints = [
        "视觉参考上限 <= 3 张，推荐 768x448 @ 73f。",
        "严禁使用 accel_cache_only（防止 8GB 显存 OOM），推荐使用 pdd_8step。",
        "Windows 需手动配置 32–48 GB 虚拟内存（页面文件）以配合系统内存卸载。",
    ]
    return {
        "recommended_tier": "entry_8g",
        "constraints": constraints,
        "pagefile_recommended_gb": pagefile_recommended_gb,
        "blocking_reasons": [],
    }


def _resolve_model_file(models_dir: Path | None, target_rel_dir: str, filename: str) -> Path | None:
    if models_dir is None:
        return None
    rel_sub = target_rel_dir
    if rel_sub.startswith("models/"):
        rel_sub = rel_sub[len("models/") :]
    elif rel_sub == "models":
        rel_sub = ""
    candidate = (models_dir / rel_sub / filename) if rel_sub else (models_dir / filename)
    return candidate


def evaluate_models_and_disk(
    manifest: dict[str, Any],
    tier_name: str,
    models_dir: Path | None,
    free_disk_gb: float,
    include_optional: bool = False,
) -> dict[str, Any]:
    """Compare local models_dir against manifest tier and evaluate free disk safety buffer."""
    safety_buffer_gb = 100.0 if tier_name == "entry_8g" else 50.0
    tiers = manifest.get("tiers", {})
    if tier_name not in tiers:
        return {
            "existing_models": [],
            "missing_models": [],
            "disk_check": {
                "target_dir": str(models_dir) if models_dir else None,
                "free_disk_gb": round(free_disk_gb, 2),
                "missing_total_gb": 0.0,
                "remaining_after_download_gb": round(free_disk_gb, 2),
                "safety_buffer_gb": safety_buffer_gb,
                "sufficient": False,
                "warning": "硬件未达最低要求，无法匹配可用模型档位。",
            },
        }

    existing_models: list[dict[str, Any]] = []
    missing_models: list[dict[str, Any]] = []
    missing_total_gb = 0.0

    for item in tiers[tier_name].get("models", []):
        if item.get("optional") and not include_optional:
            continue
        rel_dir = str(item.get("target_rel_dir", ""))
        filename = str(item.get("recommended_filename", ""))
        est_size = float(item.get("estimated_size_gb", 0.0))
        candidate = _resolve_model_file(models_dir, rel_dir, filename)
        entry = {
            "role": item.get("role"),
            "recommended_filename": filename,
            "target_rel_dir": rel_dir,
            "estimated_size_gb": round(est_size, 1),
            "optional": bool(item.get("optional", False)),
            "official_repo_url": item.get("official_repo_url"),
            "license": item.get("license"),
        }
        if candidate is not None and candidate.is_file() and candidate.stat().st_size > 0:
            entry["local_path"] = str(candidate)
            existing_models.append(entry)
        else:
            missing_models.append(entry)
            missing_total_gb += est_size

    missing_total_gb = round(missing_total_gb, 1)
    remaining_gb = round(free_disk_gb - missing_total_gb, 2)
    sufficient = remaining_gb >= safety_buffer_gb
    warning = (
        None
        if sufficient
        else (
            f"目标盘下载后剩余空间不足安全缓冲：预计剩余 {remaining_gb:.1f} GB，"
            f"{tier_name} 档建议至少保留 {safety_buffer_gb:.0f} GB 缓冲（请改选大容量 HDD 存放 models/）。"
        )
    )

    return {
        "existing_models": existing_models,
        "missing_models": missing_models,
        "disk_check": {
            "target_dir": str(models_dir) if models_dir else None,
            "free_disk_gb": round(free_disk_gb, 2),
            "missing_total_gb": missing_total_gb,
            "remaining_after_download_gb": remaining_gb,
            "safety_buffer_gb": safety_buffer_gb,
            "sufficient": sufficient,
            "warning": warning,
        },
    }


def _build_pagefile_check(tier_name: str, hardware: dict[str, Any]) -> dict[str, Any]:
    pf = hardware.get("pagefile_gb", "unknown")
    if tier_name != "entry_8g":
        return {
            "required": False,
            "current_gb": pf,
            "recommended_gb": None,
            "ok": True,
            "note": "当前档位无需额外扩充虚拟内存。",
        }

    ok = isinstance(pf, (int, float)) and pf >= 32.0
    note = (
        f"当前页面文件 {pf} GB 已满足 entry_8g 建议（32–48 GB）。"
        if ok
        else f"entry_8g 档强烈建议将 Windows 虚拟内存（页面文件）调整至 32–48 GB（当前探测：{pf}）。本脚本严格只读，请用户手动调整。"
    )
    return {
        "required": True,
        "current_gb": pf,
        "recommended_gb": [32, 48],
        "ok": ok,
        "note": note,
    }


def run_preflight(
    comfyui_root: str | Path | None = None,
    models_dir: str | Path | None = None,
    include_optional: bool = False,
    hardware_override: dict[str, Any] | None = None,
    free_disk_gb_override: float | None = None,
) -> dict[str, Any]:
    """Run complete read-only hardware, model inventory, disk, and pagefile preflight."""
    manifest = load_models_manifest()
    hardware = dict(hardware_override) if hardware_override is not None else probe_hardware()

    comfy_path = Path(comfyui_root).resolve() if comfyui_root else None
    if models_dir:
        resolved_models_dir: Path | None = Path(models_dir).resolve()
    elif comfy_path:
        resolved_models_dir = comfy_path / "models"
    else:
        resolved_models_dir = None

    disk_target = resolved_models_dir or comfy_path or REPO_ROOT
    free_disk_gb = (
        float(free_disk_gb_override)
        if free_disk_gb_override is not None
        else probe_free_disk_gb(disk_target)
    )

    decision = determine_hardware_tier(
        vram_gb=float(hardware.get("vram_total_gb", 0.0)),
        ram_gb=float(hardware.get("ram_total_gb", 0.0)),
        has_nvidia=bool(hardware.get("has_nvidia_gpu", False)),
    )
    tier_name = decision["recommended_tier"]
    eval_res = evaluate_models_and_disk(
        manifest=manifest,
        tier_name=tier_name,
        models_dir=resolved_models_dir,
        free_disk_gb=free_disk_gb,
        include_optional=include_optional,
    )
    pagefile_check = _build_pagefile_check(tier_name, hardware)

    next_actions: list[str] = []
    if tier_name == "unsupported":
        status = "blocked"
        next_actions.extend(decision["blocking_reasons"])
    else:
        has_disk_warn = not eval_res["disk_check"]["sufficient"]
        has_pf_warn = pagefile_check["required"] and not pagefile_check["ok"]
        status = "warn" if (has_disk_warn or has_pf_warn) else "ready"

        if comfy_path:
            next_actions.append(
                f"安装插件与工作流：运行 setup/install_deps.bat \"{comfy_path}\" --dry-run 确认后执行安装。"
            )
        else:
            next_actions.append(
                "指定本地 ComfyUI 目录并运行 setup/install_deps.bat <COMFYUI_ROOT>（或 install_deps.sh）。"
            )

        if eval_res["missing_models"]:
            next_actions.append(
                f"待下载 {len(eval_res['missing_models'])} 个权重（约 {eval_res['disk_check']['missing_total_gb']} GB），"
                f"请按 setup/models_manifest.json [{tier_name}] 从官方仓库下载至 HDD 模型目录。"
            )
        else:
            next_actions.append(f"当前档位 [{tier_name}] 所需权重已全部就位，可直接打开 ComfyUI 运行工作流。")

        if has_disk_warn and eval_res["disk_check"]["warning"]:
            next_actions.append(eval_res["disk_check"]["warning"])
        if has_pf_warn:
            next_actions.append(pagefile_check["note"])

    return {
        "status": status,
        "hardware": hardware,
        "recommended_tier": tier_name,
        "tier_constraints": decision["constraints"],
        "blocking_reasons": decision["blocking_reasons"],
        "existing_models": eval_res["existing_models"],
        "missing_models": eval_res["missing_models"],
        "disk_check": eval_res["disk_check"],
        "pagefile_check": pagefile_check,
        "next_actions": next_actions,
    }


def _print_human_report(report: dict[str, Any]) -> None:
    hw = report["hardware"]
    dc = report["disk_check"]
    pf = report["pagefile_check"]
    print("=" * 72)
    print(f"PromptAssistant_H3_Kit Hardware Preflight | Status: {report['status'].upper()}")
    print("=" * 72)
    print(f"OS         : {hw.get('os')}")
    print(f"CPU        : {hw.get('cpu')} ({hw.get('cpu_cores')} cores)")
    print(f"System RAM : {hw.get('ram_total_gb')} GB")
    print(f"GPU        : {hw.get('gpu_name') or 'None'} | VRAM: {hw.get('vram_total_gb')} GiB | Driver: {hw.get('gpu_driver') or 'N/A'}")
    print(f"Tier       : {report['recommended_tier']}")
    print(f"Disk Free  : {dc['free_disk_gb']} GB | Missing Models: {len(report['missing_models'])} ({dc['missing_total_gb']} GB)")
    print(f"Disk Buffer: remaining {dc['remaining_after_download_gb']} GB (required >= {dc['safety_buffer_gb']} GB) -> {'OK' if dc['sufficient'] else 'WARN'}")
    print(f"Pagefile   : current={pf['current_gb']} GB | {pf['note']}")
    print("-" * 72)
    print("Next Actions:")
    for idx, act in enumerate(report["next_actions"], 1):
        print(f"  {idx}. {act}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only hardware preflight and auto-tiering check for PromptAssistant_H3_Kit."
    )
    parser.add_argument("--comfyui-root", default=None, help="Optional ComfyUI installation root directory")
    parser.add_argument("--models-dir", default=None, help="Optional models directory (defaults to <comfyui-root>/models)")
    parser.add_argument("--include-optional", action="store_true", help="Include optional extensions (e.g. Z-Image-Turbo)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit pure JSON report for agent parsing")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    report = run_preflight(
        comfyui_root=args.comfyui_root,
        models_dir=args.models_dir,
        include_optional=args.include_optional,
    )
    if args.as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print_human_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
