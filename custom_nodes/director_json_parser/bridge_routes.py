from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .manifest_core import ensure_project_dirs, resolve_safe_rel_path

BRIDGE_VERSION = "1.0.0"

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_AUDIO_EXTS = frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a"})
_VIDEO_EXTS = frozenset({".mp4", ".mov", ".webm", ".mkv"})

MA_UNET_NAME = "minimax_h3_image_pruned_int8_convrot.safetensors"
MA_CLIP_NAME = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
MA_CLIP_TYPE = "minimax"
MA_VAE_NAME = "minimax_h3_image_vae_fp16.safetensors"

REF2VA_UNET_NAME = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
REF2VA_VIDEO_VAE_NAME = "minimax_h3_video_vae_fp16.safetensors"
REF2VA_AUDIO_VAE_NAME = "minimax_h3_audio_vae_fp32.safetensors"
REF2VA_PDD_FILE = "MiniMax-H3-Ref2VA-Acc-8Step.safetensors"


def _validate_safe_id(value: str, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID_RE.match(value):
        raise ValueError(f"Invalid {label}: {value!r} (must match ^[A-Za-z0-9_-]+$)")
    return value


def _validate_project_root(project_root: str | Path) -> Path:
    if isinstance(project_root, str) and not project_root.strip():
        raise ValueError("project_root must be a non-empty path")
    root = Path(project_root).expanduser().resolve()
    return root


def build_cors_headers(origin: str | None) -> dict[str, str]:
    allow_origin = origin.strip() if isinstance(origin, str) and origin.strip() else "*"
    return {
        "Access-Control-Allow-Origin": allow_origin,
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, Authorization, X-Requested-With",
        "Access-Control-Allow-Private-Network": "true",
        "Vary": "Origin",
    }


def scan_project_media(project_root: str | Path) -> dict[str, Any]:
    root = _validate_project_root(project_root)
    assets: dict[str, dict[str, Any]] = {}
    clips: dict[str, dict[str, str | None]] = {}

    def _ensure_asset(asset_id: str) -> dict[str, Any]:
        if asset_id not in assets:
            assets[asset_id] = {"approved": None, "candidates": []}
        return assets[asset_id]

    def _ensure_clip(clip_id: str) -> dict[str, str | None]:
        if clip_id not in clips:
            clips[clip_id] = {"previz": None, "final": None}
        return clips[clip_id]

    assets_dir = root / "01_assets"
    if assets_dir.is_dir():
        for entry in sorted(assets_dir.iterdir(), key=lambda p: p.name):
            if entry.is_file() and entry.stat().st_size > 0:
                ext = entry.suffix.lower()
                if ext in _IMAGE_EXTS or ext in _AUDIO_EXTS:
                    item = _ensure_asset(entry.stem)
                    item["approved"] = f"01_assets/{entry.name}"

        candidates_root = assets_dir / "_candidates"
        if candidates_root.is_dir():
            for sub in sorted(candidates_root.iterdir(), key=lambda p: p.name):
                if not sub.is_dir():
                    continue
                asset_id = sub.name
                found: list[str] = []
                for img in sorted(sub.iterdir(), key=lambda p: p.name):
                    if img.is_file() and img.stat().st_size > 0 and img.suffix.lower() in _IMAGE_EXTS:
                        found.append(f"01_assets/_candidates/{asset_id}/{img.name}")
                if found:
                    item = _ensure_asset(asset_id)
                    item["candidates"] = found

    for stage_key, folder_name in (("previz", "03_previz"), ("final", "04_final_shots")):
        stage_dir = root / folder_name
        if stage_dir.is_dir():
            for entry in sorted(stage_dir.iterdir(), key=lambda p: p.name):
                if entry.is_file() and entry.stat().st_size > 0 and entry.suffix.lower() in _VIDEO_EXTS:
                    clip_entry = _ensure_clip(entry.stem)
                    clip_entry[stage_key] = f"{folder_name}/{entry.name}"

    return {
        "project_root": str(root),
        "assets": assets,
        "clips": clips,
    }


def approve_asset_candidate(
    project_root: str | Path,
    asset_id: str,
    candidate_rel_path: str,
) -> str:
    root = _validate_project_root(project_root)
    safe_id = _validate_safe_id(asset_id, "asset_id")
    src = resolve_safe_rel_path(root, candidate_rel_path)
    if not src.is_file() or src.stat().st_size <= 0:
        raise ValueError(f"Candidate file missing or empty: {candidate_rel_path!r}")

    approved_rel = f"01_assets/{safe_id}.png"
    dst = resolve_safe_rel_path(root, approved_rel)
    dst.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{safe_id}_", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return approved_rel


def build_ma_asset_prompt_graph(
    project_root: str,
    asset_id: str,
    prompt: str,
    width: int = 1280,
    height: int = 720,
    seed: int = 42,
    ref_rel_paths: list[str] | None = None,
    auto_approve: bool = False,
) -> dict[str, Any]:
    root = _validate_project_root(project_root)
    safe_id = _validate_safe_id(asset_id, "asset_id")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if width <= 0 or width % 16 != 0 or height <= 0 or height % 16 != 0:
        raise ValueError(f"width/height must be positive multiples of 16, got {width}x{height}")

    ensure_project_dirs(root, asset_ids=[safe_id])
    output_rel_path = f"01_assets/{safe_id}.png"

    resolved_refs: list[str] = []
    for rel in ref_rel_paths or []:
        ref_path = resolve_safe_rel_path(root, rel)
        if not ref_path.is_file() or ref_path.stat().st_size <= 0:
            raise ValueError(f"Reference image missing or empty on disk: {rel!r}")
        resolved_refs.append(str(ref_path))

    cond_inputs: dict[str, Any] = {
        "clip": ["2", 0],
        "vae": ["3", 0],
        "prompt": prompt.strip(),
        "width": int(width),
        "height": int(height),
    }

    graph: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": MA_UNET_NAME,
                "weight_dtype": "default",
            },
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": MA_CLIP_NAME,
                "type": MA_CLIP_TYPE,
                "device": "default",
            },
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": MA_VAE_NAME,
            },
        },
        "4": {
            "class_type": "MiniMaxH3ImageConditioning",
            "inputs": cond_inputs,
        },
        "5": {
            "class_type": "ConditioningZeroOut",
            "inputs": {
                "conditioning": ["4", 0],
            },
        },
        "6": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "seed": int(seed),
                "steps": 6,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["4", 1],
                "denoise": 1.0,
            },
        },
        "7": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["6", 0],
                "vae": ["3", 0],
            },
        },
        "8": {
            "class_type": "DirectorAssetSaver",
            "inputs": {
                "images": ["7", 0],
                "project_root": str(root),
                "asset_id": safe_id,
                "output_rel_path": output_rel_path,
                "also_save_as_approved": bool(auto_approve),
            },
        },
    }

    if resolved_refs:
        refs_json = json.dumps(resolved_refs, ensure_ascii=False)
        for idx, _ in enumerate(resolved_refs[:9]):
            node_id = str(100 + idx)
            graph[node_id] = {
                "class_type": "DirectorLoadRefImage",
                "inputs": {
                    "ref_asset_paths_json": refs_json,
                    "ref_index": idx,
                    "fallback_empty": False,
                },
            }
            cond_inputs[f"images.image_{idx + 1}"] = [node_id, 0]

    return graph


def build_ref2va_clip_prompt_graph(
    project_root: str,
    clip_id: str,
    prompt: str,
    width: int = 1152,
    height: int = 640,
    frames: int = 124,
    seed: int = 42,
    ref_rel_paths: list[str] | None = None,
    voice_rel_path: str | None = None,
    render_stage: str = "previz",
) -> dict[str, Any]:
    root = _validate_project_root(project_root)
    safe_clip_id = _validate_safe_id(clip_id, "clip_id")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if render_stage not in ("previz", "final"):
        raise ValueError(f"render_stage must be 'previz' or 'final', got {render_stage!r}")
    if width <= 0 or width % 32 != 0 or height <= 0 or height % 32 != 0:
        raise ValueError(f"width/height must be positive multiples of 32, got {width}x{height}")
    if frames <= 0 or (frames - 5) % 17 != 0:
        raise ValueError(f"frames must satisfy (frames - 5) % 17 == 0, got {frames}")
    if not ref_rel_paths:
        raise ValueError("Ref2VA clip requires at least one reference image")

    resolved_refs: list[str] = []
    for rel in ref_rel_paths[:9]:
        ref_path = resolve_safe_rel_path(root, rel)
        if not ref_path.is_file() or ref_path.stat().st_size <= 0:
            raise ValueError(f"Reference image missing or does not exist on disk: {rel!r}")
        resolved_refs.append(str(ref_path))

    if voice_rel_path:
        voice_path = resolve_safe_rel_path(root, voice_rel_path)
        if not voice_path.is_file() or voice_path.stat().st_size <= 0:
            raise ValueError(f"Voice reference file missing or does not exist on disk: {voice_rel_path!r}")

    ensure_project_dirs(root)
    stage_dir = "03_previz" if render_stage == "previz" else "04_final_shots"
    output_rel_path = f"{stage_dir}/{safe_clip_id}.mp4"
    vhs_prefix = f"{stage_dir}/{safe_clip_id}"

    ref2va_inputs: dict[str, Any] = {
        "clip": ["2", 0],
        "prompt": prompt.strip(),
        "width": int(width),
        "height": int(height),
        "length": int(frames),
        "ref_image_size": "match",
        "vae": ["3", 0],
        "audio_vae": ["4", 0],
    }

    graph: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": REF2VA_UNET_NAME,
                "weight_dtype": "default",
            },
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": MA_CLIP_NAME,
                "type": MA_CLIP_TYPE,
                "device": "default",
            },
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": REF2VA_VIDEO_VAE_NAME,
            },
        },
        "4": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": REF2VA_AUDIO_VAE_NAME,
            },
        },
        "5": {
            "class_type": "MiniMaxH3SigmaShift",
            "inputs": {
                "model": ["1", 0],
                "shift_video": 12.0,
                "shift_audio": 3.0,
            },
        },
        "6": {
            "class_type": "MiniMaxH3PDDAccApply",
            "inputs": {
                "model": ["5", 0],
                "pdd_file": REF2VA_PDD_FILE,
                "nfe": "8",
                "lora_strength": 1.0,
                "head_strength": 1.0,
                "on_off_grid": "error",
                "partition": "",
                "enabled": True,
                "partition_check": "error",
            },
        },
        "7": {
            "class_type": "MiniMaxH3ReferenceToVideo",
            "inputs": ref2va_inputs,
        },
        "8": {
            "class_type": "BasicGuider",
            "inputs": {
                "model": ["6", 0],
                "conditioning": ["7", 0],
            },
        },
        "9": {
            "class_type": "RandomNoise",
            "inputs": {
                "noise_seed": int(seed),
            },
        },
        "10": {
            "class_type": "KSamplerSelect",
            "inputs": {
                "sampler_name": "euler",
            },
        },
        "11": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["9", 0],
                "guider": ["8", 0],
                "sampler": ["10", 0],
                "sigmas": ["6", 1],
                "latent_image": ["7", 1],
            },
        },
        "12": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["11", 0],
                "vae": ["3", 0],
            },
        },
        "13": {
            "class_type": "VAEDecodeAudio",
            "inputs": {
                "samples": ["11", 0],
                "vae": ["4", 0],
            },
        },
        "14": {
            "class_type": "VHS_VideoCombine",
            "inputs": {
                "images": ["12", 0],
                "audio": ["13", 0],
                "frame_rate": 24,
                "loop_count": 0,
                "filename_prefix": vhs_prefix,
                "format": "video/h264-mp4",
                "pix_fmt": "yuv420p",
                "crf": 19,
                "save_metadata": True,
                "trim_to_audio": False,
                "pingpong": False,
                "save_output": True,
            },
        },
        "15": {
            "class_type": "DirectorVideoArchive",
            "inputs": {
                "filenames": ["14", 0],
                "project_root": str(root),
                "output_rel_path": output_rel_path,
            },
        },
    }

    refs_json = json.dumps(resolved_refs, ensure_ascii=False)
    for idx, _ in enumerate(resolved_refs):
        node_id = str(100 + idx)
        graph[node_id] = {
            "class_type": "DirectorLoadRefImage",
            "inputs": {
                "ref_asset_paths_json": refs_json,
                "ref_index": idx,
                "fallback_empty": False,
            },
        }
        ref2va_inputs[f"ref_images.ref_image_{idx + 1}"] = [node_id, 0]

    return graph
