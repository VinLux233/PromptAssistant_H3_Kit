from __future__ import annotations

import asyncio
import json
import mimetypes
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .manifest_core import ensure_project_dirs, resolve_safe_rel_path
from .post_package import (
    TimelineClipEntry,
    build_fcpxml_content,
    build_srt_content,
    compute_recommended_frames,
    default_kokoro_tts_runner,
    default_narrated_rough_cut_stitcher,
    probe_media_duration_sec,
    read_wav_duration_sec,
)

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

ZIMAGE_UNET_NAME = "z_image_turbo_bf16.safetensors"
ZIMAGE_CLIP_NAME = "qwen_3_4b.safetensors"
ZIMAGE_CLIP_TYPE = "lumina2"
ZIMAGE_VAE_NAME = "ae.safetensors"

FLUX2_UNET_NAME = "flux2_dev_fp8mixed.safetensors"
FLUX2_CLIP_NAME = "mistral_3_small_flux2_fp8.safetensors"
FLUX2_CLIP_TYPE = "flux2"
FLUX2_VAE_NAME = "flux2-vae.safetensors"

WAN22_HIGH_UNET_NAME = "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
WAN22_LOW_UNET_NAME = "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
WAN22_CLIP_NAME = "umt5_xxl_int8_convrot.safetensors"
WAN22_VAE_NAME = "wan_2.1_vae.safetensors"

QWEN_EDIT_UNET_NAME = "qwen_image_edit_2511_int8_convrot.safetensors"
QWEN_EDIT_LORA_NAME = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
QWEN_EDIT_CLIP_NAME = "qwen_2.5_vl_7b_fp8_scaled.safetensors"
QWEN_EDIT_VAE_NAME = "qwen_image_vae.safetensors"

QWEN_LAYERED_UNET_NAME = "qwen_image_layered_fp8mixed.safetensors"
QWEN_LAYERED_VAE_NAME = "qwen_image_layered_vae.safetensors"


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

    def _ensure_clip(clip_id: str) -> dict[str, Any]:
        if clip_id not in clips:
            clips[clip_id] = {
                "previz": None,
                "final": None,
                "previz_candidates": [],
                "final_candidates": [],
            }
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

            cand_root = stage_dir / "_candidates"
            if cand_root.is_dir():
                cand_field = f"{stage_key}_candidates"
                for sub in sorted(cand_root.iterdir(), key=lambda p: p.name):
                    if not sub.is_dir():
                        continue
                    cid = sub.name
                    found_takes: list[str] = []
                    for vid in sorted(sub.iterdir(), key=lambda p: p.name):
                        if vid.is_file() and vid.stat().st_size > 0 and vid.suffix.lower() in _VIDEO_EXTS:
                            found_takes.append(f"{folder_name}/_candidates/{cid}/{vid.name}")
                    if found_takes:
                        clip_entry = _ensure_clip(cid)
                        clip_entry[cand_field] = found_takes

    kf_dir = root / "03_previz" / "_keyframes"
    if kf_dir.is_dir():
        for entry in sorted(kf_dir.iterdir(), key=lambda p: p.name):
            if entry.is_file() and entry.stat().st_size > 0 and entry.suffix.lower() in _IMAGE_EXTS:
                clip_entry = _ensure_clip(entry.stem)
                clip_entry["keyframe"] = f"03_previz/_keyframes/{entry.name}"
            elif entry.is_dir():
                cid = entry.name
                found_kfs = [
                    f"03_previz/_keyframes/{cid}/{f.name}"
                    for f in sorted(entry.iterdir(), key=lambda p: p.name)
                    if f.is_file() and f.stat().st_size > 0 and f.suffix.lower() in _IMAGE_EXTS
                ]
                if found_kfs:
                    clip_entry = _ensure_clip(cid)
                    clip_entry["keyframe_candidates"] = found_kfs

    audio_dir = root / "04_audio"
    if audio_dir.is_dir():
        for entry in sorted(audio_dir.iterdir(), key=lambda p: p.name):
            if entry.is_file() and entry.stat().st_size > 0 and entry.suffix.lower() in _AUDIO_EXTS:
                clip_entry = _ensure_clip(entry.stem)
                clip_entry["audio"] = f"04_audio/{entry.name}"

    rough_cut_rel: str | None = None
    export_dir = root / "06_export"
    if export_dir.is_dir():
        video_exports = [
            entry
            for entry in export_dir.iterdir()
            if entry.is_file() and entry.stat().st_size > 0 and entry.suffix.lower() in _VIDEO_EXTS
        ]
        if video_exports:
            # Prefer newest rough_cut_*.mp4 (so a freshly generated rough_cut_2k.mp4 takes precedence over older preview)
            named_cuts = [e for e in video_exports if e.name.lower().startswith("rough_cut")]
            chosen = max(named_cuts or video_exports, key=lambda p: (p.stat().st_mtime, p.name))
            rough_cut_rel = f"06_export/{chosen.name}"

    post_package: dict[str, str | None] | None = None
    post_dir = root / "05_post_package"
    if post_dir.is_dir():
        mp4_p = post_dir / "rough_cut_narrated.mp4"
        srt_p = post_dir / "subtitles.srt"
        xml_p = post_dir / "timeline.fcpxml"
        if mp4_p.is_file() or srt_p.is_file() or xml_p.is_file():
            post_package = {
                "mp4": "05_post_package/rough_cut_narrated.mp4" if mp4_p.is_file() else None,
                "srt": "05_post_package/subtitles.srt" if srt_p.is_file() else None,
                "fcpxml": "05_post_package/timeline.fcpxml" if xml_p.is_file() else None,
            }

    return {
        "project_root": str(root),
        "assets": assets,
        "clips": clips,
        "rough_cut": rough_cut_rel,
        "post_package": post_package,
    }


def _find_ffmpeg_bin() -> str | None:
    env_bin = os.environ.get("FFMPEG_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return str(exe)
    except Exception:
        pass
    return None


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def init_project_on_disk(
    parent_dir: str | Path,
    project_id: str,
    manifest: dict[str, Any],
    script_md: str = "",
) -> Path:
    parent = _validate_project_root(parent_dir)
    safe_pid = _validate_safe_id(project_id, "project_id")
    proj_dir = resolve_safe_rel_path(parent, safe_pid)
    proj_dir.mkdir(parents=True, exist_ok=True)
    ensure_project_dirs(proj_dir)
    (proj_dir / "03_previz" / "_candidates").mkdir(parents=True, exist_ok=True)
    (proj_dir / "04_final_shots" / "_candidates").mkdir(parents=True, exist_ok=True)

    _atomic_write_text(
        proj_dir / "project_manifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    )
    if script_md and script_md.strip():
        _atomic_write_text(proj_dir / "script.md", script_md)
    return proj_dir


def save_project_on_disk(
    project_root: str | Path,
    manifest: dict[str, Any],
    script_md: str = "",
) -> Path:
    proj_dir = _validate_project_root(project_root)
    proj_dir.mkdir(parents=True, exist_ok=True)
    ensure_project_dirs(proj_dir)
    (proj_dir / "03_previz" / "_candidates").mkdir(parents=True, exist_ok=True)
    (proj_dir / "04_final_shots" / "_candidates").mkdir(parents=True, exist_ok=True)

    _atomic_write_text(
        proj_dir / "project_manifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    )
    if script_md and script_md.strip():
        _atomic_write_text(proj_dir / "script.md", script_md)
    return proj_dir


def next_clip_candidate_rel_path(
    project_root: str | Path,
    clip_id: str,
    render_stage: str = "previz",
) -> str:
    root = _validate_project_root(project_root)
    safe_id = _validate_safe_id(clip_id, "clip_id")
    if render_stage not in ("previz", "final"):
        raise ValueError(f"render_stage must be 'previz' or 'final', got {render_stage!r}")
    stage_dir = "03_previz" if render_stage == "previz" else "04_final_shots"
    cand_dir = resolve_safe_rel_path(root, f"{stage_dir}/_candidates/{safe_id}")
    max_idx = 0
    if cand_dir.is_dir():
        pat = re.compile(rf"^{re.escape(safe_id)}_(\d+)\.mp4$", re.IGNORECASE)
        for p in cand_dir.iterdir():
            m = pat.match(p.name)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
    return f"{stage_dir}/_candidates/{safe_id}/{safe_id}_{max_idx + 1:04d}.mp4"


def approve_clip_candidate(
    project_root: str | Path,
    clip_id: str,
    candidate_rel_path: str,
    render_stage: str = "previz",
) -> str:
    root = _validate_project_root(project_root)
    safe_id = _validate_safe_id(clip_id, "clip_id")
    if render_stage not in ("previz", "final"):
        raise ValueError(f"render_stage must be 'previz' or 'final', got {render_stage!r}")
    src = resolve_safe_rel_path(root, candidate_rel_path)
    if not src.is_file() or src.stat().st_size <= 0:
        raise ValueError(f"Clip candidate file missing or empty: {candidate_rel_path!r}")
    stage_dir = "03_previz" if render_stage == "previz" else "04_final_shots"
    approved_rel = f"{stage_dir}/{safe_id}.mp4"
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


def merge_clips_to_rough_cut(
    project_root: str | Path,
    clip_rel_paths: list[str],
    output_filename: str = "rough_cut_preview.mp4",
    upscale_2k: bool = False,
) -> tuple[str, int]:
    root = _validate_project_root(project_root)
    if not clip_rel_paths:
        raise ValueError("clip_rel_paths must contain at least one generated clip video")

    clean_name = Path(output_filename or "rough_cut_preview.mp4").name
    if not clean_name.lower().endswith(".mp4"):
        clean_name = f"{clean_name}.mp4"
    output_rel = f"06_export/{clean_name}"
    out_path = resolve_safe_rel_path(root, output_rel)

    resolved_inputs: list[Path] = []
    for rel in clip_rel_paths:
        p = resolve_safe_rel_path(root, rel)
        if not p.is_file() or p.stat().st_size <= 0:
            raise ValueError(f"Clip video missing or empty on disk: {rel!r}")
        resolved_inputs.append(p)

    ensure_project_dirs(root)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = _find_ffmpeg_bin()
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg executable not found in PATH or imageio_ffmpeg")

    concat_inputs = resolved_inputs
    if upscale_2k:
        upscaled_list: list[Path] = []
        up_dir = root / "05_upscaled_2k"
        up_dir.mkdir(parents=True, exist_ok=True)
        for src_clip in resolved_inputs:
            up_target = up_dir / f"{src_clip.stem}_2k.mp4"
            needs_upscale = (
                not up_target.is_file()
                or up_target.stat().st_size <= 0
                or src_clip.stat().st_mtime > up_target.stat().st_mtime
            )
            if needs_upscale:
                up_tmp = up_target.with_suffix(".part.mp4")
                cmd_up = [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    str(src_clip),
                    "-vf",
                    "scale=w='if(gte(iw,ih),2048,-2)':h='if(gte(iw,ih),-2,2048)':flags=lanczos",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "16",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-movflags",
                    "+faststart",
                    str(up_tmp),
                ]
                try:
                    up_res = subprocess.run(
                        cmd_up,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=600,
                    )
                    if up_res.returncode != 0 or not up_tmp.is_file() or up_tmp.stat().st_size <= 0:
                        raise RuntimeError(f"2K upscale failed for {src_clip.name}: {(up_res.stderr or '')[:200]}")
                    os.replace(up_tmp, up_target)
                finally:
                    if up_tmp.exists():
                        up_tmp.unlink(missing_ok=True)
            upscaled_list.append(up_target)
        concat_inputs = upscaled_list

    fd, list_name = tempfile.mkstemp(prefix=".roughcut_", suffix=".txt", dir=str(out_path.parent))
    os.close(fd)
    list_path = Path(list_name)
    tmp_out = out_path.with_suffix(".part.mp4")

    try:
        lines = []
        for clip_path in concat_inputs:
            escaped = str(clip_path).replace("\\", "/").replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        list_path.write_text("\n".join(lines), encoding="utf-8")

        cmd_copy = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(tmp_out),
        ]
        res = subprocess.run(
            cmd_copy,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
        )
        if res.returncode != 0 or not tmp_out.is_file() or tmp_out.stat().st_size <= 0:
            cmd_reencode = [
                ffmpeg_bin,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_path),
                "-c:v",
                "libx264",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                str(tmp_out),
            ]
            res2 = subprocess.run(
                cmd_reencode,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=600,
            )
            if res2.returncode != 0 or not tmp_out.is_file() or tmp_out.stat().st_size <= 0:
                raise RuntimeError(f"ffmpeg rough cut failed: {(res2.stderr or res.stderr or '')[:300]}")

        os.replace(tmp_out, out_path)
    finally:
        list_path.unlink(missing_ok=True)
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)

    return output_rel, len(resolved_inputs)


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


def approve_clip_keyframe(
    project_root: str | Path,
    clip_id: str,
    candidate_rel_path: str,
) -> str:
    root = _validate_project_root(project_root)
    safe_id = _validate_safe_id(clip_id, "clip_id")
    src = resolve_safe_rel_path(root, candidate_rel_path)
    if not src.is_file() or src.stat().st_size <= 0:
        raise ValueError(f"Keyframe candidate missing or empty: {candidate_rel_path!r}")

    approved_rel = f"03_previz/_keyframes/{safe_id}.png"
    dst = resolve_safe_rel_path(root, approved_rel)
    dst.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=f".kf_{safe_id}_", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return approved_rel


def _compute_keyframe_resolution(video_width: int, video_height: int) -> tuple[int, int]:
    """Scale clip video dimensions up to crisp M_A keyframe dimensions (multiples of 16)."""
    if video_height > video_width:
        return 1088, 1920
    if video_width > video_height:
        return 1920, 1088
    return 1536, 1536


def build_ma_clip_keyframe_prompt_graph(
    project_root: str,
    clip_id: str,
    prompt: str,
    width: int = 576,
    height: int = 1024,
    seed: int = 42,
    ref_rel_paths: list[str] | None = None,
    auto_approve: bool = True,
) -> dict[str, Any]:
    root = _validate_project_root(project_root)
    safe_clip_id = _validate_safe_id(clip_id, "clip_id")
    kf_w, kf_h = _compute_keyframe_resolution(int(width), int(height))
    graph = build_ma_asset_prompt_graph(
        project_root=str(root),
        asset_id=safe_clip_id,
        prompt=prompt,
        width=kf_w,
        height=kf_h,
        seed=seed,
        ref_rel_paths=ref_rel_paths,
        auto_approve=auto_approve,
    )
    for node in graph.values():
        if node.get("class_type") == "DirectorAssetSaver":
            node["inputs"]["output_rel_path"] = f"03_previz/_keyframes/{safe_clip_id}.png"
            node["inputs"]["candidate_prefix"] = f"03_previz/_keyframes/{safe_clip_id}"
            node["inputs"]["auto_approve"] = bool(auto_approve)
    return graph


def build_flux2_clip_keyframe_prompt_graph(
    project_root: str,
    clip_id: str,
    prompt: str,
    width: int = 576,
    height: int = 1024,
    seed: int = 42,
    ref_rel_paths: list[str] | None = None,
    auto_approve: bool = True,
) -> dict[str, Any]:
    """Build FLUX.2 [dev] multi-ref keyframe graph saving into 03_previz/_keyframes/<clip_id>.png."""
    root = _validate_project_root(project_root)
    safe_clip_id = _validate_safe_id(clip_id, "clip_id")
    kf_w, kf_h = _compute_keyframe_resolution(int(width), int(height))
    graph = build_flux2_dev_prompt_graph(
        project_root=str(root),
        concept_id=safe_clip_id,
        prompt=prompt,
        width=kf_w,
        height=kf_h,
        seed=seed,
        ref_rel_paths=ref_rel_paths,
        auto_approve=auto_approve,
    )
    for node in graph.values():
        if node.get("class_type") == "DirectorAssetSaver":
            node["inputs"]["output_rel_path"] = f"03_previz/_keyframes/{safe_clip_id}.png"
            node["inputs"]["also_save_as_approved"] = False
    return graph


def build_qwen_edit_clip_keyframe_graph(
    project_root: str,
    clip_id: str,
    prompt: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Build 4-step Qwen-Image-Edit graph refining 03_previz/_keyframes/<clip_id>.png in-place."""
    root = _validate_project_root(project_root)
    safe_clip_id = _validate_safe_id(clip_id, "clip_id")
    src_rel = f"03_previz/_keyframes/{safe_clip_id}.png"
    graph = build_qwen_edit_concept_graph(
        concept_root=str(root),
        source_rel_path=src_rel,
        output_id=safe_clip_id,
        prompt=prompt,
        seed=seed,
    )
    for node in graph.values():
        if node.get("class_type") == "DirectorAssetSaver":
            node["inputs"]["output_rel_path"] = src_rel
            node["inputs"]["also_save_as_approved"] = False
    return graph


def _resolve_ffmpeg_executable() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _default_ffmpeg_extract_last_frame(src_mp4: Path, dst_png: Path) -> None:
    ffmpeg = _resolve_ffmpeg_executable()
    dst_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-sseof",
        "-0.15",
        "-i",
        str(src_mp4),
        "-update",
        "1",
        "-frames:v",
        "1",
        "-y",
        str(dst_png),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not dst_png.is_file() or dst_png.stat().st_size <= 0:
        fallback_cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_mp4),
            "-update",
            "1",
            "-frames:v",
            "1",
            "-y",
            str(dst_png),
        ]
        proc2 = subprocess.run(fallback_cmd, capture_output=True, text=True, check=False)
        if proc2.returncode != 0 or not dst_png.is_file() or dst_png.stat().st_size <= 0:
            err_msg = (proc2.stderr or proc.stderr or "ffmpeg failed").strip()
            raise RuntimeError(f"Failed to extract last frame via ffmpeg: {err_msg}")


def extract_video_last_frame_to_keyframe(
    project_root: str | Path,
    source_video_rel_path: str,
    target_clip_id: str,
    *,
    ffmpeg_runner: Callable[[Path, Path], None] | None = None,
) -> dict[str, Any]:
    """Extract the last frame of a rendered MP4 clip directly into target_clip_id's keyframe slot."""
    root = _validate_project_root(project_root)
    safe_target = _validate_safe_id(target_clip_id, "target_clip_id")
    src = resolve_safe_rel_path(root, source_video_rel_path)
    if not src.is_file() or src.stat().st_size <= 0:
        raise ValueError(f"Source video missing or empty on disk: {source_video_rel_path!r}")

    keyframe_rel = f"03_previz/_keyframes/{safe_target}.png"
    dst = resolve_safe_rel_path(root, keyframe_rel)
    if dst.is_file() and dst.stat().st_size > 0:
        hist_dir = root / "03_previz" / "_keyframes" / "_history"
        hist_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dst, hist_dir / f"{safe_target}_{int(time.time() * 1000)}.png")

    runner = ffmpeg_runner or _default_ffmpeg_extract_last_frame
    runner(src, dst)
    if not dst.is_file() or dst.stat().st_size <= 0:
        raise RuntimeError(f"Extracted keyframe file missing or empty: {keyframe_rel}")

    return {"keyframe_rel_path": keyframe_rel}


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


def build_zimage_turbo_prompt_graph(
    project_root: str,
    concept_id: str,
    prompt: str,
    width: int = 1536,
    height: int = 864,
    seed: int = 42,
    auto_approve: bool = True,
) -> dict[str, Any]:
    """Build verified Z-Image-Turbo (~18s) fast concept generation graph (01b)."""
    root = _validate_project_root(project_root)
    safe_id = _validate_safe_id(concept_id, "concept_id")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if width <= 0 or width % 16 != 0 or height <= 0 or height % 16 != 0:
        raise ValueError(f"width/height must be positive multiples of 16, got {width}x{height}")

    ensure_project_dirs(root, asset_ids=[safe_id])
    output_rel_path = f"01_assets/{safe_id}.png"

    return {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": ZIMAGE_UNET_NAME,
                "weight_dtype": "default",
            },
        },
        "2": {
            "class_type": "ModelSamplingAuraFlow",
            "inputs": {
                "model": ["1", 0],
                "shift": 3.0,
            },
        },
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": ZIMAGE_CLIP_NAME,
                "type": ZIMAGE_CLIP_TYPE,
                "device": "default",
            },
        },
        "4": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": ZIMAGE_VAE_NAME,
            },
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "clip": ["3", 0],
                "text": prompt.strip(),
            },
        },
        "6": {
            "class_type": "ConditioningZeroOut",
            "inputs": {
                "conditioning": ["5", 0],
            },
        },
        "7": {
            "class_type": "EmptySD3LatentImage",
            "inputs": {
                "width": int(width),
                "height": int(height),
                "batch_size": 1,
            },
        },
        "8": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["2", 0],
                "seed": int(seed),
                "steps": 8,
                "cfg": 1.0,
                "sampler_name": "res_multistep",
                "scheduler": "simple",
                "positive": ["5", 0],
                "negative": ["6", 0],
                "latent_image": ["7", 0],
                "denoise": 1.0,
            },
        },
        "9": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["8", 0],
                "vae": ["4", 0],
            },
        },
        "10": {
            "class_type": "DirectorAssetSaver",
            "inputs": {
                "images": ["9", 0],
                "project_root": str(root),
                "asset_id": safe_id,
                "output_rel_path": output_rel_path,
                "also_save_as_approved": bool(auto_approve),
            },
        },
    }


def build_flux2_dev_prompt_graph(
    project_root: str,
    concept_id: str,
    prompt: str,
    width: int = 1536,
    height: int = 864,
    seed: int = 42,
    steps: int = 28,
    guidance: float = 3.5,
    ref_rel_paths: list[str] | None = None,
    auto_approve: bool = True,
) -> dict[str, Any]:
    """Build official FLUX.2 [dev] (FP8 + Mistral 3 Small) graph with optional multi-ref conditioning."""
    root = _validate_project_root(project_root)
    safe_id = _validate_safe_id(concept_id, "concept_id")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if width <= 0 or width % 16 != 0 or height <= 0 or height % 16 != 0:
        raise ValueError(f"width/height must be positive multiples of 16, got {width}x{height}")

    resolved_refs: list[str] = []
    for rel in (ref_rel_paths or [])[:6]:
        ref_path = resolve_safe_rel_path(root, rel)
        if not ref_path.is_file() or ref_path.stat().st_size <= 0:
            raise ValueError(f"Reference image missing or empty on disk: {rel!r}")
        resolved_refs.append(str(ref_path))

    ensure_project_dirs(root, asset_ids=[safe_id])
    output_rel_path = f"01_assets/{safe_id}.png"

    graph: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": FLUX2_UNET_NAME,
                "weight_dtype": "default",
            },
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": FLUX2_CLIP_NAME,
                "type": FLUX2_CLIP_TYPE,
                "device": "default",
            },
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": FLUX2_VAE_NAME,
            },
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "clip": ["2", 0],
                "text": prompt.strip(),
            },
        },
        "5": {
            "class_type": "FluxGuidance",
            "inputs": {
                "conditioning": ["4", 0],
                "guidance": float(guidance),
            },
        },
    }

    last_cond_id = "5"
    if resolved_refs:
        refs_json = json.dumps(resolved_refs, ensure_ascii=False)
        for idx, _ in enumerate(resolved_refs):
            load_id = str(100 + idx * 3)
            enc_id = str(101 + idx * 3)
            ref_id = str(102 + idx * 3)
            graph[load_id] = {
                "class_type": "DirectorLoadRefImage",
                "inputs": {
                    "ref_asset_paths_json": refs_json,
                    "ref_index": idx,
                    "fallback_empty": False,
                },
            }
            graph[enc_id] = {
                "class_type": "VAEEncode",
                "inputs": {
                    "pixels": [load_id, 0],
                    "vae": ["3", 0],
                },
            }
            graph[ref_id] = {
                "class_type": "ReferenceLatent",
                "inputs": {
                    "conditioning": [last_cond_id, 0],
                    "latent": [enc_id, 0],
                },
            }
            last_cond_id = ref_id

    graph["6"] = {
        "class_type": "BasicGuider",
        "inputs": {
            "model": ["1", 0],
            "conditioning": [last_cond_id, 0],
        },
    }
    graph["7"] = {
        "class_type": "RandomNoise",
        "inputs": {
            "noise_seed": int(seed),
        },
    }
    graph["8"] = {
        "class_type": "KSamplerSelect",
        "inputs": {
            "sampler_name": "euler",
        },
    }
    graph["9"] = {
        "class_type": "Flux2Scheduler",
        "inputs": {
            "steps": int(steps),
            "width": int(width),
            "height": int(height),
        },
    }
    graph["10"] = {
        "class_type": "EmptyFlux2LatentImage",
        "inputs": {
            "width": int(width),
            "height": int(height),
            "batch_size": 1,
        },
    }
    graph["11"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["7", 0],
            "guider": ["6", 0],
            "sampler": ["8", 0],
            "sigmas": ["9", 0],
            "latent_image": ["10", 0],
        },
    }
    graph["12"] = {
        "class_type": "VAEDecode",
        "inputs": {
            "samples": ["11", 0],
            "vae": ["3", 0],
        },
    }
    graph["13"] = {
        "class_type": "DirectorAssetSaver",
        "inputs": {
            "images": ["12", 0],
            "project_root": str(root),
            "asset_id": safe_id,
            "output_rel_path": output_rel_path,
            "also_save_as_approved": bool(auto_approve),
        },
    }
    return graph


def build_wan22_i2v_clip_prompt_graph(
    project_root: str,
    clip_id: str,
    prompt: str,
    width: int = 832,
    height: int = 480,
    frames: int = 81,
    seed: int = 42,
    ref_rel_paths: list[str] | None = None,
    render_stage: str = "final",
    use_candidate_path: bool = False,
) -> dict[str, Any]:
    """Build Wan 2.2 I2V 14B dual-expert (high-noise + low-noise) MoE video graph."""
    root = _validate_project_root(project_root)
    safe_clip_id = _validate_safe_id(clip_id, "clip_id")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if not ref_rel_paths:
        raise ValueError("Wan 2.2 I2V requires a start/keyframe reference image")

    start_path = resolve_safe_rel_path(root, ref_rel_paths[0])
    if not start_path.is_file() or start_path.stat().st_size <= 0:
        raise ValueError(f"Start image missing or empty on disk: {ref_rel_paths[0]!r}")

    wan_w = max(256, int(round(width / 16.0)) * 16)
    wan_h = max(256, int(round(height / 16.0)) * 16)
    wan_len = max(17, ((max(17, int(frames)) - 1) // 4) * 4 + 1)
    if wan_len > 121:
        wan_len = 81

    ensure_project_dirs(root)
    stage_dir = "03_previz" if render_stage == "previz" else "04_final_shots"
    output_rel_path = (
        next_clip_candidate_rel_path(root, safe_clip_id, "previz" if render_stage == "previz" else "final")
        if use_candidate_path
        else f"{stage_dir}/{safe_clip_id}.mp4"
    )
    vhs_prefix = f"{stage_dir}/{safe_clip_id}"
    refs_json = json.dumps([str(start_path)], ensure_ascii=False)

    return {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": WAN22_HIGH_UNET_NAME,
                "weight_dtype": "default",
            },
        },
        "2": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": WAN22_LOW_UNET_NAME,
                "weight_dtype": "default",
            },
        },
        "3": {
            "class_type": "ModelSamplingSD3",
            "inputs": {
                "model": ["1", 0],
                "shift": 5.0,
            },
        },
        "4": {
            "class_type": "ModelSamplingSD3",
            "inputs": {
                "model": ["2", 0],
                "shift": 5.0,
            },
        },
        "5": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": WAN22_CLIP_NAME,
                "type": "wan",
                "device": "default",
            },
        },
        "6": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": WAN22_VAE_NAME,
            },
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "clip": ["5", 0],
                "text": prompt.strip(),
            },
        },
        "8": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "clip": ["5", 0],
                "text": "blurry, distorted, low quality, watermark, text, static frozen frame, ugly artifacts",
            },
        },
        "9": {
            "class_type": "DirectorLoadRefImage",
            "inputs": {
                "ref_asset_paths_json": refs_json,
                "ref_index": 0,
                "fallback_empty": False,
            },
        },
        "10": {
            "class_type": "WanImageToVideo",
            "inputs": {
                "positive": ["7", 0],
                "negative": ["8", 0],
                "vae": ["6", 0],
                "width": wan_w,
                "height": wan_h,
                "length": wan_len,
                "batch_size": 1,
                "start_image": ["9", 0],
            },
        },
        "11": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["3", 0],
                "add_noise": "enable",
                "noise_seed": int(seed),
                "steps": 20,
                "cfg": 3.5,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["10", 0],
                "negative": ["10", 1],
                "latent_image": ["10", 2],
                "start_at_step": 0,
                "end_at_step": 10,
                "return_with_leftover_noise": "enable",
            },
        },
        "12": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["4", 0],
                "add_noise": "disable",
                "noise_seed": int(seed),
                "steps": 20,
                "cfg": 3.5,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["10", 0],
                "negative": ["10", 1],
                "latent_image": ["11", 0],
                "start_at_step": 10,
                "end_at_step": 20,
                "return_with_leftover_noise": "disable",
            },
        },
        "13": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["12", 0],
                "vae": ["6", 0],
            },
        },
        "14": {
            "class_type": "VHS_VideoCombine",
            "inputs": {
                "images": ["13", 0],
                "frame_rate": 16,
                "loop_count": 0,
                "filename_prefix": vhs_prefix,
                "format": "video/h264-mp4",
                "pix_fmt": "yuv420p",
                "crf": 18,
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


def build_qwen_edit_concept_graph(
    concept_root: str,
    source_rel_path: str,
    output_id: str,
    prompt: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Build 4-step Lightning Qwen-Image-Edit-2511 graph for precise local image edits."""
    root = _validate_project_root(concept_root)
    safe_id = _validate_safe_id(output_id, "output_id")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Edit prompt must be a non-empty string")
    src = resolve_safe_rel_path(root, source_rel_path)
    if not src.is_file() or src.stat().st_size <= 0:
        raise ValueError(f"Source concept image missing or empty: {source_rel_path!r}")

    ensure_project_dirs(root, asset_ids=[safe_id])
    refs_json = json.dumps([str(src)], ensure_ascii=False)
    output_rel_path = f"01_assets/{safe_id}.png"

    return {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": QWEN_EDIT_UNET_NAME, "weight_dtype": "default"},
        },
        "2": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["1", 0],
                "lora_name": QWEN_EDIT_LORA_NAME,
                "strength_model": 1.0,
            },
        },
        "3": {
            "class_type": "ModelSamplingAuraFlow",
            "inputs": {"model": ["2", 0], "shift": 3.1},
        },
        "4": {
            "class_type": "CFGNorm",
            "inputs": {"model": ["3", 0], "strength": 1.0},
        },
        "5": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": QWEN_EDIT_CLIP_NAME, "type": "qwen_image", "device": "default"},
        },
        "6": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": QWEN_EDIT_VAE_NAME},
        },
        "7": {
            "class_type": "DirectorLoadRefImage",
            "inputs": {"ref_asset_paths_json": refs_json, "ref_index": 0, "fallback_empty": False},
        },
        "8": {
            "class_type": "FluxKontextImageScale",
            "inputs": {"image": ["7", 0]},
        },
        "9": {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["8", 0], "vae": ["6", 0]},
        },
        "10": {
            "class_type": "TextEncodeQwenImageEditPlus",
            "inputs": {"clip": ["5", 0], "prompt": prompt.strip(), "vae": ["6", 0], "image1": ["8", 0]},
        },
        "11": {
            "class_type": "TextEncodeQwenImageEditPlus",
            "inputs": {"clip": ["5", 0], "prompt": "", "vae": ["6", 0], "image1": ["8", 0]},
        },
        "12": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["4", 0],
                "seed": int(seed),
                "steps": 4,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["10", 0],
                "negative": ["11", 0],
                "latent_image": ["9", 0],
                "denoise": 1.0,
            },
        },
        "13": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["12", 0], "vae": ["6", 0]},
        },
        "14": {
            "class_type": "DirectorAssetSaver",
            "inputs": {
                "images": ["13", 0],
                "project_root": str(root),
                "asset_id": safe_id,
                "output_rel_path": output_rel_path,
                "also_save_as_approved": True,
            },
        },
    }


def build_qwen_layered_split_graph(
    concept_root: str,
    source_rel_path: str,
    output_id: str,
    layers: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Build Qwen-Image-Layered graph splitting a concept image into N transparent RGBA layers."""
    root = _validate_project_root(concept_root)
    safe_id = _validate_safe_id(output_id, "output_id")
    layer_count = max(2, min(6, int(layers)))
    src = resolve_safe_rel_path(root, source_rel_path)
    if not src.is_file() or src.stat().st_size <= 0:
        raise ValueError(f"Source concept image missing or empty: {source_rel_path!r}")

    layer_ids = [f"{safe_id}_L{i + 1}" for i in range(layer_count)]
    ensure_project_dirs(root, asset_ids=layer_ids)
    refs_json = json.dumps([str(src)], ensure_ascii=False)

    graph: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": QWEN_LAYERED_UNET_NAME, "weight_dtype": "default"},
        },
        "2": {
            "class_type": "ModelSamplingAuraFlow",
            "inputs": {"model": ["1", 0], "shift": 1.0},
        },
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": QWEN_EDIT_CLIP_NAME, "type": "qwen_image", "device": "default"},
        },
        "4": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": QWEN_LAYERED_VAE_NAME},
        },
        "5": {
            "class_type": "DirectorLoadRefImage",
            "inputs": {"ref_asset_paths_json": refs_json, "ref_index": 0, "fallback_empty": False},
        },
        "6": {
            "class_type": "ImageScaleToMaxDimension",
            "inputs": {"image": ["5", 0], "upscale_method": "lanczos", "largest_size": 640},
        },
        "7": {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["6", 0], "vae": ["4", 0]},
        },
        "8": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["3", 0], "text": ""},
        },
        "9": {
            "class_type": "ReferenceLatent",
            "inputs": {"conditioning": ["8", 0], "latent": ["7", 0]},
        },
        "10": {
            "class_type": "EmptyQwenImageLayeredLatentImage",
            "inputs": {"width": 640, "height": 640, "layers": layer_count, "batch_size": 1},
        },
        "11": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["2", 0],
                "seed": int(seed),
                "steps": 20,
                "cfg": 2.5,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["9", 0],
                "negative": ["9", 0],
                "latent_image": ["10", 0],
                "denoise": 1.0,
            },
        },
        "12": {
            "class_type": "LatentCut",
            "inputs": {"samples": ["11", 0], "dim": "t", "index": 1, "amount": 16384},
        },
        "13": {
            "class_type": "LatentCutToBatch",
            "inputs": {"samples": ["12", 0], "dim": "t", "batch_size": 1},
        },
        "14": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["13", 0], "vae": ["4", 0]},
        },
    }

    for idx, lid in enumerate(layer_ids):
        slice_id = str(200 + idx * 2)
        save_id = str(201 + idx * 2)
        graph[slice_id] = {
            "class_type": "ImageFromBatch",
            "inputs": {"image": ["14", 0], "batch_index": idx, "length": 1},
        }
        graph[save_id] = {
            "class_type": "DirectorAssetSaver",
            "inputs": {
                "images": [slice_id, 0],
                "project_root": str(root),
                "asset_id": lid,
                "output_rel_path": f"01_assets/{lid}.png",
                "also_save_as_approved": True,
            },
        }
    return graph


def build_birefnet_rmbg_graph(
    concept_root: str,
    source_rel_path: str,
    output_id: str,
) -> dict[str, Any]:
    """Build 3-node BiRefNetRMBG transparent PNG cutout graph."""
    root = _validate_project_root(concept_root)
    safe_id = _validate_safe_id(output_id, "output_id")
    src = resolve_safe_rel_path(root, source_rel_path)
    if not src.is_file() or src.stat().st_size <= 0:
        raise ValueError(f"Source concept image missing or empty: {source_rel_path!r}")

    ensure_project_dirs(root, asset_ids=[safe_id])
    refs_json = json.dumps([str(src)], ensure_ascii=False)
    output_rel_path = f"01_assets/{safe_id}.png"

    return {
        "1": {
            "class_type": "DirectorLoadRefImage",
            "inputs": {"ref_asset_paths_json": refs_json, "ref_index": 0, "fallback_empty": False},
        },
        "2": {
            "class_type": "BiRefNetRMBG",
            "inputs": {
                "image": ["1", 0],
                "model": "BiRefNet-general",
                "sensitivity": 1.0,
                "mask_blur": 0,
                "mask_offset": 0,
                "invert_output": False,
                "refine_foreground": True,
                "unload_model": True,
                "background": "Alpha",
                "background_color": "#222222",
            },
        },
        "3": {
            "class_type": "DirectorAssetSaver",
            "inputs": {
                "images": ["2", 0],
                "project_root": str(root),
                "asset_id": safe_id,
                "output_rel_path": output_rel_path,
                "also_save_as_approved": True,
            },
        },
    }


def list_concept_items(concept_root: str | Path) -> list[dict[str, Any]]:
    """Scan `<concept_root>/01_assets/*.png` and pair each with `<stem>.meta.json`."""
    root = _validate_project_root(concept_root)
    assets_dir = root / "01_assets"
    if not assets_dir.is_dir():
        return []

    entries = [
        p
        for p in assets_dir.iterdir()
        if p.is_file() and p.stat().st_size > 0 and p.suffix.lower() in _IMAGE_EXTS
    ]
    entries.sort(key=lambda p: (-p.stat().st_mtime, p.name))

    items: list[dict[str, Any]] = []
    for entry in entries:
        meta: dict[str, Any] = {}
        meta_path = assets_dir / f"{entry.stem}.meta.json"
        if meta_path.is_file():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = loaded
            except Exception:
                meta = {}
        st = entry.stat()
        items.append(
            {
                "concept_id": entry.stem,
                "rel_path": f"01_assets/{entry.name}",
                "engine": str(meta.get("engine") or "unknown"),
                "prompt": str(meta.get("prompt") or ""),
                "prompt_zh": str(meta.get("prompt_zh") or ""),
                "negative_prompt": str(meta.get("negative_prompt") or ""),
                "negative_prompt_zh": str(meta.get("negative_prompt_zh") or ""),
                "width": int(meta.get("width") or 0),
                "height": int(meta.get("height") or 0),
                "seed": int(meta.get("seed") or 0),
                "ref_rel_paths": list(meta.get("ref_rel_paths") or []),
                "created_at": meta.get("created_at") or st.st_mtime,
                "size_bytes": st.st_size,
            }
        )
    return items


def import_concept_to_asset(
    concept_root: str | Path,
    concept_rel_path: str,
    project_root: str | Path,
    asset_id: str,
) -> tuple[str, str]:
    """Atomically copy a rendered concept image into a Director project's 01_assets/ as approved."""
    c_root = _validate_project_root(concept_root)
    p_root = _validate_project_root(project_root)
    safe_asset_id = _validate_safe_id(asset_id, "asset_id")
    src = resolve_safe_rel_path(c_root, concept_rel_path)
    if not src.is_file() or src.stat().st_size <= 0:
        raise ValueError(f"Concept image missing or empty: {concept_rel_path!r}")
    ext = src.suffix.lower()
    if ext not in _IMAGE_EXTS:
        raise ValueError(f"Unsupported image extension: {ext!r}")

    ensure_project_dirs(p_root, asset_ids=[safe_asset_id])
    assets_dir = p_root / "01_assets"
    cand_dir = assets_dir / "_candidates" / safe_asset_id
    cand_dir.mkdir(parents=True, exist_ok=True)

    # Next candidate slot so Infinite Canvas candidate switcher always works cleanly
    existing = [p for p in cand_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS]
    next_idx = len(existing) + 1
    cand_name = f"{safe_asset_id}_{next_idx:04d}{ext}"
    cand_dst = cand_dir / cand_name

    approved_name = f"{safe_asset_id}{ext}"
    approved_dst = assets_dir / approved_name

    def _atomic_copy(src_path: Path, dst_path: Path) -> None:
        fd, tmp_name = tempfile.mkstemp(prefix=".import_asset_", suffix=".tmp", dir=str(dst_path.parent))
        os.close(fd)
        try:
            shutil.copy2(src_path, tmp_name)
            os.replace(tmp_name, dst_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    _atomic_copy(src, cand_dst)
    _atomic_copy(src, approved_dst)
    return f"01_assets/{approved_name}", f"01_assets/_candidates/{safe_asset_id}/{cand_name}"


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
    use_candidate_path: bool = False,
) -> dict[str, Any]:
    root = _validate_project_root(project_root)
    safe_clip_id = _validate_safe_id(clip_id, "clip_id")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if render_stage not in ("previz", "final", "ultra"):
        raise ValueError(f"render_stage must be 'previz', 'final', or 'ultra', got {render_stage!r}")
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
    output_rel_path = (
        next_clip_candidate_rel_path(root, safe_clip_id, "previz" if render_stage == "previz" else "final")
        if use_candidate_path
        else f"{stage_dir}/{safe_clip_id}.mp4"
    )
    vhs_prefix = f"{stage_dir}/{safe_clip_id}"
    is_ultra_25step = render_stage == "ultra"
    use_hq_20step = render_stage == "final"
    use_scheduler = is_ultra_25step or use_hq_20step
    model_source_ref = ["5", 0] if is_ultra_25step else ["6", 0]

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
        **(
            {}
            if is_ultra_25step
            else {
                "6": (
                    {
                        "class_type": "MiniMaxH3Accelerator",
                        "inputs": {
                            "model": ["5", 0],
                            "preset": "Balanced",
                        },
                    }
                    if use_hq_20step
                    else {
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
                    }
                )
            }
        ),
        **(
            {
                "60": {
                    "class_type": "BasicScheduler",
                    "inputs": {
                        "model": model_source_ref,
                        "scheduler": "simple",
                        "steps": 25 if is_ultra_25step else 20,
                        "denoise": 1.0,
                    },
                }
            }
            if use_scheduler
            else {}
        ),
        "7": {
            "class_type": "MiniMaxH3ReferenceToVideo",
            "inputs": ref2va_inputs,
        },
        "8": {
            "class_type": "BasicGuider",
            "inputs": {
                "model": model_source_ref,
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
                "sigmas": ["60", 0] if use_scheduler else ["6", 1],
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

    if voice_rel_path:
        graph["200"] = {
            "class_type": "DirectorLoadRefAudio",
            "inputs": {
                "project_root": str(root),
                "voice_rel_path": voice_rel_path,
            },
        }
        ref2va_inputs["ref_audios.ref_audio_1"] = ["200", 0]

    return graph


@dataclass
class BridgeResponse:
    status: int
    headers: dict[str, str]
    body: bytes
    content_type: str = "application/json"


def _json_response(
    payload: dict[str, Any],
    *,
    status: int = 200,
    origin: str | None = None,
) -> BridgeResponse:
    headers = build_cors_headers(origin)
    return BridgeResponse(
        status=status,
        headers=headers,
        body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        content_type="application/json",
    )


def _guess_mime_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".png":
        return "image/png"
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    if ext == ".mp4":
        return "video/mp4"
    if ext == ".webm":
        return "video/webm"
    if ext == ".wav":
        return "audio/wav"
    if ext == ".mp3":
        return "audio/mpeg"
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


class DirectorBridgeApp:
    def __init__(
        self,
        *,
        submit_prompt: Callable[[dict[str, Any]], str] | None = None,
        get_prompt_status: Callable[[str], dict[str, Any]] | None = None,
        get_queue_summary: Callable[[], dict[str, int]] | None = None,
        pick_directory: Callable[[str, str], str] | None = None,
        tts_runner: Callable[[str, Path, int, float], None] | None = None,
        duration_prober: Callable[[Path], float] | None = None,
        narrated_stitcher: Callable[[list[TimelineClipEntry], Path], None] | None = None,
    ) -> None:
        self._submit_prompt = submit_prompt
        self._get_prompt_status = get_prompt_status
        self._get_queue_summary = get_queue_summary
        self._pick_directory = pick_directory or pick_directory_native
        self._tts_runner = tts_runner or default_kokoro_tts_runner
        self._duration_prober = duration_prober or probe_media_duration_sec
        self._narrated_stitcher = narrated_stitcher or default_narrated_rough_cut_stitcher
        self._job_meta: dict[str, dict[str, Any]] = {}

    def handle_options(self, *, origin: str | None = None) -> BridgeResponse:
        return BridgeResponse(
            status=204,
            headers=build_cors_headers(origin),
            body=b"",
            content_type="text/plain",
        )

    def handle_ping(self, *, origin: str | None = None) -> BridgeResponse:
        queue_info = {"queue_running": 0, "queue_pending": 0}
        if self._get_queue_summary is not None:
            try:
                queue_info.update(self._get_queue_summary())
            except Exception:
                pass
        return _json_response(
            {
                "ok": True,
                "version": BRIDGE_VERSION,
                "engines": ["M_A", "Ref2VA"],
                "queue_running": int(queue_info.get("queue_running", 0)),
                "queue_pending": int(queue_info.get("queue_pending", 0)),
            },
            status=200,
            origin=origin,
        )

    def handle_scan_project(
        self,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        try:
            project_root = payload.get("project_root", "")
            result = scan_project_media(project_root)
            return _json_response({"ok": True, **result}, status=200, origin=origin)
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=400, origin=origin)

    def handle_pick_directory(
        self,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        try:
            initial_dir = str(payload.get("initial_dir") or "")
            title = str(payload.get("title") or "选择工程目录")
            selected = self._pick_directory(initial_dir, title)
            return _json_response(
                {"ok": True, "selected_dir": selected, "cancelled": not bool(selected)},
                status=200,
                origin=origin,
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=500, origin=origin)

    def handle_init_project(
        self,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        try:
            manifest = payload.get("manifest")
            if not isinstance(manifest, dict):
                raise ValueError("manifest must be a JSON object")
            proj_dir = init_project_on_disk(
                payload.get("parent_dir", ""),
                str(payload.get("project_id", "")),
                manifest,
                str(payload.get("script_md") or ""),
            )
            return _json_response(
                {"ok": True, "project_root": str(proj_dir)},
                status=200,
                origin=origin,
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=400, origin=origin)

    def handle_save_project(
        self,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        try:
            manifest = payload.get("manifest")
            if not isinstance(manifest, dict):
                raise ValueError("manifest must be a JSON object")
            proj_dir = save_project_on_disk(
                payload.get("project_root", ""),
                manifest,
                str(payload.get("script_md") or ""),
            )
            return _json_response(
                {"ok": True, "project_root": str(proj_dir)},
                status=200,
                origin=origin,
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=400, origin=origin)

    def handle_approve_clip(
        self,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        try:
            approved_rel = approve_clip_candidate(
                payload.get("project_root", ""),
                str(payload.get("clip_id", "")),
                str(payload.get("candidate_rel_path", "")),
                str(payload.get("render_stage") or "previz"),
            )
            return _json_response(
                {"ok": True, "approved_rel_path": approved_rel},
                status=200,
                origin=origin,
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=400, origin=origin)

    def handle_approve_clip_keyframe(
        self,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        try:
            approved_rel = approve_clip_keyframe(
                payload.get("project_root", ""),
                str(payload.get("clip_id", "")),
                str(payload.get("candidate_rel_path", "")),
            )
            return _json_response(
                {"ok": True, "approved_rel_path": approved_rel},
                status=200,
                origin=origin,
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=400, origin=origin)

    def handle_generate_clip_keyframe(
        self,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        if self._submit_prompt is None:
            return _json_response({"ok": False, "error": "ComfyUI submit backend not configured"}, status=503, origin=origin)
        try:
            raw_seed = payload.get("seed")
            seed = int(raw_seed) if raw_seed is not None else random.randint(1, 2_147_483_647)
            auto_approve = bool(payload.get("auto_approve", True))
            clip_id = str(payload.get("clip_id", ""))
            engine = str(payload.get("engine") or "minimax_h3").strip().lower()
            if engine not in {"flux2_dev", "minimax_h3"}:
                raise ValueError(f"Unsupported keyframe engine: {engine!r}")
            builder = (
                build_flux2_clip_keyframe_prompt_graph
                if engine == "flux2_dev"
                else build_ma_clip_keyframe_prompt_graph
            )
            graph = builder(
                project_root=str(payload.get("project_root", "")),
                clip_id=clip_id,
                prompt=str(payload.get("prompt", "")),
                width=int(payload.get("width", 576)),
                height=int(payload.get("height", 1024)),
                seed=seed,
                ref_rel_paths=list(payload.get("ref_rel_paths") or []),
                auto_approve=auto_approve,
            )
            prompt_id = self._submit_prompt(graph)
            safe_id = _validate_safe_id(clip_id, "clip_id")
            expected_rel = f"03_previz/_keyframes/{safe_id}.png" if auto_approve else f"03_previz/_keyframes/{safe_id}"
            self._job_meta[prompt_id] = {
                "kind": "clip_keyframe",
                "clip_id": safe_id,
                "engine": engine,
                "output_rel_path": expected_rel,
            }
            return _json_response(
                {
                    "ok": True,
                    "prompt_id": prompt_id,
                    "engine": engine,
                    "seed": seed,
                    "expected_output_rel_path": expected_rel,
                },
                status=200,
                origin=origin,
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=400, origin=origin)

    def handle_edit_clip_keyframe(
        self,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        if self._submit_prompt is None:
            return _json_response({"ok": False, "error": "ComfyUI submit backend not configured"}, status=503, origin=origin)
        try:
            project_root = str(payload.get("project_root", ""))
            clip_id = str(payload.get("clip_id", ""))
            prompt = str(payload.get("prompt", "")).strip()
            raw_seed = payload.get("seed")
            seed = int(raw_seed) if raw_seed is not None else random.randint(1, 2_147_483_647)

            root = _validate_project_root(project_root)
            safe_id = _validate_safe_id(clip_id, "clip_id")
            kf_rel = f"03_previz/_keyframes/{safe_id}.png"
            kf_path = resolve_safe_rel_path(root, kf_rel)
            if not kf_path.is_file() or kf_path.stat().st_size <= 0:
                raise ValueError(f"Keyframe not found for clip {safe_id!r}; generate a keyframe first.")

            hist_dir = root / "03_previz" / "_keyframes" / "_history"
            hist_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(kf_path, hist_dir / f"{safe_id}_{int(time.time() * 1000)}.png")

            graph = build_qwen_edit_clip_keyframe_graph(
                project_root=str(root),
                clip_id=safe_id,
                prompt=prompt,
                seed=seed,
            )
            prompt_id = self._submit_prompt(graph)
            self._job_meta[prompt_id] = {
                "kind": "edit_clip_keyframe",
                "clip_id": safe_id,
                "output_rel_path": kf_rel,
            }
            return _json_response(
                {
                    "ok": True,
                    "prompt_id": prompt_id,
                    "seed": seed,
                    "expected_output_rel_path": kf_rel,
                },
                status=200,
                origin=origin,
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=400, origin=origin)

    def handle_extract_last_frame(
        self,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        try:
            res = extract_video_last_frame_to_keyframe(
                project_root=str(payload.get("project_root", "")),
                source_video_rel_path=str(payload.get("source_video_rel_path", "")),
                target_clip_id=str(payload.get("target_clip_id", "")),
            )
            return _json_response(
                {"ok": True, "keyframe_rel_path": res["keyframe_rel_path"]},
                status=200,
                origin=origin,
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=400, origin=origin)

    def handle_generate_narration(
        self,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        try:
            root = _validate_project_root(payload.get("project_root", ""))
            safe_id = _validate_safe_id(str(payload.get("clip_id", "")), "clip_id")
            text = str(payload.get("text", "")).strip()
            if not text:
                raise ValueError("Narration text must be non-empty")
            speaker_id = int(payload.get("speaker_id", 58))
            speed = max(0.5, min(1.8, float(payload.get("speed", 1.0))))
            fps = max(1, int(payload.get("fps", 24)))

            audio_rel = f"04_audio/{safe_id}.wav"
            dst_wav = resolve_safe_rel_path(root, audio_rel)
            dst_wav.parent.mkdir(parents=True, exist_ok=True)
            self._tts_runner(text, dst_wav, speaker_id, speed)
            if not dst_wav.is_file() or dst_wav.stat().st_size <= 44:
                raise RuntimeError(f"Generated narration WAV missing or empty: {audio_rel}")

            duration_sec = read_wav_duration_sec(dst_wav)
            recommended_frames = compute_recommended_frames(duration_sec, fps=fps)
            return _json_response(
                {
                    "ok": True,
                    "clip_id": safe_id,
                    "audio_rel_path": audio_rel,
                    "duration_sec": duration_sec,
                    "recommended_frames": recommended_frames,
                    "speaker_id": speaker_id,
                    "speed": speed,
                },
                status=200,
                origin=origin,
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=400, origin=origin)

    def handle_export_post_package(
        self,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        try:
            root = _validate_project_root(payload.get("project_root", ""))
            project_title = str(payload.get("project_title") or root.name).strip() or "Director_Timeline"
            fps = max(1, int(payload.get("fps", 24)))
            width = max(64, int(payload.get("width", 576)))
            height = max(64, int(payload.get("height", 1024)))
            raw_clips = payload.get("clips")
            if not isinstance(raw_clips, list) or len(raw_clips) == 0:
                raise ValueError("clips must be a non-empty list")

            entries: list[TimelineClipEntry] = []
            for item in raw_clips:
                if not isinstance(item, dict):
                    continue
                cid = _validate_safe_id(str(item.get("clip_id", "")), "clip_id")
                v_rel = str(item.get("video_rel_path", "")).strip()
                if not v_rel:
                    raise ValueError(f"Missing video_rel_path for clip {cid}")
                v_path = resolve_safe_rel_path(root, v_rel)
                if not v_path.is_file() or v_path.stat().st_size <= 0:
                    raise ValueError(f"Video file missing or empty: {v_rel!r}")

                a_path: Path | None = None
                a_dur = 0.0
                a_rel = str(item.get("audio_rel_path") or "").strip()
                if a_rel:
                    cand_audio = resolve_safe_rel_path(root, a_rel)
                    if cand_audio.is_file() and cand_audio.stat().st_size > 44:
                        a_path = cand_audio
                        try:
                            a_dur = read_wav_duration_sec(cand_audio)
                        except Exception:
                            a_dur = 0.0

                v_dur = float(self._duration_prober(v_path))
                if v_dur <= 0:
                    v_dur = 4.0
                narration_zh = str(item.get("narration_zh") or "").strip()
                entries.append(
                    TimelineClipEntry(
                        clip_id=cid,
                        video_path=v_path,
                        audio_path=a_path,
                        duration_sec=v_dur,
                        audio_duration_sec=a_dur,
                        narration_zh=narration_zh,
                    )
                )

            if not entries:
                raise ValueError("No valid clips provided for post package export")

            post_dir = root / "05_post_package"
            post_dir.mkdir(parents=True, exist_ok=True)
            srt_path = post_dir / "subtitles.srt"
            xml_path = post_dir / "timeline.fcpxml"
            mp4_path = post_dir / "rough_cut_narrated.mp4"

            srt_text = build_srt_content(entries)
            _atomic_write_text(srt_path, srt_text)

            fcpxml_text = build_fcpxml_content(
                project_title,
                entries,
                fps=fps,
                width=width,
                height=height,
            )
            _atomic_write_text(xml_path, fcpxml_text)

            self._narrated_stitcher(entries, mp4_path)
            total_dur = round(sum(e.duration_sec for e in entries), 3)
            return _json_response(
                {
                    "ok": True,
                    "mp4_rel_path": "05_post_package/rough_cut_narrated.mp4",
                    "srt_rel_path": "05_post_package/subtitles.srt",
                    "fcpxml_rel_path": "05_post_package/timeline.fcpxml",
                    "total_duration_sec": total_dur,
                    "clip_count": len(entries),
                },
                status=200,
                origin=origin,
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=400, origin=origin)

    def handle_approve_asset(
        self,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        try:
            approved_rel = approve_asset_candidate(
                payload.get("project_root", ""),
                str(payload.get("asset_id", "")),
                str(payload.get("candidate_rel_path", "")),
            )
            return _json_response(
                {"ok": True, "approved_rel_path": approved_rel},
                status=200,
                origin=origin,
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=400, origin=origin)

    def handle_generate_asset(
        self,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        if self._submit_prompt is None:
            return _json_response(
                {"ok": False, "error": "ComfyUI prompt submission backend is not connected"},
                status=503,
                origin=origin,
            )
        try:
            seed = payload.get("seed")
            seed_int = int(seed) if seed is not None else random.randint(1, 2**31 - 1)
            asset_id = str(payload.get("asset_id", ""))
            auto_approve = bool(payload.get("auto_approve", False))
            graph = build_ma_asset_prompt_graph(
                project_root=str(payload.get("project_root", "")),
                asset_id=asset_id,
                prompt=str(payload.get("prompt", "")),
                width=int(payload.get("width", 1280)),
                height=int(payload.get("height", 720)),
                seed=seed_int,
                ref_rel_paths=payload.get("ref_rel_paths") or [],
                auto_approve=auto_approve,
            )
            prompt_id = self._submit_prompt(graph)
            expected_rel = f"01_assets/{asset_id}.png" if auto_approve else f"01_assets/_candidates/{asset_id}"
            self._job_meta[prompt_id] = {
                "kind": "asset",
                "asset_id": asset_id,
                "project_root": str(payload.get("project_root", "")),
                "output_rel_path": expected_rel,
            }
            return _json_response(
                {
                    "ok": True,
                    "prompt_id": prompt_id,
                    "seed": seed_int,
                    "expected_output_rel_path": expected_rel,
                },
                status=200,
                origin=origin,
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=400, origin=origin)

    def handle_generate_concept(
        self,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        if self._submit_prompt is None:
            return _json_response(
                {"ok": False, "error": "ComfyUI prompt submission backend is not connected"},
                status=503,
                origin=origin,
            )
        try:
            concept_root_raw = str(payload.get("concept_root") or payload.get("project_root") or "")
            root = _validate_project_root(concept_root_raw)
            concept_id = _validate_safe_id(str(payload.get("concept_id", "")), "concept_id")
            engine = str(payload.get("engine") or "z_image_turbo").strip().lower()
            if engine not in ("flux2_dev", "z_image_turbo", "minimax_h3"):
                raise ValueError(
                    f"Unsupported concept engine: {engine!r} (expected 'flux2_dev', 'z_image_turbo', or 'minimax_h3')"
                )

            prompt = str(payload.get("prompt", "")).strip()
            prompt_zh = str(payload.get("prompt_zh", "") or "").strip()
            negative_prompt = str(payload.get("negative_prompt", "") or "").strip()
            negative_prompt_zh = str(payload.get("negative_prompt_zh", "") or "").strip()
            effective_neg = negative_prompt or negative_prompt_zh
            if effective_neg:
                sep = " " if prompt.endswith((".", "!", "?", "。", "！", "？")) else ". "
                compiled_prompt = f"{prompt}{sep}Strictly avoid: {effective_neg}."
            else:
                compiled_prompt = prompt

            width = int(payload.get("width", 1536))
            height = int(payload.get("height", 864))
            seed = payload.get("seed")
            seed_int = int(seed) if seed is not None else random.randint(1, 2**31 - 1)
            ref_rel_paths = [str(p) for p in (payload.get("ref_rel_paths") or []) if str(p).strip()]

            if engine == "flux2_dev":
                graph = build_flux2_dev_prompt_graph(
                    project_root=str(root),
                    concept_id=concept_id,
                    prompt=compiled_prompt,
                    width=width,
                    height=height,
                    seed=seed_int,
                    ref_rel_paths=ref_rel_paths,
                    auto_approve=True,
                )
            elif engine == "z_image_turbo":
                graph = build_zimage_turbo_prompt_graph(
                    project_root=str(root),
                    concept_id=concept_id,
                    prompt=compiled_prompt,
                    width=width,
                    height=height,
                    seed=seed_int,
                    auto_approve=True,
                )
            else:
                graph = build_ma_asset_prompt_graph(
                    project_root=str(root),
                    asset_id=concept_id,
                    prompt=compiled_prompt,
                    width=width,
                    height=height,
                    seed=seed_int,
                    ref_rel_paths=ref_rel_paths,
                    auto_approve=True,
                )

            assets_dir = root / "01_assets"
            assets_dir.mkdir(parents=True, exist_ok=True)
            meta_payload = {
                "concept_id": concept_id,
                "engine": engine,
                "prompt": prompt,
                "prompt_zh": prompt_zh,
                "negative_prompt": negative_prompt,
                "negative_prompt_zh": negative_prompt_zh,
                "width": width,
                "height": height,
                "seed": seed_int,
                "ref_rel_paths": ref_rel_paths if engine in ("flux2_dev", "minimax_h3") else [],
            }
            meta_path = assets_dir / f"{concept_id}.meta.json"
            fd, tmp_name = tempfile.mkstemp(prefix=".concept_meta_", suffix=".tmp", dir=str(assets_dir))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(meta_payload, fh, ensure_ascii=False, indent=2)
                os.replace(tmp_name, meta_path)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise

            prompt_id = self._submit_prompt(graph)
            expected_rel = f"01_assets/{concept_id}.png"
            self._job_meta[prompt_id] = {
                "kind": "concept",
                "concept_id": concept_id,
                "engine": engine,
                "project_root": str(root),
                "output_rel_path": expected_rel,
            }
            return _json_response(
                {
                    "ok": True,
                    "prompt_id": prompt_id,
                    "concept_id": concept_id,
                    "engine": engine,
                    "seed": seed_int,
                    "expected_output_rel_path": expected_rel,
                },
                status=200,
                origin=origin,
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=400, origin=origin)

    def handle_list_concepts(
        self,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        try:
            concept_root_raw = str(payload.get("concept_root") or payload.get("project_root") or "")
            items = list_concept_items(concept_root_raw)
            return _json_response({"ok": True, "items": items}, status=200, origin=origin)
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=400, origin=origin)

    def handle_import_concept_to_asset(
        self,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        try:
            asset_id = str(payload.get("asset_id", "")).strip()
            approved_rel, candidate_rel = import_concept_to_asset(
                payload.get("concept_root", ""),
                str(payload.get("concept_rel_path", "")),
                payload.get("project_root", ""),
                asset_id,
            )
            return _json_response(
                {
                    "ok": True,
                    "asset_id": asset_id,
                    "approved_rel_path": approved_rel,
                    "candidate_rel_path": candidate_rel,
                },
                status=200,
                origin=origin,
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=400, origin=origin)

    def handle_concept_tool(
        self,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        if self._submit_prompt is None:
            return _json_response(
                {"ok": False, "error": "ComfyUI prompt submission backend is not connected"},
                status=503,
                origin=origin,
            )
        try:
            concept_root_raw = str(payload.get("concept_root") or payload.get("project_root") or "")
            root = _validate_project_root(concept_root_raw)
            source_rel_path = str(payload.get("source_rel_path") or "").strip()
            output_id = _validate_safe_id(str(payload.get("output_id", "")), "output_id")
            tool = str(payload.get("tool") or "").strip().lower()
            seed = payload.get("seed")
            seed_int = int(seed) if seed is not None else random.randint(1, 2**31 - 1)
            prompt = str(payload.get("prompt") or "").strip()
            prompt_zh = str(payload.get("prompt_zh") or "").strip()
            assets_dir = root / "01_assets"
            assets_dir.mkdir(parents=True, exist_ok=True)

            def _write_meta(cid: str, engine_tag: str, p_en: str, p_zh: str) -> None:
                meta_path = assets_dir / f"{cid}.meta.json"
                fd, tmp_name = tempfile.mkstemp(prefix=".tool_meta_", suffix=".tmp", dir=str(assets_dir))
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as fh:
                        json.dump(
                            {
                                "concept_id": cid,
                                "engine": engine_tag,
                                "prompt": p_en,
                                "prompt_zh": p_zh,
                                "seed": seed_int,
                                "ref_rel_paths": [source_rel_path],
                            },
                            fh,
                            ensure_ascii=False,
                            indent=2,
                        )
                    os.replace(tmp_name, meta_path)
                except Exception:
                    if os.path.exists(tmp_name):
                        os.unlink(tmp_name)
                    raise

            output_ids: list[str] = []
            if tool == "qwen_edit":
                graph = build_qwen_edit_concept_graph(
                    concept_root=str(root),
                    source_rel_path=source_rel_path,
                    output_id=output_id,
                    prompt=prompt or prompt_zh,
                    seed=seed_int,
                )
                _write_meta(output_id, "qwen_edit", prompt, prompt_zh or f"定向修图：{prompt}")
                output_ids = [output_id]
            elif tool == "split_layers":
                layers = max(2, min(6, int(payload.get("layers", 4))))
                graph = build_qwen_layered_split_graph(
                    concept_root=str(root),
                    source_rel_path=source_rel_path,
                    output_id=output_id,
                    layers=layers,
                    seed=seed_int,
                )
                for idx in range(layers):
                    lid = f"{output_id}_L{idx + 1}"
                    _write_meta(lid, "rgba_layer", f"RGBA layer {idx + 1}/{layers}", f"透明拆层 L{idx + 1}/{layers}（来自 {Path(source_rel_path).stem}）")
                    output_ids.append(lid)
            elif tool == "remove_bg":
                graph = build_birefnet_rmbg_graph(
                    concept_root=str(root),
                    source_rel_path=source_rel_path,
                    output_id=output_id,
                )
                _write_meta(output_id, "rmbg", "Transparent RGBA cutout (BiRefNet)", f"透明抠图去背（来自 {Path(source_rel_path).stem}）")
                output_ids = [output_id]
            else:
                raise ValueError(f"Unsupported concept tool: {tool!r} (expected 'qwen_edit', 'split_layers', or 'remove_bg')")

            prompt_id = self._submit_prompt(graph)
            self._job_meta[prompt_id] = {
                "kind": f"concept_tool:{tool}",
                "project_root": str(root),
                "output_rel_path": f"01_assets/{output_ids[0]}.png",
            }
            return _json_response(
                {
                    "ok": True,
                    "prompt_id": prompt_id,
                    "tool": tool,
                    "output_ids": output_ids,
                    "expected_output_rel_paths": [f"01_assets/{cid}.png" for cid in output_ids],
                },
                status=200,
                origin=origin,
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=400, origin=origin)

    def handle_generate_clip(
        self,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        if self._submit_prompt is None:
            return _json_response(
                {"ok": False, "error": "ComfyUI prompt submission backend is not connected"},
                status=503,
                origin=origin,
            )
        try:
            seed = payload.get("seed")
            seed_int = int(seed) if seed is not None else random.randint(1, 2**31 - 1)
            clip_id = str(payload.get("clip_id", ""))
            render_stage = str(payload.get("render_stage", "previz"))
            video_engine = str(payload.get("video_engine", "minimax_h3")).strip().lower()
            use_candidate_path = bool(payload.get("use_candidate_path", False))
            auto_approve = bool(payload.get("auto_approve", False))
            if video_engine == "wan22_i2v":
                graph = build_wan22_i2v_clip_prompt_graph(
                    project_root=str(root) if "root" in locals() else str(payload.get("project_root", "")),
                    clip_id=clip_id,
                    prompt=str(payload.get("prompt", "")),
                    width=int(payload.get("width", 832)),
                    height=int(payload.get("height", 480)),
                    frames=int(payload.get("frames", 81)),
                    seed=seed_int,
                    ref_rel_paths=payload.get("ref_rel_paths") or [],
                    render_stage=render_stage,
                    use_candidate_path=use_candidate_path,
                )
            else:
                graph = build_ref2va_clip_prompt_graph(
                    project_root=str(payload.get("project_root", "")),
                    clip_id=clip_id,
                    prompt=str(payload.get("prompt", "")),
                    width=int(payload.get("width", 1152)),
                    height=int(payload.get("height", 640)),
                    frames=int(payload.get("frames", 124)),
                    seed=seed_int,
                    ref_rel_paths=payload.get("ref_rel_paths") or [],
                    voice_rel_path=payload.get("voice_rel_path") or None,
                    render_stage=render_stage,
                    use_candidate_path=use_candidate_path,
                )
            prompt_id = self._submit_prompt(graph)
            expected_rel = graph["15"]["inputs"]["output_rel_path"]
            self._job_meta[prompt_id] = {
                "kind": "clip",
                "clip_id": clip_id,
                "render_stage": render_stage,
                "auto_approve": auto_approve and use_candidate_path,
                "project_root": str(payload.get("project_root", "")),
                "output_rel_path": expected_rel,
            }
            return _json_response(
                {
                    "ok": True,
                    "prompt_id": prompt_id,
                    "seed": seed_int,
                    "expected_output_rel_path": expected_rel,
                },
                status=200,
                origin=origin,
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=400, origin=origin)

    def handle_rough_cut(
        self,
        payload: dict[str, Any],
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        try:
            upscale_2k = bool(payload.get("upscale_2k", False))
            default_name = "rough_cut_2k.mp4" if upscale_2k else "rough_cut_preview.mp4"
            output_rel, included_count = merge_clips_to_rough_cut(
                payload.get("project_root", ""),
                list(payload.get("clip_rel_paths") or []),
                str(payload.get("output_filename") or default_name),
                upscale_2k=upscale_2k,
            )
            return _json_response(
                {
                    "ok": True,
                    "output_rel_path": output_rel,
                    "included_count": included_count,
                    "upscale_2k": upscale_2k,
                },
                status=200,
                origin=origin,
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=400, origin=origin)

    def handle_job_status(
        self,
        prompt_id: str,
        *,
        origin: str | None = None,
    ) -> BridgeResponse:
        if not prompt_id or not prompt_id.strip():
            return _json_response({"ok": False, "error": "prompt_id is required"}, status=400, origin=origin)
        meta = self._job_meta.get(prompt_id, {})
        if self._get_prompt_status is None:
            return _json_response(
                {
                    "ok": True,
                    "prompt_id": prompt_id,
                    "status": "unknown",
                    "output_rel_path": meta.get("output_rel_path"),
                    "error": None,
                },
                status=200,
                origin=origin,
            )
        try:
            info = self._get_prompt_status(prompt_id)
            status = info.get("status", "unknown")
            if status == "done" and meta.get("kind") == "clip" and meta.get("auto_approve"):
                try:
                    approve_clip_candidate(
                        meta["project_root"],
                        meta["clip_id"],
                        meta["output_rel_path"],
                        meta.get("render_stage", "previz"),
                    )
                    meta["auto_approve"] = False
                except Exception:
                    pass
            return _json_response(
                {
                    "ok": True,
                    "prompt_id": prompt_id,
                    "status": status,
                    "output_rel_path": info.get("output_rel_path") or meta.get("output_rel_path"),
                    "error": info.get("error"),
                },
                status=200,
                origin=origin,
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=500, origin=origin)

    def handle_media(
        self,
        project_root: str,
        rel_path: str,
        *,
        origin: str | None = None,
        range_header: str | None = None,
    ) -> BridgeResponse:
        try:
            root = _validate_project_root(project_root)
            target = resolve_safe_rel_path(root, rel_path)
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=400, origin=origin)

        if not target.is_file():
            return _json_response({"ok": False, "error": f"File not found: {rel_path}"}, status=404, origin=origin)

        allowed_media_exts = _IMAGE_EXTS | _AUDIO_EXTS | _VIDEO_EXTS
        if target.suffix.lower() not in allowed_media_exts:
            return _json_response(
                {"ok": False, "error": f"Unsupported media file type: {target.suffix or '<none>'}"},
                status=403,
                origin=origin,
            )

        file_size = target.stat().st_size
        mime_type = _guess_mime_type(target)
        headers = build_cors_headers(origin)
        headers["Accept-Ranges"] = "bytes"
        headers["Cache-Control"] = "no-store"

        if range_header and range_header.lower().startswith("bytes="):
            spec = range_header[len("bytes=") :].split(",")[0].strip()
            parts = spec.split("-", 1)
            try:
                if not parts[0] and len(parts) > 1 and parts[1]:
                    # Suffix range: bytes=-N (last N bytes)
                    suffix_len = int(parts[1])
                    if suffix_len <= 0:
                        raise ValueError("Invalid suffix length")
                    start = max(0, file_size - suffix_len)
                    end = file_size - 1
                else:
                    start = int(parts[0]) if parts[0] else 0
                    if len(parts) > 1 and parts[1]:
                        end = int(parts[1])
                    else:
                        # Cap open-ended range chunks to 4 MiB so large 2K videos stream without OOM
                        end = min(file_size - 1, start + 4 * 1024 * 1024 - 1)
            except ValueError:
                err_resp = _json_response({"ok": False, "error": "Invalid Range header"}, status=416, origin=origin)
                err_resp.headers["Content-Range"] = f"bytes */{file_size}"
                return err_resp
            start = max(0, start)
            end = min(file_size - 1, end)
            if start > end or start >= file_size:
                err_resp = _json_response({"ok": False, "error": "Range not satisfiable"}, status=416, origin=origin)
                err_resp.headers["Content-Range"] = f"bytes */{file_size}"
                return err_resp
            length = end - start + 1
            with target.open("rb") as fh:
                fh.seek(start)
                chunk = fh.read(length)
            headers["Content-Range"] = f"bytes {start}-{end}/{file_size}"
            headers["Content-Length"] = str(length)
            return BridgeResponse(status=206, headers=headers, body=chunk, content_type=mime_type)

        data = target.read_bytes()
        headers["Content-Length"] = str(len(data))
        return BridgeResponse(status=200, headers=headers, body=data, content_type=mime_type)


def _loopback_base_url(prompt_server: Any) -> str:
    port = getattr(prompt_server, "port", 8188) or 8188
    return f"http://127.0.0.1:{port}"


def pick_directory_native(
    initial_dir: str = "",
    title: str = "选择工程目录",
) -> str:
    """Open the native OS folder picker dialog in an isolated subprocess (main-thread safe for Tk)."""
    init_arg = str(Path(initial_dir).resolve()) if initial_dir and Path(initial_dir).is_dir() else ""
    script = (
        "import sys, tkinter as tk; from tkinter import filedialog; "
        "r = tk.Tk(); r.withdraw(); "
        "r.attributes('-topmost', True); "
        "kw = {'title': sys.argv[1]}; "
        "sys.argv[2] and kw.update({'initialdir': sys.argv[2]}); "
        "p = filedialog.askdirectory(**kw); "
        "r.destroy(); "
        "print(p or '', end='')"
    )
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, "-c", script, title, init_arg],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=300,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Folder picker failed: {(proc.stderr or '').strip()[:200]}")
    selected = (proc.stdout or "").strip()
    return str(Path(selected)) if selected else ""


def _make_comfy_backends(prompt_server: Any) -> tuple[
    Callable[[dict[str, Any]], str],
    Callable[[str], dict[str, Any]],
    Callable[[], dict[str, int]],
]:
    base_url = _loopback_base_url(prompt_server)

    def submit_prompt(graph: dict[str, Any]) -> str:
        body = json.dumps({"prompt": graph, "client_id": "director_bridge"}).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/prompt",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ComfyUI rejected prompt ({exc.code}): {detail}") from exc
        prompt_id = data.get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI /prompt did not return prompt_id: {data}")
        return str(prompt_id)

    def get_queue_summary() -> dict[str, int]:
        try:
            running, pending = prompt_server.prompt_queue.get_current_queue()
            return {"queue_running": len(running), "queue_pending": len(pending)}
        except Exception:
            return {"queue_running": 0, "queue_pending": 0}

    def get_prompt_status(prompt_id: str) -> dict[str, Any]:
        try:
            running, pending = prompt_server.prompt_queue.get_current_queue()
            for item in running:
                if len(item) > 1 and str(item[1]) == prompt_id:
                    return {"status": "running", "error": None}
            for item in pending:
                if len(item) > 1 and str(item[1]) == prompt_id:
                    return {"status": "queued", "error": None}
        except Exception:
            pass

        try:
            history = prompt_server.prompt_queue.get_history(prompt_id=prompt_id)
            if prompt_id in history:
                entry = history[prompt_id]
                status_obj = entry.get("status", {}) if isinstance(entry, dict) else {}
                status_str = status_obj.get("status_str", "")
                if status_str == "error":
                    return {"status": "error", "error": str(status_obj.get("messages", "Execution error"))}
                return {"status": "done", "error": None}
        except Exception:
            pass
        return {"status": "unknown", "error": None}

    return submit_prompt, get_prompt_status, get_queue_summary


_REGISTERED = False


def create_bridge_pna_middleware() -> Callable[[Any, Any], Any]:
    """Create a middleware that appends Access-Control-Allow-Private-Network: true
    strictly on /director_bridge/* responses already permitted by ComfyUI's CORS layer.
    """
    async def _bridge_pna_middleware(request: Any, handler: Any) -> Any:
        response = await handler(request)
        path = getattr(request, "path", "") or ""
        if (
            path.startswith("/director_bridge/")
            and getattr(response, "status", 500) < 400
            and "Access-Control-Allow-Origin" in getattr(response, "headers", {})
        ):
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response

    return _bridge_pna_middleware


def register_bridge_routes(prompt_server: Any = None) -> bool:
    """Register /director_bridge/* HTTP routes on a live ComfyUI PromptServer.

    Returns False cleanly when ComfyUI server or aiohttp is unavailable (offline/test mode).
    """
    global _REGISTERED
    if _REGISTERED:
        return True

    if prompt_server is None:
        try:
            from server import PromptServer  # type: ignore

            prompt_server = getattr(PromptServer, "instance", None)
        except Exception:
            return False

    if prompt_server is None or not hasattr(prompt_server, "routes"):
        return False

    try:
        from aiohttp import web  # type: ignore
    except Exception:
        return False

    submit_prompt, get_prompt_status, get_queue_summary = _make_comfy_backends(prompt_server)
    bridge = DirectorBridgeApp(
        submit_prompt=submit_prompt,
        get_prompt_status=get_prompt_status,
        get_queue_summary=get_queue_summary,
    )

    def _to_web(resp: BridgeResponse) -> Any:
        return web.Response(
            status=resp.status,
            headers=resp.headers,
            body=resp.body,
            content_type=resp.content_type,
        )

    routes = prompt_server.routes

    app_obj = getattr(prompt_server, "app", None)
    if app_obj is not None and hasattr(app_obj, "middlewares"):
        try:
            pna_mw = web.middleware(create_bridge_pna_middleware())
            app_obj.middlewares.insert(0, pna_mw)
        except Exception:
            pass

    @routes.options("/director_bridge/{tail:.*}")
    async def _bridge_options(request: Any) -> Any:
        return _to_web(bridge.handle_options(origin=request.headers.get("Origin")))

    @routes.get("/director_bridge/ping")
    async def _bridge_ping(request: Any) -> Any:
        return _to_web(bridge.handle_ping(origin=request.headers.get("Origin")))

    @routes.post("/director_bridge/scan_project")
    async def _bridge_scan(request: Any) -> Any:
        payload = await request.json()
        resp = await asyncio.to_thread(
            bridge.handle_scan_project, payload, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.post("/director_bridge/pick_directory")
    async def _bridge_pick_directory(request: Any) -> Any:
        payload = await request.json()
        resp = await asyncio.to_thread(
            bridge.handle_pick_directory, payload, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.post("/director_bridge/init_project")
    async def _bridge_init_project(request: Any) -> Any:
        payload = await request.json()
        resp = await asyncio.to_thread(
            bridge.handle_init_project, payload, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.post("/director_bridge/save_project")
    async def _bridge_save_project(request: Any) -> Any:
        payload = await request.json()
        resp = await asyncio.to_thread(
            bridge.handle_save_project, payload, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.post("/director_bridge/approve_clip")
    async def _bridge_approve_clip(request: Any) -> Any:
        payload = await request.json()
        resp = await asyncio.to_thread(
            bridge.handle_approve_clip, payload, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.post("/director_bridge/approve_clip_keyframe")
    async def _bridge_approve_clip_keyframe(request: Any) -> Any:
        payload = await request.json()
        resp = await asyncio.to_thread(
            bridge.handle_approve_clip_keyframe, payload, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.post("/director_bridge/generate_clip_keyframe")
    async def _bridge_gen_clip_keyframe(request: Any) -> Any:
        payload = await request.json()
        resp = await asyncio.to_thread(
            bridge.handle_generate_clip_keyframe, payload, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.post("/director_bridge/edit_clip_keyframe")
    async def _bridge_edit_clip_keyframe(request: Any) -> Any:
        payload = await request.json()
        resp = await asyncio.to_thread(
            bridge.handle_edit_clip_keyframe, payload, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.post("/director_bridge/extract_last_frame")
    async def _bridge_extract_last_frame(request: Any) -> Any:
        payload = await request.json()
        resp = await asyncio.to_thread(
            bridge.handle_extract_last_frame, payload, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.post("/director_bridge/generate_narration")
    async def _bridge_generate_narration(request: Any) -> Any:
        payload = await request.json()
        resp = await asyncio.to_thread(
            bridge.handle_generate_narration, payload, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.post("/director_bridge/export_post_package")
    async def _bridge_export_post_package(request: Any) -> Any:
        payload = await request.json()
        resp = await asyncio.to_thread(
            bridge.handle_export_post_package, payload, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.post("/director_bridge/approve_asset")
    async def _bridge_approve(request: Any) -> Any:
        payload = await request.json()
        resp = await asyncio.to_thread(
            bridge.handle_approve_asset, payload, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.post("/director_bridge/generate_asset")
    async def _bridge_gen_asset(request: Any) -> Any:
        payload = await request.json()
        resp = await asyncio.to_thread(
            bridge.handle_generate_asset, payload, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.post("/director_bridge/generate_concept")
    async def _bridge_gen_concept(request: Any) -> Any:
        payload = await request.json()
        resp = await asyncio.to_thread(
            bridge.handle_generate_concept, payload, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.post("/director_bridge/list_concepts")
    async def _bridge_list_concepts(request: Any) -> Any:
        payload = await request.json()
        resp = await asyncio.to_thread(
            bridge.handle_list_concepts, payload, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.post("/director_bridge/import_concept_to_asset")
    async def _bridge_import_concept_to_asset(request: Any) -> Any:
        payload = await request.json()
        resp = await asyncio.to_thread(
            bridge.handle_import_concept_to_asset, payload, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.post("/director_bridge/concept_tool")
    async def _bridge_concept_tool(request: Any) -> Any:
        payload = await request.json()
        resp = await asyncio.to_thread(
            bridge.handle_concept_tool, payload, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.post("/director_bridge/generate_clip")
    async def _bridge_gen_clip(request: Any) -> Any:
        payload = await request.json()
        resp = await asyncio.to_thread(
            bridge.handle_generate_clip, payload, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.post("/director_bridge/rough_cut")
    async def _bridge_rough_cut(request: Any) -> Any:
        payload = await request.json()
        resp = await asyncio.to_thread(
            bridge.handle_rough_cut, payload, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.get("/director_bridge/job/{prompt_id}")
    async def _bridge_job(request: Any) -> Any:
        prompt_id = request.match_info.get("prompt_id", "")
        resp = await asyncio.to_thread(
            bridge.handle_job_status, prompt_id, origin=request.headers.get("Origin")
        )
        return _to_web(resp)

    @routes.get("/director_bridge/media")
    async def _bridge_media(request: Any) -> Any:
        project_root = request.query.get("project_root", "")
        rel_path = request.query.get("rel_path", "")
        resp = await asyncio.to_thread(
            bridge.handle_media,
            project_root,
            rel_path,
            origin=request.headers.get("Origin"),
            range_header=request.headers.get("Range"),
        )
        return _to_web(resp)

    _REGISTERED = True
    return True

