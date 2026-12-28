from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
_PARSER_DIR = REPO_ROOT / "custom_nodes" / "director_json_parser"
if str(_PARSER_DIR) not in sys.path:
    sys.path.insert(0, str(_PARSER_DIR))

from manifest_core import (  # noqa: E402
    ensure_project_dirs,
    load_manifest,
    resolve_safe_rel_path,
)

UPSCALE_BACKENDS = (
    "auto",
    "tela",
    "tela_relayvsr_2k",
    "tela_seedvr2_2k",
    "ffmpeg_lanczos",
    "none",
)
_TELA_ENGINES = frozenset({"tela", "tela_relayvsr_2k", "tela_seedvr2_2k"})
STAGES = ("final", "previz")

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VIDEO_RES_RE = re.compile(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})(?:[\s,\[])")
_VIDEO_FPS_RE = re.compile(r"Video:.*?,\s*(\d+(?:\.\d+)?)\s*fps")
_AUDIO_STREAM_RE = re.compile(r"Stream #\d+:\d+.*?:\s*Audio:")
_SECRET_RE = re.compile(
    r"(?:Bearer\s+\S+|sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9_-]{12,}|hf_[A-Za-z0-9_-]{12,})",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ClipMediaInfo:
    path: Path
    duration_sec: float
    has_audio: bool
    width: int = 0
    height: int = 0
    fps: float = 0.0


@dataclass(frozen=True)
class PostPipelineConfig:
    upscale_engine: str = "auto"
    upscale_input_dir: Path | None = None
    upscale_output_dir: Path = Path("05_upscaled_2k")
    rough_cut_output: Path = Path("06_export/rough_cut_preview.mp4")
    crossfade_sec: float = 0.35


def _redact_secrets(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED]", str(text or ""))


def _is_non_empty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def extract_ordered_clips(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Prefer flat clips[] when non-empty; otherwise flatten shots[].clips[] in order."""
    flat = manifest.get("clips")
    if isinstance(flat, list) and len(flat) > 0:
        return [c for c in flat if isinstance(c, dict)]

    flattened: list[dict[str, Any]] = []
    shots = manifest.get("shots")
    if isinstance(shots, list):
        for shot in shots:
            if not isinstance(shot, dict):
                continue
            sub_clips = shot.get("clips")
            if isinstance(sub_clips, list):
                flattened.extend(c for c in sub_clips if isinstance(c, dict))
    return flattened


def parse_post_pipeline(manifest: dict[str, Any], root_path: Path) -> PostPipelineConfig:
    """Parse optional manifest.post_pipeline with strict relative path safety validation."""
    raw = manifest.get("post_pipeline")
    cfg = raw if isinstance(raw, dict) else {}

    engine = str(cfg.get("upscale_engine") or "auto").strip()
    if engine not in UPSCALE_BACKENDS:
        raise ValueError(f"Unsupported post_pipeline.upscale_engine: {engine!r}")

    input_dir_raw = cfg.get("upscale_input_dir")
    input_dir = (
        resolve_safe_rel_path(root_path, str(input_dir_raw))
        if isinstance(input_dir_raw, str) and input_dir_raw.strip()
        else None
    )

    output_dir_raw = cfg.get("upscale_output_dir") or "05_upscaled_2k"
    output_dir = resolve_safe_rel_path(root_path, str(output_dir_raw))

    rough_cut_raw = cfg.get("rough_cut_output") or "06_export/rough_cut_preview.mp4"
    rough_cut_output = resolve_safe_rel_path(root_path, str(rough_cut_raw))

    crossfade_raw = cfg.get("crossfade_sec", 0.35)
    try:
        crossfade_sec = float(crossfade_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid post_pipeline.crossfade_sec: {crossfade_raw!r}") from exc

    return PostPipelineConfig(
        upscale_engine=engine,
        upscale_input_dir=input_dir,
        upscale_output_dir=output_dir,
        rough_cut_output=rough_cut_output,
        crossfade_sec=crossfade_sec,
    )


def resolve_ffmpeg_bin(explicit: str | None = None) -> str:
    """Resolve FFmpeg binary from explicit arg, FFMPEG_BIN/TELA_FFMPEG, PATH, or imageio_ffmpeg."""
    if explicit:
        return explicit

    for env_key in ("FFMPEG_BIN", "TELA_FFMPEG"):
        env_val = os.environ.get(env_key)
        if env_val and Path(env_val).is_file():
            return env_val

    from_path = shutil.which("ffmpeg")
    if from_path:
        return from_path

    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass

    raise FileNotFoundError(
        "FFmpeg executable not found. Pass --ffmpeg-bin, set FFMPEG_BIN/TELA_FFMPEG, or install ffmpeg/imageio-ffmpeg."
    )


def build_tela_env(
    project_root: str | Path,
    ffmpeg_bin: str,
    *,
    overwrite: bool = False,
) -> dict[str, str]:
    """Build subprocess env for Tela: preserve external HDD caches, default unset caches to project HDD."""
    env = dict(os.environ)
    root = Path(project_root).resolve()
    persistent_cache_root = root / ".tela_cache"

    if not (env.get("TELA_CACHE") or "").strip():
        env["TELA_CACHE"] = str(persistent_cache_root)
    if not (env.get("TELA_SPILL_DIR") or "").strip():
        env["TELA_SPILL_DIR"] = str(Path(env["TELA_CACHE"]) / "spill")
    if not (env.get("HF_HOME") or "").strip():
        env["HF_HOME"] = str(persistent_cache_root / "hf")
    if not (env.get("HF_HUB_CACHE") or "").strip():
        env["HF_HUB_CACHE"] = str(Path(env["HF_HOME"]) / "hub")

    env["TELA_FFMPEG"] = ffmpeg_bin
    env["TELA_OFFLINE"] = "1"
    if overwrite:
        env["TELA_OVERWRITE"] = "1"
    else:
        env.pop("TELA_OVERWRITE", None)
    return env


def detect_tela_upscaler(
    tela_bin: str | None = None,
    tela_upscaler_model: str | None = None,
    *,
    preferred_engine: str = "auto",
) -> tuple[str | None, str | None]:
    """Detect Tela binary and dedicated upscaler checkpoint without hardcoded drive paths."""
    resolved_bin = tela_bin or os.environ.get("TELA_BIN") or shutil.which("tela")
    resolved_model = tela_upscaler_model or os.environ.get("TELA_UPSCALER_MODEL")

    if resolved_bin and not resolved_model:
        try:
            proc = subprocess.run(
                [resolved_bin, "doctor", "--json"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.stdout.strip().startswith("{"):
                data = json.loads(proc.stdout)
                ckpts = [
                    str(c["name"])
                    for c in data.get("models", {}).get("checkpoints", [])
                    if c.get("upscaler") is True and c.get("name")
                ]
                if preferred_engine == "tela_relayvsr_2k":
                    matched = [n for n in ckpts if "relay" in n.lower()]
                    resolved_model = matched[0] if matched else None
                elif preferred_engine == "tela_seedvr2_2k":
                    matched = [n for n in ckpts if "seedvr" in n.lower()]
                    resolved_model = matched[0] if matched else None
                elif ckpts:
                    resolved_model = ckpts[0]
        except Exception:
            pass

    return resolved_bin, resolved_model


def resolve_upscale_backend(
    requested: str,
    tela_bin: str | None = None,
    tela_upscaler_model: str | None = None,
    *,
    strict: bool = False,
) -> tuple[str, str]:
    """Resolve effective upscale backend ('tela' | 'ffmpeg_lanczos' | 'none') with log message."""
    if requested not in UPSCALE_BACKENDS:
        raise ValueError(f"Unsupported --upscale-backend: {requested!r}")

    if requested == "none":
        return "none", "已跳过 2K 超分（none / --skip-upscale），直接拼接成片。"

    if requested == "ffmpeg_lanczos":
        return "ffmpeg_lanczos", "超分后端：ffmpeg_lanczos（长边 2048，偶数对齐，lanczos + CRF 16）。"

    # requested is 'auto' or one of _TELA_ENGINES
    if tela_bin and tela_upscaler_model:
        return (
            "tela",
            f"超分后端：tela（engine={requested}, binary={tela_bin}, upscaler={tela_upscaler_model}）。",
        )

    reason = "未检测到 Tela 可执行文件" if not tela_bin else f"未检测到 {requested} 对应的 Tela 独立超分权重"
    if strict and requested in _TELA_ENGINES:
        raise FileNotFoundError(f"Strict mode blocked: {reason}。")

    return (
        "ffmpeg_lanczos",
        f"提示：{reason}，自动平滑降级为 ffmpeg_lanczos 2K 超分（长边 2048，lanczos + CRF 16）。",
    )


def probe_media_info(video_path: Path, ffmpeg_bin: str) -> ClipMediaInfo:
    """Probe duration, resolution, fps, and audio presence via `ffmpeg -i` (no ffprobe required)."""
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-i", str(video_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    stderr = proc.stderr or ""
    duration_sec = 0.0
    dur_match = _DURATION_RE.search(stderr)
    if dur_match:
        h, m, s = int(dur_match.group(1)), int(dur_match.group(2)), float(dur_match.group(3))
        duration_sec = h * 3600.0 + m * 60.0 + s

    width, height = 0, 0
    res_match = _VIDEO_RES_RE.search(stderr)
    if res_match:
        width, height = int(res_match.group(1)), int(res_match.group(2))

    fps = 0.0
    fps_match = _VIDEO_FPS_RE.search(stderr)
    if fps_match:
        fps = float(fps_match.group(1))

    has_audio = bool(_AUDIO_STREAM_RE.search(stderr))
    return ClipMediaInfo(
        path=video_path,
        duration_sec=duration_sec,
        has_audio=has_audio,
        width=width,
        height=height,
        fps=fps,
    )


def build_upscale_command(
    src_path: Path,
    dst_path: Path,
    ffmpeg_bin: str = "ffmpeg",
    backend: str = "ffmpeg_lanczos",
    tela_bin: str | None = None,
    tela_upscaler_model: str | None = None,
) -> list[str]:
    """Build 2K upscale command for one clip (matches Tela 0.5.25 CLI or FFmpeg lanczos)."""
    if backend == "tela" and tela_bin and tela_upscaler_model:
        return [
            tela_bin,
            "render",
            "-i",
            str(src_path),
            "--upscaler",
            f"{tela_upscaler_model}:x2",
            "--preview",
            "off",
            "--offline",
            "-o",
            str(dst_path),
        ]

    # Long edge 2048, preserve aspect ratio for both landscape & portrait, force even dimensions (-2)
    scale_filter = "scale='if(gte(iw,ih),2048,-2)':'if(gte(iw,ih),-2,2048)':flags=lanczos"
    return [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src_path),
        "-vf",
        scale_filter,
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(dst_path),
    ]


def build_concat_command(
    clips: Sequence[ClipMediaInfo],
    output_path: Path,
    crossfade_sec: float = 0.35,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Build FFmpeg rough-cut concatenation command (single, direct concat, or xfade+acrossfade)."""
    if not clips:
        raise ValueError("clips must be non-empty")

    if len(clips) == 1:
        return [
            ffmpeg_bin,
            "-y",
            "-i",
            str(clips[0].path),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(output_path),
        ]

    cmd: list[str] = [ffmpeg_bin, "-y"]
    for clip in clips:
        cmd.extend(["-i", str(clip.path)])

    any_audio = any(c.has_audio for c in clips)
    min_dur = min((c.duration_sec for c in clips if c.duration_sec > 0), default=2.0)

    # Direct hard-cut concat when crossfade_sec <= 0 or clips are too short for safe fade
    if crossfade_sec <= 0 or min_dur <= 0.12:
        filter_parts: list[str] = []
        concat_inputs: list[str] = []
        for idx, clip in enumerate(clips):
            filter_parts.append(f"[{idx}:v]setpts=PTS-STARTPTS,fps=24,format=yuv420p[v{idx}]")
            if any_audio:
                if clip.has_audio:
                    filter_parts.append(
                        f"[{idx}:a]asetpts=PTS-STARTPTS,aresample=44100,aformat=channel_layouts=stereo[a{idx}]"
                    )
                else:
                    dur = max(clip.duration_sec, 0.1)
                    filter_parts.append(
                        f"anullsrc=channel_layout=stereo:sample_rate=44100,atrim=0:{dur:.3f},asetpts=PTS-STARTPTS[a{idx}]"
                    )
                concat_inputs.append(f"[v{idx}][a{idx}]")
            else:
                concat_inputs.append(f"[v{idx}]")

        a_flag = 1 if any_audio else 0
        out_pads = "[vout][aout]" if any_audio else "[vout]"
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={len(clips)}:v=1:a={a_flag}{out_pads}")
        cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[vout]"])
        if any_audio:
            cmd.extend(["-map", "[aout]", "-c:a", "aac", "-b:a", "192k"])
        else:
            cmd.append("-an")
        cmd.extend(["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_path)])
        return cmd

    # Crossfade mode: clamp fade duration safely against shortest clip
    fade = min(float(crossfade_sec), max(0.05, min_dur * 0.45))

    filter_parts = []
    for idx, clip in enumerate(clips):
        filter_parts.append(f"[{idx}:v]setpts=PTS-STARTPTS,fps=24,format=yuv420p[v{idx}]")
        if any_audio:
            if clip.has_audio:
                filter_parts.append(
                    f"[{idx}:a]asetpts=PTS-STARTPTS,aresample=44100,aformat=channel_layouts=stereo[a{idx}]"
                )
            else:
                dur = max(clip.duration_sec, fade + 0.1)
                filter_parts.append(
                    f"anullsrc=channel_layout=stereo:sample_rate=44100,atrim=0:{dur:.3f},asetpts=PTS-STARTPTS[a{idx}]"
                )

    running_dur = clips[0].duration_sec if clips[0].duration_sec > 0 else 2.0
    prev_v = "v0"
    for idx in range(1, len(clips)):
        offset = max(0.0, running_dur - fade)
        next_v = f"vx{idx}" if idx < len(clips) - 1 else "vout"
        filter_parts.append(
            f"[{prev_v}][v{idx}]xfade=transition=fade:duration={fade:.3f}:offset={offset:.3f}[{next_v}]"
        )
        prev_v = next_v
        clip_dur = clips[idx].duration_sec if clips[idx].duration_sec > 0 else 2.0
        running_dur = offset + clip_dur

    if any_audio:
        prev_a = "a0"
        for idx in range(1, len(clips)):
            next_a = f"ax{idx}" if idx < len(clips) - 1 else "aout"
            filter_parts.append(f"[{prev_a}][a{idx}]acrossfade=d={fade:.3f}[{next_a}]")
            prev_a = next_a

    cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[vout]"])
    if any_audio:
        cmd.extend(["-map", "[aout]", "-c:a", "aac", "-b:a", "192k"])
    else:
        cmd.append("-an")
    cmd.extend(["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_path)])
    return cmd


def _find_clip_source_file(
    clip: dict[str, Any],
    root_path: Path,
    stage: str,
    override_input_dir: Path | None,
) -> Path | None:
    clip_id = str(clip.get("clip_id", "")).strip()
    if not clip_id:
        return None

    output_key = "final_rel_path" if stage == "final" else "previz_rel_path"
    rel_path = clip.get(output_key)
    candidates_exact: list[Path] = []
    if override_input_dir is not None:
        candidates_exact.append(override_input_dir / f"{clip_id}.mp4")
    if isinstance(rel_path, str) and rel_path.strip():
        candidates_exact.append(resolve_safe_rel_path(root_path, rel_path))
    else:
        default_dir = "04_final_shots" if stage == "final" else "03_previz"
        candidates_exact.append(resolve_safe_rel_path(root_path, f"{default_dir}/{clip_id}.mp4"))

    for exact in candidates_exact:
        if _is_non_empty_file(exact):
            return exact

    # Fallback: match VHS-suffixed files (<stem>*.mp4) picking latest mtime
    for exact in candidates_exact:
        if exact.parent.is_dir():
            matches = [p for p in exact.parent.glob(f"{exact.stem}*.mp4") if _is_non_empty_file(p)]
            if matches:
                matches.sort(key=lambda p: (p.stat().st_mtime_ns, p.name))
                return matches[-1]
    return None


def _run_atomic_video_step(
    cmd_builder_target: Path,
    final_dst: Path,
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
) -> None:
    """Execute cmd writing to temporary .part.mp4 on HDD, then atomically replace final_dst."""
    final_dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(cmd, check=True, env=env, shell=False)
        if not _is_non_empty_file(cmd_builder_target):
            raise RuntimeError(f"Output video was not created or is empty: {cmd_builder_target}")
        os.replace(cmd_builder_target, final_dst)
    finally:
        if cmd_builder_target != final_dst and cmd_builder_target.exists():
            cmd_builder_target.unlink(missing_ok=True)


def run_pipeline(
    project_root: str | Path,
    manifest_rel_path: str = "project_manifest.json",
    stage: str = "final",
    crossfade_sec: float | None = None,
    upscale_backend: str | None = None,
    ffmpeg_bin: str | None = None,
    tela_bin: str | None = None,
    tela_upscaler_model: str | None = None,
    output_name: str | None = None,
    dry_run: bool = False,
    skip_upscale: bool = False,
    strict: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Execute or dry-run the 2K upscale + rough-cut pipeline in exact manifest order."""
    if stage not in STAGES:
        raise ValueError(f"--stage must be one of {STAGES}, got {stage!r}")

    root_path = Path(project_root).resolve()
    manifest_path = resolve_safe_rel_path(root_path, manifest_rel_path)
    manifest = load_manifest(manifest_path)

    pp_cfg = parse_post_pipeline(manifest, root_path)
    effective_crossfade = pp_cfg.crossfade_sec if crossfade_sec is None else float(crossfade_sec)
    requested_backend = "none" if skip_upscale else (upscale_backend or pp_cfg.upscale_engine)
    upscaled_dir = pp_cfg.upscale_output_dir
    export_output = (
        resolve_safe_rel_path(root_path, f"06_export/{output_name}")
        if output_name
        else pp_cfg.rough_cut_output
    )

    ordered_clips = extract_ordered_clips(manifest)
    matched_clips: list[tuple[str, Path]] = []
    missing_ids: list[str] = []

    for clip in ordered_clips:
        clip_id = str(clip.get("clip_id", "")).strip()
        src = _find_clip_source_file(clip, root_path, stage, pp_cfg.upscale_input_dir)
        if src is not None:
            matched_clips.append((clip_id, src))
        else:
            missing_ids.append(clip_id)

    if missing_ids:
        if strict:
            raise FileNotFoundError(
                f"Missing {stage} clip video(s) on disk: {', '.join(missing_ids)}. "
                f"Run render workflows first or pass --stage previz."
            )
        print(f"[WARN] Skipping missing {stage} clip(s): {', '.join(missing_ids)}")

    if not matched_clips:
        raise FileNotFoundError(
            f"No existing clip videos found for stage={stage!r}. Missing: {', '.join(missing_ids)}"
        )

    resolved_ffmpeg = ffmpeg_bin or ("ffmpeg" if dry_run else resolve_ffmpeg_bin())
    detected_tela_bin, detected_tela_model = detect_tela_upscaler(
        tela_bin,
        tela_upscaler_model,
        preferred_engine=requested_backend,
    )
    effective_backend, backend_note = resolve_upscale_backend(
        requested_backend,
        tela_bin=detected_tela_bin,
        tela_upscaler_model=detected_tela_model,
        strict=strict,
    )

    planned_commands: list[list[str]] = []
    upscale_tasks: list[tuple[str, Path, Path, list[str]]] = []
    skipped_upscale_ids: list[str] = []
    concat_sources: list[Path] = []
    clip_ids = [cid for cid, _ in matched_clips]

    for clip_id, src_path in matched_clips:
        dst_path = upscaled_dir / f"{clip_id}.mp4"
        if effective_backend == "none":
            # In --skip-upscale mode, prefer already-upscaled 2K clip if present, else source clip
            concat_sources.append(dst_path if _is_non_empty_file(dst_path) else src_path)
            continue

        if _is_non_empty_file(dst_path) and not force:
            skipped_upscale_ids.append(clip_id)
            concat_sources.append(dst_path)
            continue

        part_path = dst_path.with_name(f".{dst_path.stem}.part.mp4")
        cmd = build_upscale_command(
            src_path=src_path,
            dst_path=dst_path if dry_run else part_path,
            ffmpeg_bin=resolved_ffmpeg,
            backend=effective_backend,
            tela_bin=detected_tela_bin,
            tela_upscaler_model=detected_tela_model,
        )
        planned_commands.append(cmd)
        upscale_tasks.append((clip_id, part_path, dst_path, cmd))
        concat_sources.append(dst_path)

    if dry_run:
        dummy_infos = [ClipMediaInfo(path=p, duration_sec=2.0, has_audio=True) for p in concat_sources]
        concat_cmd = build_concat_command(
            dummy_infos,
            export_output,
            crossfade_sec=effective_crossfade,
            ffmpeg_bin=resolved_ffmpeg,
        )
        planned_commands.append(concat_cmd)
        print(f"[DRY-RUN] {backend_note}")
        print(f"[DRY-RUN] Stage: {stage} | Clips ({len(clip_ids)}): {', '.join(clip_ids)}")
        if skipped_upscale_ids:
            print(f"[DRY-RUN] Resume-skip existing 2K clip(s): {', '.join(skipped_upscale_ids)}")
        print(f"[DRY-RUN] Upscale Dir: {upscaled_dir}")
        print(f"[DRY-RUN] Rough Cut Output: {export_output}")
        for idx, cmd in enumerate(planned_commands, 1):
            print(f"[DRY-RUN] Step {idx}: {' '.join(cmd)}")
        return {
            "dry_run": True,
            "backend": effective_backend,
            "backend_note": backend_note,
            "clip_ids": clip_ids,
            "missing_clip_ids": missing_ids,
            "skipped_upscale_ids": skipped_upscale_ids,
            "commands": planned_commands,
            "output_video": str(export_output),
        }

    ensure_project_dirs(root_path)
    upscaled_dir.mkdir(parents=True, exist_ok=True)
    export_output.parent.mkdir(parents=True, exist_ok=True)
    print(f"[POST] {backend_note}")
    if skipped_upscale_ids:
        print(f"[POST] Resume-skip existing 2K clip(s): {', '.join(skipped_upscale_ids)}")

    tela_env = (
        build_tela_env(root_path, resolved_ffmpeg, overwrite=force)
        if effective_backend == "tela"
        else None
    )
    if tela_env is not None:
        Path(tela_env["TELA_CACHE"]).mkdir(parents=True, exist_ok=True)
        Path(tela_env["TELA_SPILL_DIR"]).mkdir(parents=True, exist_ok=True)
        Path(tela_env["HF_HOME"]).mkdir(parents=True, exist_ok=True)

    for _cid, part_path, dst_path, cmd in upscale_tasks:
        _run_atomic_video_step(part_path, dst_path, cmd, env=tela_env)

    probed_infos = [probe_media_info(p, ffmpeg_bin=resolved_ffmpeg) for p in concat_sources]
    export_part = export_output.with_name(f".{export_output.stem}.part.mp4")
    concat_cmd = build_concat_command(
        probed_infos,
        export_part,
        crossfade_sec=effective_crossfade,
        ffmpeg_bin=resolved_ffmpeg,
    )
    _run_atomic_video_step(export_part, export_output, concat_cmd)

    return {
        "dry_run": False,
        "backend": effective_backend,
        "backend_note": backend_note,
        "clip_ids": clip_ids,
        "missing_clip_ids": missing_ids,
        "skipped_upscale_ids": skipped_upscale_ids,
        "upscaled_videos": [str(p) for p in concat_sources],
        "output_video": str(export_output),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline 2K upscale + rough-cut concatenation pipeline for PromptAssistant_H3_Kit."
    )
    parser.add_argument("--project-root", required=True, help="Project root directory containing project_manifest.json")
    parser.add_argument("--manifest-rel-path", default="project_manifest.json", help="Relative path to project manifest")
    parser.add_argument("--stage", choices=STAGES, default="final", help="Source clip stage (default: final)")
    parser.add_argument("--crossfade-sec", type=float, default=None, help="Crossfade duration in seconds (0 = direct concat)")
    parser.add_argument("--upscale-backend", choices=UPSCALE_BACKENDS, default=None, help="2K upscale backend")
    parser.add_argument("--skip-upscale", action="store_true", help="Skip 2K upscale and concatenate existing clips directly")
    parser.add_argument("--strict", action="store_true", help="Fail if any clip is missing or requested Tela upscaler is unavailable")
    parser.add_argument("--force", action="store_true", help="Re-run 2K upscale even if target file already exists")
    parser.add_argument("--ffmpeg-bin", default=None, help="Explicit FFmpeg binary path (optional)")
    parser.add_argument("--tela-bin", default=None, help="Explicit Tela binary path (optional)")
    parser.add_argument("--tela-upscaler-model", default=None, help="Explicit Tela upscaler checkpoint name/path (optional)")
    parser.add_argument("--output-name", default=None, help="Override output filename inside 06_export/")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without executing")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        run_pipeline(
            project_root=args.project_root,
            manifest_rel_path=args.manifest_rel_path,
            stage=args.stage,
            crossfade_sec=args.crossfade_sec,
            upscale_backend=args.upscale_backend,
            ffmpeg_bin=args.ffmpeg_bin,
            tela_bin=args.tela_bin,
            tela_upscaler_model=args.tela_upscaler_model,
            output_name=args.output_name,
            dry_run=args.dry_run,
            skip_upscale=args.skip_upscale,
            strict=args.strict,
            force=args.force,
        )
        return 0
    except subprocess.CalledProcessError as exc:
        detail = _redact_secrets(exc.stderr or exc.stdout or str(exc))
        print(f"[ERROR] Subprocess failed (code={exc.returncode}): {detail}", file=sys.stderr)
        return exc.returncode or 1
    except Exception as exc:
        print(f"[ERROR] {_redact_secrets(str(exc))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
