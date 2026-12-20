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
    collect_ordered_clip_videos,
    ensure_project_dirs,
    load_manifest,
    resolve_safe_rel_path,
)

UPSCALE_BACKENDS = ("auto", "tela", "ffmpeg_lanczos", "none")
STAGES = ("final", "previz")

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VIDEO_RES_RE = re.compile(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})(?:[\s,\[])")
_AUDIO_STREAM_RE = re.compile(r"Stream #\d+:\d+.*?:\s*Audio:")


@dataclass(frozen=True)
class ClipMediaInfo:
    path: Path
    duration_sec: float
    has_audio: bool
    width: int = 0
    height: int = 0


def resolve_ffmpeg_bin(explicit: str | None = None) -> str:
    """Resolve an FFmpeg executable from explicit arg, env, PATH, or imageio_ffmpeg."""
    if explicit:
        return explicit

    for env_key in ("TELA_FFMPEG", "FFMPEG_BIN"):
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
        "FFmpeg executable not found. Pass --ffmpeg-bin, set TELA_FFMPEG, or install ffmpeg/imageio-ffmpeg."
    )


def detect_tela_upscaler(
    tela_bin: str | None = None,
    tela_upscaler_model: str | None = None,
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
                for ckpt in data.get("models", {}).get("checkpoints", []):
                    if ckpt.get("upscaler") is True and ckpt.get("name"):
                        resolved_model = str(ckpt["name"])
                        break
        except Exception:
            pass

    return resolved_bin, resolved_model


def resolve_upscale_backend(
    requested: str,
    tela_bin: str | None = None,
    tela_upscaler_model: str | None = None,
) -> tuple[str, str]:
    """Resolve effective upscale backend ('tela' | 'ffmpeg_lanczos' | 'none') with log message."""
    if requested not in UPSCALE_BACKENDS:
        raise ValueError(f"Unsupported --upscale-backend: {requested!r}")

    if requested == "none":
        return "none", "已跳过 2K 超分（--upscale-backend none），直接拼接原片。"

    if requested == "ffmpeg_lanczos":
        return "ffmpeg_lanczos", "超分后端：ffmpeg_lanczos（长边 2048，偶数对齐，lanczos + CRF 16）。"

    # requested is 'auto' or 'tela'
    if tela_bin and tela_upscaler_model:
        return (
            "tela",
            f"超分后端：tela（binary={tela_bin}, upscaler={tela_upscaler_model}）。",
        )

    reason = "未检测到 Tela 可执行文件" if not tela_bin else "未检测到 Tela 独立超分权重"
    return (
        "ffmpeg_lanczos",
        f"提示：{reason}，自动平滑降级为 ffmpeg_lanczos 2K 超分（长边 2048，lanczos + CRF 16）。",
    )


def probe_media_info(video_path: Path, ffmpeg_bin: str) -> ClipMediaInfo:
    """Probe duration, resolution, and audio presence via `ffmpeg -i` (works even without ffprobe)."""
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

    has_audio = bool(_AUDIO_STREAM_RE.search(stderr))
    return ClipMediaInfo(
        path=video_path,
        duration_sec=duration_sec,
        has_audio=has_audio,
        width=width,
        height=height,
    )


def build_upscale_command(
    src_path: Path,
    dst_path: Path,
    ffmpeg_bin: str = "ffmpeg",
    backend: str = "ffmpeg_lanczos",
    tela_bin: str | None = None,
    tela_upscaler_model: str | None = None,
) -> list[str]:
    """Build 2K upscale command for one clip."""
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

    # Long edge 2048, preserve aspect ratio, force even width/height (-2)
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
    all_audio = all(c.has_audio for c in clips)

    # Direct concat without crossfade
    if crossfade_sec <= 0:
        filter_parts: list[str] = []
        concat_inputs: list[str] = []
        for idx, clip in enumerate(clips):
            filter_parts.append(f"[{idx}:v]setpts=PTS-STARTPTS[v{idx}]")
            if any_audio:
                if clip.has_audio:
                    filter_parts.append(f"[{idx}:a]asetpts=PTS-STARTPTS[a{idx}]")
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
    min_dur = min((c.duration_sec for c in clips if c.duration_sec > 0), default=2.0)
    fade = min(float(crossfade_sec), max(0.05, min_dur * 0.45))

    filter_parts = []
    for idx, clip in enumerate(clips):
        filter_parts.append(f"[{idx}:v]setpts=PTS-STARTPTS,fps=24,format=yuv420p[v{idx}]")
        if any_audio:
            if clip.has_audio:
                filter_parts.append(f"[{idx}:a]asetpts=PTS-STARTPTS,aresample=44100[a{idx}]")
            else:
                dur = max(clip.duration_sec, fade + 0.1)
                filter_parts.append(
                    f"anullsrc=channel_layout=stereo:sample_rate=44100,atrim=0:{dur:.3f},asetpts=PTS-STARTPTS[a{idx}]"
                )

    # Chain video xfade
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

    # Chain audio acrossfade only when at least one clip has audio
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
    _ = all_audio
    return cmd


def run_pipeline(
    project_root: str | Path,
    manifest_rel_path: str = "project_manifest.json",
    stage: str = "final",
    crossfade_sec: float = 0.35,
    upscale_backend: str = "auto",
    ffmpeg_bin: str | None = None,
    tela_bin: str | None = None,
    tela_upscaler_model: str | None = None,
    output_name: str = "rough_cut_preview.mp4",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute or dry-run the 2K upscale + rough-cut pipeline in exact manifest order."""
    if stage not in STAGES:
        raise ValueError(f"--stage must be one of {STAGES}, got {stage!r}")

    root_path = Path(project_root).resolve()
    manifest_path = resolve_safe_rel_path(root_path, manifest_rel_path)
    manifest = load_manifest(manifest_path)

    clip_ids = [str(c.get("clip_id", "")) for c in manifest.get("clips", [])]
    existing_paths, missing_ids = collect_ordered_clip_videos(manifest, root_path, render_stage=stage)
    if missing_ids:
        raise FileNotFoundError(
            f"Missing {stage} clip video(s) on disk: {', '.join(missing_ids)}. "
            f"Run render workflows first or pass --stage previz."
        )
    if not existing_paths:
        raise FileNotFoundError(f"No clips found in manifest for stage={stage!r}.")

    resolved_ffmpeg = ffmpeg_bin or ("ffmpeg" if dry_run else resolve_ffmpeg_bin())
    detected_tela_bin, detected_tela_model = detect_tela_upscaler(tela_bin, tela_upscaler_model)
    effective_backend, backend_note = resolve_upscale_backend(
        upscale_backend,
        tela_bin=detected_tela_bin,
        tela_upscaler_model=detected_tela_model,
    )

    upscaled_dir = resolve_safe_rel_path(root_path, "05_upscaled_2k")
    export_output = resolve_safe_rel_path(root_path, f"06_export/{output_name}")

    planned_commands: list[list[str]] = []
    concat_sources: list[Path] = []

    for clip_id, src_path in zip(clip_ids, existing_paths):
        if effective_backend == "none":
            concat_sources.append(src_path)
        else:
            dst_path = resolve_safe_rel_path(root_path, f"05_upscaled_2k/{clip_id}.mp4")
            planned_commands.append(
                build_upscale_command(
                    src_path=src_path,
                    dst_path=dst_path,
                    ffmpeg_bin=resolved_ffmpeg,
                    backend=effective_backend,
                    tela_bin=detected_tela_bin,
                    tela_upscaler_model=detected_tela_model,
                )
            )
            concat_sources.append(dst_path)

    if dry_run:
        dummy_infos = [ClipMediaInfo(path=p, duration_sec=2.0, has_audio=True) for p in concat_sources]
        concat_cmd = build_concat_command(
            dummy_infos,
            export_output,
            crossfade_sec=crossfade_sec,
            ffmpeg_bin=resolved_ffmpeg,
        )
        planned_commands.append(concat_cmd)
        print(f"[DRY-RUN] {backend_note}")
        print(f"[DRY-RUN] Stage: {stage} | Clips ({len(clip_ids)}): {', '.join(clip_ids)}")
        print(f"[DRY-RUN] Upscale Dir: {upscaled_dir}")
        print(f"[DRY-RUN] Rough Cut Output: {export_output}")
        for idx, cmd in enumerate(planned_commands, 1):
            print(f"[DRY-RUN] Step {idx}: {' '.join(cmd)}")
        return {
            "dry_run": True,
            "backend": effective_backend,
            "backend_note": backend_note,
            "clip_ids": clip_ids,
            "commands": planned_commands,
            "output_video": str(export_output),
        }

    # Real execution: ensure standard directories (including 05_upscaled_2k & 06_export)
    ensure_project_dirs(root_path)
    print(f"[POST] {backend_note}")

    for cmd in planned_commands:
        subprocess.run(cmd, check=True)

    probed_infos = [probe_media_info(p, ffmpeg_bin=resolved_ffmpeg) for p in concat_sources]
    concat_cmd = build_concat_command(
        probed_infos,
        export_output,
        crossfade_sec=crossfade_sec,
        ffmpeg_bin=resolved_ffmpeg,
    )
    subprocess.run(concat_cmd, check=True)

    return {
        "dry_run": False,
        "backend": effective_backend,
        "backend_note": backend_note,
        "clip_ids": clip_ids,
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
    parser.add_argument("--crossfade-sec", type=float, default=0.35, help="Crossfade duration in seconds (0 = direct concat)")
    parser.add_argument("--upscale-backend", choices=UPSCALE_BACKENDS, default="auto", help="2K upscale backend")
    parser.add_argument("--ffmpeg-bin", default=None, help="Explicit FFmpeg binary path (optional)")
    parser.add_argument("--tela-bin", default=None, help="Explicit Tela binary path (optional)")
    parser.add_argument("--output-name", default="rough_cut_preview.mp4", help="Output filename inside 06_export/")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without executing")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_pipeline(
        project_root=args.project_root,
        manifest_rel_path=args.manifest_rel_path,
        stage=args.stage,
        crossfade_sec=args.crossfade_sec,
        upscale_backend=args.upscale_backend,
        ffmpeg_bin=args.ffmpeg_bin,
        tela_bin=args.tela_bin,
        output_name=args.output_name,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
