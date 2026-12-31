from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence
from xml.sax.saxutils import escape as xml_escape


@dataclass(frozen=True)
class TimelineClipEntry:
    clip_id: str
    video_path: Path
    duration_sec: float
    narration_zh: str = ""
    audio_path: Path | None = None
    audio_duration_sec: float = 0.0


def compute_recommended_frames(
    duration_sec: float,
    fps: int = 24,
    *,
    breath_padding_sec: float = 0.4,
    min_frames: int = 48,
    max_frames: int = 240,
) -> int:
    """Convert measured speech duration into recommended video frames with breath padding."""
    safe_dur = max(0.0, float(duration_sec))
    safe_fps = max(1, int(fps))
    raw = int(round((safe_dur + breath_padding_sec) * safe_fps))
    return max(min_frames, min(max_frames, raw))


def read_wav_duration_sec(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        if rate <= 0:
            return 0.0
        return round(frames / float(rate), 3)


def _format_srt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours = ms_total // 3_600_000
    rem = ms_total % 3_600_000
    minutes = rem // 60_000
    rem = rem % 60_000
    secs = rem // 1000
    ms = rem % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def build_srt_content(entries: Sequence[TimelineClipEntry]) -> str:
    """Build standard UTF-8 SRT subtitle file from sequential timeline entries."""
    blocks: list[str] = []
    cursor = 0.0
    index = 1
    for entry in entries:
        dur = max(0.1, float(entry.duration_sec))
        text = (entry.narration_zh or "").strip()
        if text:
            sub_dur = dur
            if entry.audio_duration_sec and entry.audio_duration_sec > 0:
                sub_dur = min(dur, float(entry.audio_duration_sec))
            start_ts = _format_srt_ts(cursor)
            end_ts = _format_srt_ts(cursor + max(0.2, sub_dur))
            blocks.append(f"{index}\n{start_ts} --> {end_ts}\n{text}\n")
            index += 1
        cursor += dur
    return "\n".join(blocks)


def _fcpxml_time(seconds: float, fps: int = 24) -> str:
    frames = max(1, int(round(max(0.0, float(seconds)) * fps)))
    return f"{frames}/{fps}s"


def _file_uri(path: Path) -> str:
    try:
        return path.resolve().as_uri()
    except Exception:
        posix = str(path).replace("\\", "/")
        return f"file:///{posix.lstrip('/')}"


def build_fcpxml_content(
    project_title: str,
    entries: Sequence[TimelineClipEntry],
    *,
    fps: int = 24,
    width: int = 576,
    height: int = 1024,
) -> str:
    """Build Final Cut Pro XML 1.9 timeline compatible with Jianying Pro 12.x and DaVinci Resolve."""
    safe_fps = max(1, int(fps))
    safe_title = xml_escape((project_title or "Director_Timeline").strip() or "Director_Timeline")
    total_sec = sum(max(0.1, float(e.duration_sec)) for e in entries)
    total_dur = _fcpxml_time(total_sec, safe_fps)

    resources: list[str] = [
        f'    <format id="r1" name="FFVideoFormat{width}x{height}p{safe_fps}" '
        f'frameDuration="1/{safe_fps}s" width="{int(width)}" height="{int(height)}" colorSpace="1-1-1 (Rec. 709)"/>'
    ]
    spine_clips: list[str] = []

    res_id = 2
    cursor_frames = 0
    for entry in entries:
        dur_frames = max(1, int(round(max(0.1, float(entry.duration_sec)) * safe_fps)))
        dur_str = f"{dur_frames}/{safe_fps}s"
        offset_str = f"{cursor_frames}/{safe_fps}s"

        vid_rid = f"r{res_id}"
        res_id += 1
        vid_name = xml_escape(entry.clip_id)
        vid_src = xml_escape(_file_uri(entry.video_path))
        resources.append(
            f'    <asset id="{vid_rid}" name="{vid_name}" start="0s" duration="{dur_str}" '
            f'hasVideo="1" format="r1" hasAudio="1">'
            f'<media-rep kind="original-media" src="{vid_src}"/></asset>'
        )

        audio_xml = ""
        if entry.audio_path is not None:
            aud_rid = f"r{res_id}"
            res_id += 1
            aud_sec = entry.audio_duration_sec if entry.audio_duration_sec > 0 else entry.duration_sec
            aud_frames = max(1, int(round(min(float(entry.duration_sec), float(aud_sec)) * safe_fps)))
            aud_dur = f"{aud_frames}/{safe_fps}s"
            aud_src = xml_escape(_file_uri(entry.audio_path))
            aud_name = xml_escape(f"{entry.clip_id}_narration")
            resources.append(
                f'    <asset id="{aud_rid}" name="{aud_name}" start="0s" duration="{aud_dur}" '
                f'hasAudio="1" audioSources="1" audioChannels="1" audioRate="24000">'
                f'<media-rep kind="original-media" src="{aud_src}"/></asset>'
            )
            audio_xml = (
                f'\n            <asset-clip name="{aud_name}" ref="{aud_rid}" lane="-1" '
                f'offset="0s" duration="{aud_dur}" start="0s" role="dialogue"/>'
            )

        if audio_xml:
            spine_clips.append(
                f'          <asset-clip name="{vid_name}" ref="{vid_rid}" offset="{offset_str}" '
                f'duration="{dur_str}" start="0s" format="r1">{audio_xml}\n          </asset-clip>'
            )
        else:
            spine_clips.append(
                f'          <asset-clip name="{vid_name}" ref="{vid_rid}" offset="{offset_str}" '
                f'duration="{dur_str}" start="0s" format="r1"/>'
            )

        cursor_frames += dur_frames

    resources_block = "\n".join(resources)
    spine_block = "\n".join(spine_clips)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE fcpxml>\n'
        '<fcpxml version="1.9">\n'
        '  <resources>\n'
        f'{resources_block}\n'
        '  </resources>\n'
        '  <library>\n'
        f'    <event name="{safe_title}">\n'
        f'      <project name="{safe_title}">\n'
        f'        <sequence format="r1" duration="{total_dur}" tcStart="0s" tcFormat="NDF" audioLayout="stereo" audioRate="48k">\n'
        '          <spine>\n'
        f'{spine_block}\n'
        '          </spine>\n'
        '        </sequence>\n'
        '      </project>\n'
        '    </event>\n'
        '  </library>\n'
        '</fcpxml>\n'
    )


def _discover_kokoro_dirs() -> tuple[Path | None, Path | None]:
    """Locate kokoro-multi-lang-v1_1 model dir and isolated tts_venv python without hardcoded user paths."""
    env_model = os.environ.get("DIRECTOR_TTS_MODEL_DIR", "").strip()
    env_py = os.environ.get("DIRECTOR_TTS_PYTHON", "").strip()

    model_candidates: list[Path] = []
    py_candidates: list[Path] = []

    if env_model:
        model_candidates.append(Path(env_model))
    if env_py:
        py_candidates.append(Path(env_py))

    # Try ComfyUI folder_paths (including extra_model_paths.yaml shared roots)
    try:
        import folder_paths  # type: ignore

        roots: list[Path] = [Path(folder_paths.models_dir)]
        for key in ("checkpoints", "diffusion_models", "vae"):
            try:
                for p in folder_paths.get_folder_paths(key):
                    roots.append(Path(p).parent)
            except Exception:
                pass
        for models_root in roots:
            model_candidates.append(models_root / "tts" / "kokoro-multi-lang-v1_1")
            py_candidates.append(models_root.parent / "tts_venv" / "Scripts" / "python.exe")
            py_candidates.append(models_root.parent / "tts_venv" / "bin" / "python")
    except Exception:
        pass

    # Fallback: walk relative parents from this file (handles custom_nodes junction inside ComfyUI-Installs)
    here = Path(__file__).resolve()
    for parent in list(here.parents)[:6]:
        for shared_name in ("ComfyUI-Shared", "models"):
            base = parent / shared_name
            if base.name == "ComfyUI-Shared":
                model_candidates.append(base / "models" / "tts" / "kokoro-multi-lang-v1_1")
                py_candidates.append(base / "tts_venv" / "Scripts" / "python.exe")
            else:
                model_candidates.append(base / "tts" / "kokoro-multi-lang-v1_1")

    found_model = next((p for p in model_candidates if (p / "model.onnx").is_file()), None)
    found_py = next((p for p in py_candidates if p.is_file()), None)
    return found_model, found_py


_KOKORO_SUBPROCESS_SCRIPT = r"""
import sys, wave, struct
from pathlib import Path
import sherpa_onnx

model_dir = Path(sys.argv[1])
dst_wav = Path(sys.argv[2])
speaker_id = int(sys.argv[3])
speed = float(sys.argv[4])
text = sys.stdin.read().strip()

lexicons = [str(p) for p in [model_dir / "lexicon-us-en.txt", model_dir / "lexicon-zh.txt"] if p.is_file()]
fsts = [str(p) for p in [model_dir / "phone-zh.fst", model_dir / "date-zh.fst", model_dir / "number-zh.fst"] if p.is_file()]
dict_dir = model_dir / "dict"

kokoro_cfg = sherpa_onnx.OfflineTtsKokoroModelConfig(
    model=str(model_dir / "model.onnx"),
    voices=str(model_dir / "voices.bin"),
    tokens=str(model_dir / "tokens.txt"),
    data_dir=str(model_dir / "espeak-ng-data"),
    dict_dir=str(dict_dir) if dict_dir.is_dir() else "",
    lexicon=",".join(lexicons),
)
tts_cfg = sherpa_onnx.OfflineTtsConfig(
    model=sherpa_onnx.OfflineTtsModelConfig(kokoro=kokoro_cfg, num_threads=4),
    rule_fsts=",".join(fsts),
    max_num_sentences=1,
)
tts = sherpa_onnx.OfflineTts(tts_cfg)
audio = tts.generate(text, sid=speaker_id, speed=speed)
if not audio.samples:
    raise RuntimeError("Kokoro TTS generated empty audio samples")

dst_wav.parent.mkdir(parents=True, exist_ok=True)
pcm = [max(-32768, min(32767, int(round(s * 32767.0)))) for s in audio.samples]
with wave.open(str(dst_wav), "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(int(audio.sample_rate))
    wf.writeframes(struct.pack("<" + "h" * len(pcm), *pcm))
"""


def default_kokoro_tts_runner(text: str, dst_wav: Path, speaker_id: int = 58, speed: float = 1.0) -> None:
    """Synthesize Chinese/English narration WAV using local offline Kokoro-82M-v1.1-zh via sherpa-onnx."""
    model_dir, py_exe = _discover_kokoro_dirs()
    if model_dir is None:
        raise RuntimeError(
            "Local Kokoro TTS model (kokoro-multi-lang-v1_1/model.onnx) not found. "
            "Set DIRECTOR_TTS_MODEL_DIR or place it under models/tts/kokoro-multi-lang-v1_1."
        )
    runner_py = str(py_exe) if py_exe is not None else sys.executable
    proc = subprocess.run(
        [runner_py, "-c", _KOKORO_SUBPROCESS_SCRIPT, str(model_dir), str(dst_wav), str(int(speaker_id)), str(float(speed))],
        input=text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0 or not dst_wav.is_file() or dst_wav.stat().st_size <= 44:
        err = (proc.stderr or proc.stdout or "unknown sherpa-onnx error").strip()
        raise RuntimeError(f"Local Kokoro TTS failed: {err}")


def _resolve_ffmpeg_bin(name: str = "ffmpeg") -> str:
    exe = shutil.which(name)
    if exe:
        return exe
    if name == "ffmpeg":
        try:
            import imageio_ffmpeg  # type: ignore
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass
    return name


def probe_media_duration_sec(media_path: Path, fallback_sec: float = 4.0) -> float:
    if media_path.suffix.lower() == ".wav":
        try:
            d = read_wav_duration_sec(media_path)
            if d > 0:
                return d
        except Exception:
            pass
    ffprobe = _resolve_ffmpeg_bin("ffprobe")
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            val = float(proc.stdout.strip())
            if val > 0:
                return round(val, 3)
    except Exception:
        pass
    return float(fallback_sec)


def default_narrated_rough_cut_stitcher(entries: Sequence[TimelineClipEntry], dst_mp4: Path) -> None:
    """Stitch video clips and overlay per-clip narration WAVs (padding silence where silent) into one MP4."""
    if not entries:
        raise ValueError("Cannot stitch empty clip list")
    ffmpeg = _resolve_ffmpeg_bin("ffmpeg")
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="director_narrated_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        seg_paths: list[Path] = []
        for idx, entry in enumerate(entries):
            seg_out = tmp_dir / f"seg_{idx:04d}.mp4"
            dur = max(0.2, float(entry.duration_sec))
            if entry.audio_path is not None and entry.audio_path.is_file():
                cmd = [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(entry.video_path),
                    "-i",
                    str(entry.audio_path),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "19",
                    "-c:a",
                    "aac",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-af",
                    "apad",
                    "-t",
                    f"{dur:.3f}",
                    "-y",
                    str(seg_out),
                ]
            else:
                cmd = [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(entry.video_path),
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=channel_layout=stereo:sample_rate=48000",
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "19",
                    "-c:a",
                    "aac",
                    "-t",
                    f"{dur:.3f}",
                    "-y",
                    str(seg_out),
                ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not seg_out.is_file():
                raise RuntimeError(f"FFmpeg segment mux failed for {entry.clip_id}: {proc.stderr.strip()}")
            seg_paths.append(seg_out)

        concat_list = tmp_dir / "concat.txt"
        concat_lines = []
        for p in seg_paths:
            escaped = str(p).replace("\\", "/").replace("'", "'\\''")
            concat_lines.append(f"file '{escaped}'")
        concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

        concat_cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            "-y",
            str(dst_mp4),
        ]
        proc = subprocess.run(concat_cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not dst_mp4.is_file():
            raise RuntimeError(f"FFmpeg concat failed: {proc.stderr.strip()}")
