from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from post.run_upscale_and_roughcut import (  # noqa: E402
    ClipMediaInfo,
    build_concat_command,
    build_upscale_command,
    main,
    probe_media_info,
    resolve_ffmpeg_bin,
    resolve_upscale_backend,
    run_pipeline,
)


def _setup_project(tmp_path: Path, stage: str = "final", create_clips: list[str] | None = None) -> Path:
    manifest = json.loads((FIXTURES_DIR / "00_valid_minimal.json").read_text(encoding="utf-8"))
    (tmp_path / "project_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    stage_dir = "04_final_shots" if stage == "final" else "03_previz"
    if create_clips:
        (tmp_path / stage_dir).mkdir(parents=True, exist_ok=True)
        for clip_id in create_clips:
            (tmp_path / stage_dir / f"{clip_id}.mp4").write_bytes(b"fake-mp4-bytes")
    return tmp_path


def _find_local_ffmpeg() -> str | None:
    try:
        return resolve_ffmpeg_bin()
    except FileNotFoundError:
        pass
    # Also check ComfyUI venv imageio_ffmpeg if present in env
    env_bin = os.environ.get("TELA_FFMPEG")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    return None


def test_dry_run_plans_in_manifest_order_with_zero_side_effects(tmp_path: Path, capsys):
    project_root = _setup_project(tmp_path, stage="final", create_clips=["SH010_C01", "SH020_C01"])

    exit_code = main([
        "--project-root", str(project_root),
        "--stage", "final",
        "--upscale-backend", "ffmpeg_lanczos",
        "--crossfade-sec", "0.35",
        "--ffmpeg-bin", "ffmpeg",
        "--dry-run",
    ])
    assert exit_code == 0
    captured = capsys.readouterr().out
    assert "SH010_C01" in captured
    assert "SH020_C01" in captured
    assert captured.index("SH010_C01") < captured.index("SH020_C01")
    assert "05_upscaled_2k" in captured
    assert "06_export" in captured
    # Zero side effects on disk during dry-run
    assert not (project_root / "05_upscaled_2k").exists()
    assert not (project_root / "06_export").exists()


def test_missing_clips_raises_clear_error(tmp_path: Path):
    # Only create SH010_C01, leaving SH020_C01 missing
    project_root = _setup_project(tmp_path, stage="final", create_clips=["SH010_C01"])

    with pytest.raises(FileNotFoundError) as exc_info:
        run_pipeline(
            project_root=project_root,
            stage="final",
            upscale_backend="ffmpeg_lanczos",
            crossfade_sec=0.35,
            ffmpeg_bin="ffmpeg",
            dry_run=True,
        )
    assert "SH020_C01" in str(exc_info.value)


def test_backend_resolution_graceful_fallback():
    backend_auto, note_auto = resolve_upscale_backend("auto", tela_bin=None, tela_upscaler_model=None)
    assert backend_auto == "ffmpeg_lanczos"
    assert "ffmpeg_lanczos" in note_auto

    backend_tela, note_tela = resolve_upscale_backend("tela", tela_bin=None, tela_upscaler_model=None)
    assert backend_tela == "ffmpeg_lanczos"
    assert "降级" in note_tela or "fallback" in note_tela.lower()

    backend_none, _ = resolve_upscale_backend("none", tela_bin=None, tela_upscaler_model=None)
    assert backend_none == "none"


def test_concat_command_single_no_fade_with_audio_and_silent(tmp_path: Path):
    out_path = tmp_path / "06_export" / "rough_cut_preview.mp4"
    c1 = ClipMediaInfo(path=tmp_path / "a.mp4", duration_sec=2.0, has_audio=True)
    c2 = ClipMediaInfo(path=tmp_path / "b.mp4", duration_sec=2.0, has_audio=True)

    # Single clip -> no xfade
    cmd_single = build_concat_command([c1], out_path, crossfade_sec=0.35, ffmpeg_bin="ffmpeg")
    assert "xfade" not in " ".join(cmd_single)

    # Multi clip with crossfade=0 -> direct concat without xfade
    cmd_zero = build_concat_command([c1, c2], out_path, crossfade_sec=0.0, ffmpeg_bin="ffmpeg")
    joined_zero = " ".join(cmd_zero)
    assert "xfade" not in joined_zero
    assert "concat=" in joined_zero

    # Multi clip with crossfade=0.35 and audio -> xfade + acrossfade
    cmd_av = build_concat_command([c1, c2], out_path, crossfade_sec=0.35, ffmpeg_bin="ffmpeg")
    joined_av = " ".join(cmd_av)
    assert "xfade=transition=fade:duration=0.350:offset=1.650" in joined_av
    assert "acrossfade=d=0.350" in joined_av

    # Multi clip with NO audio -> xfade only, NO acrossfade
    s1 = ClipMediaInfo(path=tmp_path / "a.mp4", duration_sec=2.0, has_audio=False)
    s2 = ClipMediaInfo(path=tmp_path / "b.mp4", duration_sec=2.0, has_audio=False)
    cmd_silent = build_concat_command([s1, s2], out_path, crossfade_sec=0.35, ffmpeg_bin="ffmpeg")
    joined_silent = " ".join(cmd_silent)
    assert "xfade=transition=fade:duration=0.350:offset=1.650" in joined_silent
    assert "acrossfade" not in joined_silent


def test_upscale_command_uses_2048_lanczos_and_crf16(tmp_path: Path):
    cmd = build_upscale_command(
        src_path=tmp_path / "in.mp4",
        dst_path=tmp_path / "out.mp4",
        ffmpeg_bin="ffmpeg",
    )
    joined = " ".join(cmd)
    assert "2048" in joined
    assert "lanczos" in joined
    assert "-crf 16" in joined


def test_real_ffmpeg_2k_upscale_and_crossfade_e2e(tmp_path: Path):
    ffmpeg_bin = _find_local_ffmpeg()
    if not ffmpeg_bin:
        pytest.skip("No local ffmpeg binary available for real E2E test")

    project_root = _setup_project(tmp_path, stage="final", create_clips=None)
    final_dir = project_root / "04_final_shots"
    final_dir.mkdir(parents=True, exist_ok=True)

    # Synthesize 2 real 1-second 640x360 MP4 clips with color bars + sine wave audio
    for idx, (clip_id, freq) in enumerate([("SH010_C01", 440), ("SH020_C01", 660)]):
        clip_path = final_dir / f"{clip_id}.mp4"
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-f", "lavfi", "-i", f"testsrc=duration=1.0:size=640x360:rate=24",
                "-f", "lavfi", "-i", f"sine=frequency={freq}:duration=1.0:sample_rate=44100",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                "-c:a", "aac", "-shortest",
                str(clip_path),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    result = run_pipeline(
        project_root=project_root,
        stage="final",
        upscale_backend="ffmpeg_lanczos",
        crossfade_sec=0.25,
        ffmpeg_bin=ffmpeg_bin,
        dry_run=False,
    )

    upscaled_1 = project_root / "05_upscaled_2k" / "SH010_C01.mp4"
    upscaled_2 = project_root / "05_upscaled_2k" / "SH020_C01.mp4"
    merged = project_root / "06_export" / "rough_cut_preview.mp4"

    assert upscaled_1.is_file() and upscaled_1.stat().st_size > 0
    assert upscaled_2.is_file() and upscaled_2.stat().st_size > 0
    assert merged.is_file() and merged.stat().st_size > 0
    assert Path(result["output_video"]) == merged

    info = probe_media_info(merged, ffmpeg_bin=ffmpeg_bin)
    assert max(info.width, info.height) == 2048
    assert info.width % 2 == 0 and info.height % 2 == 0
    assert info.has_audio is True
    assert info.duration_sec >= 1.5
