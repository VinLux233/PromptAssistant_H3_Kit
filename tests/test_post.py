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


def test_missing_clips_raises_clear_error_in_strict_mode_and_warns_by_default(
    tmp_path: Path, capsys
):
    # Only create SH010_C01, leaving SH020_C01 missing
    project_root = _setup_project(tmp_path, stage="final", create_clips=["SH010_C01"])

    # strict=True -> blocks with FileNotFoundError naming missing clip
    with pytest.raises(FileNotFoundError) as exc_info:
        run_pipeline(
            project_root=project_root,
            stage="final",
            upscale_backend="ffmpeg_lanczos",
            crossfade_sec=0.35,
            ffmpeg_bin="ffmpeg",
            dry_run=True,
            strict=True,
        )
    assert "SH020_C01" in str(exc_info.value)

    # Default (strict=False) -> skips missing clip with clear warning and continues
    res = run_pipeline(
        project_root=project_root,
        stage="final",
        upscale_backend="ffmpeg_lanczos",
        crossfade_sec=0.35,
        ffmpeg_bin="ffmpeg",
        dry_run=True,
        strict=False,
    )
    out = capsys.readouterr().out
    assert "SH020_C01" in out
    assert res["clip_ids"] == ["SH010_C01"]
    assert res["missing_clip_ids"] == ["SH020_C01"]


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


def test_parses_shots_nested_clips_and_post_pipeline_with_path_guard(tmp_path: Path):
    from post.run_upscale_and_roughcut import extract_ordered_clips, parse_post_pipeline

    # 1. Flat clips[] takes priority when non-empty (no duplication even if shots[] exists)
    manifest_both = {
        "clips": [{"clip_id": "C01"}],
        "shots": [{"clips": [{"clip_id": "C01"}, {"clip_id": "C02"}]}],
    }
    assert [c["clip_id"] for c in extract_ordered_clips(manifest_both)] == ["C01"]

    # 2. When clips[] is empty/absent, flattens shots[].clips[] in order
    manifest_nested = {
        "clips": [],
        "shots": [
            {"shot_id": "S1", "clips": [{"clip_id": "S1_C01"}, {"clip_id": "S1_C02"}]},
            {"shot_id": "S2", "clips": [{"clip_id": "S2_C01"}]},
        ],
        "post_pipeline": {
            "upscale_engine": "tela_relayvsr_2k",
            "upscale_input_dir": "04_final_shots",
            "upscale_output_dir": "05_upscaled_2k",
            "rough_cut_output": "06_export/custom_cut.mp4",
            "crossfade_sec": 0.5,
        },
    }
    assert [c["clip_id"] for c in extract_ordered_clips(manifest_nested)] == [
        "S1_C01",
        "S1_C02",
        "S2_C01",
    ]
    pp = parse_post_pipeline(manifest_nested, tmp_path)
    assert pp.upscale_engine == "tela_relayvsr_2k"
    assert pp.crossfade_sec == 0.5
    assert pp.rough_cut_output == (tmp_path / "06_export" / "custom_cut.mp4").resolve()

    # 3. Path traversal or absolute path in post_pipeline is blocked
    bad_manifest = {"post_pipeline": {"upscale_output_dir": "../escape_dir"}}
    with pytest.raises(ValueError, match="Unsafe|traversal"):
        parse_post_pipeline(bad_manifest, tmp_path)

    bad_abs = {"post_pipeline": {"rough_cut_output": "C:/evil/out.mp4"}}
    with pytest.raises(ValueError, match="Unsafe|drive|absolute"):
        parse_post_pipeline(bad_abs, tmp_path)


def test_skip_upscale_and_resume_with_force_and_atomic_part_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    project_root = _setup_project(tmp_path, stage="final", create_clips=["SH010_C01", "SH020_C01"])
    upscaled_dir = project_root / "05_upscaled_2k"
    upscaled_dir.mkdir(parents=True, exist_ok=True)
    # Pre-populate SH010_C01 in 05_upscaled_2k (already done)
    (upscaled_dir / "SH010_C01.mp4").write_bytes(b"already-upscaled-bytes")

    # 1. --skip-upscale uses existing 05_upscaled_2k/SH010_C01.mp4 and falls back to 04_final_shots/SH020_C01.mp4
    res_skip = run_pipeline(
        project_root=project_root,
        stage="final",
        skip_upscale=True,
        ffmpeg_bin="ffmpeg",
        dry_run=True,
    )
    assert res_skip["backend"] == "none"
    assert len(res_skip["commands"]) == 1  # only concat command, zero upscale commands
    joined_skip = " ".join(res_skip["commands"][0])
    assert str((upscaled_dir / "SH010_C01.mp4").resolve()) in joined_skip
    assert str((project_root / "04_final_shots" / "SH020_C01.mp4").resolve()) in joined_skip

    # 2. Resume: default skips existing SH010_C01 and only upscales SH020_C01 via atomic .part.mp4
    executed_cmds: list[list[str]] = []

    def fake_run(cmd, *args, **kwargs):
        executed_cmds.append(list(cmd))
        # Simulate ffmpeg/tela producing output file
        if "-i" in cmd and not ("-hide_banner" in cmd and len(cmd) == 4):
            out_file = Path(cmd[-1])
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_bytes(b"rendered-mp4-data")
        proc = subprocess.CompletedProcess(cmd, 0, stdout="", stderr="Duration: 00:00:02.00\nStream #0:0: Video: h264, 2048x1152, 24 fps\nStream #0:1: Audio: aac")
        return proc

    monkeypatch.setattr(subprocess, "run", fake_run)
    res_resume = run_pipeline(
        project_root=project_root,
        stage="final",
        upscale_backend="ffmpeg_lanczos",
        ffmpeg_bin="ffmpeg",
        dry_run=False,
        force=False,
    )
    assert res_resume["skipped_upscale_ids"] == ["SH010_C01"]
    assert (upscaled_dir / "SH020_C01.mp4").is_file()
    # Atomic .part.mp4 must be renamed and not left behind
    assert list(upscaled_dir.glob("*.part.mp4")) == []
    # Only SH020_C01 was upscaled (1 upscale cmd writing to 05_upscaled_2k/*.part.mp4)
    upscale_cmds = [c for c in executed_cmds if "05_upscaled_2k" in c[-1] and ".part.mp4" in c[-1]]
    assert len(upscale_cmds) == 1
    assert "SH020_C01" in upscale_cmds[0][-1]

    # 3. --force re-runs both clips
    executed_cmds.clear()
    res_force = run_pipeline(
        project_root=project_root,
        stage="final",
        upscale_backend="ffmpeg_lanczos",
        ffmpeg_bin="ffmpeg",
        dry_run=False,
        force=True,
    )
    assert res_force["skipped_upscale_ids"] == []
    assert len([c for c in executed_cmds if "05_upscaled_2k" in c[-1] and ".part.mp4" in c[-1]]) == 2


def test_tela_env_passthrough_and_persistent_hdd_cache_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from post.run_upscale_and_roughcut import build_tela_env

    monkeypatch.delenv("TELA_CACHE", raising=False)
    monkeypatch.delenv("TELA_SPILL_DIR", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("TELA_MODELS", str(tmp_path / "ext_models"))
    monkeypatch.setenv("COMFYUI_MODELS", str(tmp_path / "ext_comfy_models"))

    env_no_overwrite = build_tela_env(tmp_path, ffmpeg_bin="/fake/ffmpeg", overwrite=False)
    assert env_no_overwrite["TELA_FFMPEG"] == "/fake/ffmpeg"
    assert env_no_overwrite["TELA_OFFLINE"] == "1"
    assert env_no_overwrite["TELA_MODELS"] == str(tmp_path / "ext_models")
    assert env_no_overwrite["COMFYUI_MODELS"] == str(tmp_path / "ext_comfy_models")
    assert "TELA_OVERWRITE" not in env_no_overwrite
    assert str(tmp_path.resolve()) in env_no_overwrite["TELA_CACHE"]
    assert str(tmp_path.resolve()) in env_no_overwrite["HF_HOME"]

    # When external TELA_CACHE is already set, preserve it; when overwrite=True, set TELA_OVERWRITE=1
    monkeypatch.setenv("TELA_CACHE", str(tmp_path / "shared_hdd_cache"))
    env_overwrite = build_tela_env(tmp_path, ffmpeg_bin="/fake/ffmpeg", overwrite=True)
    assert env_overwrite["TELA_CACHE"] == str(tmp_path / "shared_hdd_cache")
    assert env_overwrite["TELA_OVERWRITE"] == "1"


def test_mixed_audio_and_long_crossfade_clamping_and_sanitized_subprocess_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    # Mixed audio (clip1 has audio, clip2 silent) + crossfade >= clip duration
    c1 = ClipMediaInfo(path=tmp_path / "a.mp4", duration_sec=0.5, has_audio=True)
    c2 = ClipMediaInfo(path=tmp_path / "b.mp4", duration_sec=0.4, has_audio=False)
    cmd = build_concat_command([c1, c2], tmp_path / "out.mp4", crossfade_sec=1.0, ffmpeg_bin="ffmpeg")
    joined = " ".join(cmd)
    assert "anullsrc" in joined
    assert "acrossfade" in joined
    # Fade clamped below min_dur (0.4 * 0.45 = 0.180)
    assert "duration=0.180" in joined

    # Subprocess failure returns non-zero exit code and redacts secrets
    project_root = _setup_project(tmp_path, stage="final", create_clips=["SH010_C01", "SH020_C01"])
    fake_secret = "sk-" + "POSTSECRET" + "9876543210ab"

    def fail_run(cmd, *args, **kwargs):
        raise subprocess.CalledProcessError(
            returncode=2,
            cmd=cmd,
            stderr=f"fatal error with Authorization: Bearer {fake_secret}",
        )

    monkeypatch.setattr(subprocess, "run", fail_run)
    code = main([
        "--project-root", str(project_root),
        "--stage", "final",
        "--upscale-backend", "ffmpeg_lanczos",
        "--ffmpeg-bin", "ffmpeg",
    ])
    assert code != 0
    err_out = capsys.readouterr().err
    assert fake_secret not in err_out
    assert "[REDACTED]" in err_out

