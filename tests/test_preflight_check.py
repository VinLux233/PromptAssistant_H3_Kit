from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from setup.preflight_check import (  # noqa: E402
    determine_hardware_tier,
    evaluate_models_and_disk,
    load_models_manifest,
    main,
    run_preflight,
)


def test_models_manifest_has_estimated_size_gb_on_all_entries():
    manifest = load_models_manifest()
    for tier_name, tier_data in manifest["tiers"].items():
        for item in tier_data["models"]:
            size_gb = item.get("estimated_size_gb")
            assert isinstance(size_gb, (int, float)) and size_gb > 0, (
                f"{tier_name}/{item.get('recommended_filename')} missing positive estimated_size_gb"
            )


@pytest.mark.parametrize(
    "has_nvidia,vram_gb,ram_gb,expected_tier",
    [
        (True, 24.0, 64.0, "flagship_24g"),
        (True, 20.0, 32.0, "flagship_24g"),
        (True, 16.0, 48.0, "balanced_16g"),
        (True, 14.0, 32.0, "balanced_16g"),
        (True, 12.0, 32.0, "entry_8g"),
        (True, 8.0, 32.0, "entry_8g"),
        (True, 7.5, 24.0, "entry_8g"),
        (True, 8.0, 16.0, "unsupported"),
        (True, 6.0, 32.0, "unsupported"),
        (True, 24.0, 12.0, "unsupported"),
        (False, 0.0, 64.0, "unsupported"),
    ],
)
def test_determine_hardware_tier_matrix(
    has_nvidia: bool,
    vram_gb: float,
    ram_gb: float,
    expected_tier: str,
):
    decision = determine_hardware_tier(vram_gb=vram_gb, ram_gb=ram_gb, has_nvidia=has_nvidia)
    assert decision["recommended_tier"] == expected_tier

    if expected_tier == "entry_8g":
        assert decision["pagefile_recommended_gb"] == [32, 48]
        assert any("accel_cache_only" in note for note in decision["constraints"])
    elif expected_tier == "unsupported":
        assert decision["blocking_reasons"], "unsupported tier must include clear blocking_reasons"


def test_evaluate_models_and_disk_counts_existing_missing_and_safety_buffer(tmp_path: Path):
    manifest = load_models_manifest()
    models_dir = tmp_path / "models"
    # Pre-populate one required model (video_vae) as non-empty
    vae_file = models_dir / "vae" / "minimax_h3_video_vae_fp16.safetensors"
    vae_file.parent.mkdir(parents=True, exist_ok=True)
    vae_file.write_bytes(b"non-empty-placeholder")

    # Flagship with plenty of free disk (500 GB) and exclude optional
    res_ok = evaluate_models_and_disk(
        manifest=manifest,
        tier_name="flagship_24g",
        models_dir=models_dir,
        free_disk_gb=500.0,
        include_optional=False,
    )
    existing_names = {m["recommended_filename"] for m in res_ok["existing_models"]}
    missing_names = {m["recommended_filename"] for m in res_ok["missing_models"]}
    assert "minimax_h3_video_vae_fp16.safetensors" in existing_names
    assert "minimax_h3_ref2va_pruned_int8_convrot.safetensors" in missing_names
    assert "z_image_turbo_bf16.safetensors" not in missing_names
    assert res_ok["disk_check"]["sufficient"] is True
    assert res_ok["disk_check"]["safety_buffer_gb"] == 50.0

    # With include_optional=True, optional Z-Image-Turbo models are counted
    res_opt = evaluate_models_and_disk(
        manifest=manifest,
        tier_name="flagship_24g",
        models_dir=models_dir,
        free_disk_gb=500.0,
        include_optional=True,
    )
    missing_opt_names = {m["recommended_filename"] for m in res_opt["missing_models"]}
    assert "z_image_turbo_bf16.safetensors" in missing_opt_names
    assert res_opt["disk_check"]["missing_total_gb"] > res_ok["disk_check"]["missing_total_gb"]

    # Entry 8G with tight disk (< 100 GB remaining after download) triggers insufficient warning
    res_tight = evaluate_models_and_disk(
        manifest=manifest,
        tier_name="entry_8g",
        models_dir=models_dir,
        free_disk_gb=110.0,
        include_optional=False,
    )
    assert res_tight["disk_check"]["safety_buffer_gb"] == 100.0
    assert res_tight["disk_check"]["sufficient"] is False


def test_cli_json_output_structure(tmp_path: Path, capsys):
    # Use run_preflight with injected hardware probe and test CLI --json output
    report = run_preflight(
        comfyui_root=tmp_path,
        models_dir=tmp_path / "models",
        include_optional=False,
        hardware_override={
            "os": "Windows",
            "cpu": "MockCPU",
            "ram_total_gb": 64.0,
            "has_nvidia_gpu": True,
            "gpu_name": "RTX 4090",
            "vram_total_gb": 24.0,
            "gpu_driver": "572.16",
            "pagefile_gb": 32.0,
        },
        free_disk_gb_override=400.0,
    )
    for key in (
        "status",
        "hardware",
        "recommended_tier",
        "missing_models",
        "disk_check",
        "pagefile_check",
        "next_actions",
    ):
        assert key in report, f"Missing required key in report: {key}"
    assert report["recommended_tier"] == "flagship_24g"

    exit_code = main(["--models-dir", str(tmp_path / "models"), "--json"])
    assert exit_code == 0
    parsed = json.loads(capsys.readouterr().out)
    for key in (
        "status",
        "hardware",
        "recommended_tier",
        "missing_models",
        "disk_check",
        "pagefile_check",
        "next_actions",
    ):
        assert key in parsed
