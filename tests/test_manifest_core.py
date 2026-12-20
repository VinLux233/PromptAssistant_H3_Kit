from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
PLUGIN_DIR = REPO_ROOT / "custom_nodes" / "director_json_parser"

if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

from manifest_core import (  # noqa: E402
    collect_ordered_clip_videos,
    ensure_project_dirs,
    list_clips_by_track,
    list_image_assets,
    load_manifest,
    resolve_safe_rel_path,
    validate_manifest,
)


def _materialize_assets(manifest: dict, project_root: Path, content: bytes = b"dummy") -> None:
    """Create non-empty files on disk for all assets declared in the manifest."""
    for asset in manifest.get("assets", []):
        rel_path = asset.get("output_rel_path", "")
        if not rel_path or rel_path.startswith(("/", "\\")) or ".." in rel_path.replace("\\", "/").split("/"):
            continue
        if len(rel_path) >= 2 and rel_path[1] == ":":
            continue
        target = project_root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)


class TestValidMinimalFixture:
    def test_valid_minimal_passes_even_with_pending_status_when_files_exist(self, tmp_path: Path) -> None:
        manifest = load_manifest(FIXTURES_DIR / "00_valid_minimal.json")
        # prod_tea_can has status="pending" in 00_valid_minimal.json,
        # but disk file existence is the sole runtime truth.
        assert any(a.get("status") == "pending" for a in manifest["assets"])
        _materialize_assets(manifest, tmp_path, content=b"non-empty-image-bytes")

        errors = validate_manifest(manifest, project_root=tmp_path)
        assert errors == []

    def test_disk_truth_rejects_empty_zero_byte_file(self, tmp_path: Path) -> None:
        manifest = load_manifest(FIXTURES_DIR / "00_valid_minimal.json")
        _materialize_assets(manifest, tmp_path, content=b"ok")
        # Overwrite one asset with 0 bytes
        (tmp_path / "01_assets" / "prod_tea_can.png").write_bytes(b"")

        errors = validate_manifest(manifest, project_root=tmp_path)
        assert any("prod_tea_can" in err or "01_assets/prod_tea_can.png" in err for err in errors)


class TestInvalidFixtures01To08:
    def test_01_invalid_width_not_mult32(self, tmp_path: Path) -> None:
        manifest = load_manifest(FIXTURES_DIR / "01_invalid_width_not_mult32.json")
        _materialize_assets(manifest, tmp_path)

        errors = validate_manifest(manifest, project_root=tmp_path)
        assert any("width" in err for err in errors)

    def test_02_invalid_frames_not_17k5(self, tmp_path: Path) -> None:
        manifest = load_manifest(FIXTURES_DIR / "02_invalid_frames_not_17k5.json")
        _materialize_assets(manifest, tmp_path)

        errors = validate_manifest(manifest, project_root=tmp_path)
        assert any("frames" in err for err in errors)

    def test_03_invalid_fl2va_with_refs(self, tmp_path: Path) -> None:
        manifest = load_manifest(FIXTURES_DIR / "03_invalid_fl2va_with_refs.json")
        _materialize_assets(manifest, tmp_path)

        errors = validate_manifest(manifest, project_root=tmp_path)
        assert any("FL2VA" in err and "ref_asset_ids" in err for err in errors)

    def test_04_invalid_ref2va_too_many_refs_entry_8g(self, tmp_path: Path) -> None:
        manifest = load_manifest(FIXTURES_DIR / "04_invalid_ref2va_too_many_refs.json")
        _materialize_assets(manifest, tmp_path)

        errors = validate_manifest(manifest, project_root=tmp_path)
        assert any("ref_asset_ids" in err and "3" in err for err in errors)

    def test_05_invalid_pdd_not_euler_steps_and_residual(self, tmp_path: Path) -> None:
        manifest = load_manifest(FIXTURES_DIR / "05_invalid_pdd_not_euler.json")
        _materialize_assets(manifest, tmp_path)

        errors = validate_manifest(manifest, project_root=tmp_path)
        assert any("sampler" in err and "euler" in err for err in errors)
        assert any("steps" in err for err in errors)
        assert any("residual_forecast" in err for err in errors)

    def test_06_invalid_path_traversal_and_drive_letter(self, tmp_path: Path) -> None:
        manifest = load_manifest(FIXTURES_DIR / "06_invalid_path_traversal.json")

        errors = validate_manifest(manifest, project_root=tmp_path)
        assert any("output_rel_path" in err or "../Series_Vault" in err for err in errors)
        assert any("previz_rel_path" in err or "D:/AI_Projects" in err for err in errors)

    def test_07_invalid_missing_asset_file_ignores_approved_status(self, tmp_path: Path) -> None:
        manifest = load_manifest(FIXTURES_DIR / "07_invalid_missing_asset_file.json")
        # Status is "approved" in JSON, but file does not exist on disk.
        assert manifest["assets"][0]["status"] == "approved"

        errors = validate_manifest(manifest, project_root=tmp_path)
        assert any("ghost_asset" in err or "does_not_exist.png" in err for err in errors)

    def test_08_invalid_schema_version(self, tmp_path: Path) -> None:
        manifest = load_manifest(FIXTURES_DIR / "08_invalid_schema_version.json")

        errors = validate_manifest(manifest, project_root=tmp_path)
        assert any("schema_version" in err for err in errors)


class TestAdditionalSchemaConstraints:
    def test_entry_8g_forbids_accel_cache_only(self, tmp_path: Path) -> None:
        manifest = load_manifest(FIXTURES_DIR / "00_valid_minimal.json")
        manifest["hardware_tier"] = "entry_8g"
        manifest["clips"][1]["accel_preset"] = "accel_cache_only"
        _materialize_assets(manifest, tmp_path)

        errors = validate_manifest(manifest, project_root=tmp_path)
        assert any("accel_cache_only" in err and "entry_8g" in err for err in errors)

    @pytest.mark.parametrize("tier", ["flagship_24g", "balanced_16g"])
    def test_ref2va_allows_9_and_rejects_10_on_high_tiers(self, tmp_path: Path, tier: str) -> None:
        manifest = load_manifest(FIXTURES_DIR / "00_valid_minimal.json")
        manifest["hardware_tier"] = tier
        manifest["assets"] = [
            {
                "asset_id": f"a{i}",
                "type": "prop",
                "tier": "hero",
                "output_rel_path": f"01_assets/a{i}.png",
            }
            for i in range(10)
        ]
        manifest["clips"] = [copy.deepcopy(manifest["clips"][1])]
        manifest["clips"][0]["voice_ref_asset_id"] = None
        _materialize_assets(manifest, tmp_path)

        # 9 refs is valid
        manifest["clips"][0]["ref_asset_ids"] = [f"a{i}" for i in range(9)]
        assert validate_manifest(manifest, project_root=tmp_path) == []

        # 10 refs is invalid
        manifest["clips"][0]["ref_asset_ids"] = [f"a{i}" for i in range(10)]
        errors = validate_manifest(manifest, project_root=tmp_path)
        assert any("ref_asset_ids" in err and "9" in err for err in errors)

    def test_height_not_mult32_rejected(self, tmp_path: Path) -> None:
        manifest = load_manifest(FIXTURES_DIR / "00_valid_minimal.json")
        manifest["clips"][0]["height"] = 650
        _materialize_assets(manifest, tmp_path)

        errors = validate_manifest(manifest, project_root=tmp_path)
        assert any("height" in err for err in errors)

    @pytest.mark.parametrize("bad_rel_path", [
        "/etc/passwd",
        "\\Windows\\System32\\cmd.exe",
        "C:/secret/a.png",
        "D:\\AI_Projects\\a.png",
        "../escape.png",
        "01_assets/../../escape.png",
        "",
    ])
    def test_resolve_safe_rel_path_blocks_unsafe_paths(self, tmp_path: Path, bad_rel_path: str) -> None:
        with pytest.raises(ValueError):
            resolve_safe_rel_path(tmp_path, bad_rel_path)

    def test_resolve_safe_rel_path_allows_valid_relative_path(self, tmp_path: Path) -> None:
        resolved = resolve_safe_rel_path(tmp_path, "01_assets/prod_tea_can.png")
        assert resolved == (tmp_path / "01_assets" / "prod_tea_can.png").resolve()


class TestAssetAndClipHelpers:
    def test_list_image_assets_skips_voice_and_checks_disk(self, tmp_path: Path) -> None:
        manifest = load_manifest(FIXTURES_DIR / "00_valid_minimal.json")
        _materialize_assets(manifest, tmp_path)

        image_assets = list_image_assets(manifest, project_root=tmp_path)
        ids = [a["asset_id"] for a in image_assets]
        assert ids == ["prod_tea_can", "scene_tea_room"]
        assert all(a["type"] != "voice" for a in image_assets)
        assert all(a["exists_on_disk"] is True for a in image_assets)

    def test_list_clips_by_track_and_render_stage_switch(self, tmp_path: Path) -> None:
        manifest = load_manifest(FIXTURES_DIR / "00_valid_minimal.json")

        fl2va_previz = list_clips_by_track(manifest, "FL2VA", render_stage="previz", project_root=tmp_path)
        assert len(fl2va_previz) == 1
        assert fl2va_previz[0]["clip_id"] == "SH010_C01"
        assert fl2va_previz[0]["output_rel_path"] == "03_previz/SH010_C01.mp4"
        assert fl2va_previz[0]["chain_from_prev"] is False
        assert Path(fl2va_previz[0]["resolved_output_path"]) == (tmp_path / "03_previz" / "SH010_C01.mp4").resolve()

        ref2va_final = list_clips_by_track(manifest, "Ref2VA", render_stage="final", project_root=tmp_path)
        assert len(ref2va_final) == 1
        assert ref2va_final[0]["clip_id"] == "SH020_C01"
        assert ref2va_final[0]["output_rel_path"] == "04_final_shots/SH020_C01.mp4"
        assert Path(ref2va_final[0]["resolved_output_path"]) == (tmp_path / "04_final_shots" / "SH020_C01.mp4").resolve()
        assert ref2va_final[0]["vhs_filename_prefix"] == "04_final_shots/SH020_C01"

        all_previz = list_clips_by_track(manifest, "ALL", render_stage="previz", project_root=tmp_path)
        assert [c["clip_id"] for c in all_previz] == ["SH010_C01", "SH020_C01"]
        assert all(not c["vhs_filename_prefix"].endswith(".mp4") for c in all_previz)

    def test_list_clips_by_track_rejects_invalid_stage_or_track(self) -> None:
        manifest = load_manifest(FIXTURES_DIR / "00_valid_minimal.json")

        with pytest.raises(ValueError):
            list_clips_by_track(manifest, "FL2VA", render_stage="draft")

        with pytest.raises(ValueError):
            list_clips_by_track(manifest, "T2V", render_stage="previz")


class TestEnsureProjectDirs:
    def test_ensure_project_dirs_creates_standard_and_asset_subdirs(self, tmp_path: Path) -> None:
        created = ensure_project_dirs(tmp_path, asset_ids=["prod_tea_can", "scene_tea_room"])
        assert len(created) >= 6
        for rel in (
            "01_assets",
            "01_assets/_candidates",
            "03_previz",
            "04_final_shots",
            "06_export",
            "01_assets/_candidates/prod_tea_can",
            "01_assets/_candidates/scene_tea_room",
        ):
            assert (tmp_path / rel).is_dir()

    @pytest.mark.parametrize("bad_asset_id", ["../escape", "a/b", "C:drive", ""])
    def test_ensure_project_dirs_blocks_unsafe_asset_ids(self, tmp_path: Path, bad_asset_id: str) -> None:
        with pytest.raises(ValueError):
            ensure_project_dirs(tmp_path, asset_ids=[bad_asset_id])


class TestCollectOrderedClipVideos:
    def test_collects_existing_in_manifest_order_and_reports_missing(self, tmp_path: Path) -> None:
        manifest = load_manifest(FIXTURES_DIR / "00_valid_minimal.json")
        # Create second clip's previz only, leave first clip missing
        c2 = tmp_path / "03_previz" / "SH020_C01.mp4"
        c2.parent.mkdir(parents=True, exist_ok=True)
        c2.write_bytes(b"mp4-clip-2")

        found, missing = collect_ordered_clip_videos(manifest, tmp_path, render_stage="previz")
        assert found == [c2.resolve()]
        assert missing == ["SH010_C01"]

        # Create first clip too -> order must strictly follow manifest["clips"] (SH010 then SH020)
        c1 = tmp_path / "03_previz" / "SH010_C01.mp4"
        c1.write_bytes(b"mp4-clip-1")
        found2, missing2 = collect_ordered_clip_videos(manifest, tmp_path, render_stage="previz")
        assert found2 == [c1.resolve(), c2.resolve()]
        assert missing2 == []

    def test_collects_vhs_suffixed_mp4_picking_latest_mtime(self, tmp_path: Path) -> None:
        import os

        manifest = load_manifest(FIXTURES_DIR / "00_valid_minimal.json")
        previz_dir = tmp_path / "03_previz"
        previz_dir.mkdir(parents=True, exist_ok=True)
        old_vhs = previz_dir / "SH020_C01_00001-audio.mp4"
        new_vhs = previz_dir / "SH020_C01.mp4_00004-audio.mp4"
        old_vhs.write_bytes(b"old")
        new_vhs.write_bytes(b"new")
        os.utime(old_vhs, (1_000_000, 1_000_000))
        os.utime(new_vhs, (2_000_000, 2_000_000))

        found, missing = collect_ordered_clip_videos(manifest, tmp_path, render_stage="previz")
        assert found == [new_vhs.resolve()]
        assert missing == ["SH010_C01"]
