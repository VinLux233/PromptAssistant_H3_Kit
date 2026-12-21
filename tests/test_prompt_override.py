from __future__ import annotations

import importlib
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
CUSTOM_NODES_DIR = REPO_ROOT / "custom_nodes"

if str(CUSTOM_NODES_DIR) not in sys.path:
    sys.path.insert(0, str(CUSTOM_NODES_DIR))


def _setup_project(tmp_path: Path, fixture_name: str = "00_valid_minimal.json") -> tuple[Path, dict]:
    manifest_src = FIXTURES_DIR / fixture_name
    manifest_dst = tmp_path / "project_manifest.json"
    shutil.copyfile(manifest_src, manifest_dst)
    manifest = json.loads(manifest_dst.read_text(encoding="utf-8"))
    for asset in manifest.get("assets", []):
        target = tmp_path / asset["output_rel_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"non-empty-placeholder")
    return manifest_dst, manifest


class TestApplyPromptEdits:
    def test_empty_override_and_append_returns_base_unchanged(self) -> None:
        from director_json_parser.manifest_core import apply_prompt_edits

        base = "Minimalist celadon tea canister on dark slate table"
        assert apply_prompt_edits(base) == base
        assert apply_prompt_edits(base, prompt_override="   ", prompt_append="  ") == base

    def test_append_only_joins_with_comma_space(self) -> None:
        from director_json_parser.manifest_core import apply_prompt_edits

        assert (
            apply_prompt_edits("celadon tea canister", prompt_append="soft rim lighting, 8k")
            == "celadon tea canister, soft rim lighting, 8k"
        )
        assert (
            apply_prompt_edits("celadon tea canister, ", prompt_append=", soft rim lighting")
            == "celadon tea canister, soft rim lighting"
        )

    def test_override_only_replaces_base(self) -> None:
        from director_json_parser.manifest_core import apply_prompt_edits

        assert (
            apply_prompt_edits("old prompt", prompt_override="brand new prompt")
            == "brand new prompt"
        )

    def test_override_and_append_combines_both(self) -> None:
        from director_json_parser.manifest_core import apply_prompt_edits

        assert (
            apply_prompt_edits(
                "old prompt",
                prompt_override="brand new prompt",
                prompt_append="cinematic 35mm film grain",
            )
            == "brand new prompt, cinematic 35mm film grain"
        )


class TestUpdateManifestPrompt:
    def test_updates_asset_and_clip_prompts_preserving_other_fields(self, tmp_path: Path) -> None:
        from director_json_parser.manifest_core import load_manifest, update_manifest_prompt

        manifest_dst, original = _setup_project(tmp_path)

        update_manifest_prompt(
            tmp_path,
            "project_manifest.json",
            "asset",
            "prod_tea_can",
            "Updated celadon canister prompt",
        )
        after_asset = load_manifest(manifest_dst)
        assert after_asset["project_id"] == original["project_id"]
        assert after_asset["clips"] == original["clips"]
        updated_asset = next(a for a in after_asset["assets"] if a["asset_id"] == "prod_tea_can")
        assert updated_asset["prompt"] == "Updated celadon canister prompt"
        assert updated_asset["output_rel_path"] == "01_assets/prod_tea_can.png"

        update_manifest_prompt(
            tmp_path,
            "project_manifest.json",
            "clip",
            "SH020_C01",
            "Updated Ref2VA clip prompt",
        )
        after_clip = load_manifest(manifest_dst)
        updated_clip = next(c for c in after_clip["clips"] if c["clip_id"] == "SH020_C01")
        assert updated_clip["prompt"] == "Updated Ref2VA clip prompt"
        assert updated_clip["frames"] == 124
        # No leftover temp files in project directory
        assert list(tmp_path.glob("*.tmp")) == []

    def test_blocks_unsafe_paths_and_missing_item_id(self, tmp_path: Path) -> None:
        from director_json_parser.manifest_core import update_manifest_prompt

        _setup_project(tmp_path)

        with pytest.raises(ValueError, match="Unsafe|traversal|absolute"):
            update_manifest_prompt(tmp_path, "../escape.json", "asset", "prod_tea_can", "x")

        with pytest.raises(ValueError, match="Unsafe|absolute"):
            update_manifest_prompt(tmp_path, "/etc/passwd", "asset", "prod_tea_can", "x")

        with pytest.raises(ValueError, match="Unsafe|drive"):
            update_manifest_prompt(tmp_path, "C:/evil.json", "asset", "prod_tea_can", "x")

        with pytest.raises(ValueError, match="not found|missing_id"):
            update_manifest_prompt(
                tmp_path, "project_manifest.json", "asset", "missing_id", "new prompt"
            )

        with pytest.raises(ValueError, match="not found|missing_clip"):
            update_manifest_prompt(
                tmp_path, "project_manifest.json", "clip", "missing_clip", "new prompt"
            )


class TestNodePromptOverrideAndGuardrails:
    def test_manifest_browser_exposes_asset_and_clip_prompt_maps_in_ui(self, tmp_path: Path) -> None:
        pkg = importlib.import_module("director_json_parser")
        _setup_project(tmp_path)
        browser = pkg.NODE_CLASS_MAPPINGS["DirectorManifestBrowser"]()
        out = browser.load_project_manifest(
            project_root=str(tmp_path), manifest_rel_path="project_manifest.json"
        )

        assert "asset_prompts" in out["ui"]
        assert "clip_prompts" in out["ui"]
        assert isinstance(out["ui"]["asset_prompts"], list)
        assert isinstance(out["ui"]["clip_prompts"], list)
        asset_map = out["ui"]["asset_prompts"][0]
        clip_map = out["ui"]["clip_prompts"][0]
        assert "prod_tea_can" in asset_map
        assert "scene_tea_room" in asset_map
        assert "voice_narrator" not in asset_map
        assert "SH010_C01" in clip_map
        assert "SH020_C01" in clip_map

    def test_asset_picker_override_append_and_writeback(self, tmp_path: Path) -> None:
        pkg = importlib.import_module("director_json_parser")
        manifest_dst, _ = _setup_project(tmp_path)
        manifest_json = manifest_dst.read_text(encoding="utf-8")

        picker_cls = pkg.NODE_CLASS_MAPPINGS["DirectorAssetPicker"]
        optional = picker_cls.INPUT_TYPES()["optional"]
        for key in ("prompt_override", "prompt_append", "save_override_to_manifest", "manifest_rel_path"):
            assert key in optional

        picker = picker_cls()

        # Append only without saving
        out_append = picker.pick_asset(
            manifest_json=manifest_json,
            project_root=str(tmp_path),
            asset_id="prod_tea_can",
            prompt_append="macro lens, ultra sharp",
        )
        assert out_append[1].endswith(", macro lens, ultra sharp")
        assert out_append["ui"]["base_prompt"][0] != out_append["ui"]["final_prompt"][0]
        assert json.loads(manifest_dst.read_text(encoding="utf-8"))["assets"][0]["prompt"] != out_append[1]

        # Override + append + save_override_to_manifest=True
        out_saved = picker.pick_asset(
            manifest_json=manifest_json,
            project_root=str(tmp_path),
            asset_id="prod_tea_can",
            prompt_override="Matte celadon tea canister on wet bluestone",
            prompt_append="dramatic rim light",
            save_override_to_manifest=True,
            manifest_rel_path="project_manifest.json",
        )
        expected = "Matte celadon tea canister on wet bluestone, dramatic rim light"
        assert out_saved[1] == expected
        assert out_saved["ui"]["final_prompt"] == [expected]
        reloaded = json.loads(manifest_dst.read_text(encoding="utf-8"))
        assert reloaded["assets"][0]["prompt"] == expected

    def test_shot_picker_single_shot_override_and_writeback(self, tmp_path: Path) -> None:
        pkg = importlib.import_module("director_json_parser")
        manifest_dst, _ = _setup_project(tmp_path)
        manifest_json = manifest_dst.read_text(encoding="utf-8")

        picker_cls = pkg.NODE_CLASS_MAPPINGS["DirectorShotPicker"]
        optional = picker_cls.INPUT_TYPES()["optional"]
        for key in ("prompt_override", "prompt_append", "save_override_to_manifest", "manifest_rel_path"):
            assert key in optional

        picker = picker_cls()
        out = picker.pick_shot(
            manifest_json=manifest_json,
            project_root=str(tmp_path),
            track_filter="Ref2VA",
            render_stage="previz",
            run_mode="SINGLE_SHOT",
            clip_id="SH020_C01",
            prompt_override="Custom camera push-in on celadon canister",
            prompt_append="24fps anamorphic",
            save_override_to_manifest=True,
            manifest_rel_path="project_manifest.json",
        )
        expected = "Custom camera push-in on celadon canister, 24fps anamorphic"
        assert out[1] == [expected]
        assert out["ui"]["final_prompt"] == [expected]
        reloaded = json.loads(manifest_dst.read_text(encoding="utf-8"))
        clip2 = next(c for c in reloaded["clips"] if c["clip_id"] == "SH020_C01")
        assert clip2["prompt"] == expected

    def test_shot_picker_all_sequential_multi_shot_guardrail(self, tmp_path: Path) -> None:
        pkg = importlib.import_module("director_json_parser")
        manifest_dst, original = _setup_project(tmp_path)
        manifest_json = manifest_dst.read_text(encoding="utf-8")
        orig_prompts = [c["prompt"] for c in original["clips"]]

        picker = pkg.NODE_CLASS_MAPPINGS["DirectorShotPicker"]()
        out = picker.pick_shot(
            manifest_json=manifest_json,
            project_root=str(tmp_path),
            track_filter="ALL",
            render_stage="previz",
            run_mode="ALL_SEQUENTIAL",
            prompt_override="DANGEROUS SINGLE OVERRIDE THAT MUST NOT CLOBBER ALL CLIPS",
            prompt_append="film grain",
            save_override_to_manifest=True,
            manifest_rel_path="project_manifest.json",
        )
        # prompt_override is skipped for multi-shot batch; prompt_append safely applies to all clips
        assert len(out[1]) == 2
        assert out[1][0] == f"{orig_prompts[0]}, film grain"
        assert out[1][1] == f"{orig_prompts[1]}, film grain"
        assert "DANGEROUS SINGLE OVERRIDE" not in out[1][0]
        assert "DANGEROUS SINGLE OVERRIDE" not in out[1][1]

        # save_override_to_manifest must NOT write back during multi-shot batch
        reloaded = json.loads(manifest_dst.read_text(encoding="utf-8"))
        assert [c["prompt"] for c in reloaded["clips"]] == orig_prompts
