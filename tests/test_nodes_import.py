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


def _setup_project_from_fixture(
    tmp_path: Path,
    fixture_name: str,
    *,
    materialize_assets: bool = True,
    content: bytes = b"non-empty-bytes",
) -> tuple[Path, dict]:
    manifest_src = FIXTURES_DIR / fixture_name
    manifest_dst = tmp_path / "project_manifest.json"
    shutil.copyfile(manifest_src, manifest_dst)
    manifest = json.loads(manifest_dst.read_text(encoding="utf-8"))
    if materialize_assets:
        for asset in manifest.get("assets", []):
            rel_path = asset["output_rel_path"]
            target = tmp_path / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    return manifest_dst, manifest


class TestPackageExports:
    def test_init_exports_mappings_and_web_directory(self) -> None:
        pkg = importlib.import_module("director_json_parser")

        assert hasattr(pkg, "NODE_CLASS_MAPPINGS")
        assert hasattr(pkg, "NODE_DISPLAY_NAME_MAPPINGS")
        assert getattr(pkg, "WEB_DIRECTORY", None) == "./web"

        expected_keys = {
            "DirectorManifestBrowser",
            "DirectorAssetPicker",
            "DirectorShotPicker",
            "DirectorAssetSaver",
            "DirectorLoadRefImage",
            "DirectorRoughCutPreview",
            "DirectorVideoArchive",
        }
        assert expected_keys.issubset(pkg.NODE_CLASS_MAPPINGS.keys())
        assert expected_keys.issubset(pkg.NODE_DISPLAY_NAME_MAPPINGS.keys())

        web_js = CUSTOM_NODES_DIR / "director_json_parser" / "web" / "manifest_browser_preview.js"
        assert web_js.is_file()
        assert web_js.stat().st_size > 0

        for key in expected_keys:
            node_cls = pkg.NODE_CLASS_MAPPINGS[key]
            assert callable(getattr(node_cls, "INPUT_TYPES", None))
            assert isinstance(node_cls.INPUT_TYPES(), dict)
            assert isinstance(node_cls.RETURN_TYPES, tuple)
            assert isinstance(node_cls.RETURN_NAMES, tuple)
            assert len(node_cls.RETURN_TYPES) == len(node_cls.RETURN_NAMES)
            assert isinstance(node_cls.FUNCTION, str)
            assert hasattr(node_cls, node_cls.FUNCTION)
            assert isinstance(node_cls.CATEGORY, str)


class TestDirectorManifestBrowser:
    def test_browser_loads_valid_manifest_and_builds_summary(self, tmp_path: Path) -> None:
        pkg = importlib.import_module("director_json_parser")
        browser = pkg.NODE_CLASS_MAPPINGS["DirectorManifestBrowser"]()
        _setup_project_from_fixture(tmp_path, "00_valid_minimal.json", materialize_assets=True)

        fn = getattr(browser, browser.FUNCTION)
        out = fn(project_root=str(tmp_path), manifest_rel_path="project_manifest.json")

        assert isinstance(out, dict)
        assert "result" in out and "ui" in out
        manifest_json, project_id, genre_preset, hardware_tier, summary_text = out["result"]

        assert json.loads(manifest_json)["project_id"] == "tea_tvc_demo"
        assert project_id == "tea_tvc_demo"
        assert genre_preset == "commercial_tvc"
        assert hardware_tier == "flagship_24g"
        assert "tea_tvc_demo" in summary_text
        assert "commercial_tvc" in summary_text
        assert "flagship_24g" in summary_text
        assert out["ui"]["summary"] == [summary_text]
        assert out["ui"]["asset_choices"] == [
            "",
            "prod_tea_can | 青瓷茶罐 [prop]",
            "scene_tea_room | 极简茶室 [scene]",
        ]
        assert out["ui"]["clip_choices"] == [
            "",
            "[1/2] SH010_C01 | FL2VA (1152x640@124f)",
            "[2/2] SH020_C01 | Ref2VA (1152x640@124f)",
        ]
        assert out["ui"]["clip_choices_by_track"] == [
            {
                "ALL": [
                    "",
                    "[1/2] SH010_C01 | FL2VA (1152x640@124f)",
                    "[2/2] SH020_C01 | Ref2VA (1152x640@124f)",
                ],
                "FL2VA": ["", "[1/1] SH010_C01 | FL2VA (1152x640@124f)"],
                "Ref2VA": ["", "[1/1] SH020_C01 | Ref2VA (1152x640@124f)"],
            }
        ]

    def test_browser_raises_on_missing_asset_file_when_checking_disk(self, tmp_path: Path) -> None:
        pkg = importlib.import_module("director_json_parser")
        browser = pkg.NODE_CLASS_MAPPINGS["DirectorManifestBrowser"]()
        _setup_project_from_fixture(tmp_path, "07_invalid_missing_asset_file.json", materialize_assets=False)

        fn = getattr(browser, browser.FUNCTION)
        with pytest.raises(ValueError, match="ghost_asset|does_not_exist"):
            fn(project_root=str(tmp_path), manifest_rel_path="project_manifest.json")

    def test_browser_is_changed_updates_when_manifest_edited(self, tmp_path: Path) -> None:
        pkg = importlib.import_module("director_json_parser")
        browser_cls = pkg.NODE_CLASS_MAPPINGS["DirectorManifestBrowser"]
        manifest_dst, _ = _setup_project_from_fixture(
            tmp_path, "00_valid_minimal.json", materialize_assets=True
        )
        sig1 = browser_cls.IS_CHANGED(str(tmp_path), "project_manifest.json")
        manifest_dst.write_text(manifest_dst.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        sig2 = browser_cls.IS_CHANGED(str(tmp_path), "project_manifest.json")
        assert sig1 != sig2


class TestDirectorAssetPicker:
    def test_asset_picker_skips_voice_and_selects_by_index_and_id(self, tmp_path: Path) -> None:
        pkg = importlib.import_module("director_json_parser")
        manifest_dst, _ = _setup_project_from_fixture(
            tmp_path, "00_valid_minimal.json", materialize_assets=True
        )
        manifest_json = manifest_dst.read_text(encoding="utf-8")
        picker = pkg.NODE_CLASS_MAPPINGS["DirectorAssetPicker"]()
        fn = getattr(picker, picker.FUNCTION)

        # Index 0 -> prod_tea_can (even though status is "pending", disk file exists)
        res0 = fn(manifest_json=manifest_json, project_root=str(tmp_path), index=0)
        assert res0[0] == "prod_tea_can"
        assert "celadon tea canister" in res0[1]
        assert res0[2] == "01_assets/prod_tea_can.png"
        assert res0[3] == "01_assets/_candidates/prod_tea_can"
        assert Path(res0[4]) == (tmp_path / "01_assets" / "prod_tea_can.png").resolve()
        assert res0[5] is True

        # Index 1 -> scene_tea_room
        res1 = fn(manifest_json=manifest_json, project_root=str(tmp_path), index=1)
        assert res1[0] == "scene_tea_room"

        # Index 2 must fail because voice_narrator (type=="voice") is skipped
        with pytest.raises(ValueError):
            fn(manifest_json=manifest_json, project_root=str(tmp_path), index=2)

        # Selecting voice asset by asset_id must also fail
        with pytest.raises(ValueError):
            fn(manifest_json=manifest_json, project_root=str(tmp_path), asset_id="voice_narrator")

        # Selecting valid image asset by asset_id succeeds
        res_id = fn(manifest_json=manifest_json, project_root=str(tmp_path), asset_id="scene_tea_room")
        assert res_id[0] == "scene_tea_room"

        # Selecting by human-readable dropdown label ("<asset_id> | <name> [<type>]") also works
        res_label = fn(
            manifest_json=manifest_json,
            project_root=str(tmp_path),
            asset_id="prod_tea_can | 青瓷茶罐 [prop]",
        )
        assert res_label[0] == "prod_tea_can"


class TestDirectorShotPicker:
    def test_shot_picker_switches_render_stage_previz_and_final(self, tmp_path: Path) -> None:
        pkg = importlib.import_module("director_json_parser")
        manifest_dst, _ = _setup_project_from_fixture(
            tmp_path, "00_valid_minimal.json", materialize_assets=True
        )
        manifest_json = manifest_dst.read_text(encoding="utf-8")
        picker_cls = pkg.NODE_CLASS_MAPPINGS["DirectorShotPicker"]
        assert picker_cls.OUTPUT_IS_LIST == (True,) * len(picker_cls.RETURN_TYPES)
        picker = picker_cls()
        fn = getattr(picker, picker.FUNCTION)

        # FL2VA previz (SINGLE_SHOT)
        out_previz = fn(
            manifest_json=manifest_json,
            project_root=str(tmp_path),
            track_filter="FL2VA",
            render_stage="previz",
            run_mode="SINGLE_SHOT",
            index=0,
        )
        (
            clip_ids,
            prompts,
            widths,
            heights,
            frames_list,
            accel_presets,
            samplers,
            steps_list,
            residual_forecasts,
            output_rel_paths,
            resolved_output_paths,
            ref_asset_paths_jsons,
            voice_ref_paths,
            first_frame_paths,
            last_frame_rel_paths,
            total_clips_list,
            vhs_filename_prefixes,
        ) = out_previz

        assert clip_ids == ["SH010_C01"]
        assert total_clips_list == [1]
        assert vhs_filename_prefixes == ["03_previz/SH010_C01"]
        assert not vhs_filename_prefixes[0].endswith(".mp4")
        assert "dolly-in" in prompts[0]
        assert (widths[0], heights[0], frames_list[0]) == (1152, 640, 124)
        assert (accel_presets[0], samplers[0], steps_list[0], residual_forecasts[0]) == (
            "pdd_8step",
            "euler",
            8,
            False,
        )
        assert output_rel_paths == ["03_previz/SH010_C01.mp4"]
        assert Path(resolved_output_paths[0]) == (tmp_path / "03_previz" / "SH010_C01.mp4").resolve()
        # FL2VA clip with empty ref_asset_ids automatically falls back to [first_frame_path]
        assert [Path(p) for p in json.loads(ref_asset_paths_jsons[0])] == [
            (tmp_path / "01_assets" / "prod_tea_can.png").resolve()
        ]
        assert voice_ref_paths == [""]
        assert Path(first_frame_paths[0]) == (tmp_path / "01_assets" / "prod_tea_can.png").resolve()
        assert last_frame_rel_paths == [""]

        # Ref2VA final (SINGLE_SHOT with numbered human-readable clip_id dropdown label)
        out_final = fn(
            manifest_json=manifest_json,
            project_root=str(tmp_path),
            track_filter="Ref2VA",
            render_stage="final",
            run_mode="SINGLE_SHOT",
            clip_id="[1/1] SH020_C01 | Ref2VA (1152x640@124f)",
        )
        assert out_final[0] == ["SH020_C01"]
        assert out_final[15] == [1]
        assert out_final[16] == ["04_final_shots/SH020_C01"]
        assert out_final[9] == ["04_final_shots/SH020_C01.mp4"]
        assert Path(out_final[10][0]) == (tmp_path / "04_final_shots" / "SH020_C01.mp4").resolve()
        ref_paths = [Path(p) for p in json.loads(out_final[11][0])]
        assert ref_paths == [
            (tmp_path / "01_assets" / "prod_tea_can.png").resolve(),
            (tmp_path / "01_assets" / "scene_tea_room.png").resolve(),
        ]
        assert Path(out_final[12][0]) == (tmp_path / "01_assets" / "voice_narrator.wav").resolve()
        assert out_final[13] == [""]
        assert out_final[14] == [""]

        # track_filter="ALL" + run_mode="ALL_SEQUENTIAL" returns both clips in one call
        out_all = fn(
            manifest_json=manifest_json,
            project_root=str(tmp_path),
            track_filter="ALL",
            render_stage="previz",
            run_mode="ALL_SEQUENTIAL",
        )
        assert out_all[0] == ["SH010_C01", "SH020_C01"]
        assert out_all[15] == [2, 2]
        # SH010_C01 falls back to first_frame_path in ref_asset_paths_json
        assert [Path(p) for p in json.loads(out_all[11][0])] == [
            (tmp_path / "01_assets" / "prod_tea_can.png").resolve()
        ]
        assert [Path(p) for p in json.loads(out_all[11][1])] == [
            (tmp_path / "01_assets" / "prod_tea_can.png").resolve(),
            (tmp_path / "01_assets" / "scene_tea_room.png").resolve(),
        ]

    def test_shot_picker_blocks_when_referenced_asset_missing_on_disk(self, tmp_path: Path) -> None:
        pkg = importlib.import_module("director_json_parser")
        manifest_dst, _ = _setup_project_from_fixture(
            tmp_path, "07_invalid_missing_asset_file.json", materialize_assets=False
        )
        manifest_json = manifest_dst.read_text(encoding="utf-8")
        picker = pkg.NODE_CLASS_MAPPINGS["DirectorShotPicker"]()
        fn = getattr(picker, picker.FUNCTION)

        with pytest.raises(ValueError, match="ghost_asset|does_not_exist"):
            fn(
                manifest_json=manifest_json,
                project_root=str(tmp_path),
                track_filter="Ref2VA",
                render_stage="previz",
                index=0,
            )

    def test_shot_picker_blocks_when_referenced_asset_is_zero_bytes(self, tmp_path: Path) -> None:
        pkg = importlib.import_module("director_json_parser")
        manifest_dst, _ = _setup_project_from_fixture(
            tmp_path, "00_valid_minimal.json", materialize_assets=True
        )
        # Truncate referenced asset to 0 bytes
        (tmp_path / "01_assets" / "prod_tea_can.png").write_bytes(b"")
        manifest_json = manifest_dst.read_text(encoding="utf-8")
        picker = pkg.NODE_CLASS_MAPPINGS["DirectorShotPicker"]()
        fn = getattr(picker, picker.FUNCTION)

        with pytest.raises(ValueError, match="prod_tea_can"):
            fn(
                manifest_json=manifest_json,
                project_root=str(tmp_path),
                track_filter="Ref2VA",
                render_stage="previz",
                index=0,
            )


class TestAutoCreateDirsAndAssetSaver:
    def test_browser_auto_create_dirs_creates_project_structure(self, tmp_path: Path) -> None:
        pkg = importlib.import_module("director_json_parser")
        browser = pkg.NODE_CLASS_MAPPINGS["DirectorManifestBrowser"]()
        _setup_project_from_fixture(tmp_path, "00_valid_minimal.json", materialize_assets=False)

        fn = getattr(browser, browser.FUNCTION)
        fn(
            project_root=str(tmp_path),
            manifest_rel_path="project_manifest.json",
            check_disk_files=False,
            auto_create_dirs=True,
        )
        for rel in ("01_assets", "01_assets/_candidates", "03_previz", "04_final_shots"):
            assert (tmp_path / rel).is_dir()

    def test_asset_saver_increments_png_and_handles_approved_toggle(self, tmp_path: Path) -> None:
        pkg = importlib.import_module("director_json_parser")
        saver_cls = pkg.NODE_CLASS_MAPPINGS["DirectorAssetSaver"]
        assert getattr(saver_cls, "OUTPUT_NODE", False) is True
        saver = saver_cls()
        fn = getattr(saver, saver.FUNCTION)

        # Minimal 2x2 RGB batch (2 images in batch) as nested floats [B, H, W, C]
        img_a = [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]]
        img_b = [[[0.2, 0.4, 0.6], [0.6, 0.4, 0.2]], [[0.1, 0.2, 0.3], [0.9, 0.8, 0.7]]]

        # Run 1: also_save_as_approved=False -> saves _0001.png and _0002.png, does NOT write approved
        out1 = fn(
            images=[img_a, img_b],
            project_root=str(tmp_path),
            asset_id="prod_tea_can",
            output_rel_path="01_assets/prod_tea_can.png",
            also_save_as_approved=False,
        )
        saved1 = [Path(p) for p in json.loads(out1["result"][0])]
        assert [p.name for p in saved1] == ["prod_tea_can_0001.png", "prod_tea_can_0002.png"]
        for p in saved1:
            assert p.parent == (tmp_path / "01_assets" / "_candidates" / "prod_tea_can").resolve()
            assert p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert out1["result"][1] == ""
        assert not (tmp_path / "01_assets" / "prod_tea_can.png").exists()

        # Run 2: also_save_as_approved=True -> increments to _0003.png AND writes approved output_rel_path
        out2 = fn(
            images=[img_a],
            project_root=str(tmp_path),
            asset_id="prod_tea_can",
            output_rel_path="01_assets/prod_tea_can.png",
            also_save_as_approved=True,
        )
        saved2 = [Path(p) for p in json.loads(out2["result"][0])]
        assert [p.name for p in saved2] == ["prod_tea_can_0003.png"]
        approved = Path(out2["result"][1])
        assert approved == (tmp_path / "01_assets" / "prod_tea_can.png").resolve()
        assert approved.is_file() and approved.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert isinstance(out2["ui"]["text"], list) and len(out2["ui"]["text"]) == 1

    def test_asset_saver_blocks_path_traversal(self, tmp_path: Path) -> None:
        pkg = importlib.import_module("director_json_parser")
        saver = pkg.NODE_CLASS_MAPPINGS["DirectorAssetSaver"]()
        fn = getattr(saver, saver.FUNCTION)
        img = [[[0.5, 0.5, 0.5]]]

        with pytest.raises(ValueError):
            fn(
                images=[img],
                project_root=str(tmp_path),
                asset_id="../escape",
                output_rel_path="01_assets/ok.png",
            )

        with pytest.raises(ValueError):
            fn(
                images=[img],
                project_root=str(tmp_path),
                asset_id="prod_tea_can",
                output_rel_path="../escape.png",
            )


class TestLoadRefImageAndRoughCut:
    def test_load_ref_image_reads_project_png_and_handles_missing_slot(self, tmp_path: Path) -> None:
        pkg = importlib.import_module("director_json_parser")
        saver = pkg.NODE_CLASS_MAPPINGS["DirectorAssetSaver"]()
        loader = pkg.NODE_CLASS_MAPPINGS["DirectorLoadRefImage"]()

        img = [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]]
        saved = getattr(saver, saver.FUNCTION)(
            images=[img],
            project_root=str(tmp_path),
            asset_id="prod_tea_can",
            output_rel_path="01_assets/prod_tea_can.png",
            also_save_as_approved=True,
        )
        approved_path = saved["result"][1]
        ref_json = json.dumps([approved_path])

        # Load slot 0 -> succeeds
        tensor, loaded_path, has_image = getattr(loader, loader.FUNCTION)(
            ref_asset_paths_json=ref_json,
            ref_index=0,
            fallback_empty=True,
        )
        assert has_image is True
        assert Path(loaded_path) == Path(approved_path)
        assert tensor is not None

        # Slot 1 missing with fallback_empty=True -> safe placeholder
        _, empty_path, has_img2 = getattr(loader, loader.FUNCTION)(
            ref_asset_paths_json=ref_json,
            ref_index=1,
            fallback_empty=True,
        )
        assert has_img2 is False
        assert empty_path == ""

        # Slot 1 missing with fallback_empty=False -> raises ValueError
        with pytest.raises(ValueError):
            getattr(loader, loader.FUNCTION)(
                ref_asset_paths_json=ref_json,
                ref_index=1,
                fallback_empty=False,
            )

    def test_rough_cut_raises_clear_error_when_no_videos_exist(self, tmp_path: Path) -> None:
        pkg = importlib.import_module("director_json_parser")
        rough_cls = pkg.NODE_CLASS_MAPPINGS["DirectorRoughCutPreview"]
        assert getattr(rough_cls, "OUTPUT_NODE", False) is True
        assert getattr(rough_cls, "INPUT_IS_LIST", False) is True
        rough = rough_cls()
        manifest_dst, _ = _setup_project_from_fixture(
            tmp_path, "00_valid_minimal.json", materialize_assets=False
        )
        manifest_json = manifest_dst.read_text(encoding="utf-8")

        # INPUT_IS_LIST=True delivers list-wrapped inputs from ComfyUI
        with pytest.raises(ValueError, match="02_h3_fl2va|03_h3_ref2va|No generated clip videos"):
            getattr(rough, rough.FUNCTION)(
                manifest_json=[manifest_json],
                project_root=[str(tmp_path)],
                render_stage=["previz"],
                archived_video_paths=[],
            )

    def test_rough_cut_accepts_list_inputs_and_merges_in_order(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pkg = importlib.import_module("director_json_parser")
        nodes_mod = importlib.import_module("director_json_parser.nodes")
        rough = pkg.NODE_CLASS_MAPPINGS["DirectorRoughCutPreview"]()
        manifest_dst, _ = _setup_project_from_fixture(
            tmp_path, "00_valid_minimal.json", materialize_assets=False
        )
        manifest_json = manifest_dst.read_text(encoding="utf-8")
        c1 = tmp_path / "03_previz" / "SH010_C01.mp4"
        c2 = tmp_path / "03_previz" / "SH020_C01.mp4"
        c1.parent.mkdir(parents=True, exist_ok=True)
        c1.write_bytes(b"mp4-1")
        c2.write_bytes(b"mp4-2")

        recorded_list: list[str] = []

        def fake_run(cmd, **_kwargs):
            list_idx = cmd.index("-i") + 1
            recorded_list.extend(Path(cmd[list_idx]).read_text(encoding="utf-8").splitlines())
            Path(cmd[-1]).write_bytes(b"merged-mp4")

            class _Res:
                returncode = 0
                stderr = ""

            return _Res()

        monkeypatch.setattr(nodes_mod, "_find_ffmpeg_executable", lambda: "ffmpeg")
        monkeypatch.setattr(nodes_mod.subprocess, "run", fake_run)

        out = getattr(rough, rough.FUNCTION)(
            manifest_json=[manifest_json],
            project_root=[str(tmp_path)],
            render_stage=["previz"],
            output_filename=["rough_cut_preview.mp4"],
            archived_video_paths=[str(c1), str(c2)],
        )
        merged_path, included_count, missing_text = out["result"]
        assert Path(merged_path) == (tmp_path / "06_export" / "rough_cut_preview.mp4").resolve()
        assert included_count == 2
        assert missing_text == ""
        assert len(recorded_list) == 2
        assert "SH010_C01.mp4" in recorded_list[0]
        assert "SH020_C01.mp4" in recorded_list[1]

    def test_video_archive_prefers_audio_mp4_and_writes_clean_single_mp4_path(self, tmp_path: Path) -> None:
        pkg = importlib.import_module("director_json_parser")
        arch_cls = pkg.NODE_CLASS_MAPPINGS["DirectorVideoArchive"]
        assert getattr(arch_cls, "OUTPUT_NODE", False) is True
        arch = arch_cls()

        vhs_out_dir = tmp_path / "_vhs_global_out"
        vhs_out_dir.mkdir(parents=True, exist_ok=True)
        plain_mp4 = vhs_out_dir / "SH020_C01_00001.mp4"
        audio_mp4 = vhs_out_dir / "SH020_C01_00001-audio.mp4"
        plain_mp4.write_bytes(b"video-only-bytes")
        audio_mp4.write_bytes(b"video-plus-audio-bytes")

        # VHS_FILENAMES tuple format: (save_output: bool, [paths...])
        vhs_filenames = (True, [str(plain_mp4), str(audio_mp4)])
        project_dir = tmp_path / "my_project"
        out = getattr(arch, arch.FUNCTION)(
            filenames=vhs_filenames,
            project_root=str(project_dir),
            output_rel_path="03_previz/SH020_C01.mp4",
        )
        archived = Path(out["result"][0])
        assert archived == (project_dir / "03_previz" / "SH020_C01.mp4").resolve()
        assert archived.read_bytes() == b"video-plus-audio-bytes"
        assert ".mp4_" not in archived.name
        assert str(archived) in out["ui"]["text"][0]
