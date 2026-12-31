from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CUSTOM_NODES_DIR = REPO_ROOT / "custom_nodes"
if str(CUSTOM_NODES_DIR) not in sys.path:
    sys.path.insert(0, str(CUSTOM_NODES_DIR))


class TestBridgePureHelpers:
    def test_build_cors_headers_includes_pna_and_echoes_origin(self) -> None:
        from director_json_parser.bridge_routes import build_cors_headers

        headers = build_cors_headers("https://prompt-assistant-2yc.pages.dev")
        assert headers["Access-Control-Allow-Origin"] == "https://prompt-assistant-2yc.pages.dev"
        assert headers["Access-Control-Allow-Private-Network"] == "true"
        assert "GET" in headers["Access-Control-Allow-Methods"]
        assert "POST" in headers["Access-Control-Allow-Methods"]
        assert "OPTIONS" in headers["Access-Control-Allow-Methods"]
        assert "Content-Type" in headers["Access-Control-Allow-Headers"]

        wildcard = build_cors_headers(None)
        assert wildcard["Access-Control-Allow-Origin"] == "*"
        assert wildcard["Access-Control-Allow-Private-Network"] == "true"

    def test_scan_project_media_finds_approved_candidates_and_clips(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import scan_project_media

        (tmp_path / "01_assets").mkdir(parents=True)
        (tmp_path / "01_assets" / "hero_char.png").write_bytes(b"\x89PNG\r\n\x1a\n123")
        (tmp_path / "01_assets" / "voice_lead.wav").write_bytes(b"RIFF1234")
        cand_dir = tmp_path / "01_assets" / "_candidates" / "hero_char"
        cand_dir.mkdir(parents=True)
        (cand_dir / "hero_char_0001.png").write_bytes(b"\x89PNG\r\n\x1a\n1")
        (cand_dir / "hero_char_0002.png").write_bytes(b"\x89PNG\r\n\x1a\n2")
        (tmp_path / "03_previz").mkdir(parents=True)
        (tmp_path / "03_previz" / "SH01_C01.mp4").write_bytes(b"mp4-previz")
        (tmp_path / "04_final_shots").mkdir(parents=True)
        (tmp_path / "04_final_shots" / "SH01_C01.mp4").write_bytes(b"mp4-final")

        result = scan_project_media(tmp_path)
        assert result["assets"]["hero_char"]["approved"] == "01_assets/hero_char.png"
        assert result["assets"]["hero_char"]["candidates"] == [
            "01_assets/_candidates/hero_char/hero_char_0001.png",
            "01_assets/_candidates/hero_char/hero_char_0002.png",
        ]
        assert result["assets"]["voice_lead"]["approved"] == "01_assets/voice_lead.wav"
        assert result["clips"]["SH01_C01"]["previz"] == "03_previz/SH01_C01.mp4"
        assert result["clips"]["SH01_C01"]["final"] == "04_final_shots/SH01_C01.mp4"

    def test_approve_asset_candidate_copies_safely_and_blocks_traversal(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import approve_asset_candidate

        cand = tmp_path / "01_assets" / "_candidates" / "hero_char" / "hero_char_0002.png"
        cand.parent.mkdir(parents=True)
        cand.write_bytes(b"\x89PNG\r\n\x1a\nCANDIDATE_2")

        approved_rel = approve_asset_candidate(
            tmp_path,
            "hero_char",
            "01_assets/_candidates/hero_char/hero_char_0002.png",
        )
        assert approved_rel == "01_assets/hero_char.png"
        assert (tmp_path / "01_assets" / "hero_char.png").read_bytes() == b"\x89PNG\r\n\x1a\nCANDIDATE_2"

        with pytest.raises(ValueError):
            approve_asset_candidate(tmp_path, "hero_char", "../escape.png")
        with pytest.raises(ValueError):
            approve_asset_candidate(tmp_path, "../escape", "01_assets/_candidates/hero_char/hero_char_0002.png")

    def test_build_ma_asset_prompt_graph_uses_locked_ma_parameters(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import build_ma_asset_prompt_graph

        ref_img = tmp_path / "01_assets" / "base_ref.png"
        ref_img.parent.mkdir(parents=True)
        ref_img.write_bytes(b"\x89PNG\r\n\x1a\nREF")

        graph = build_ma_asset_prompt_graph(
            project_root=str(tmp_path),
            asset_id="hero_char",
            prompt="Full body turnaround sheet of tea master",
            width=1280,
            height=720,
            seed=42018891,
            ref_rel_paths=["01_assets/base_ref.png"],
            auto_approve=True,
        )

        by_type = {node["class_type"]: node for node in graph.values()}
        assert by_type["UNETLoader"]["inputs"]["unet_name"] == "minimax_h3_image_pruned_int8_convrot.safetensors"
        assert by_type["CLIPLoader"]["inputs"]["clip_name"] == "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
        assert by_type["CLIPLoader"]["inputs"]["type"] == "minimax"
        assert by_type["VAELoader"]["inputs"]["vae_name"] == "minimax_h3_image_vae_fp16.safetensors"

        ks = by_type["KSampler"]["inputs"]
        assert ks["steps"] == 6
        assert ks["cfg"] == 1.0
        assert ks["sampler_name"] == "euler"
        assert ks["scheduler"] == "simple"
        assert ks["seed"] == 42018891

        cond = by_type["MiniMaxH3ImageConditioning"]["inputs"]
        assert cond["width"] == 1280
        assert cond["height"] == 720
        assert "images.image_1" in cond

        saver = by_type["DirectorAssetSaver"]["inputs"]
        assert saver["asset_id"] == "hero_char"
        assert saver["output_rel_path"] == "01_assets/hero_char.png"
        assert saver["also_save_as_approved"] is True

    def test_build_ref2va_clip_prompt_graph_validates_refs_and_uses_pdd_string_nfe(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import build_ref2va_clip_prompt_graph

        # Empty ref_rel_paths must fail fast
        with pytest.raises(ValueError, match="reference"):
            build_ref2va_clip_prompt_graph(
                project_root=str(tmp_path),
                clip_id="SH01_C01",
                prompt="Slow dolly-in",
                width=1152,
                height=640,
                frames=124,
                seed=42,
                ref_rel_paths=[],
            )

        # Missing file on disk must fail fast
        with pytest.raises(ValueError, match="missing|exist"):
            build_ref2va_clip_prompt_graph(
                project_root=str(tmp_path),
                clip_id="SH01_C01",
                prompt="Slow dolly-in",
                width=1152,
                height=640,
                frames=124,
                seed=42,
                ref_rel_paths=["01_assets/missing.png"],
            )

        ref1 = tmp_path / "01_assets" / "hero_char.png"
        ref1.parent.mkdir(parents=True)
        ref1.write_bytes(b"\x89PNG\r\n\x1a\nREF1")

        graph = build_ref2va_clip_prompt_graph(
            project_root=str(tmp_path),
            clip_id="SH01_C01",
            prompt="Slow dolly-in",
            width=1152,
            height=640,
            frames=124,
            seed=42,
            ref_rel_paths=["01_assets/hero_char.png"],
            render_stage="previz",
        )

        by_type = {node["class_type"]: node for node in graph.values()}
        assert by_type["CLIPLoader"]["inputs"]["type"] == "minimax"
        assert by_type["MiniMaxH3PDDAccApply"]["inputs"]["nfe"] == "8"
        assert isinstance(by_type["MiniMaxH3PDDAccApply"]["inputs"]["nfe"], str)
        assert "ref_images.ref_image_1" in by_type["MiniMaxH3ReferenceToVideo"]["inputs"]
        assert by_type["DirectorVideoArchive"]["inputs"]["output_rel_path"] == "03_previz/SH01_C01.mp4"


class TestDirectorBridgeAppRoutes:
    def test_options_preflight_returns_204_with_pna_headers(self) -> None:
        from director_json_parser.bridge_routes import DirectorBridgeApp

        app = DirectorBridgeApp()
        resp = app.handle_options(origin="https://prompt-assistant-2yc.pages.dev")
        assert resp.status == 204
        assert resp.headers["Access-Control-Allow-Origin"] == "https://prompt-assistant-2yc.pages.dev"
        assert resp.headers["Access-Control-Allow-Private-Network"] == "true"

    def test_ping_returns_bridge_version_and_engines(self) -> None:
        from director_json_parser.bridge_routes import BRIDGE_VERSION, DirectorBridgeApp

        app = DirectorBridgeApp(
            get_queue_summary=lambda: {"queue_running": 1, "queue_pending": 2}
        )
        resp = app.handle_ping(origin="https://prompt-assistant-2yc.pages.dev")
        assert resp.status == 200
        assert resp.headers["Access-Control-Allow-Private-Network"] == "true"
        data = json.loads(resp.body.decode("utf-8"))
        assert data["ok"] is True
        assert data["version"] == BRIDGE_VERSION
        assert "M_A" in data["engines"]
        assert "Ref2VA" in data["engines"]
        assert data["queue_running"] == 1
        assert data["queue_pending"] == 2

    def test_scan_project_and_approve_asset_endpoints(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import DirectorBridgeApp

        cand = tmp_path / "01_assets" / "_candidates" / "prop_cup" / "prop_cup_0001.png"
        cand.parent.mkdir(parents=True)
        cand.write_bytes(b"\x89PNG\r\n\x1a\nCUP")

        app = DirectorBridgeApp()
        scan_resp = app.handle_scan_project({"project_root": str(tmp_path)}, origin="https://example.com")
        assert scan_resp.status == 200
        scan_data = json.loads(scan_resp.body.decode("utf-8"))
        assert scan_data["assets"]["prop_cup"]["candidates"] == [
            "01_assets/_candidates/prop_cup/prop_cup_0001.png"
        ]

        approve_resp = app.handle_approve_asset(
            {
                "project_root": str(tmp_path),
                "asset_id": "prop_cup",
                "candidate_rel_path": "01_assets/_candidates/prop_cup/prop_cup_0001.png",
            },
            origin="https://example.com",
        )
        assert approve_resp.status == 200
        approve_data = json.loads(approve_resp.body.decode("utf-8"))
        assert approve_data["approved_rel_path"] == "01_assets/prop_cup.png"
        assert (tmp_path / "01_assets" / "prop_cup.png").is_file()

        bad_resp = app.handle_approve_asset(
            {
                "project_root": str(tmp_path),
                "asset_id": "prop_cup",
                "candidate_rel_path": "../escape.png",
            },
            origin="https://example.com",
        )
        assert bad_resp.status == 400

    def test_generate_asset_and_clip_submit_prompt_and_poll_job(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import DirectorBridgeApp

        submitted: list[dict] = []

        def fake_submit(graph: dict) -> str:
            submitted.append(graph)
            return f"pid-{len(submitted)}"

        def fake_status(prompt_id: str) -> dict:
            return {"status": "done", "prompt_id": prompt_id, "error": None}

        app = DirectorBridgeApp(submit_prompt=fake_submit, get_prompt_status=fake_status)

        asset_resp = app.handle_generate_asset(
            {
                "project_root": str(tmp_path),
                "asset_id": "hero_char",
                "prompt": "Full body turnaround sheet",
                "width": 1280,
                "height": 720,
                "seed": 42,
            },
            origin="https://example.com",
        )
        assert asset_resp.status == 200
        asset_data = json.loads(asset_resp.body.decode("utf-8"))
        assert asset_data["prompt_id"] == "pid-1"

        # Missing ref_rel_paths for clip -> 400
        bad_clip_resp = app.handle_generate_clip(
            {
                "project_root": str(tmp_path),
                "clip_id": "SH01_C01",
                "prompt": "Slow pan",
                "width": 1152,
                "height": 640,
                "frames": 124,
                "seed": 42,
                "ref_rel_paths": [],
            },
            origin="https://example.com",
        )
        assert bad_clip_resp.status == 400

        # Valid clip with existing ref image -> 200
        ref_file = tmp_path / "01_assets" / "hero_char.png"
        ref_file.parent.mkdir(parents=True, exist_ok=True)
        ref_file.write_bytes(b"\x89PNG\r\n\x1a\nHERO")

        clip_resp = app.handle_generate_clip(
            {
                "project_root": str(tmp_path),
                "clip_id": "SH01_C01",
                "prompt": "Slow pan",
                "width": 1152,
                "height": 640,
                "frames": 124,
                "seed": 42,
                "ref_rel_paths": ["01_assets/hero_char.png"],
                "render_stage": "previz",
            },
            origin="https://example.com",
        )
        assert clip_resp.status == 200
        clip_data = json.loads(clip_resp.body.decode("utf-8"))
        assert clip_data["prompt_id"] == "pid-2"
        assert clip_data["expected_output_rel_path"] == "03_previz/SH01_C01.mp4"

        # Poll job status
        job_resp = app.handle_job_status("pid-2", origin="https://example.com")
        assert job_resp.status == 200
        job_data = json.loads(job_resp.body.decode("utf-8"))
        assert job_data["status"] == "done"
        assert job_data["output_rel_path"] == "03_previz/SH01_C01.mp4"

    def test_media_endpoint_serves_file_range_and_blocks_traversal(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import DirectorBridgeApp

        mp4 = tmp_path / "03_previz" / "SH01_C01.mp4"
        mp4.parent.mkdir(parents=True)
        mp4.write_bytes(b"0123456789ABCDEF")

        app = DirectorBridgeApp()

        full_resp = app.handle_media(str(tmp_path), "03_previz/SH01_C01.mp4", origin="https://example.com")
        assert full_resp.status == 200
        assert full_resp.body == b"0123456789ABCDEF"
        assert full_resp.headers["Accept-Ranges"] == "bytes"

        range_resp = app.handle_media(
            str(tmp_path),
            "03_previz/SH01_C01.mp4",
            origin="https://example.com",
            range_header="bytes=2-5",
        )
        assert range_resp.status == 206
        assert range_resp.body == b"2345"
        assert range_resp.headers["Content-Range"] == "bytes 2-5/16"

        trav_resp = app.handle_media(str(tmp_path), "../secret.txt", origin="https://example.com")
        assert trav_resp.status == 400

    def test_register_bridge_routes_noops_safely_when_server_missing(self) -> None:
        from director_json_parser.bridge_routes import register_bridge_routes

        assert register_bridge_routes(prompt_server=None) is False

    def test_pna_middleware_adds_header_only_on_allowed_bridge_responses(self) -> None:
        import asyncio
        from types import SimpleNamespace

        from director_json_parser.bridge_routes import create_bridge_pna_middleware

        middleware = create_bridge_pna_middleware()

        class FakeResp:
            def __init__(self, status: int, headers: dict[str, str]) -> None:
                self.status = status
                self.headers = headers

        # 1. Allowed CORS response on /director_bridge/* -> adds PNA header
        async def ok_handler(_req):
            return FakeResp(200, {"Access-Control-Allow-Origin": "https://prompt-assistant-2yc.pages.dev"})

        req_ok = SimpleNamespace(path="/director_bridge/ping")
        res_ok = asyncio.run(middleware(req_ok, ok_handler))
        assert res_ok.headers["Access-Control-Allow-Private-Network"] == "true"

        # 2. Denied 403 response from ComfyUI origin_only_middleware -> stays 403, no PNA bypass
        async def denied_handler(_req):
            return FakeResp(403, {})

        res_denied = asyncio.run(middleware(req_ok, denied_handler))
        assert res_denied.status == 403
        assert "Access-Control-Allow-Private-Network" not in res_denied.headers

        # 3. Unrelated ComfyUI route -> untouched
        req_other = SimpleNamespace(path="/api/prompt")
        res_other = asyncio.run(middleware(req_other, ok_handler))
        assert "Access-Control-Allow-Private-Network" not in res_other.headers

    def test_scan_project_detects_rough_cut_and_rough_cut_endpoint_merges_clips(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from director_json_parser import bridge_routes as br

        c1 = tmp_path / "03_previz" / "SH01_C01.mp4"
        c2 = tmp_path / "03_previz" / "SH02_C01.mp4"
        c1.parent.mkdir(parents=True)
        c1.write_bytes(b"mp4-1")
        c2.write_bytes(b"mp4-2")

        recorded_concat: list[str] = []

        def fake_run(cmd, **_kwargs):
            idx = cmd.index("-i") + 1
            recorded_concat.extend(Path(cmd[idx]).read_text(encoding="utf-8").splitlines())
            Path(cmd[-1]).write_bytes(b"merged-rough-cut-bytes")

            class _Res:
                returncode = 0
                stderr = ""

            return _Res()

        monkeypatch.setattr(br, "_find_ffmpeg_bin", lambda: "ffmpeg")
        monkeypatch.setattr(br.subprocess, "run", fake_run)

        app = br.DirectorBridgeApp()

        # Empty clip list -> 400
        bad = app.handle_rough_cut(
            {"project_root": str(tmp_path), "clip_rel_paths": []},
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert bad.status == 400

        # Valid merge -> 200 and creates 06_export/rough_cut_preview.mp4
        ok = app.handle_rough_cut(
            {
                "project_root": str(tmp_path),
                "clip_rel_paths": ["03_previz/SH01_C01.mp4", "03_previz/SH02_C01.mp4"],
                "output_filename": "rough_cut_preview.mp4",
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert ok.status == 200
        data = json.loads(ok.body.decode("utf-8"))
        assert data["output_rel_path"] == "06_export/rough_cut_preview.mp4"
        assert data["included_count"] == 2
        assert len(recorded_concat) == 2
        assert (tmp_path / "06_export" / "rough_cut_preview.mp4").read_bytes() == b"merged-rough-cut-bytes"

        # scan_project_media now reports rough_cut
        scan = br.scan_project_media(tmp_path)
        assert scan["rough_cut"] == "06_export/rough_cut_preview.mp4"

    def test_director_load_ref_audio_and_ref2va_voice_wiring(self, tmp_path: Path) -> None:
        import struct
        import wave
        from director_json_parser import NODE_CLASS_MAPPINGS
        from director_json_parser.bridge_routes import build_ref2va_clip_prompt_graph

        assert "DirectorLoadRefAudio" in NODE_CLASS_MAPPINGS

        wav_path = tmp_path / "01_assets" / "voice_narrator.wav"
        wav_path.parent.mkdir(parents=True)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(struct.pack("<10h", *([0, 1000, -1000, 500, -500] * 2)))

        loader = NODE_CLASS_MAPPINGS["DirectorLoadRefAudio"]()
        audio, loaded_path, has_audio = loader.load_ref_audio(
            project_root=str(tmp_path),
            voice_rel_path="01_assets/voice_narrator.wav",
        )
        assert has_audio is True
        assert Path(loaded_path) == wav_path.resolve()
        assert isinstance(audio, dict)
        assert audio["sample_rate"] == 24000
        assert "waveform" in audio

        # Path traversal must fail
        with pytest.raises(ValueError):
            loader.load_ref_audio(project_root=str(tmp_path), voice_rel_path="../escape.wav")

        # build_ref2va_clip_prompt_graph wires DirectorLoadRefAudio -> ref_audios.ref_audio_1
        ref_img = tmp_path / "01_assets" / "hero.png"
        ref_img.write_bytes(b"\x89PNG\r\n\x1a\nHERO")
        graph = build_ref2va_clip_prompt_graph(
            project_root=str(tmp_path),
            clip_id="SH01_C01",
            prompt="Slow dolly-in",
            width=576,
            height=1024,
            frames=124,
            seed=42,
            ref_rel_paths=["01_assets/hero.png"],
            voice_rel_path="01_assets/voice_narrator.wav",
        )
        by_type = {node["class_type"]: node for node in graph.values()}
        assert "DirectorLoadRefAudio" in by_type
        assert by_type["DirectorLoadRefAudio"]["inputs"]["voice_rel_path"] == "01_assets/voice_narrator.wav"
        assert "ref_audios.ref_audio_1" in by_type["MiniMaxH3ReferenceToVideo"]["inputs"]

    def test_init_and_save_project_on_disk_creates_dirs_and_writes_manifest(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import DirectorBridgeApp

        app = DirectorBridgeApp()
        manifest = {
            "schema_version": "1.1",
            "project_id": "solar_underground",
            "title": "地底太阳",
            "genre_preset": "short_drama",
            "hardware_tier": "flagship_24g",
            "assets": [],
            "clips": [],
        }

        init_resp = app.handle_init_project(
            {
                "parent_dir": str(tmp_path),
                "project_id": "solar_underground",
                "manifest": manifest,
                "script_md": "# 地底太阳\n## SC01 坠落",
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert init_resp.status == 200
        data = json.loads(init_resp.body.decode("utf-8"))
        proj_dir = tmp_path / "solar_underground"
        assert Path(data["project_root"]) == proj_dir.resolve()
        assert (proj_dir / "project_manifest.json").is_file()
        assert (proj_dir / "script.md").read_text(encoding="utf-8").startswith("# 地底太阳")
        assert (proj_dir / "01_assets" / "_candidates").is_dir()
        assert (proj_dir / "03_previz" / "_candidates").is_dir()
        assert (proj_dir / "04_final_shots" / "_candidates").is_dir()
        assert (proj_dir / "05_upscaled_2k").is_dir()
        assert (proj_dir / "06_export").is_dir()

        # Bad project_id blocked
        bad_resp = app.handle_init_project(
            {"parent_dir": str(tmp_path), "project_id": "../escape", "manifest": manifest},
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert bad_resp.status == 400

        # Save project updates manifest & script
        manifest["title"] = "地底太阳 v2"
        save_resp = app.handle_save_project(
            {
                "project_root": str(proj_dir),
                "manifest": manifest,
                "script_md": "# 地底太阳 v2",
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert save_resp.status == 200
        assert json.loads((proj_dir / "project_manifest.json").read_text(encoding="utf-8"))["title"] == "地底太阳 v2"

    def test_clip_candidates_versioning_approve_and_final_20step_graph(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import (
            DirectorBridgeApp,
            build_ref2va_clip_prompt_graph,
            scan_project_media,
        )

        ref_img = tmp_path / "01_assets" / "hero.png"
        ref_img.parent.mkdir(parents=True)
        ref_img.write_bytes(b"\x89PNG\r\n\x1a\nHERO")

        # Previz uses PDD 8-step and writes to incrementing candidate path
        g_previz = build_ref2va_clip_prompt_graph(
            project_root=str(tmp_path),
            clip_id="SH01_C01",
            prompt="Fast dolly-in",
            width=576,
            height=1024,
            frames=124,
            seed=11,
            ref_rel_paths=["01_assets/hero.png"],
            render_stage="previz",
            use_candidate_path=True,
        )
        by_type_p = {n["class_type"]: n for n in g_previz.values()}
        assert "MiniMaxH3PDDAccApply" in by_type_p
        assert by_type_p["DirectorVideoArchive"]["inputs"]["output_rel_path"] == (
            "03_previz/_candidates/SH01_C01/SH01_C01_0001.mp4"
        )

        # Final uses 20-step BasicScheduler (no PDD distillation) + Accelerator Balanced
        g_final = build_ref2va_clip_prompt_graph(
            project_root=str(tmp_path),
            clip_id="SH01_C01",
            prompt="Fast dolly-in",
            width=576,
            height=1024,
            frames=124,
            seed=11,
            ref_rel_paths=["01_assets/hero.png"],
            render_stage="final",
            use_candidate_path=True,
        )
        by_type_f = {n["class_type"]: n for n in g_final.values()}
        assert "MiniMaxH3PDDAccApply" not in by_type_f
        assert by_type_f["BasicScheduler"]["inputs"]["steps"] == 20
        assert by_type_f["DirectorVideoArchive"]["inputs"]["output_rel_path"] == (
            "04_final_shots/_candidates/SH01_C01/SH01_C01_0001.mp4"
        )

        # Scan finds candidates and approve_clip copies chosen take to approved path
        cand1 = tmp_path / "03_previz" / "_candidates" / "SH01_C01" / "SH01_C01_0001.mp4"
        cand2 = tmp_path / "03_previz" / "_candidates" / "SH01_C01" / "SH01_C01_0002.mp4"
        cand1.parent.mkdir(parents=True, exist_ok=True)
        cand1.write_bytes(b"take-1")
        cand2.write_bytes(b"take-2")

        scan = scan_project_media(tmp_path)
        assert scan["clips"]["SH01_C01"]["previz_candidates"] == [
            "03_previz/_candidates/SH01_C01/SH01_C01_0001.mp4",
            "03_previz/_candidates/SH01_C01/SH01_C01_0002.mp4",
        ]

        app = DirectorBridgeApp()
        approve = app.handle_approve_clip(
            {
                "project_root": str(tmp_path),
                "clip_id": "SH01_C01",
                "candidate_rel_path": "03_previz/_candidates/SH01_C01/SH01_C01_0002.mp4",
                "render_stage": "previz",
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert approve.status == 200
        assert (tmp_path / "03_previz" / "SH01_C01.mp4").read_bytes() == b"take-2"

    def test_pick_directory_endpoint_returns_selected_path_and_handles_cancel(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import DirectorBridgeApp

        app_ok = DirectorBridgeApp(pick_directory=lambda _init, _title: str(tmp_path))
        resp = app_ok.handle_pick_directory(
            {"initial_dir": "", "title": "选择工程父目录"},
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert resp.status == 200
        data = json.loads(resp.body.decode("utf-8"))
        assert data["selected_dir"] == str(tmp_path)
        assert data["cancelled"] is False

        app_cancel = DirectorBridgeApp(pick_directory=lambda _init, _title: "")
        resp2 = app_cancel.handle_pick_directory({}, origin="https://prompt-assistant-3yc.pages.dev")
        assert resp2.status == 200
        assert json.loads(resp2.body.decode("utf-8"))["cancelled"] is True

    def test_media_enforces_extension_allowlist_and_bounded_range_chunks(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import DirectorBridgeApp

        app = DirectorBridgeApp()
        secret = tmp_path / "secret.txt"
        secret.write_text("top-secret", encoding="utf-8")
        blocked = app.handle_media(str(tmp_path), "secret.txt", origin="https://prompt-assistant-3yc.pages.dev")
        assert blocked.status == 403

        # Suffix range bytes=-4 returns last 4 bytes
        video = tmp_path / "03_previz" / "clip.mp4"
        video.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(b"0123456789ABCDEF")
        suffix_resp = app.handle_media(
            str(tmp_path),
            "03_previz/clip.mp4",
            origin="https://prompt-assistant-3yc.pages.dev",
            range_header="bytes=-4",
        )
        assert suffix_resp.status == 206
        assert suffix_resp.body == b"CDEF"
        assert suffix_resp.headers["Content-Range"] == "bytes 12-15/16"

    def test_final_render_stage_uses_20step_hq_even_without_candidate_path(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import build_ref2va_clip_prompt_graph

        ref = tmp_path / "01_assets" / "hero.png"
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_bytes(b"\x89PNG\r\n\x1a\nHERO")

        g_final = build_ref2va_clip_prompt_graph(
            project_root=tmp_path,
            clip_id="SH01_C01",
            prompt="Cinematic shot",
            width=576,
            height=1024,
            frames=124,
            seed=42,
            ref_rel_paths=["01_assets/hero.png"],
            render_stage="final",
            use_candidate_path=False,
        )
        by_type = {n["class_type"]: n for n in g_final.values()}
        assert "MiniMaxH3PDDAccApply" not in by_type
        assert by_type["BasicScheduler"]["inputs"]["steps"] == 20

    def test_ultra_render_stage_uses_25step_pure_sampling_without_accelerator_or_pdd(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import build_ref2va_clip_prompt_graph

        ref = tmp_path / "01_assets" / "hero.png"
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_bytes(b"\x89PNG\r\n\x1a\nHERO")

        g_ultra = build_ref2va_clip_prompt_graph(
            project_root=tmp_path,
            clip_id="SH01_C01",
            prompt="Cinematic shot",
            width=576,
            height=1024,
            frames=124,
            seed=42,
            ref_rel_paths=["01_assets/hero.png"],
            render_stage="ultra",
            use_candidate_path=True,
        )
        by_type = {n["class_type"]: n for n in g_ultra.values()}
        assert "MiniMaxH3PDDAccApply" not in by_type
        assert "MiniMaxH3Accelerator" not in by_type
        assert by_type["BasicScheduler"]["inputs"]["steps"] == 25
        assert by_type["BasicScheduler"]["inputs"]["model"] == ["5", 0]
        assert by_type["BasicGuider"]["inputs"]["model"] == ["5", 0]
        assert by_type["DirectorVideoArchive"]["inputs"]["output_rel_path"].startswith(
            "04_final_shots/_candidates/SH01_C01/"
        )

    def test_generate_and_approve_clip_keyframe_and_scan_discovery(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import DirectorBridgeApp, scan_project_media

        ref = tmp_path / "01_assets" / "hero.png"
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_bytes(b"\x89PNG\r\n\x1a\nHERO")

        submitted: list[dict] = []
        app = DirectorBridgeApp(submit_prompt=lambda g: (submitted.append(g), f"kf-{len(submitted)}")[1])

        resp = app.handle_generate_clip_keyframe(
            {
                "project_root": str(tmp_path),
                "clip_id": "SH01_C01",
                "prompt": "Tiny sparrow on a massive vermilion roof tile",
                "width": 576,
                "height": 1024,
                "ref_rel_paths": ["01_assets/hero.png"],
                "auto_approve": True,
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert resp.status == 200
        data = json.loads(resp.body.decode("utf-8"))
        assert data["prompt_id"] == "kf-1"
        assert data["expected_output_rel_path"] == "03_previz/_keyframes/SH01_C01.png"
        # M_A keyframe should upscale portrait 576x1024 cleanly to crisp 1088x1920 (mult of 16)
        by_type = {n["class_type"]: n for n in submitted[0].values()}
        assert by_type["MiniMaxH3ImageConditioning"]["inputs"]["width"] == 1088
        assert by_type["MiniMaxH3ImageConditioning"]["inputs"]["height"] == 1920

        # Simulate saved keyframe candidate + approved keyframe and verify scan + approve
        kf_cand = tmp_path / "03_previz" / "_keyframes" / "SH01_C01" / "SH01_C01_0001.png"
        kf_cand.parent.mkdir(parents=True, exist_ok=True)
        kf_cand.write_bytes(b"\x89PNG\r\n\x1a\nKF1")

        approve_resp = app.handle_approve_clip_keyframe(
            {
                "project_root": str(tmp_path),
                "clip_id": "SH01_C01",
                "candidate_rel_path": "03_previz/_keyframes/SH01_C01/SH01_C01_0001.png",
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert approve_resp.status == 200
        assert (tmp_path / "03_previz" / "_keyframes" / "SH01_C01.png").read_bytes() == b"\x89PNG\r\n\x1a\nKF1"

        scan = scan_project_media(tmp_path)
        assert scan["clips"]["SH01_C01"]["keyframe"] == "03_previz/_keyframes/SH01_C01.png"
        assert scan["clips"]["SH01_C01"]["keyframe_candidates"] == [
            "03_previz/_keyframes/SH01_C01/SH01_C01_0001.png"
        ]

    def test_generate_and_list_concepts_supports_zimage_turbo_and_minimax_h3_with_sidecar_meta(
        self, tmp_path: Path
    ) -> None:
        from director_json_parser.bridge_routes import DirectorBridgeApp

        submitted: list[dict] = []
        app = DirectorBridgeApp(submit_prompt=lambda g: (submitted.append(g), f"cp-{len(submitted)}")[1])

        # 1. Default fast engine: z_image_turbo
        resp1 = app.handle_generate_concept(
            {
                "concept_root": str(tmp_path),
                "concept_id": "concept_001",
                "engine": "z_image_turbo",
                "prompt": "Layered Chinese paper-cut mountain sunrise, dramatic golden light",
                "prompt_zh": "中式多层剪纸山峦日出，戏剧化暖金晨光",
                "negative_prompt": "watermark, blurry text",
                "negative_prompt_zh": "水印，模糊文字",
                "width": 1536,
                "height": 864,
                "seed": 42,
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert resp1.status == 200
        d1 = json.loads(resp1.body.decode("utf-8"))
        assert d1["prompt_id"] == "cp-1"
        assert d1["expected_output_rel_path"] == "01_assets/concept_001.png"
        by_type1 = {n["class_type"]: n for n in submitted[0].values()}
        assert by_type1["UNETLoader"]["inputs"]["unet_name"] == "z_image_turbo_bf16.safetensors"
        assert by_type1["CLIPLoader"]["inputs"]["type"] == "lumina2"
        assert by_type1["ModelSamplingAuraFlow"]["inputs"]["shift"] == 3.0
        assert by_type1["KSampler"]["inputs"]["steps"] == 8
        assert by_type1["KSampler"]["inputs"]["sampler_name"] == "res_multistep"
        assert by_type1["VAELoader"]["inputs"]["vae_name"] == "ae.safetensors"
        assert "Strictly avoid: watermark, blurry text" in by_type1["CLIPTextEncode"]["inputs"]["text"]

        # Verify sidecar metadata was saved including negative prompts
        meta_file = tmp_path / "01_assets" / "concept_001.meta.json"
        assert meta_file.is_file()
        meta_data = json.loads(meta_file.read_text(encoding="utf-8"))
        assert meta_data["engine"] == "z_image_turbo"
        assert meta_data["seed"] == 42
        assert "中式多层剪纸" in meta_data["prompt_zh"]
        assert meta_data["negative_prompt"] == "watermark, blurry text"
        assert meta_data["negative_prompt_zh"] == "水印，模糊文字"

        # Simulate rendered PNG on disk and test list_concepts
        png_file = tmp_path / "01_assets" / "concept_001.png"
        png_file.write_bytes(b"\x89PNG\r\n\x1a\nCONCEPT1")

        # 2. High-detail / multi-ref engine: minimax_h3 referencing concept_001
        resp2 = app.handle_generate_concept(
            {
                "concept_root": str(tmp_path),
                "concept_id": "concept_002",
                "engine": "minimax_h3",
                "prompt": "Refine concept with intricate gold-leaf filigree",
                "prompt_zh": "精修加入金箔镂空细节",
                "width": 1920,
                "height": 1088,
                "seed": 99,
                "ref_rel_paths": ["01_assets/concept_001.png"],
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert resp2.status == 200
        by_type2 = {n["class_type"]: n for n in submitted[1].values()}
        assert by_type2["UNETLoader"]["inputs"]["unet_name"] == "minimax_h3_image_pruned_int8_convrot.safetensors"
        assert "images.image_1" in by_type2["MiniMaxH3ImageConditioning"]["inputs"]

        # 3. list_concepts returns saved PNG + sidecar metadata
        list_resp = app.handle_list_concepts(
            {"concept_root": str(tmp_path)},
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert list_resp.status == 200
        listed = json.loads(list_resp.body.decode("utf-8"))
        assert len(listed["items"]) == 1
        assert listed["items"][0]["concept_id"] == "concept_001"
        assert listed["items"][0]["engine"] == "z_image_turbo"
        assert listed["items"][0]["rel_path"] == "01_assets/concept_001.png"

    def test_import_concept_to_asset_copies_image_atomically_and_blocks_traversal(
        self, tmp_path: Path
    ) -> None:
        from director_json_parser.bridge_routes import DirectorBridgeApp, scan_project_media

        concept_root = tmp_path / "concepts"
        project_root = tmp_path / "director_proj"
        (concept_root / "01_assets").mkdir(parents=True)
        src_img = concept_root / "01_assets" / "concept_zt_001.png"
        src_img.write_bytes(b"\x89PNG\r\n\x1a\nHERO_CONCEPT_IMG")

        app = DirectorBridgeApp()

        # 1. Valid import copies PNG into project_root/01_assets/<asset_id>.png
        resp = app.handle_import_concept_to_asset(
            {
                "concept_root": str(concept_root),
                "concept_rel_path": "01_assets/concept_zt_001.png",
                "project_root": str(project_root),
                "asset_id": "char_elf_maiden",
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert resp.status == 200
        data = json.loads(resp.body.decode("utf-8"))
        assert data["ok"] is True
        assert data["asset_id"] == "char_elf_maiden"
        assert data["approved_rel_path"] == "01_assets/char_elf_maiden.png"

        approved_file = project_root / "01_assets" / "char_elf_maiden.png"
        assert approved_file.is_file()
        assert approved_file.read_bytes() == b"\x89PNG\r\n\x1a\nHERO_CONCEPT_IMG"

        scan = scan_project_media(project_root)
        assert scan["assets"]["char_elf_maiden"]["approved"] == "01_assets/char_elf_maiden.png"
        assert len(scan["assets"]["char_elf_maiden"]["candidates"]) >= 1

        # 2. Traversal attack in concept_rel_path must be rejected
        bad_resp = app.handle_import_concept_to_asset(
            {
                "concept_root": str(concept_root),
                "concept_rel_path": "../secret.png",
                "project_root": str(project_root),
                "asset_id": "char_bad",
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert bad_resp.status == 400

    def test_flux2_dev_concept_graph_and_wan22_i2v_clip_graph(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import DirectorBridgeApp

        submitted: list[dict] = []
        app = DirectorBridgeApp(submit_prompt=lambda g: (submitted.append(g), f"fx-{len(submitted)}")[1])

        (tmp_path / "01_assets").mkdir(parents=True)
        (tmp_path / "01_assets" / "ref1.png").write_bytes(b"\x89PNG\r\n\x1a\nREF1")

        # 1. FLUX.2 [dev] concept with reference image
        r1 = app.handle_generate_concept(
            {
                "concept_root": str(tmp_path),
                "concept_id": "concept_fx2_01",
                "engine": "flux2_dev",
                "prompt": "A wide cinematic shot of a vermilion paper-cut pavilion #C83E2B at dawn",
                "prompt_zh": "黎明时分的朱红剪纸亭台广角电影镜头",
                "width": 1536,
                "height": 864,
                "seed": 77,
                "ref_rel_paths": ["01_assets/ref1.png"],
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert r1.status == 200
        g1 = {n["class_type"]: n for n in submitted[0].values()}
        assert g1["UNETLoader"]["inputs"]["unet_name"] == "flux2_dev_fp8mixed.safetensors"
        assert g1["CLIPLoader"]["inputs"]["clip_name"] == "mistral_3_small_flux2_fp8.safetensors"
        assert g1["CLIPLoader"]["inputs"]["type"] == "flux2"
        assert g1["VAELoader"]["inputs"]["vae_name"] == "flux2-vae.safetensors"
        assert g1["EmptyFlux2LatentImage"]["inputs"]["width"] == 1536
        assert g1["Flux2Scheduler"]["inputs"]["steps"] == 28
        assert g1["FluxGuidance"]["inputs"]["guidance"] == 3.5
        assert "ReferenceLatent" in g1

        # 2. Wan 2.2 I2V 14B MoE clip via generate_clip(video_engine="wan22_i2v")
        r2 = app.handle_generate_clip(
            {
                "project_root": str(tmp_path),
                "clip_id": "SH010_C01",
                "prompt": "Slow cinematic dolly-in through mist toward the vermilion pavilion.",
                "width": 832,
                "height": 480,
                "frames": 81,
                "seed": 88,
                "ref_rel_paths": ["01_assets/ref1.png"],
                "render_stage": "final",
                "video_engine": "wan22_i2v",
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert r2.status == 200
        g2_types = [n["class_type"] for n in submitted[1].values()]
        assert "WanImageToVideo" in g2_types
        assert g2_types.count("KSamplerAdvanced") == 2
        unet_names = [n["inputs"]["unet_name"] for n in submitted[1].values() if n["class_type"] == "UNETLoader"]
        assert "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors" in unet_names
        assert "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors" in unet_names

    def test_concept_tool_supports_qwen_edit_rgba_split_and_birefnet_rmbg(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import DirectorBridgeApp

        submitted: list[dict] = []
        app = DirectorBridgeApp(submit_prompt=lambda g: (submitted.append(g), f"tool-{len(submitted)}")[1])

        (tmp_path / "01_assets").mkdir(parents=True)
        (tmp_path / "01_assets" / "src_01.png").write_bytes(b"\x89PNG\r\n\x1a\nSRC1")

        # 1. Qwen-Edit (4-step Lightning)
        r_edit = app.handle_concept_tool(
            {
                "concept_root": str(tmp_path),
                "source_rel_path": "01_assets/src_01.png",
                "output_id": "src_01_edit",
                "tool": "qwen_edit",
                "prompt": "Replace the sword with a golden folding fan. Keep everything else unchanged.",
                "prompt_zh": "把武器换成金箔折扇，其余画面保持不变",
                "seed": 11,
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert r_edit.status == 200
        g_edit = {n["class_type"]: n for n in submitted[0].values()}
        assert g_edit["UNETLoader"]["inputs"]["unet_name"] == "qwen_image_edit_2511_int8_convrot.safetensors"
        assert g_edit["LoraLoaderModelOnly"]["inputs"]["lora_name"] == "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
        assert g_edit["KSampler"]["inputs"]["steps"] == 4
        assert "TextEncodeQwenImageEditPlus" in g_edit
        assert (tmp_path / "01_assets" / "src_01_edit.meta.json").is_file()

        # 2. RGBA Layer Split (4 layers)
        r_layers = app.handle_concept_tool(
            {
                "concept_root": str(tmp_path),
                "source_rel_path": "01_assets/src_01.png",
                "output_id": "src_01_layer",
                "tool": "split_layers",
                "layers": 4,
                "seed": 22,
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert r_layers.status == 200
        g_layers_types = [n["class_type"] for n in submitted[1].values()]
        assert "EmptyQwenImageLayeredLatentImage" in g_layers_types
        assert g_layers_types.count("DirectorAssetSaver") == 4
        assert (tmp_path / "01_assets" / "src_01_layer_L1.meta.json").is_file()
        assert (tmp_path / "01_assets" / "src_01_layer_L4.meta.json").is_file()

        # 3. BiRefNet RMBG (transparent cutout)
        r_rmbg = app.handle_concept_tool(
            {
                "concept_root": str(tmp_path),
                "source_rel_path": "01_assets/src_01.png",
                "output_id": "src_01_rmbg",
                "tool": "remove_bg",
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert r_rmbg.status == 200
        g_rmbg = {n["class_type"]: n for n in submitted[2].values()}
        assert g_rmbg["BiRefNetRMBG"]["inputs"]["background"] == "Alpha"
        assert g_rmbg["BiRefNetRMBG"]["inputs"]["model"] == "BiRefNet-general"
        assert (tmp_path / "01_assets" / "src_01_rmbg.meta.json").is_file()

    def test_generate_clip_keyframe_supports_flux2_dev_engine(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import DirectorBridgeApp

        ref1 = tmp_path / "01_assets" / "hero.png"
        ref2 = tmp_path / "01_assets" / "scene.png"
        ref1.parent.mkdir(parents=True, exist_ok=True)
        ref1.write_bytes(b"\x89PNG\r\n\x1a\nHERO")
        ref2.write_bytes(b"\x89PNG\r\n\x1a\nSCENE")

        submitted: list[dict] = []
        app = DirectorBridgeApp(submit_prompt=lambda g: (submitted.append(g), f"fxkf-{len(submitted)}")[1])

        resp = app.handle_generate_clip_keyframe(
            {
                "project_root": str(tmp_path),
                "clip_id": "SH01_C02",
                "engine": "flux2_dev",
                "prompt": "Paper-cut sparrow perched on vermilion eaves at golden hour",
                "width": 570,
                "height": 1000,
                "seed": 88,
                "ref_rel_paths": ["01_assets/hero.png", "01_assets/scene.png"],
                "auto_approve": True,
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert resp.status == 200
        data = json.loads(resp.body.decode("utf-8"))
        assert data["engine"] == "flux2_dev"
        assert data["expected_output_rel_path"] == "03_previz/_keyframes/SH01_C02.png"

        graph = submitted[0]
        by_type = {n["class_type"]: n for n in graph.values()}
        assert by_type["UNETLoader"]["inputs"]["unet_name"] == "flux2_dev_fp8mixed.safetensors"
        assert by_type["CLIPLoader"]["inputs"]["clip_name"] == "mistral_3_small_flux2_fp8.safetensors"
        assert by_type["CLIPLoader"]["inputs"]["type"] == "flux2"
        assert by_type["VAELoader"]["inputs"]["vae_name"] == "flux2-vae.safetensors"
        assert by_type["EmptyFlux2LatentImage"]["inputs"]["width"] % 16 == 0
        assert by_type["EmptyFlux2LatentImage"]["inputs"]["height"] % 16 == 0
        assert [n["class_type"] for n in graph.values()].count("ReferenceLatent") == 2
        assert by_type["DirectorAssetSaver"]["inputs"]["output_rel_path"] == "03_previz/_keyframes/SH01_C02.png"

    def test_edit_clip_keyframe_backs_up_history_and_submits_qwen_edit(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import DirectorBridgeApp

        submitted: list[dict] = []
        app = DirectorBridgeApp(submit_prompt=lambda g: (submitted.append(g), f"edkf-{len(submitted)}")[1])

        # Missing keyframe -> 400
        r_missing = app.handle_edit_clip_keyframe(
            {
                "project_root": str(tmp_path),
                "clip_id": "SH01_C02",
                "prompt": "Add gold leaf feather. Keep everything else unchanged.",
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert r_missing.status == 400

        # Existing keyframe -> backed up to _history and submits 4-step Qwen-Edit
        kf = tmp_path / "03_previz" / "_keyframes" / "SH01_C02.png"
        kf.parent.mkdir(parents=True, exist_ok=True)
        kf.write_bytes(b"\x89PNG\r\n\x1a\nORIGINAL_KF")

        r_ok = app.handle_edit_clip_keyframe(
            {
                "project_root": str(tmp_path),
                "clip_id": "SH01_C02",
                "prompt": "Replace the dull feather with a glowing gold-foil feather. Keep everything else unchanged.",
                "seed": 33,
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert r_ok.status == 200
        data = json.loads(r_ok.body.decode("utf-8"))
        assert data["expected_output_rel_path"] == "03_previz/_keyframes/SH01_C02.png"

        history_files = list((tmp_path / "03_previz" / "_keyframes" / "_history").glob("SH01_C02_*.png"))
        assert len(history_files) == 1
        assert history_files[0].read_bytes() == b"\x89PNG\r\n\x1a\nORIGINAL_KF"

        by_type = {n["class_type"]: n for n in submitted[0].values()}
        assert by_type["UNETLoader"]["inputs"]["unet_name"] == "qwen_image_edit_2511_int8_convrot.safetensors"
        assert by_type["KSampler"]["inputs"]["steps"] == 4
        assert by_type["DirectorAssetSaver"]["inputs"]["output_rel_path"] == "03_previz/_keyframes/SH01_C02.png"

    def test_extract_last_frame_validates_paths_and_writes_keyframe(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import (
            DirectorBridgeApp,
            extract_video_last_frame_to_keyframe,
        )

        app = DirectorBridgeApp()

        # Path traversal -> 400
        r_bad = app.handle_extract_last_frame(
            {
                "project_root": str(tmp_path),
                "source_video_rel_path": "../outside.mp4",
                "target_clip_id": "SH01_C03",
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert r_bad.status == 400

        # Missing source MP4 -> 400
        r_missing = app.handle_extract_last_frame(
            {
                "project_root": str(tmp_path),
                "source_video_rel_path": "03_previz/SH01_C02.mp4",
                "target_clip_id": "SH01_C03",
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert r_missing.status == 400

        # Valid MP4 with mocked ffmpeg runner -> writes keyframe PNG cleanly
        src_mp4 = tmp_path / "03_previz" / "SH01_C02.mp4"
        src_mp4.parent.mkdir(parents=True, exist_ok=True)
        src_mp4.write_bytes(b"FAKE_MP4_DATA")

        def fake_ffmpeg(src: Path, dst: Path) -> None:
            assert src == src_mp4
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"\x89PNG\r\n\x1a\nLAST_FRAME")

        res = extract_video_last_frame_to_keyframe(
            project_root=tmp_path,
            source_video_rel_path="03_previz/SH01_C02.mp4",
            target_clip_id="SH01_C03",
            ffmpeg_runner=fake_ffmpeg,
        )
        assert res["keyframe_rel_path"] == "03_previz/_keyframes/SH01_C03.png"
        assert (tmp_path / "03_previz" / "_keyframes" / "SH01_C03.png").read_bytes() == b"\x89PNG\r\n\x1a\nLAST_FRAME"









