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
            render_stage="final",
        )

        by_type = {node["class_type"]: node for node in graph.values()}
        assert by_type["CLIPLoader"]["inputs"]["type"] == "minimax"
        assert by_type["MiniMaxH3PDDAccApply"]["inputs"]["nfe"] == "8"
        assert isinstance(by_type["MiniMaxH3PDDAccApply"]["inputs"]["nfe"], str)
        assert "ref_images.ref_image_1" in by_type["MiniMaxH3ReferenceToVideo"]["inputs"]
        assert by_type["DirectorVideoArchive"]["inputs"]["output_rel_path"] == "04_final_shots/SH01_C01.mp4"
