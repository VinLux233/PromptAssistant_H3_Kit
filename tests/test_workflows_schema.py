from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS_DIR = REPO_ROOT / "workflows"

EXPECTED_WORKFLOWS = [
    (
        "01_asset_gen.json",
        {
            "DirectorManifestBrowser",
            "DirectorAssetPicker",
            "UNETLoader",
            "CLIPLoader",
            "VAELoader",
            "MiniMaxH3ImageConditioning",
            "ConditioningZeroOut",
            "KSampler",
            "VAEDecode",
            "DirectorAssetSaver",
        },
        None,
    ),
    (
        "01b_asset_gen_zimage_fast.json",
        {
            "DirectorManifestBrowser",
            "DirectorAssetPicker",
            "UNETLoader",
            "ModelSamplingAuraFlow",
            "CLIPLoader",
            "VAELoader",
            "CLIPTextEncode",
            "ConditioningZeroOut",
            "EmptySD3LatentImage",
            "RepeatLatentBatch",
            "KSampler",
            "VAEDecode",
            "DirectorAssetSaver",
        },
        None,
    ),
    (
        "02_h3_fl2va.json",
        {
            "DirectorManifestBrowser",
            "DirectorShotPicker",
            "UNETLoader",
            "CLIPLoader",
            "VAELoader",
            "MiniMaxH3SigmaShift",
            "MiniMaxH3PDDAccApply",
            "MiniMaxH3ImageToVideo",
            "ImageScale",
            "SamplerCustomAdvanced",
            "VAEDecode",
            "VAEDecodeAudio",
            "VHS_VideoCombine",
            "DirectorVideoArchive",
        },
        "FL2VA",
    ),
    (
        "03_h3_ref2va.json",
        {
            "DirectorManifestBrowser",
            "DirectorShotPicker",
            "UNETLoader",
            "CLIPLoader",
            "VAELoader",
            "MiniMaxH3SigmaShift",
            "MiniMaxH3PDDAccApply",
            "MiniMaxH3ReferenceToVideo",
            "DirectorLoadRefImage",
            "LoadAudio",
            "SamplerCustomAdvanced",
            "VAEDecode",
            "VAEDecodeAudio",
            "VHS_VideoCombine",
            "DirectorVideoArchive",
            "DirectorRoughCutPreview",
        },
        "ALL",
    ),
    (
        "04_rough_cut.json",
        {
            "DirectorManifestBrowser",
            "DirectorRoughCutPreview",
        },
        None,
    ),
]

_DRIVE_PATH_PATTERN = re.compile(r"[A-Za-z]:[/\\]")
_TRAVERSAL_PATTERN = re.compile(r"(?:^|[/\\])\.\.(?:[/\\]|$)")


@pytest.mark.parametrize("filename,expected_types,expected_track", EXPECTED_WORKFLOWS)
def test_atomic_workflow_json_valid_and_clean(
    filename: str,
    expected_types: set[str],
    expected_track: str | None,
) -> None:
    wf_path = WORKFLOWS_DIR / filename
    assert wf_path.is_file(), f"Missing workflow file: {filename}"

    raw_text = wf_path.read_text(encoding="utf-8")
    assert not _DRIVE_PATH_PATTERN.search(raw_text), f"Hardcoded drive path found in {filename}"
    assert not _TRAVERSAL_PATTERN.search(raw_text), f"Path traversal '..' found in {filename}"

    data = json.loads(raw_text)
    assert isinstance(data, dict)
    min_nodes = 3 if filename == "04_rough_cut.json" else 10
    min_links = 1 if filename == "04_rough_cut.json" else 10
    assert isinstance(data.get("nodes"), list) and len(data["nodes"]) >= min_nodes
    assert isinstance(data.get("links"), list) and len(data["links"]) >= min_links
    assert "version" in data

    nodes_by_id = {node["id"]: node for node in data["nodes"]}
    assert data["last_node_id"] >= max(nodes_by_id.keys())
    assert data["last_link_id"] >= max(link[0] for link in data["links"])

    # Verify clean non-overlapping layout, organized groups, and highlighted editable nodes
    expected_groups = 2 if filename == "04_rough_cut.json" else 5
    assert isinstance(data.get("groups"), list) and len(data["groups"]) == expected_groups
    nodes_list = data["nodes"]
    for i, a in enumerate(nodes_list):
        ax1, ay1 = a["pos"]
        aw, ah = a["size"]
        ax2, ay2 = ax1 + aw, ay1 + ah
        for b in nodes_list[i + 1 :]:
            bx1, by1 = b["pos"]
            bw, bh = b["size"]
            bx2, by2 = bx1 + bw, by1 + bh
            overlaps = ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1
            assert not overlaps, f"Nodes {a['id']} and {b['id']} overlap in {filename}"

    assert any(n.get("color") == "#232" and n.get("bgcolor") == "#353" for n in nodes_list)
    if filename != "04_rough_cut.json":
        assert any(n.get("color") == "#322" and n.get("bgcolor") == "#533" for n in nodes_list)
    assert any(n.get("type") == "Note" and n.get("bgcolor") == "#000" for n in nodes_list)

    node_types = {node["type"] for node in data["nodes"]}
    assert expected_types.issubset(node_types), f"Missing node types: {expected_types - node_types}"

    link_ids_seen: set[int] = set()
    for link in data["links"]:
        # ComfyUI link tuple: [link_id, origin_id, origin_slot, target_id, target_slot, type]
        assert len(link) == 6
        link_id, origin_id, origin_slot, target_id, target_slot, _link_type = link
        assert link_id not in link_ids_seen, f"Duplicate link id {link_id} in {filename}"
        link_ids_seen.add(link_id)
        assert origin_id in nodes_by_id
        assert target_id in nodes_by_id
        assert origin_slot < len(nodes_by_id[origin_id].get("outputs", []))
        assert target_slot < len(nodes_by_id[target_id].get("inputs", []))

    if filename == "01_asset_gen.json":
        clip_nodes = [n for n in nodes_list if n["type"] == "CLIPLoader"]
        assert len(clip_nodes) == 1
        assert clip_nodes[0]["widgets_values"][0] == "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
        assert clip_nodes[0]["widgets_values"][1] == "minimax"
        ksampler_nodes = [n for n in nodes_list if n["type"] == "KSampler"]
        assert len(ksampler_nodes) == 1
        # [seed, control_after_generate, steps, cfg, sampler_name, scheduler, denoise]
        assert ksampler_nodes[0]["widgets_values"][1] == "randomize"
        assert ksampler_nodes[0]["widgets_values"][2] == 6
        assert ksampler_nodes[0]["widgets_values"][3] == 1
        assert ksampler_nodes[0]["widgets_values"][4] == "euler"
        assert ksampler_nodes[0]["widgets_values"][5] == "simple"
        # MiniMax H3 strictly supports batch_size == 1; forbid RepeatLatentBatch
        assert "RepeatLatentBatch" not in node_types

    if filename == "03_h3_ref2va.json":
        arch_ids = {n["id"] for n in nodes_list if n["type"] == "DirectorVideoArchive"}
        rough_ids = {n["id"] for n in nodes_list if n["type"] == "DirectorRoughCutPreview"}
        assert any(link[1] in arch_ids and link[3] in rough_ids for link in data["links"])
        shot_nodes = [n for n in nodes_list if n["type"] == "DirectorShotPicker"]
        assert "ALL_SEQUENTIAL" in shot_nodes[0].get("widgets_values", [])

    if expected_track is not None:
        shot_nodes = [n for n in data["nodes"] if n["type"] == "DirectorShotPicker"]
        assert len(shot_nodes) == 1
        widgets = shot_nodes[0].get("widgets_values", [])
        assert expected_track in widgets
        assert "previz" in widgets
