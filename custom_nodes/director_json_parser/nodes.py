from __future__ import annotations

import json
import re
import shutil
import struct
import subprocess
import zlib
from pathlib import Path
from typing import Any

try:
    from .manifest_core import (
        apply_prompt_edits,
        collect_ordered_clip_videos,
        ensure_project_dirs,
        list_clips_by_track,
        list_image_assets,
        load_manifest,
        resolve_safe_rel_path,
        update_manifest_prompt,
        validate_manifest,
    )
    from .prompt_translator import contains_cjk, maybe_translate_prompt_to_en
except ImportError:  # pragma: no cover
    from manifest_core import (
        apply_prompt_edits,
        collect_ordered_clip_videos,
        ensure_project_dirs,
        list_clips_by_track,
        list_image_assets,
        load_manifest,
        resolve_safe_rel_path,
        update_manifest_prompt,
        validate_manifest,
    )
    from prompt_translator import contains_cjk, maybe_translate_prompt_to_en

CATEGORY = "DirectorJSON"


class _NodeUIResult(dict):
    """ComfyUI {'ui': ..., 'result': ...} dict that also supports tuple indexing and unpacking."""

    def __init__(self, ui: dict[str, Any], result: tuple[Any, ...]) -> None:
        super().__init__(ui=ui, result=result)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, slice)):
            return super().__getitem__("result")[key]
        return super().__getitem__(key)

    def __iter__(self):
        return iter(super().__getitem__("result"))

    def __len__(self) -> int:
        return len(super().__getitem__("result"))


def _parse_manifest_json(manifest_json: str) -> dict[str, Any]:
    data = json.loads(manifest_json)
    if not isinstance(data, dict):
        raise ValueError("manifest_json must decode to a JSON object")
    return data


def _extract_raw_id(target_id: str) -> str:
    cleaned = (target_id or "").strip()
    if not cleaned:
        return ""
    cleaned = re.sub(r"^\[\d+/\d+\]\s*", "", cleaned)
    if " | " in cleaned:
        return cleaned.split(" | ", 1)[0].strip()
    if " [" in cleaned:
        return cleaned.split(" [", 1)[0].strip()
    return cleaned


def _select_item(
    items: list[dict[str, Any]],
    id_key: str,
    target_id: str,
    index: int,
    item_label: str,
) -> dict[str, Any]:
    cleaned_id = _extract_raw_id(target_id)
    if cleaned_id:
        for item in items:
            if item.get(id_key) == cleaned_id:
                return item
        raise ValueError(f"{item_label} with {id_key}={cleaned_id!r} not found")

    if not items:
        raise ValueError(f"No {item_label} entries available in manifest")
    if index < 0 or index >= len(items):
        raise ValueError(
            f"{item_label} index {index} out of range (available: 0..{len(items) - 1})"
        )
    return items[index]


def _build_asset_choices(manifest: dict[str, Any]) -> list[str]:
    choices = [""]
    for asset in list_image_assets(manifest):
        aid = str(asset.get("asset_id", ""))
        atype = str(asset.get("type", ""))
        name = str(asset.get("name") or "").strip()
        label = f"{aid} | {name} [{atype}]" if name else f"{aid} [{atype}]"
        choices.append(label)
    return choices


def _format_clip_choice(index_1based: int, total: int, clip: dict[str, Any]) -> str:
    cid = str(clip.get("clip_id", ""))
    track = str(clip.get("track", ""))
    w = clip.get("width", "")
    h = clip.get("height", "")
    frames = clip.get("frames", "")
    return f"[{index_1based}/{total}] {cid} | {track} ({w}x{h}@{frames}f)"


def _build_clip_choices(manifest: dict[str, Any]) -> tuple[list[str], dict[str, list[str]]]:
    clips = manifest.get("clips", [])
    total = len(clips)
    all_choices = [""] + [_format_clip_choice(i, total, clip) for i, clip in enumerate(clips, 1)]

    by_track: dict[str, list[str]] = {"ALL": list(all_choices)}
    for track in ("FL2VA", "Ref2VA"):
        t_clips = [c for c in clips if c.get("track") == track]
        t_total = len(t_clips)
        by_track[track] = [""] + [
            _format_clip_choice(i, t_total, clip) for i, clip in enumerate(t_clips, 1)
        ]
    return all_choices, by_track


def _build_prompt_maps(
    manifest: dict[str, Any],
) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str]]:
    asset_prompts = {
        str(asset["asset_id"]): str(asset.get("prompt", ""))
        for asset in list_image_assets(manifest)
        if "asset_id" in asset
    }
    asset_prompts_zh = {
        str(asset["asset_id"]): str(asset.get("prompt_zh") or "")
        for asset in list_image_assets(manifest)
        if "asset_id" in asset
    }
    clip_prompts = {
        str(clip["clip_id"]): str(clip.get("prompt", ""))
        for clip in manifest.get("clips", [])
        if isinstance(clip, dict) and "clip_id" in clip
    }
    clip_prompts_zh = {
        str(clip["clip_id"]): str(clip.get("prompt_zh") or "")
        for clip in manifest.get("clips", [])
        if isinstance(clip, dict) and "clip_id" in clip
    }
    return asset_prompts, clip_prompts, asset_prompts_zh, clip_prompts_zh


def _select_effective_base_prompt(
    base_prompt: str,
    base_prompt_zh: str,
    *,
    prompt_source: str = "en_first",
    zh_to_en_mode: str = "off",
) -> str:
    en = base_prompt.strip()
    zh = base_prompt_zh.strip()
    if prompt_source == "zh_first":
        return base_prompt_zh if zh else base_prompt
    if zh_to_en_mode == "translate_via_llm" and zh:
        return base_prompt_zh
    return base_prompt if en else base_prompt_zh


def _build_summary_text(manifest: dict[str, Any]) -> str:
    assets = manifest.get("assets", [])
    clips = manifest.get("clips", [])
    image_count = len(list_image_assets(manifest))
    voice_count = sum(1 for a in assets if a.get("type") == "voice")
    fl2va_count = len(list_clips_by_track(manifest, "FL2VA"))
    ref2va_count = len(list_clips_by_track(manifest, "Ref2VA"))
    return (
        f"Project: {manifest.get('project_id', '')}\n"
        f"Genre: {manifest.get('genre_preset', '')} | Hardware: {manifest.get('hardware_tier', '')}\n"
        f"Assets: {len(assets)} total ({image_count} visual, {voice_count} voice)\n"
        f"Clips: {len(clips)} total (FL2VA: {fl2va_count}, Ref2VA: {ref2va_count})"
    )


class DirectorManifestBrowser:
    """Offline ComfyUI node that loads and validates a v1.1 project manifest."""

    CATEGORY = CATEGORY
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = (
        "manifest_json",
        "project_id",
        "genre_preset",
        "hardware_tier",
        "summary_text",
    )
    FUNCTION = "load_project_manifest"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "project_root": ("STRING", {"default": ""}),
                "manifest_rel_path": ("STRING", {"default": "project_manifest.json"}),
            },
            "optional": {
                "check_disk_files": ("BOOLEAN", {"default": True}),
                "auto_create_dirs": ("BOOLEAN", {"default": True}),
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        project_root: str,
        manifest_rel_path: str,
        check_disk_files: bool = True,
        auto_create_dirs: bool = True,
    ) -> str:
        try:
            manifest_path = resolve_safe_rel_path(project_root, manifest_rel_path)
            st = manifest_path.stat()
            return f"{manifest_path}:{st.st_mtime_ns}:{st.st_size}:{check_disk_files}:{auto_create_dirs}"
        except Exception:
            return "missing"

    def load_project_manifest(
        self,
        project_root: str,
        manifest_rel_path: str,
        check_disk_files: bool = True,
        auto_create_dirs: bool = True,
    ) -> dict[str, Any]:
        manifest_path = resolve_safe_rel_path(project_root, manifest_rel_path)
        manifest = load_manifest(manifest_path)
        if auto_create_dirs:
            ensure_project_dirs(project_root)
        errors = validate_manifest(
            manifest,
            project_root=project_root,
            check_disk_files=check_disk_files,
        )
        if errors:
            raise ValueError("Manifest validation failed:\n- " + "\n- ".join(errors))

        manifest_json = json.dumps(manifest, ensure_ascii=False)
        project_id = str(manifest["project_id"])
        genre_preset = str(manifest["genre_preset"])
        hardware_tier = str(manifest["hardware_tier"])
        summary_text = _build_summary_text(manifest)
        clip_choices, clip_choices_by_track = _build_clip_choices(manifest)
        asset_prompts, clip_prompts, asset_prompts_zh, clip_prompts_zh = _build_prompt_maps(manifest)
        return {
            "ui": {
                "summary": [summary_text],
                "asset_choices": _build_asset_choices(manifest),
                "clip_choices": clip_choices,
                "clip_choices_by_track": [clip_choices_by_track],
                "asset_prompts": [asset_prompts],
                "clip_prompts": [clip_prompts],
                "asset_prompts_zh": [asset_prompts_zh],
                "clip_prompts_zh": [clip_prompts_zh],
            },
            "result": (
                manifest_json,
                project_id,
                genre_preset,
                hardware_tier,
                summary_text,
            ),
        }


class DirectorAssetPicker:
    """Offline ComfyUI node that selects a non-voice visual asset by asset_id or index."""

    CATEGORY = CATEGORY
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING", "BOOLEAN")
    RETURN_NAMES = (
        "asset_id",
        "prompt",
        "output_rel_path",
        "candidate_prefix",
        "resolved_output_path",
        "exists_on_disk",
    )
    FUNCTION = "pick_asset"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "manifest_json": ("STRING", {"forceInput": True}),
                "project_root": ("STRING", {"default": ""}),
            },
            "optional": {
                "asset_id": ("STRING", {"default": ""}),
                "index": ("INT", {"default": 0, "min": 0, "step": 1}),
                "prompt_override": ("STRING", {"default": "", "multiline": True}),
                "prompt_append": ("STRING", {"default": "", "multiline": False}),
                "prompt_source": (["en_first", "zh_first"], {"default": "en_first"}),
                "zh_to_en_mode": (["off", "translate_via_llm"], {"default": "off"}),
                "save_override_to_manifest": ("BOOLEAN", {"default": False}),
                "manifest_rel_path": ("STRING", {"default": "project_manifest.json"}),
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        manifest_json: str,
        project_root: str,
        asset_id: str = "",
        index: int = 0,
        prompt_override: str = "",
        prompt_append: str = "",
        prompt_source: str = "en_first",
        zh_to_en_mode: str = "off",
        save_override_to_manifest: bool = False,
        manifest_rel_path: str = "project_manifest.json",
    ) -> Any:
        if zh_to_en_mode == "translate_via_llm" or save_override_to_manifest:
            return float("nan")
        return (
            manifest_json,
            project_root,
            asset_id,
            index,
            prompt_override,
            prompt_append,
            prompt_source,
            zh_to_en_mode,
            manifest_rel_path,
        )

    def pick_asset(
        self,
        manifest_json: str,
        project_root: str,
        asset_id: str = "",
        index: int = 0,
        prompt_override: str = "",
        prompt_append: str = "",
        prompt_source: str = "en_first",
        zh_to_en_mode: str = "off",
        save_override_to_manifest: bool = False,
        manifest_rel_path: str = "project_manifest.json",
    ) -> _NodeUIResult:
        manifest = _parse_manifest_json(manifest_json)
        root = project_root if project_root.strip() else None
        image_assets = list_image_assets(manifest, project_root=root)
        asset = _select_item(image_assets, "asset_id", asset_id, index, "Image asset")
        base_prompt = str(asset.get("prompt", ""))
        base_prompt_zh = str(asset.get("prompt_zh") or "")
        effective_base = _select_effective_base_prompt(
            base_prompt,
            base_prompt_zh,
            prompt_source=prompt_source,
            zh_to_en_mode=zh_to_en_mode,
        )
        edited_prompt = apply_prompt_edits(
            effective_base,
            prompt_override=prompt_override,
            prompt_append=prompt_append,
        )
        translated = maybe_translate_prompt_to_en(
            edited_prompt,
            mode=zh_to_en_mode,
            prompt_kind="asset",
        )
        final_prompt = translated.text
        sync_notices: list[str] = []
        if save_override_to_manifest and root is not None:
            if contains_cjk(final_prompt):
                if final_prompt != base_prompt_zh:
                    update_manifest_prompt(
                        root,
                        manifest_rel_path,
                        "asset",
                        str(asset["asset_id"]),
                        final_prompt,
                        field="prompt_zh",
                    )
                    base_prompt_zh = final_prompt
                    if base_prompt.strip():
                        sync_notices.append(
                            "已保存中文 prompt_zh（原英文 prompt 已保留）；清空覆盖框后如需生效请切 prompt_source='zh_first' 或开启 translate_via_llm"
                        )
            elif final_prompt != base_prompt:
                update_manifest_prompt(
                    root,
                    manifest_rel_path,
                    "asset",
                    str(asset["asset_id"]),
                    final_prompt,
                    field="prompt",
                )
        ui_payload: dict[str, Any] = {
            "base_prompt": [base_prompt],
            "base_prompt_zh": [base_prompt_zh],
            "final_prompt": [final_prompt],
        }
        if translated.warnings:
            ui_payload["translation_warnings"] = translated.warnings
        if sync_notices:
            ui_payload["sync_notice"] = sync_notices
        return _NodeUIResult(
            ui=ui_payload,
            result=(
                str(asset["asset_id"]),
                final_prompt,
                str(asset["output_rel_path"]),
                str(asset.get("candidate_prefix") or ""),
                str(asset.get("resolved_output_path", "")),
                bool(asset.get("exists_on_disk", False)),
            ),
        )


class DirectorShotPicker:
    """Offline ComfyUI node that selects a single-shot clip by track, stage, and id/index."""

    CATEGORY = CATEGORY
    RETURN_TYPES = (
        "STRING",
        "STRING",
        "INT",
        "INT",
        "INT",
        "STRING",
        "STRING",
        "INT",
        "BOOLEAN",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "INT",
        "STRING",
    )
    RETURN_NAMES = (
        "clip_id",
        "prompt",
        "width",
        "height",
        "frames",
        "accel_preset",
        "sampler",
        "steps",
        "residual_forecast",
        "output_rel_path",
        "resolved_output_path",
        "ref_asset_paths_json",
        "voice_ref_path",
        "first_frame_path",
        "last_frame_rel_path",
        "total_clips",
        "vhs_filename_prefix",
    )
    OUTPUT_IS_LIST = (True,) * len(RETURN_TYPES)
    FUNCTION = "pick_shot"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "manifest_json": ("STRING", {"forceInput": True}),
                "project_root": ("STRING", {"default": ""}),
                "track_filter": (["ALL", "Ref2VA", "FL2VA"],),
                "render_stage": (["previz", "final"],),
                "run_mode": (["ALL_SEQUENTIAL", "SINGLE_SHOT"],),
            },
            "optional": {
                "clip_id": ("STRING", {"default": ""}),
                "index": ("INT", {"default": 0, "min": 0, "step": 1}),
                "prompt_override": ("STRING", {"default": "", "multiline": True}),
                "prompt_append": ("STRING", {"default": "", "multiline": False}),
                "prompt_source": (["en_first", "zh_first"], {"default": "en_first"}),
                "zh_to_en_mode": (["off", "translate_via_llm"], {"default": "off"}),
                "save_override_to_manifest": ("BOOLEAN", {"default": False}),
                "manifest_rel_path": ("STRING", {"default": "project_manifest.json"}),
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        manifest_json: str,
        project_root: str,
        track_filter: str,
        render_stage: str,
        run_mode: str = "ALL_SEQUENTIAL",
        clip_id: str = "",
        index: int = 0,
        prompt_override: str = "",
        prompt_append: str = "",
        prompt_source: str = "en_first",
        zh_to_en_mode: str = "off",
        save_override_to_manifest: bool = False,
        manifest_rel_path: str = "project_manifest.json",
    ) -> Any:
        if zh_to_en_mode == "translate_via_llm" or save_override_to_manifest:
            return float("nan")
        return (
            manifest_json,
            project_root,
            track_filter,
            render_stage,
            run_mode,
            clip_id,
            index,
            prompt_override,
            prompt_append,
            prompt_source,
            zh_to_en_mode,
            manifest_rel_path,
        )

    def pick_shot(
        self,
        manifest_json: str,
        project_root: str,
        track_filter: str,
        render_stage: str,
        run_mode: str = "ALL_SEQUENTIAL",
        clip_id: str = "",
        index: int = 0,
        prompt_override: str = "",
        prompt_append: str = "",
        prompt_source: str = "en_first",
        zh_to_en_mode: str = "off",
        save_override_to_manifest: bool = False,
        manifest_rel_path: str = "project_manifest.json",
    ) -> _NodeUIResult:
        if not project_root or not project_root.strip():
            raise ValueError("project_root must be a non-empty path")

        manifest = _parse_manifest_json(manifest_json)
        clips = list_clips_by_track(
            manifest,
            track_filter,
            render_stage=render_stage,
            project_root=project_root,
        )

        if run_mode == "ALL_SEQUENTIAL":
            if not clips:
                raise ValueError(f"No {track_filter} clips available in manifest")
            selected_clips = clips
        elif run_mode == "SINGLE_SHOT":
            selected_clips = [_select_item(clips, "clip_id", clip_id, index, f"{track_filter} clip")]
        else:
            raise ValueError(f"run_mode must be 'ALL_SEQUENTIAL' or 'SINGLE_SHOT', got {run_mode!r}")

        is_multi_shot_batch = run_mode == "ALL_SEQUENTIAL" and len(selected_clips) > 1
        effective_override = "" if is_multi_shot_batch else prompt_override
        allow_save = bool(save_override_to_manifest) and not is_multi_shot_batch

        asset_index = {
            a["asset_id"]: a for a in manifest.get("assets", []) if isinstance(a, dict) and "asset_id" in a
        }

        total_clips = len(clips)
        columns: list[list[Any]] = [[] for _ in range(len(self.RETURN_TYPES))]
        base_prompts: list[str] = []
        base_prompts_zh: list[str] = []
        final_prompts: list[str] = []
        translation_warnings: list[str] = []
        sync_notices: list[str] = []

        for selected in selected_clips:
            referenced_ids = list(selected.get("ref_asset_ids", []))
            voice_ref_id = selected.get("voice_ref_asset_id")
            if voice_ref_id is not None:
                referenced_ids.append(voice_ref_id)

            scoped_assets = [asset_index[aid] for aid in dict.fromkeys(referenced_ids) if aid in asset_index]
            scoped_manifest = {
                "schema_version": manifest.get("schema_version"),
                "project_id": manifest.get("project_id"),
                "genre_preset": manifest.get("genre_preset"),
                "hardware_tier": manifest.get("hardware_tier"),
                "assets": scoped_assets,
                "clips": [selected],
            }
            errors = validate_manifest(scoped_manifest, project_root=project_root, check_disk_files=True)
            if errors:
                raise ValueError(
                    f"Clip {selected.get('clip_id')!r} blocked by manifest/disk validation:\n- "
                    + "\n- ".join(errors)
                )

            ref_paths = [
                str(resolve_safe_rel_path(project_root, asset_index[aid]["output_rel_path"]))
                for aid in selected.get("ref_asset_ids", [])
            ]
            voice_ref_path = (
                str(resolve_safe_rel_path(project_root, asset_index[voice_ref_id]["output_rel_path"]))
                if voice_ref_id is not None
                else ""
            )
            first_frame_rel = selected.get("first_frame_rel_path")
            first_frame_path = (
                str(resolve_safe_rel_path(project_root, first_frame_rel))
                if first_frame_rel
                else ""
            )
            # When running FL2VA clips through Ref2VA under track_filter='ALL', fall back to first_frame_path
            if not ref_paths and first_frame_path:
                ref_paths = [first_frame_path]

            last_frame_rel_path = str(selected.get("last_frame_rel_path") or "")
            base_prompt = str(selected["prompt"])
            base_prompt_zh = str(selected.get("prompt_zh") or "")
            effective_base = _select_effective_base_prompt(
                base_prompt,
                base_prompt_zh,
                prompt_source=prompt_source,
                zh_to_en_mode=zh_to_en_mode,
            )
            edited_prompt = apply_prompt_edits(
                effective_base,
                prompt_override=effective_override,
                prompt_append=prompt_append,
            )
            translated = maybe_translate_prompt_to_en(
                edited_prompt,
                mode=zh_to_en_mode,
                prompt_kind="shot_h3_ir",
            )
            final_prompt = translated.text
            if translated.warnings:
                translation_warnings.extend(translated.warnings)
            if allow_save:
                if contains_cjk(final_prompt):
                    if final_prompt != base_prompt_zh:
                        update_manifest_prompt(
                            project_root,
                            manifest_rel_path,
                            "clip",
                            str(selected["clip_id"]),
                            final_prompt,
                            field="prompt_zh",
                        )
                        base_prompt_zh = final_prompt
                        if base_prompt.strip():
                            sync_notices.append(
                                "已保存中文 prompt_zh（原英文 prompt 已保留）；清空覆盖框后如需生效请切 prompt_source='zh_first' 或开启 translate_via_llm"
                            )
                elif final_prompt != base_prompt:
                    update_manifest_prompt(
                        project_root,
                        manifest_rel_path,
                        "clip",
                        str(selected["clip_id"]),
                        final_prompt,
                        field="prompt",
                    )

            base_prompts.append(base_prompt)
            base_prompts_zh.append(base_prompt_zh)
            final_prompts.append(final_prompt)

            row = (
                str(selected["clip_id"]),
                final_prompt,
                int(selected["width"]),
                int(selected["height"]),
                int(selected["frames"]),
                str(selected["accel_preset"]),
                str(selected["sampler"]),
                int(selected["steps"]),
                bool(selected.get("residual_forecast", False)),
                str(selected["output_rel_path"]),
                str(selected["resolved_output_path"]),
                json.dumps(ref_paths, ensure_ascii=False),
                voice_ref_path,
                first_frame_path,
                last_frame_rel_path,
                total_clips,
                str(selected["vhs_filename_prefix"]),
            )
            for col_idx, val in enumerate(row):
                columns[col_idx].append(val)

        ui_payload: dict[str, Any] = {
            "base_prompt": base_prompts,
            "base_prompt_zh": base_prompts_zh,
            "final_prompt": final_prompts,
        }
        if translation_warnings:
            ui_payload["translation_warnings"] = translation_warnings
        if sync_notices:
            ui_payload["sync_notice"] = sync_notices
        return _NodeUIResult(
            ui=ui_payload,
            result=tuple(columns),
        )


def _to_uint8_rows(image_item: Any) -> tuple[int, int, list[bytes]]:
    """Convert a ComfyUI IMAGE tensor/ndarray/nested-list [H, W, C] into RGB uint8 scanlines."""
    if hasattr(image_item, "detach"):
        image_item = image_item.detach().cpu().numpy()
    if hasattr(image_item, "tolist"):
        data = image_item.tolist()
    else:
        data = image_item

    height = len(data)
    if height == 0:
        raise ValueError("Cannot save an empty image")
    width = len(data[0])
    if width == 0:
        raise ValueError("Cannot save an image with zero width")

    rows: list[bytes] = []
    for row in data:
        buf = bytearray(width * 3)
        for x, pixel in enumerate(row):
            r = pixel[0]
            g = pixel[1] if len(pixel) > 1 else r
            b = pixel[2] if len(pixel) > 2 else r
            if isinstance(r, float) or isinstance(g, float) or isinstance(b, float):
                ri = max(0, min(255, int(round(float(r) * 255.0))))
                gi = max(0, min(255, int(round(float(g) * 255.0))))
                bi = max(0, min(255, int(round(float(b) * 255.0))))
            else:
                ri = max(0, min(255, int(r)))
                gi = max(0, min(255, int(g)))
                bi = max(0, min(255, int(b)))
            offset = x * 3
            buf[offset] = ri
            buf[offset + 1] = gi
            buf[offset + 2] = bi
        rows.append(bytes(buf))
    return width, height, rows


def _write_png_stdlib(width: int, height: int, rows: list[bytes], dest: Path) -> None:
    def _chunk(chunk_type: bytes, chunk_data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
        return struct.pack(">I", len(chunk_data)) + chunk_type + chunk_data + struct.pack(">I", crc)

    raw = b"".join(b"\x00" + row for row in rows)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=6))
        + _chunk(b"IEND", b"")
    )
    dest.write_bytes(png_bytes)


def _save_image_as_png(image_item: Any, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        import numpy as np
        from PIL import Image

        arr = image_item.detach().cpu().numpy() if hasattr(image_item, "detach") else np.asarray(image_item)
        if arr.dtype.kind == "f":
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 4:
            Image.fromarray(arr, mode="RGBA").save(dest, format="PNG")
        else:
            if arr.ndim == 3 and arr.shape[2] > 3:
                arr = arr[:, :, :3]
            Image.fromarray(arr, mode="RGB").save(dest, format="PNG")
        return
    except ImportError:
        pass

    width, height, rows = _to_uint8_rows(image_item)
    _write_png_stdlib(width, height, rows, dest)


def _next_candidate_index(candidate_dir: Path, asset_id: str) -> int:
    pattern = re.compile(rf"^{re.escape(asset_id)}_(\d+)\.png$")
    max_idx = 0
    if candidate_dir.is_dir():
        for entry in candidate_dir.iterdir():
            if not entry.is_file():
                continue
            m = pattern.match(entry.name)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


class DirectorAssetSaver:
    """Output node that saves candidate PNGs per asset_id and optionally promotes to approved."""

    CATEGORY = CATEGORY
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("saved_paths_json", "approved_path")
    FUNCTION = "save_assets"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "images": ("IMAGE",),
                "project_root": ("STRING", {"default": ""}),
                "asset_id": ("STRING", {"default": ""}),
                "output_rel_path": ("STRING", {"default": ""}),
            },
            "optional": {
                "also_save_as_approved": ("BOOLEAN", {"default": False}),
            },
        }

    def save_assets(
        self,
        images: Any,
        project_root: str,
        asset_id: str,
        output_rel_path: str,
        also_save_as_approved: bool = False,
    ) -> dict[str, Any]:
        ensure_project_dirs(project_root, asset_ids=[asset_id])
        approved_target = resolve_safe_rel_path(project_root, output_rel_path)
        candidate_dir = resolve_safe_rel_path(project_root, f"01_assets/_candidates/{asset_id}")

        next_idx = _next_candidate_index(candidate_dir, asset_id)
        saved_paths: list[str] = []
        ui_images: list[dict[str, str]] = []

        temp_preview_dir: Path | None = None
        try:
            import folder_paths  # type: ignore

            temp_preview_dir = Path(folder_paths.get_temp_directory()) / "director_preview"
            temp_preview_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            temp_preview_dir = None

        for offset, img in enumerate(images):
            filename = f"{asset_id}_{next_idx + offset:04d}.png"
            dest = candidate_dir / filename
            _save_image_as_png(img, dest)
            saved_paths.append(str(dest))

            if temp_preview_dir is not None:
                preview_file = temp_preview_dir / filename
                shutil.copyfile(dest, preview_file)
                ui_images.append({
                    "filename": filename,
                    "subfolder": "director_preview",
                    "type": "temp",
                })

        approved_path = ""
        if also_save_as_approved and saved_paths:
            approved_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(saved_paths[0], approved_target)
            approved_path = str(approved_target)

        summary_lines = [f"Saved {len(saved_paths)} candidate(s) for {asset_id}:"]
        summary_lines.extend(saved_paths)
        if approved_path:
            summary_lines.append(f"Approved -> {approved_path}")

        return {
            "ui": {
                "images": ui_images,
                "text": ["\n".join(summary_lines)],
            },
            "result": (json.dumps(saved_paths, ensure_ascii=False), approved_path),
        }


def _make_empty_image_tensor(height: int = 64, width: int = 64) -> Any:
    try:
        import torch

        return torch.zeros((1, height, width, 3), dtype=torch.float32)
    except ImportError:
        pass
    try:
        import numpy as np

        return np.zeros((1, height, width, 3), dtype=np.float32)
    except ImportError:
        return [[[[0.0, 0.0, 0.0] for _ in range(width)] for _ in range(height)]]


def _load_image_tensor(path: Path) -> Any:
    try:
        import numpy as np
        from PIL import Image

        with Image.open(path) as img:
            rgb = img.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            arr = arr[None, ...]  # [1, H, W, 3]
        try:
            import torch

            return torch.from_numpy(arr)
        except ImportError:
            return arr
    except ImportError:
        # Lightweight stdlib fallback for minimal test environments without Pillow
        raw = path.read_bytes()
        if not raw.startswith(b"\x89PNG\r\n\x1a\n") or len(raw) < 24:
            raise ValueError(f"Unsupported or corrupted image file: {path}")
        width, height = struct.unpack(">II", raw[16:24])
        return _make_empty_image_tensor(height=min(height, 64), width=min(width, 64))


class DirectorLoadRefImage:
    """Loads a locked project reference image directly from ref_asset_paths_json."""

    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE", "STRING", "BOOLEAN")
    RETURN_NAMES = ("image", "loaded_path", "has_image")
    FUNCTION = "load_ref_image"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "ref_asset_paths_json": ("STRING", {"forceInput": True}),
            },
            "optional": {
                "ref_index": ("INT", {"default": 0, "min": 0, "max": 8, "step": 1}),
                "fallback_empty": ("BOOLEAN", {"default": True}),
            },
        }

    def load_ref_image(
        self,
        ref_asset_paths_json: str,
        ref_index: int = 0,
        fallback_empty: bool = True,
    ) -> tuple[Any, str, bool]:
        paths = json.loads(ref_asset_paths_json or "[]")
        if not isinstance(paths, list):
            raise ValueError("ref_asset_paths_json must decode to a JSON array of paths")

        if 0 <= ref_index < len(paths):
            target = Path(str(paths[ref_index]))
            if target.is_file() and target.stat().st_size > 0:
                return (_load_image_tensor(target), str(target), True)

        if fallback_empty:
            return (_make_empty_image_tensor(), "", False)
        raise ValueError(
            f"Reference image at ref_index={ref_index} not found on disk (available: {len(paths)})"
        )


def _find_ffmpeg_executable() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "ffmpeg executable not found in PATH or imageio_ffmpeg; cannot concatenate rough cut."
        ) from exc


def _first_scalar(value: Any, default: str = "") -> str:
    if isinstance(value, list):
        return str(value[0]) if value else default
    if value is None:
        return default
    return str(value)


class DirectorRoughCutPreview:
    """Concatenates generated clip MP4s in manifest order into <project_root>/06_export/."""

    CATEGORY = CATEGORY
    RETURN_TYPES = ("STRING", "INT", "STRING")
    RETURN_NAMES = ("merged_video_path", "included_count", "missing_clips_text")
    FUNCTION = "build_rough_cut"
    INPUT_IS_LIST = True
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "manifest_json": ("STRING", {"forceInput": True}),
                "project_root": ("STRING", {"default": ""}),
                "render_stage": (["previz", "final"],),
            },
            "optional": {
                "output_filename": ("STRING", {"default": "rough_cut_preview.mp4"}),
                "archived_video_paths": ("STRING", {"forceInput": True}),
            },
        }

    def build_rough_cut(
        self,
        manifest_json: Any,
        project_root: Any,
        render_stage: Any,
        output_filename: Any = "rough_cut_preview.mp4",
        archived_video_paths: Any = None,
    ) -> dict[str, Any]:
        _ = archived_video_paths  # Fan-in sync barrier from upstream DirectorVideoArchive list
        raw_manifest = _first_scalar(manifest_json)
        root = _first_scalar(project_root)
        stage = _first_scalar(render_stage, "previz")
        filename = _first_scalar(output_filename, "rough_cut_preview.mp4")

        ensure_project_dirs(root)
        manifest = _parse_manifest_json(raw_manifest)
        out_path = resolve_safe_rel_path(root, f"06_export/{filename}")

        existing_paths, missing_ids = collect_ordered_clip_videos(
            manifest, root, render_stage=stage
        )
        if not existing_paths:
            raise ValueError(
                f"No generated clip videos found for render_stage={stage!r}. "
                f"Please run 02_h3_fl2va / 03_h3_ref2va first. Missing clips: {', '.join(missing_ids)}"
            )

        ffmpeg_exe = _find_ffmpeg_executable()
        concat_list = out_path.parent / f".concat_{out_path.stem}.txt"
        lines = [f"file '{p.as_posix()}'" for p in existing_paths]
        concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

        try:
            cmd_copy = [
                ffmpeg_exe,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                str(out_path),
            ]
            proc = subprocess.run(cmd_copy, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                cmd_reencode = [
                    ffmpeg_exe,
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_list),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    str(out_path),
                ]
                proc2 = subprocess.run(
                    cmd_reencode,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=600,
                    check=False,
                )
                if proc2.returncode != 0:
                    raise RuntimeError(f"ffmpeg concat failed: {proc2.stderr.strip()}")
        finally:
            if concat_list.exists():
                concat_list.unlink()

        missing_text = ", ".join(missing_ids)
        summary = (
            f"Rough Cut Exported: {out_path}\n"
            f"Included: {len(existing_paths)} clip(s) | Missing: {missing_text or 'None'}"
        )
        return {
            "ui": {"text": [summary]},
            "result": (str(out_path), len(existing_paths), missing_text),
        }


def _flatten_vhs_filenames(filenames: Any) -> list[str]:
    found: list[str] = []
    if isinstance(filenames, str):
        found.append(filenames)
    elif isinstance(filenames, (list, tuple)):
        for item in filenames:
            found.extend(_flatten_vhs_filenames(item))
    elif isinstance(filenames, dict):
        for val in filenames.values():
            found.extend(_flatten_vhs_filenames(val))
    return found


class DirectorVideoArchive:
    """Archives VHS_VideoCombine output directly into <project_root>/<output_rel_path>."""

    CATEGORY = CATEGORY
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("archived_video_path",)
    FUNCTION = "archive_video"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "filenames": ("VHS_FILENAMES",),
                "project_root": ("STRING", {"default": ""}),
                "output_rel_path": ("STRING", {"default": ""}),
            }
        }

    def archive_video(
        self,
        filenames: Any,
        project_root: str,
        output_rel_path: str,
    ) -> dict[str, Any]:
        ensure_project_dirs(project_root)
        dest = resolve_safe_rel_path(project_root, output_rel_path)

        raw_paths = _flatten_vhs_filenames(filenames)
        existing = [Path(p) for p in raw_paths if Path(p).is_file() and Path(p).stat().st_size > 0]

        audio_mp4s = [p for p in existing if p.name.lower().endswith("-audio.mp4")]
        plain_mp4s = [p for p in existing if p.name.lower().endswith(".mp4")]

        chosen: Path | None = None
        if audio_mp4s:
            chosen = audio_mp4s[-1]
        elif plain_mp4s:
            chosen = plain_mp4s[-1]

        if chosen is None:
            raise ValueError(
                f"DirectorVideoArchive: no valid MP4 file found in VHS_FILENAMES ({raw_paths!r})"
            )

        dest.parent.mkdir(parents=True, exist_ok=True)
        if chosen.resolve() != dest.resolve():
            tmp_dest = dest.with_suffix(".part.mp4")
            try:
                shutil.copyfile(chosen, tmp_dest)
                tmp_dest.replace(dest)
            finally:
                if tmp_dest.exists():
                    tmp_dest.unlink(missing_ok=True)

        summary = f"Archived Video -> {dest}"
        return {
            "ui": {"text": [summary]},
            "result": (str(dest),),
        }


def _read_wav_pcm_fallback(path: Path) -> tuple[list[list[list[float]]], int]:
    import struct
    import wave

    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth == 2:
        total_samples = len(raw) // 2
        ints = struct.unpack(f"<{total_samples}h", raw)
        floats = [v / 32768.0 for v in ints]
    elif sampwidth == 1:
        floats = [(b - 128) / 128.0 for b in raw]
    else:
        raise ValueError(f"Unsupported WAV sample width {sampwidth}; install torchaudio or use 16-bit PCM WAV")

    per_channel: list[list[float]] = [[] for _ in range(max(1, channels))]
    for i, sample in enumerate(floats):
        per_channel[i % channels].append(sample)
    return [per_channel], int(sample_rate)


class DirectorLoadRefAudio:
    """Loads a voice reference audio file directly from <project_root>/<voice_rel_path>."""

    CATEGORY = CATEGORY
    RETURN_TYPES = ("AUDIO", "STRING", "BOOLEAN")
    RETURN_NAMES = ("audio", "loaded_path", "has_audio")
    FUNCTION = "load_ref_audio"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "project_root": ("STRING", {"default": ""}),
                "voice_rel_path": ("STRING", {"default": ""}),
            },
        }

    def load_ref_audio(
        self,
        project_root: str,
        voice_rel_path: str,
    ) -> tuple[dict[str, Any], str, bool]:
        if not project_root or not project_root.strip():
            raise ValueError("project_root must be a non-empty path")
        target = resolve_safe_rel_path(project_root, voice_rel_path)
        if not target.is_file() or target.stat().st_size <= 0:
            raise ValueError(f"Voice reference audio missing or empty on disk: {voice_rel_path!r}")

        try:
            import torchaudio  # type: ignore

            waveform, sample_rate = torchaudio.load(str(target))
            return (
                {"waveform": waveform.unsqueeze(0), "sample_rate": int(sample_rate)},
                str(target),
                True,
            )
        except Exception:
            waveform_list, sample_rate = _read_wav_pcm_fallback(target)
            try:
                import torch  # type: ignore

                waveform_obj: Any = torch.tensor(waveform_list, dtype=torch.float32)
            except Exception:
                waveform_obj = waveform_list
            return (
                {"waveform": waveform_obj, "sample_rate": int(sample_rate)},
                str(target),
                True,
            )

