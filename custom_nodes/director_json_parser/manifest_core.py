from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Collection, Iterable

SCHEMA_VERSION = "1.1"

GENRE_PRESETS = frozenset({
    "film",
    "tv_series",
    "commercial_tvc",
    "commercial_ecom",
    "short_drama",
})

HARDWARE_TIERS = frozenset({
    "flagship_24g",
    "balanced_16g",
    "entry_8g",
})

ASSET_TYPES = frozenset({"character", "scene", "prop", "voice"})
ASSET_TIERS = frozenset({"hero", "transient"})
CLIP_TRACKS = frozenset({"FL2VA", "Ref2VA"})
TRACK_FILTERS = frozenset({"ALL", "FL2VA", "Ref2VA"})
RENDER_STAGES = frozenset({"previz", "final"})

ACCEL_PRESETS = frozenset({
    "none",
    "pdd_8step",
    "turbo_8step",
    "turbo_4step",
    "accel_balanced",
    "accel_max",
    "accel_cache_only",
})

PDD_ALLOWED_STEPS = frozenset({4, 6, 8})
REF2VA_MAX_REFS = {
    "flagship_24g": 9,
    "balanced_16g": 9,
    "entry_8g": 3,
}

_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
_DRIVE_PREFIX_PATTERN = re.compile(r"^[A-Za-z]:")

PROJECT_STANDARD_DIRS = (
    "01_assets",
    "01_assets/_candidates",
    "03_previz",
    "04_final_shots",
    "05_upscaled_2k",
    "06_export",
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _file_exists_and_non_empty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _check_enum(
    value: Any,
    allowed: Collection[str],
    field_label: str,
    errors: list[str],
) -> bool:
    if value not in allowed:
        errors.append(f"{field_label} must be one of {sorted(allowed)}, got {value!r}")
        return False
    return True


def _check_id(value: Any, field_label: str, errors: list[str]) -> bool:
    if not isinstance(value, str) or not _ID_PATTERN.match(value):
        errors.append(f"{field_label} must match ^[A-Za-z0-9_-]+$, got {value!r}")
        return False
    return True


def resolve_safe_rel_path(project_root: str | Path, rel_path: str) -> Path:
    """Resolve a manifest relative path safely under project_root.

    Blocks leading '/', leading '\\', drive-letter prefixes (e.g. 'C:', 'D:'),
    and any '..' path segment.
    """
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("Relative path must be a non-empty string")
    if rel_path.startswith(("/", "\\")):
        raise ValueError(f"Unsafe absolute path (leading slash): {rel_path!r}")
    if _DRIVE_PREFIX_PATTERN.match(rel_path):
        raise ValueError(f"Unsafe absolute path (drive prefix): {rel_path!r}")

    normalized = rel_path.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part != ""]
    if any(part == ".." for part in parts):
        raise ValueError(f"Unsafe path traversal segment '..': {rel_path!r}")

    root_resolved = Path(project_root).resolve()
    candidate = (root_resolved / Path(*parts)).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Resolved path escapes project_root: {rel_path!r}") from exc
    return candidate


def ensure_project_dirs(
    project_root: str | Path,
    asset_ids: Iterable[str] | None = None,
) -> list[Path]:
    """Safely create standard project subdirectories and optional per-asset candidate folders."""
    if isinstance(project_root, str) and not project_root.strip():
        raise ValueError("project_root must be a non-empty path")
    root = Path(project_root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    created: list[Path] = []
    for rel_dir in PROJECT_STANDARD_DIRS:
        target = resolve_safe_rel_path(root, rel_dir)
        target.mkdir(parents=True, exist_ok=True)
        created.append(target)

    if asset_ids is not None:
        for asset_id in asset_ids:
            if not isinstance(asset_id, str) or not _ID_PATTERN.match(asset_id):
                raise ValueError(f"Invalid asset_id for candidate directory: {asset_id!r}")
            sub = resolve_safe_rel_path(root, f"01_assets/_candidates/{asset_id}")
            sub.mkdir(parents=True, exist_ok=True)
            created.append(sub)

    return created


def load_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Load and parse a v1.1 project manifest JSON file."""
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Manifest root must be a JSON object")
    return data


def _check_rel_path_field(
    rel_path: Any,
    field_label: str,
    root_path: Path | None,
    errors: list[str],
    *,
    allow_none: bool = False,
    check_disk: bool = False,
) -> Path | None:
    if rel_path is None:
        if not allow_none:
            errors.append(f"{field_label} must be a non-empty relative path")
        return None
    if not isinstance(rel_path, str) or not rel_path.strip():
        errors.append(f"{field_label} must be a non-empty relative path")
        return None

    base = root_path if root_path is not None else Path(".")
    try:
        resolved = resolve_safe_rel_path(base, rel_path)
    except ValueError as exc:
        errors.append(f"{field_label}: {exc}")
        return None

    if check_disk and root_path is not None and not _file_exists_and_non_empty(resolved):
        errors.append(f"{field_label} missing or empty on disk: {rel_path!r}")
    return resolved


def _validate_assets(
    assets: Any,
    root_path: Path | None,
    check_disk_files: bool,
    errors: list[str],
) -> dict[str, dict[str, Any]]:
    asset_index: dict[str, dict[str, Any]] = {}
    if not isinstance(assets, list):
        errors.append("assets must be a list")
        return asset_index

    for idx, asset in enumerate(assets):
        prefix = f"assets[{idx}]"
        if not isinstance(asset, dict):
            errors.append(f"{prefix} must be an object")
            continue

        asset_id = asset.get("asset_id")
        if _check_id(asset_id, f"{prefix}.asset_id", errors):
            if asset_id in asset_index:
                errors.append(f"Duplicate asset_id: {asset_id!r}")
            else:
                asset_index[asset_id] = asset

        _check_enum(asset.get("type"), ASSET_TYPES, f"{prefix}.type", errors)
        _check_enum(asset.get("tier"), ASSET_TIERS, f"{prefix}.tier", errors)

        # Disk existence is the sole runtime truth (ignore JSON 'status').
        _check_rel_path_field(
            asset.get("output_rel_path"),
            f"{prefix}({asset_id}).output_rel_path",
            root_path,
            errors,
            check_disk=check_disk_files,
        )
        if asset.get("candidate_prefix") is not None:
            _check_rel_path_field(
                asset.get("candidate_prefix"),
                f"{prefix}({asset_id}).candidate_prefix",
                root_path,
                errors,
            )

    return asset_index


def _validate_clip(
    clip: Any,
    idx: int,
    hardware_tier: Any,
    asset_index: dict[str, dict[str, Any]],
    root_path: Path | None,
    check_disk_files: bool,
    errors: list[str],
) -> None:
    prefix = f"clips[{idx}]"
    if not isinstance(clip, dict):
        errors.append(f"{prefix} must be an object")
        return

    clip_id = clip.get("clip_id")
    _check_id(clip_id, f"{prefix}.clip_id", errors)
    label = f"{prefix}({clip_id})"

    track = clip.get("track")
    _check_enum(track, CLIP_TRACKS, f"{label}.track", errors)

    for dim_name in ("width", "height"):
        dim_val = clip.get(dim_name)
        if not _is_strict_int(dim_val) or dim_val < 32 or dim_val % 32 != 0:
            errors.append(f"{label}.{dim_name} must be a positive multiple of 32, got {dim_val!r}")

    frames = clip.get("frames")
    if not _is_strict_int(frames) or frames < 22 or (frames - 5) % 17 != 0:
        errors.append(
            f"{label}.frames must be a positive integer >= 22 with (frames - 5) % 17 == 0, "
            f"got {frames!r}"
        )

    accel_preset = clip.get("accel_preset")
    _check_enum(accel_preset, ACCEL_PRESETS, f"{label}.accel_preset", errors)

    sampler = clip.get("sampler")
    if not isinstance(sampler, str) or not sampler.strip():
        errors.append(f"{label}.sampler must be a non-empty string")

    steps = clip.get("steps")
    if not _is_strict_int(steps) or steps < 1:
        errors.append(f"{label}.steps must be a positive integer, got {steps!r}")

    residual_forecast = clip.get("residual_forecast", False)
    if not isinstance(residual_forecast, bool):
        errors.append(f"{label}.residual_forecast must be a boolean")

    if not isinstance(clip.get("prompt"), str):
        errors.append(f"{label}.prompt must be a string")

    if accel_preset == "pdd_8step":
        if sampler != "euler":
            errors.append(f"{label}: pdd_8step requires sampler == 'euler', got {sampler!r}")
        if not _is_strict_int(steps) or steps not in PDD_ALLOWED_STEPS:
            errors.append(
                f"{label}: pdd_8step requires steps in {sorted(PDD_ALLOWED_STEPS)}, got {steps!r}"
            )
        if residual_forecast is not False:
            errors.append(f"{label}: pdd_8step requires residual_forecast == False")

    if hardware_tier == "entry_8g" and accel_preset == "accel_cache_only":
        errors.append(f"{label}: entry_8g forbids accel_preset == 'accel_cache_only'")

    _validate_clip_refs(clip, label, track, hardware_tier, asset_index, errors)

    for frame_field in ("first_frame_rel_path", "last_frame_rel_path"):
        _check_rel_path_field(
            clip.get(frame_field),
            f"{label}.{frame_field}",
            root_path,
            errors,
            allow_none=True,
            check_disk=check_disk_files,
        )

    for out_field in ("previz_rel_path", "final_rel_path"):
        _check_rel_path_field(
            clip.get(out_field),
            f"{label}.{out_field}",
            root_path,
            errors,
        )


def _validate_clip_refs(
    clip: dict[str, Any],
    label: str,
    track: Any,
    hardware_tier: Any,
    asset_index: dict[str, dict[str, Any]],
    errors: list[str],
) -> None:
    ref_asset_ids = clip.get("ref_asset_ids", [])
    if not isinstance(ref_asset_ids, list) or not all(isinstance(r, str) for r in ref_asset_ids):
        errors.append(f"{label}.ref_asset_ids must be a list of strings")
    else:
        if track == "FL2VA" and ref_asset_ids:
            errors.append(f"{label}: FL2VA forbids non-empty ref_asset_ids")
        elif track == "Ref2VA" and hardware_tier in REF2VA_MAX_REFS:
            max_refs = REF2VA_MAX_REFS[hardware_tier]
            if len(ref_asset_ids) > max_refs:
                errors.append(
                    f"{label}: Ref2VA ref_asset_ids count {len(ref_asset_ids)} exceeds "
                    f"{hardware_tier} limit of {max_refs}"
                )
        for ref_id in ref_asset_ids:
            if ref_id not in asset_index:
                errors.append(f"{label}.ref_asset_ids references unknown asset {ref_id!r}")
            elif asset_index[ref_id].get("type") == "voice":
                errors.append(
                    f"{label}.ref_asset_ids must not contain voice asset {ref_id!r}; "
                    f"use voice_ref_asset_id instead"
                )

    voice_ref_id = clip.get("voice_ref_asset_id")
    if voice_ref_id is not None:
        if not isinstance(voice_ref_id, str):
            errors.append(f"{label}.voice_ref_asset_id must be a string or null")
        elif voice_ref_id not in asset_index:
            errors.append(f"{label}.voice_ref_asset_id references unknown asset {voice_ref_id!r}")
        elif asset_index[voice_ref_id].get("type") != "voice":
            errors.append(
                f"{label}.voice_ref_asset_id must reference a voice asset, got {voice_ref_id!r}"
            )


def validate_manifest(
    manifest: dict[str, Any],
    project_root: str | Path | None = None,
    *,
    check_disk_files: bool = True,
) -> list[str]:
    """Validate manifest against v1.1 schema rules and disk truth.

    Returns a list of validation error messages (empty list means valid).
    """
    if not isinstance(manifest, dict):
        return ["manifest must be a dict"]

    errors: list[str] = []
    root_path = Path(project_root).resolve() if project_root is not None else None

    if manifest.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"schema_version must be '{SCHEMA_VERSION}', got {manifest.get('schema_version')!r}"
        )

    _check_id(manifest.get("project_id"), "project_id", errors)
    _check_enum(manifest.get("genre_preset"), GENRE_PRESETS, "genre_preset", errors)

    hardware_tier = manifest.get("hardware_tier")
    _check_enum(hardware_tier, HARDWARE_TIERS, "hardware_tier", errors)

    asset_index = _validate_assets(manifest.get("assets"), root_path, check_disk_files, errors)

    clips = manifest.get("clips")
    if not isinstance(clips, list):
        errors.append("clips must be a list")
    else:
        for idx, clip in enumerate(clips):
            _validate_clip(clip, idx, hardware_tier, asset_index, root_path, check_disk_files, errors)

    return errors


def list_image_assets(
    manifest: dict[str, Any],
    project_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return non-voice assets from the manifest, ignoring JSON status for disk truth."""
    root_path = Path(project_root).resolve() if project_root is not None else None
    result: list[dict[str, Any]] = []
    for asset in manifest.get("assets", []):
        if asset.get("type") == "voice":
            continue
        item = dict(asset)
        if root_path is not None:
            resolved = resolve_safe_rel_path(root_path, asset["output_rel_path"])
            item["resolved_output_path"] = str(resolved)
            item["exists_on_disk"] = _file_exists_and_non_empty(resolved)
        result.append(item)
    return result


def collect_ordered_clip_videos(
    manifest: dict[str, Any],
    project_root: str | Path,
    render_stage: str = "previz",
) -> tuple[list[Path], list[str]]:
    """Collect existing non-empty clip MP4 paths in exact manifest order, plus missing clip IDs."""
    if render_stage not in RENDER_STAGES:
        raise ValueError(f"render_stage must be one of {sorted(RENDER_STAGES)}, got {render_stage!r}")

    output_key = "previz_rel_path" if render_stage == "previz" else "final_rel_path"
    root_path = Path(project_root).resolve()

    existing: list[Path] = []
    missing: list[str] = []
    for clip in manifest.get("clips", []):
        clip_id = str(clip.get("clip_id", ""))
        rel_path = clip.get(output_key)
        if not isinstance(rel_path, str) or not rel_path.strip():
            missing.append(clip_id)
            continue

        exact = resolve_safe_rel_path(root_path, rel_path)
        if _file_exists_and_non_empty(exact):
            existing.append(exact)
            continue

        # Also support VHS_VideoCombine numbered/audio suffix (e.g. SH010_C01*.mp4) picking latest mtime
        parent = exact.parent
        matched: Path | None = None
        if parent.is_dir():
            candidates = [
                p
                for p in parent.glob(f"{exact.stem}*.mp4")
                if _file_exists_and_non_empty(p)
            ]
            if candidates:
                candidates.sort(key=lambda p: (p.stat().st_mtime_ns, p.name))
                matched = candidates[-1]

        if matched is not None:
            existing.append(matched)
        else:
            missing.append(clip_id)

    return existing, missing


def _strip_video_ext(rel_path: str) -> str:
    lower = rel_path.lower()
    if lower.endswith(".mp4"):
        return rel_path[:-4]
    return rel_path


def apply_prompt_edits(
    base_prompt: str,
    prompt_override: str = "",
    prompt_append: str = "",
) -> str:
    """Apply optional full override and/or comma-joined suffix to a base prompt."""
    override = (prompt_override or "").strip()
    append = (prompt_append or "").strip()
    if not override and not append:
        return base_prompt

    core = override if override else (base_prompt or "").strip()
    if not append:
        return core
    if not core:
        return append

    left = core.rstrip(",， ")
    right = append.lstrip(",， ")
    if not left:
        return right
    if not right:
        return left
    return f"{left}, {right}"


def update_manifest_prompt(
    project_root: str | Path,
    manifest_rel_path: str,
    item_type: str,
    item_id: str,
    new_prompt: str,
    *,
    field: str = "prompt",
) -> Path:
    """Atomically update an asset or clip prompt ('prompt' or 'prompt_zh') in project_manifest.json."""
    if item_type not in ("asset", "clip"):
        raise ValueError(f"item_type must be 'asset' or 'clip', got {item_type!r}")
    if field not in ("prompt", "prompt_zh"):
        raise ValueError(f"field must be 'prompt' or 'prompt_zh', got {field!r}")

    manifest_path = resolve_safe_rel_path(project_root, manifest_rel_path)
    manifest = load_manifest(manifest_path)

    list_key = "assets" if item_type == "asset" else "clips"
    id_key = "asset_id" if item_type == "asset" else "clip_id"
    items = manifest.get(list_key)
    if not isinstance(items, list):
        raise ValueError(f"Manifest field {list_key!r} must be a list")

    target_item: dict[str, Any] | None = None
    for item in items:
        if isinstance(item, dict) and item.get(id_key) == item_id:
            target_item = item
            break

    if target_item is None:
        raise ValueError(f"{item_type} with {id_key}={item_id!r} not found in manifest")

    target_item[field] = str(new_prompt)

    payload = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=manifest_path.parent,
            prefix=f".{manifest_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(payload)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, manifest_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return manifest_path


def list_clips_by_track(
    manifest: dict[str, Any],
    track: str,
    render_stage: str = "previz",
    project_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return clips filtered by track ('ALL' | 'FL2VA' | 'Ref2VA') with stage-selected output path."""
    if track not in TRACK_FILTERS:
        raise ValueError(f"track must be one of {sorted(TRACK_FILTERS)}, got {track!r}")
    if render_stage not in RENDER_STAGES:
        raise ValueError(f"render_stage must be one of {sorted(RENDER_STAGES)}, got {render_stage!r}")

    output_key = "previz_rel_path" if render_stage == "previz" else "final_rel_path"
    root_path = Path(project_root).resolve() if project_root is not None else None

    result: list[dict[str, Any]] = []
    for clip in manifest.get("clips", []):
        if track != "ALL" and clip.get("track") != track:
            continue
        item = dict(clip)
        item["render_stage"] = render_stage
        item["chain_from_prev"] = bool(clip.get("chain_from_prev", False))
        item["output_rel_path"] = clip[output_key]
        item["vhs_filename_prefix"] = _strip_video_ext(clip[output_key])
        if root_path is not None:
            item["resolved_output_path"] = str(resolve_safe_rel_path(root_path, clip[output_key]))
        result.append(item)
    return result
