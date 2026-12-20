from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_WORKFLOWS = (
    "01_asset_gen.json",
    "01b_asset_gen_zimage_fast.json",
    "02_h3_fl2va.json",
    "03_h3_ref2va.json",
    "04_rough_cut.json",
)

IGNORED_DIRS = {".git", ".pytest_cache", "__pycache__", ".venv"}
TEXT_SUFFIXES = {".py", ".js", ".json", ".md", ".bat", ".sh", ".txt", ".yml", ".yaml"}
FORBIDDEN_BINARY_SUFFIXES = {".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".mp4", ".mov", ".exe", ".dll"}

# Build patterns dynamically so this test file itself never contains literal personal strings
_PERSONAL_PATH_RE = re.compile(
    r"(?:"
    + r"C:\\Users\\1304" + r"9"
    + r"|"
    + r"D:\\AI_Pro" + r"ject\\"
    + r"|"
    + r"C:\\AI_To" + r"ols"
    + r")",
    re.IGNORECASE,
)
_REAL_SECRET_RE = re.compile(r"(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,})")
_DRIVE_OR_TRAVERSAL_RE = re.compile(r"(?:^[A-Za-z]:|^[\\/]|(?:^|[\\/])\.\.(?:$|[\\/]))")
_FORBIDDEN_MODEL_RE = re.compile(r"qwen[-_]?image[-_]?2\.1", re.IGNORECASE)
_FORBIDDEN_CORE_PIP_RE = re.compile(
    r"pip\s+install[^\n\r]*(?:\btorch\b|\btorchvision\b|\btorchaudio\b|\bnumpy\b|\bcuda\b)",
    re.IGNORECASE,
)


def test_license_and_gitignore_exist_and_cover_artifacts():
    license_path = REPO_ROOT / "LICENSE"
    gitignore_path = REPO_ROOT / ".gitignore"

    assert license_path.is_file(), "LICENSE (MIT) must exist at repo root"
    license_text = license_path.read_text(encoding="utf-8")
    assert "MIT License" in license_text
    assert "Permission is hereby granted, free of charge" in license_text

    assert gitignore_path.is_file(), ".gitignore must exist at repo root"
    gitignore_text = gitignore_path.read_text(encoding="utf-8")
    for pattern in (".pytest_cache/", "__pycache__/", "*.pyc", "*.safetensors", "*.mp4", "*.png", ".venv/"):
        assert pattern in gitignore_text, f".gitignore missing required rule: {pattern}"

    # Redundant .gitkeep placeholders should be cleaned up
    for stale in ("workflows/.gitkeep", "post/.gitkeep", "setup/.gitkeep"):
        assert not (REPO_ROOT / stale).exists(), f"Redundant placeholder should be removed: {stale}"


def test_models_manifest_schema_tiers_and_compliance():
    manifest_path = REPO_ROOT / "setup" / "models_manifest.json"
    assert manifest_path.is_file(), "setup/models_manifest.json must exist"

    raw_text = manifest_path.read_text(encoding="utf-8")
    assert not _FORBIDDEN_MODEL_RE.search(raw_text), "Non-commercial Qwen-Image 2.1 must not appear in models_manifest.json"

    data = json.loads(raw_text)
    assert data.get("schema_version") == "1.1"
    tiers = data.get("tiers")
    assert isinstance(tiers, dict)

    for tier_name in ("flagship_24g", "balanced_16g", "entry_8g"):
        assert tier_name in tiers, f"Missing hardware tier: {tier_name}"
        tier = tiers[tier_name]
        models = tier.get("models")
        assert isinstance(models, list) and len(models) >= 4
        for item in models:
            rel_dir = item.get("target_rel_dir", "")
            filename = item.get("recommended_filename", "")
            repo_url = item.get("official_repo_url", "")
            lic = item.get("license", "")
            assert rel_dir and not _DRIVE_OR_TRAVERSAL_RE.search(rel_dir), f"Unsafe target_rel_dir: {rel_dir!r}"
            assert filename and not _DRIVE_OR_TRAVERSAL_RE.search(filename), f"Unsafe filename: {filename!r}"
            assert repo_url.startswith("https://"), f"official_repo_url must be https://, got {repo_url!r}"
            assert isinstance(lic, str) and lic.strip(), f"Missing license on {filename}"

    entry_tier = tiers["entry_8g"]
    assert entry_tier.get("max_visual_refs") == 3
    assert "accel_cache_only" in entry_tier.get("forbidden_accel_presets", [])
    notes_blob = json.dumps(entry_tier, ensure_ascii=False)
    assert "32" in notes_blob and "48" in notes_blob


def test_install_scripts_exist_and_never_touch_core_python_deps():
    bat_path = REPO_ROOT / "setup" / "install_deps.bat"
    sh_path = REPO_ROOT / "setup" / "install_deps.sh"
    assert bat_path.is_file(), "setup/install_deps.bat must exist"
    assert sh_path.is_file(), "setup/install_deps.sh must exist"

    for script_path in (bat_path, sh_path):
        text = script_path.read_text(encoding="utf-8")
        assert "--dry-run" in text
        assert "--link" in text
        assert not _FORBIDDEN_CORE_PIP_RE.search(text), f"{script_path.name} must not install core torch/cuda/numpy deps"


def test_clean_comfyui_install_drill_dry_run_and_copy(tmp_path: Path):
    if sys.platform != "win32":
        pytest.skip("install_deps.bat drill runs on Windows")

    bat_path = REPO_ROOT / "setup" / "install_deps.bat"
    assert bat_path.is_file()

    mock_comfy = tmp_path / "MockComfyUI"
    (mock_comfy / "custom_nodes").mkdir(parents=True)
    existing_marker = mock_comfy / "custom_nodes" / "keep_me.txt"
    existing_marker.write_text("existing-plugin-marker", encoding="utf-8")

    # 1. Dry-run: exit 0 and zero files written
    dry_proc = subprocess.run(
        ["cmd.exe", "/c", str(bat_path), str(mock_comfy), "--dry-run"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    assert dry_proc.returncode == 0, f"dry-run failed: {dry_proc.stdout}\n{dry_proc.stderr}"
    assert "DRY-RUN" in dry_proc.stdout.upper()
    assert not (mock_comfy / "custom_nodes" / "director_json_parser").exists()
    assert not (mock_comfy / "user" / "default" / "workflows" / "Director_H3_Kit").exists()

    # 2. Real copy install
    real_proc = subprocess.run(
        ["cmd.exe", "/c", str(bat_path), str(mock_comfy)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    assert real_proc.returncode == 0, f"install failed: {real_proc.stdout}\n{real_proc.stderr}"

    installed_plugin = mock_comfy / "custom_nodes" / "director_json_parser"
    installed_wf_dir = mock_comfy / "user" / "default" / "workflows" / "Director_H3_Kit"
    assert (installed_plugin / "__init__.py").is_file()
    assert (installed_plugin / "manifest_core.py").is_file()
    assert (installed_plugin / "nodes.py").is_file()
    assert (installed_plugin / "web" / "manifest_browser_preview.js").is_file()

    for wf in EXPECTED_WORKFLOWS:
        assert (installed_wf_dir / wf).is_file(), f"Missing installed workflow: {wf}"

    # Existing files must remain intact
    assert existing_marker.read_text(encoding="utf-8") == "existing-plugin-marker"


def test_repo_privacy_and_hygiene_scan():
    violations: list[str] = []
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in IGNORED_DIRS]
        for fname in files:
            fpath = Path(root) / fname
            rel = fpath.relative_to(REPO_ROOT).as_posix()
            suffix = fpath.suffix.lower()

            if suffix in FORBIDDEN_BINARY_SUFFIXES:
                violations.append(f"Forbidden binary file in repo: {rel}")
                continue

            if suffix in TEXT_SUFFIXES or fname in {"LICENSE", ".gitignore"}:
                content = fpath.read_text(encoding="utf-8", errors="ignore")
                if _PERSONAL_PATH_RE.search(content):
                    violations.append(f"Personal drive path found in {rel}")
                if _REAL_SECRET_RE.search(content):
                    violations.append(f"Potential real secret found in {rel}")

    assert violations == [], "Privacy/hygiene violations:\n" + "\n".join(violations)


def test_readme_contains_quickstart_tiers_and_license_compliance():
    readme_path = REPO_ROOT / "README.md"
    assert readme_path.is_file()
    text = readme_path.read_text(encoding="utf-8")

    for required in (
        "MIT",
        "GPL-3.0",
        "MiniMax",
        "Apache-2.0",
        "BUSL-1.1",
        "FLUX",
        "flagship_24g",
        "balanced_16g",
        "entry_8g",
        "install_deps.bat",
        "models_manifest.json",
        "run_upscale_and_roughcut.py",
    ):
        assert required in text, f"README.md missing required section/term: {required}"
