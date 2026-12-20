#!/usr/bin/env bash
# ============================================================================
# PromptAssistant_H3_Kit - Linux/macOS Offline Installer (MIT)
# Installs custom_nodes/director_json_parser and 4 atomic workflows into an
# existing ComfyUI directory without touching torch/cuda/numpy dependencies.
#
# Usage:
#   ./setup/install_deps.sh <COMFYUI_ROOT> [--dry-run] [--link]
# ============================================================================
set -euo pipefail

COMFYUI_ROOT=""
DRY_RUN=0
USE_LINK=0

usage() {
  echo "Usage: $0 <COMFYUI_ROOT> [--dry-run] [--link]"
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --link)
      USE_LINK=1
      shift
      ;;
    -h|--help)
      usage
      ;;
    *)
      if [[ -z "$COMFYUI_ROOT" ]]; then
        COMFYUI_ROOT="$1"
        shift
      else
        echo "[ERROR] Unknown argument: $1" >&2
        usage
      fi
      ;;
  esac
done

if [[ -z "$COMFYUI_ROOT" ]]; then
  echo "[ERROR] Missing required <COMFYUI_ROOT> argument." >&2
  usage
fi

if [[ ! -d "$COMFYUI_ROOT" ]]; then
  echo "[ERROR] ComfyUI directory does not exist: $COMFYUI_ROOT" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SRC_PLUGIN="$KIT_ROOT/custom_nodes/director_json_parser"
SRC_WORKFLOWS="$KIT_ROOT/workflows"
DST_PLUGIN="$COMFYUI_ROOT/custom_nodes/director_json_parser"
DST_WORKFLOWS_PARENT="$COMFYUI_ROOT/user/default/workflows"
DST_WORKFLOWS="$DST_WORKFLOWS_PARENT/Director_H3_Kit"

if [[ ! -f "$SRC_PLUGIN/__init__.py" ]]; then
  echo "[ERROR] Source plugin not found at $SRC_PLUGIN" >&2
  exit 1
fi

echo "============================================================================"
echo "PromptAssistant_H3_Kit Installer"
echo "  Kit Root     : $KIT_ROOT"
echo "  ComfyUI Root : $COMFYUI_ROOT"
if [[ "$USE_LINK" -eq 1 ]]; then
  echo "  Mode         : Symlink (--link)"
else
  echo "  Mode         : Safe Copy (default)"
fi
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "  Dry-Run      : ON (no files will be modified)"
fi
echo "============================================================================"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DRY-RUN] Step 1: Ensure $COMFYUI_ROOT/custom_nodes and $DST_WORKFLOWS_PARENT exist."
  if [[ "$USE_LINK" -eq 1 ]]; then
    echo "[DRY-RUN] Step 2: ln -s \"$SRC_PLUGIN\" \"$DST_PLUGIN\""
    echo "[DRY-RUN] Step 3: ln -s \"$SRC_WORKFLOWS\" \"$DST_WORKFLOWS\""
  else
    echo "[DRY-RUN] Step 2: Copy \"$SRC_PLUGIN\" -> \"$DST_PLUGIN\" (excluding __pycache__)"
    echo "[DRY-RUN] Step 3: Copy \"$SRC_WORKFLOWS/*.json\" -> \"$DST_WORKFLOWS\""
  fi
  echo "[DRY-RUN] Step 4: No Python core packages (torch/cuda/numpy) will be modified."
  echo "[DRY-RUN] Completed successfully."
  exit 0
fi

mkdir -p "$COMFYUI_ROOT/custom_nodes" "$DST_WORKFLOWS_PARENT"

if [[ "$USE_LINK" -eq 1 ]]; then
  if [[ -e "$DST_PLUGIN" ]]; then
    echo "[SKIP] Plugin path already exists: $DST_PLUGIN"
  else
    ln -s "$SRC_PLUGIN" "$DST_PLUGIN"
  fi
  if [[ -e "$DST_WORKFLOWS" ]]; then
    echo "[SKIP] Workflows path already exists: $DST_WORKFLOWS"
  else
    ln -s "$SRC_WORKFLOWS" "$DST_WORKFLOWS"
  fi
else
  mkdir -p "$DST_PLUGIN"
  cp -R "$SRC_PLUGIN/." "$DST_PLUGIN/"
  rm -rf "$DST_PLUGIN/__pycache__"

  mkdir -p "$DST_WORKFLOWS"
  cp "$SRC_WORKFLOWS"/*.json "$DST_WORKFLOWS/"
fi

echo "[OK] Installed plugin    : $DST_PLUGIN"
echo "[OK] Installed workflows : $DST_WORKFLOWS"
echo ""
echo "Next Steps:"
echo "  1. Prepare model weights according to setup/models_manifest.json (flagship_24g / balanced_16g / entry_8g)."
echo "  2. Export project_manifest.json or ZIP from the Prompt_assistant Director Workspace."
echo "  3. Restart/refresh ComfyUI and open workflows under Director_H3_Kit/ (01_asset_gen -> 03_h3_ref2va / 02_h3_fl2va -> 04_rough_cut)."
