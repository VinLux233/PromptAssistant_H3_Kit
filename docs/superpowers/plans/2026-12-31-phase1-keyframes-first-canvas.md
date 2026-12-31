# Phase 1: Keyframes-First & Last-Frame Continuity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade the Infinite Canvas (`DirectorCanvasBoard.vue`) and ComfyUI Bridge (`bridge_routes.py`) to a Keyframes-First production loop: `FLUX.2 [dev]` multi-ref keyframes, in-place 4-step `Qwen-Edit` keyframe refinement (with history backup), FFmpeg last-frame-to-next-keyframe continuity, and dual `首帧 / 视频` card views.

**Architecture:** Extend `PromptAssistant_H3_Kit/custom_nodes/director_json_parser/bridge_routes.py` with `flux2_dev` keyframe routing, `edit_clip_keyframe`, and `extract_last_frame`, then wire `Prompt_assistant/src/director/comfyBridge.ts` and `DirectorCanvasBoard.vue` to expose the 4-step shot loop without altering upstream `ManifestClip` schemas.

**Tech Stack:** Python 3 (ComfyUI Bridge + pytest + local FFmpeg), TypeScript + Vue 2 + Vitest + Vite.

**Spec:** `docs/superpowers/specs/2026-12-31-keyframes-first-and-local-audio-loop-design.md`

## Global Constraints

- Zero C: drive writes for models or media; all outputs stay under `project_root` (`03_previz/_keyframes/`).
- Zero new model downloads and zero new pip/npm dependencies in Phase 1.
- Never commit `workflows/02_h3_fl2va.json` (backend) or `docs/` (frontend); zero personal drive paths or literal API keys in tracked files.
- Preserve all existing backend (`128 passed, 1 skipped`) and frontend (`137 passed`) tests.

## Review Focus

- `generate_clip_keyframe` receives non-multiple-of-16 dimensions (e.g., `576x1024` is valid, `570x1000` is not): must snap or validate cleanly so FLUX.2 latent sizing never crashes ComfyUI.
- `edit_clip_keyframe` called when `03_previz/_keyframes/<clip_id>.png` does not exist yet: must return HTTP 400 with a clear Chinese/English error instead of submitting a broken graph.
- `edit_clip_keyframe` called repeatedly on the same clip: must copy the previous keyframe into `03_previz/_keyframes/_history/<clip_id>_<timestamp>.png` before overwriting, never losing prior work.
- `extract_last_frame` called with a path traversal attempt (`../outside.mp4`) or missing/empty MP4: must reject with HTTP 400 via `resolve_safe_rel_path`.
- `DirectorCanvasBoard.vue` shot card when a clip already has a video: user must still be able to switch back to `🖼 首帧`, run `✏ 4步修首帧`, or `⏮ 接上镜尾帧` without deleting the existing video candidates.

---

### Task 1: Backend `generate_clip_keyframe` FLUX.2 [dev] Engine Support

**Files:**
- Modify: `custom_nodes/director_json_parser/bridge_routes.py` (`build_flux2_clip_keyframe_prompt_graph`, `handle_generate_clip_keyframe`)
- Test: `tests/test_bridge_routes.py`

**Interfaces:**
- Consumes: `FLUX2_UNET_NAME`, `FLUX2_CLIP_NAME`, `FLUX2_CLIP_TYPE`, `FLUX2_VAE_NAME`, `build_ma_clip_keyframe_prompt_graph`
- Produces: `build_flux2_clip_keyframe_prompt_graph(project_root, clip_id, prompt, width=576, height=1024, seed=42, ref_rel_paths=None, auto_approve=True) -> dict[str, Any]` and `handle_generate_clip_keyframe` accepting `engine: "flux2_dev" | "minimax_h3"` (default `"flux2_dev"`).

- [ ] **Step 1: Write failing test in `tests/test_bridge_routes.py`**

Add `test_generate_clip_keyframe_supports_flux2_dev_and_minimax_h3_engines` asserting:
1. Default `engine="flux2_dev"` uses `UNETLoader(flux2_dev_fp8mixed.safetensors)`, `CLIPLoader(mistral_3_small_flux2_fp8.safetensors, type="flux2")`, `VAELoader(flux2-vae.safetensors)`, attaches `DirectorLoadRefImage` + `VAEEncode` + `ReferenceLatent` for asset refs, snaps non-16 dims cleanly, and writes `03_previz/_keyframes/<clip_id>.png`.
2. `engine="minimax_h3"` routes to `MiniMaxH3ImageConditioning` for backwards compatibility.

- [ ] **Step 2: Run test to verify RED**

Run: `uv run --with pytest pytest tests/test_bridge_routes.py -k flux2_dev_and_minimax_h3 -v`
Expected: FAIL (`KeyError` or assertion mismatch because `handle_generate_clip_keyframe` always builds MiniMax-H3).

- [ ] **Step 3: Implement `build_flux2_clip_keyframe_prompt_graph` & update `handle_generate_clip_keyframe`**

In `custom_nodes/director_json_parser/bridge_routes.py`:
- Add `build_flux2_clip_keyframe_prompt_graph` snapping `width`/`height` to positive multiples of 16 (`max(256, (dim // 16) * 16)`), wiring up to 6 `ref_rel_paths` through `DirectorLoadRefImage -> VAEEncode -> ReferenceLatent`, and saving via `DirectorAssetSaver` to `03_previz/_keyframes/<safe_id>.png` (`also_save_as_approved=False`).
- Update `handle_generate_clip_keyframe` to read `engine = str(payload.get("engine") or "flux2_dev").strip().lower()` and dispatch `"minimax_h3"` vs `"flux2_dev"`.

- [ ] **Step 4: Run pytest to verify GREEN**

Run: `uv run --with pytest pytest -q`
Expected: PASS (`129 passed, 1 skipped`).

---

### Task 2: Backend `edit_clip_keyframe` (4-Step Qwen-Edit + Backup) & `extract_last_frame` (FFmpeg)

**Files:**
- Modify: `custom_nodes/director_json_parser/bridge_routes.py`
- Test: `tests/test_bridge_routes.py`

**Interfaces:**
- Consumes: `QWEN_EDIT_UNET_NAME`, `QWEN_EDIT_LORA_NAME`, `QWEN_EDIT_CLIP_NAME`, `QWEN_EDIT_VAE_NAME`, `resolve_safe_rel_path`
- Produces:
  - `POST /director_bridge/edit_clip_keyframe` (`handle_edit_clip_keyframe`)
  - `POST /director_bridge/extract_last_frame` (`handle_extract_last_frame`)
  - Pure helper `extract_video_last_frame_to_keyframe(project_root, source_video_rel_path, target_clip_id, *, ffmpeg_runner=None) -> dict[str, Any]`

- [ ] **Step 1: Write failing tests in `tests/test_bridge_routes.py`**

Add `test_edit_clip_keyframe_backs_up_history_and_submits_qwen_edit` and `test_extract_last_frame_validates_paths_and_writes_keyframe`:
1. Missing keyframe returns HTTP 400.
2. Existing keyframe is backed up to `03_previz/_keyframes/_history/<clip_id>_*.png` before submitting 4-step Qwen-Edit graph outputting to `03_previz/_keyframes/<clip_id>.png`.
3. `extract_last_frame` rejects path traversal (`../evil.mp4`) and missing MP4 with HTTP 400; with a mocked `ffmpeg_runner` that writes a valid PNG, returns `{ ok: True, keyframe_rel_path: "03_previz/_keyframes/<target_clip_id>.png" }`.

- [ ] **Step 2: Run test to verify RED**

Run: `uv run --with pytest pytest tests/test_bridge_routes.py -k "edit_clip_keyframe or extract_last_frame" -v`
Expected: FAIL (`AttributeError`).

- [ ] **Step 3: Implement helpers, handlers, and aiohttp routes in `bridge_routes.py`**

- `build_qwen_edit_clip_keyframe_graph(...)` saving directly to `03_previz/_keyframes/<safe_id>.png` (`also_save_as_approved=False`).
- `handle_edit_clip_keyframe` backing up current `03_previz/_keyframes/<safe_id>.png` into `03_previz/_keyframes/_history/<safe_id>_<stamp>.png` before submission.
- `extract_video_last_frame_to_keyframe(...)` locating `ffmpeg` (PATH or `imageio_ffmpeg.get_ffmpeg_exe()`), running `-sseof -0.15 -i <src> -update 1 -frames:v 1 -y <dst>` with fallback to `-i <src> -vf "select=eq(n\,0)"` / standard end-frame capture if needed, and `handle_extract_last_frame` + route registrations.

- [ ] **Step 4: Run full backend pytest & commit**

Run: `uv run --with pytest pytest -q`
Expected: PASS (`131 passed, 1 skipped`).
Commit ONLY `custom_nodes/director_json_parser/bridge_routes.py` and `tests/test_bridge_routes.py`.

---

### Task 3: Frontend Bridge Contracts (`comfyBridge.ts` + Vitest)

**Files:**
- Modify: `Prompt_assistant/src/director/comfyBridge.ts`
- Test: `Prompt_assistant/src/director/__tests__/comfy_bridge.test.ts`

**Interfaces:**
- Produces:
  - `KeyframeEngine = "flux2_dev" | "minimax_h3"`
  - `GenerateClipKeyframePayload.engine?: KeyframeEngine`
  - `requestEditClipKeyframe(payload: EditClipKeyframePayload, baseUrl?, fetchImpl?)`
  - `requestExtractLastFrame(payload: ExtractLastFramePayload, baseUrl?, fetchImpl?)`

- [ ] **Step 1: Write failing tests in `comfy_bridge.test.ts`**

Test that:
1. `requestGenerateClipKeyframe` forwards `engine: "flux2_dev"` to `/director_bridge/generate_clip_keyframe`.
2. `requestEditClipKeyframe` posts `{ project_root, clip_id, prompt, prompt_zh, seed }` to `/director_bridge/edit_clip_keyframe`.
3. `requestExtractLastFrame` posts `{ project_root, source_video_rel_path, target_clip_id }` to `/director_bridge/extract_last_frame`.

- [ ] **Step 2: Run Vitest to verify RED**

Run: `npx vitest run src/director/__tests__/comfy_bridge.test.ts`
Expected: FAIL (`requestEditClipKeyframe is not a function`).

- [ ] **Step 3: Implement types & functions in `comfyBridge.ts` and verify GREEN**

Run: `npx vitest run src/director/__tests__/comfy_bridge.test.ts`
Expected: PASS.

---

### Task 4: Infinite Canvas UI (`DirectorCanvasBoard.vue`) + Full Verification & Push

**Files:**
- Modify: `Prompt_assistant/src/director/DirectorCanvasBoard.vue`

**Interfaces:**
- Consumes: `requestGenerateClipKeyframe` (`engine`), `requestEditClipKeyframe`, `requestExtractLastFrame`, `getOfficialEditSystemPrompt`, `buildOfficialEditUserMessage`, `sanitizeCompiledPromptForEngine`

- [ ] **Step 1: Upgrade `DirectorCanvasBoard.vue`**

1. Toolbar: add compact keyframe engine selector (`🏆 FLUX.2 首帧` / `🎨 H3 首帧`, default `flux2_dev`).
2. Shot card media header: add `🖼 首帧` / `🎬 视频` toggle pills when both or either exist, so users can always inspect/edit the keyframe even after rendering a video.
3. Shot card actions:
   - `🏆 生成/重抽首帧` (passes selected `keyframeEngine`, auto-attaches approved asset refs);
   - `⏮ 接上镜尾帧` (enabled when the previous clip in the episode has an approved or candidate MP4, calls `requestExtractLastFrame`, refreshes media & switches view to `🖼 首帧`);
   - `✏ 4步修首帧` (enabled when current clip has a keyframe; toggles a compact inline Chinese edit bar, compiles via `getOfficialEditSystemPrompt` when BYOK is configured or falls back to Chinese, calls `requestEditClipKeyframe`, polls via `pollJobUntilDone`, refreshes media).
4. Ensure `onClickGenerateSingleClip` continues placing `clipKeyframeRelPath(clip_id)` first in `ref_rel_paths` for both `Wan 2.2 I2V 14B` and `MiniMax-H3`.

- [ ] **Step 2: Run full verification on BOTH repos, privacy scan, commit & push**

- Backend: `uv run --with pytest pytest -q`, privacy scan (`0` hits), `git push origin main`.
- Frontend: `npx vitest run`, `npx tsc --noEmit`, `npm run build`, privacy scan (`0` hits), commit scoped files only, `git push origin main`.
