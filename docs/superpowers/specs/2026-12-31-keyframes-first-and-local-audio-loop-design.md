# 电影级短片本地闭环生产设计文档（一期：关键帧先导与首尾帧连贯 / 二期：本地全离线配音与剪映直出）

- **日期**：2026-12-31
- **目标用户与核心动机**：创作者希望使用当前工作台（`Prompt_assistant` 线上前端 + `PromptAssistant_H3_Kit` 本机 ComfyUI 桥接）**在零云端生图/配音费用的前提下，亲自制作并发布 1～2 部高水准完整短片**（如《剪纸世界》）。
- **核心架构约束**：
  - 全部模型权重、工程素材与渲染缓存严格落在 D 盘 HDD，**零写 C 盘**；
  - 保持“Cloudflare Pages 线上前端 + 本机 `127.0.0.1:8188` ComfyUI Bridge”的零部署轻架构；
  - 严格遵守 TDD 与最小增量改动，不破坏现有 128 项后端测试与 137 项前端测试。

---

## 一、方案选型与分期策略（Approaches）

我们评估了三条演进路线：
1. **路线 1（关键帧先导 + 轻量化剪映导出）**：优先攻克本地视频构图飘、人物比例失调、镜头跳切三大画面痛点，再对接剪映出片。
2. **路线 2（本地全离线配音 + 自动时长对齐 + 剪映草稿闭环）**：补齐旁白/角色语音、按语速自动校准镜头秒数、SRT 字幕与多轨成片导出。
3. **路线 3（开源平台化 / 通用工作流导入器）**：面向外部社区扩展，但短期不直接提升单部短片画质与出片效率。

**最终拍板**：放弃路线 3，合并执行 **路线 1（一期）→ 路线 2（二期）**。两期拆分为两个独立交付里程碑，先完整交付并实拍验证一期，再启动二期，避免一次性改面过大导致系统臃肿。

---

## 二、一期详细设计：无限画板「关键帧先导 + 4步局部修首帧 + 尾帧接首帧」

### 2.1 现有基线盘点（不重复造轮子）
代码核查发现，仓库已经具备以下基础：
- 后端 `bridge_routes.py` 已有 `POST /director_bridge/generate_clip_keyframe`（写入 `03_previz/_keyframes/<clip_id>.png`），但目前写死为 `MiniMax-H3-Image`，尚不支持 `FLUX.2 [dev]`；
- 后端已有 `build_flux2_dev_prompt_graph`（支持最多 6 张参考图）与 `build_qwen_edit_concept_graph`（4 步 Lightning 局部修图）；
- 前端 `DirectorCanvasBoard.vue` 已有 `clipKeyframeRelPath` 与 `🖼 生成首帧` 按钮，但缺少引擎切换、原地 4 步修首帧、抽取上一镜尾帧作首帧，以及视频生成后的首帧/视频双视图切换。

### 2.2 一期目标与非目标
- **目标（Goals）**：
  1. **旗舰首帧引擎升级**：`generate_clip_keyframe` 支持 `engine: "flux2_dev" | "minimax_h3"`（默认 `flux2_dev`，自动挂载该镜已定版的资产参考图，锁死画风、人物比例与构图）。
  2. **原地 4 步修首帧**：新增 `POST /director_bridge/edit_clip_keyframe`，直接调用本机 `Qwen-Image-Edit 4步 Lightning` 对当前镜头首帧进行局部修改（改动作、道具、文字、比例），自动覆盖更新或存候选并刷新预览。
  3. **上一镜尾帧接下一镜首帧**：新增 `POST /director_bridge/extract_last_frame`，使用本机 FFmpeg（零新增 Python 依赖）精准抽取指定已渲染视频的最后一帧 PNG，直接写入目标镜头的 `03_previz/_keyframes/<target_clip_id>.png`，彻底消灭连续镜头跳切。
  4. **无限画板镜头卡片双段式升级**：每张镜头卡片清晰展示 **首帧 / 视频双视图切换**（即使已出视频，仍可随时切回看首帧、修首帧或重抽首帧），并一键触发：`🏆 FLUX.2 首帧`、`⏮ 接上镜尾帧`、`✏ 4步修首帧`、`🎬 首帧驱动出视频 (Wan 2.2 / H3)`。
- **非目标（Non-Goals）**：
  - 一期不下载任何新模型权重（100% 复用 D 盘已有的 `FLUX.2 [dev]`、`Qwen-Edit 4步`、`Wan 2.2 I2V 14B`、`MiniMax-H3`）；
  - 一期不改动剧本/资产/分镜上游数据结构（`ManifestClip` 保持向后兼容）。
- **反目标（Anti-Goals）**：
  - 不允许在无限画板中堆砌过多复杂参数滑块（保持单卡操作不超过 4 个清晰按钮）；
  - 不允许跳过首帧校验或静默覆盖用户已定版视频。

### 2.3 后端接口契约（`PromptAssistant_H3_Kit`）

1. **升级 `POST /director_bridge/generate_clip_keyframe`**
   - 请求体新增可选字段：`engine?: "flux2_dev" | "minimax_h3"`（默认 `"flux2_dev"`）。
   - 当 `engine == "flux2_dev"` 时，复用 `build_flux2_dev_prompt_graph` 逻辑但输出到 `03_previz/_keyframes/<safe_clip_id>.png`（确保宽高对齐 16 的倍数，支持最多 6 张资产参考图 `ref_rel_paths`）。
   - 当 `engine == "minimax_h3"` 时，保持现有 `build_ma_clip_keyframe_prompt_graph` 行为不变（100% 向后兼容旧测试）。

2. **新增 `POST /director_bridge/edit_clip_keyframe`**
   - 请求体：`{ project_root, clip_id, prompt, prompt_zh?, seed? }`
   - 校验 `03_previz/_keyframes/<clip_id>.png` 存在，复用 `Qwen-Image-Edit 4步 Lightning` 构图器，将编辑后的新图原子保存回 `03_previz/_keyframes/<clip_id>.png`（同时在 `03_previz/_keyframes/_history/` 保留上一版备份以防误改）。
   - 返回：`{ ok: true, prompt_id, seed, expected_output_rel_path: "03_previz/_keyframes/<clip_id>.png" }`。

3. **新增 `POST /director_bridge/extract_last_frame`**
   - 请求体：`{ project_root, source_video_rel_path, target_clip_id }`
   - 路径安全校验（`resolve_safe_rel_path` 防止目录穿越），确认源 MP4 存在且非空；
   - 通过本机 `ffmpeg -sseof -0.15 -i <src_mp4> -update 1 -frames:v 1 -y <dst_png>`（若首试失败回退至标准尾帧提取）将最后一帧无损保存为 `03_previz/_keyframes/<target_clip_id>.png`；
   - 返回：`{ ok: true, keyframe_rel_path: "03_previz/_keyframes/<target_clip_id>.png", width, height }`。

### 2.4 前端交互契约（`Prompt_assistant`）

- **`comfyBridge.ts`**：
  - `requestGenerateClipKeyframe` 增加可选 `engine?: "flux2_dev" | "minimax_h3"`；
  - 新增 `requestEditClipKeyframe` 与 `requestExtractLastFrame`。
- **`DirectorCanvasBoard.vue`**：
  - 顶部工具条增加紧凑的 **首帧引擎选择**（`🏆 FLUX.2 首帧` / `🎨 H3 首帧`，默认 `FLUX.2`）；
  - 每张镜头卡片媒体区顶部增加 **「🖼 首帧 / 🎬 视频」双标签切换**（有视频时默认看视频，随时可切回看首帧）；
  - 镜头卡片操作区提供清晰的 4 步流：
    1. `🏆 生成/重抽首帧`（带当前镜关联资产参考图）
    2. `⏮ 接上镜尾帧`（当同集/同场上一镜已有视频时高亮可用，一键抽尾帧为本镜首帧）
    3. `✏ 4步修首帧`（当前镜已有首帧时可用，展开 1 行中文修图指令框，自动走 `getOfficialEditSystemPrompt()` 编译并原地精修首帧）
    4. `▶ 首帧驱动视频`（按顶部所选 `Wan 2.2 I2V 14B` 或 `MiniMax-H3` 渲染动态视频，已有首帧时强制把首帧放在 `ref_rel_paths[0]`）。

---

## 三、二期蓝图（一期验收后启动）：本地全离线配音 + 自动对齐 + 剪映草稿直出

二期将围绕 **“零云端费用、全本地离线出成片”** 展开（届时单独出细化实施计划）：
1. **本地离线中文 TTS 引擎**：在 D 盘部署轻量开源中文高拟真配音模型（首选 `IndexTTS` 或 `CosyVoice`，支持 3–10 秒参考音频克隆角色/旁白音色），暴露 `POST /director_bridge/generate_narration`，每镜输出 `04_audio/<clip_id>.wav` 并返回精确音频时长（秒）。
2. **语速驱动镜头秒数校准**：网页端读取实测旁白时长，一键建议或自动同步每镜 `frames`（确保台词不截断、不留大段死寂）。
3. **字幕与剪映草稿一键直出**：新增 `POST /director_bridge/export_jianying_draft`，自动将所有已定版镜头视频（视频轨）、本地旁白 WAV（音频轨）及精确时间码 SRT（字幕轨）打包为标准剪映草稿目录，在剪映里打开即可直接配 BGM、微调转场与调色导出发布。

---

## 四、留给实施阶段决定的工程细节
- `ffmpeg` 可执行文件探测顺序（优先系统 PATH，其次 ComfyUI 内置 / `imageio_ffmpeg` 路径）；
- `extract_last_frame` 对超短 MP4（< 0.5 秒）的回退提取参数；
- 镜头卡片修首帧微调输入框的折叠与键盘快捷键体验。
