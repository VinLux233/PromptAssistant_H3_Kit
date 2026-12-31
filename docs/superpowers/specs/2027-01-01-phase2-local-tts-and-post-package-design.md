# 二期设计文档：D 盘本地离线中文 TTS + 语速校准镜头秒数 + 剪映 12.2 剪辑包一键直出

- **日期**：2027-01-01
- **目标**：在不产生任何云端配音费用、不污染 ComfyUI Python 环境、不写 C 盘的前提下，把「🧩 无限画板」补齐成真正能输出**有声、有字幕、可进剪映 12.2 分轨精剪**的电影短片闭环。
- **实机环境前提**：
  - 本机剪映为 **12.2.0.15103**（6.0+ 已加密 `draft_content.json`），因此采用 **FCPXML 1.9 多轨工程 + 毫秒级 SRT 字幕 + 带声粗剪 MP4** 三件套剪辑包，100% 兼容剪映 12.2 与达芬奇，彻底规避加密草稿报错。
  - D 盘剩余空间充裕（> 3 TB），模型与隔离运行环境全落 D 盘。

---

## 一、本地离线中文 TTS 架构（`Kokoro-82M-v1.1-zh` + `sherpa-onnx`）

### 1.1 零显存、零冲突部署
- **模型包**：`k2-fsa/sherpa-onnx` 官方发布的 `kokoro-multi-lang-v1_1`（约 330 MB，基于 `Kokoro-82M-v1.1-zh`，24kHz，内置 100 个中文男女音色 `zf` 3–57 / `zm` 58–102）。
- **落盘位置**：D 盘 ComfyUI 共享模型目录 `models/tts/kokoro-multi-lang-v1_1/`；运行器使用独立轻量虚拟环境或 `uv` 隔离 `sherpa-onnx`（纯 ONNX CPU 推理，**0 显存占用**，与 `FLUX.2 [dev]` / `Wan 2.2` 并行不 OOM）。
- **路径配置（零硬编码个人路径）**：后端通过环境变量 `DIRECTOR_TTS_MODEL_DIR` / `DIRECTOR_TTS_PYTHON` 或自动探测 ComfyUI `models/tts/kokoro-multi-lang-v1_1` 定位模型，仓库代码中不出现任何本机盘符。

### 1.2 精选电影旁白音色预设
内置 6 个高辨识度中文音色预设（前端下拉即选，支持语速 `0.8x ~ 1.25x`）：
- `zm_009` (`sid=58`)：沉稳叙事男声（纪录片/国风旁白推荐）
- `zm_010` (`sid=59`)：磁性低沉男声
- `zm_025` (`sid=74`)：清亮少年男声
- `zf_001` (`sid=3`)：温润讲述女声（故事旁白推荐）
- `zf_002` (`sid=4`)：清雅古风女声
- `zf_018` (`sid=20`)：干练现代女声

---

## 二、后端接口契约（`PromptAssistant_H3_Kit`）

### 2.1 新增 `POST /director_bridge/generate_narration`
- **请求体**：`{ project_root, clip_id, text, speaker_id?: number, speed?: number, fps?: number }`
- **行为**：
  1. 校验 `project_root` 与 `clip_id`，非空 `text`；
  2. 调用本地隔离 `sherpa-onnx` 合成 24kHz 16-bit PCM WAV 至 `project_root/04_audio/<clip_id>.wav`；
  3. 用 Python 标准库 `wave` 精确读取 `duration_sec`，并计算建议视频帧数：`recommended_frames = clamp(round((duration_sec + 0.4) * fps), 48, 240)`；
  4. 返回 `{ ok: true, audio_rel_path: "04_audio/<clip_id>.wav", duration_sec, recommended_frames, speaker_id, speed }`。
- **同步扩展 `scan_project_media`**：在 `clips[clip_id]` 中新增 `audio: "04_audio/<clip_id>.wav" | null` 字段，并在根节点新增 `post_package: { mp4, srt, fcpxml } | null`。

### 2.2 新增 `POST /director_bridge/export_post_package`
- **请求体**：
  ```json
  {
    "project_root": "...",
    "project_title": "剪纸世界",
    "fps": 24,
    "clips": [
      { "clip_id": "SH01_C01", "video_rel_path": "03_previz/SH01_C01.mp4", "audio_rel_path": "04_audio/SH01_C01.wav", "narration_zh": "瓦缝间一线金箔光尘正往下漏..." }
    ]
  }
  ```
- **输出目录**：`project_root/05_post_package/`
  1. **`subtitles.srt`**：纯 Python 生成的标准 UTF-8 SRT 字幕（按每镜实际视频时长精确累加起止时间码 `HH:MM:SS,mmm --> HH:MM:SS,mmm`）；
  2. **`timeline.fcpxml`**：标准 Final Cut Pro XML 1.9 多轨工程（V1 顺序视频轨 + A1 旁白 WAV 独立音轨，可直接导入剪映 12.2 / 达芬奇）；
  3. **`rough_cut_narrated.mp4`**：本机 FFmpeg 将所有片段视频与对应旁白 WAV 自动对轨混音（无旁白镜头自动补同长静音轨），一次输出可播放的带声粗剪成片。
- **返回**：`{ ok: true, mp4_rel_path, srt_rel_path, fcpxml_rel_path, total_duration_sec, clip_count }`。

---

## 三、前端交互升级（`Prompt_assistant`）

1. **`comfyBridge.ts`**：
   - 新增 `NARRATION_VOICE_PRESETS`、`requestGenerateNarration`、`requestExportPostPackage`；
   - `ProjectMediaScan` 扩展 `clips[id].audio` 与 `post_package`。
2. **`DirectorCanvasBoard.vue`**：
   - **顶部/粗剪控制区**：新增旁白音色选择器（6 音色 + 语速）与 **`🎙 一键生成全集旁白`** 按钮；
   - **每张镜头卡片**：
     - 旁白输入框右侧增加 **`🎙 配音`** 按钮；
     - 已生成旁白时显示迷你 `<audio controls>` 试听条 + 实测时长徽标（如 `4.2s`）；
     - 若旁白时长大于当前镜头设定秒数，自动高亮显示 **`⏱ 校准为 Xs`** 按钮（一键更新 `clip.frames` 并标提示，确保台词不被截断）；
   - **粗剪成片卡片**：新增 **`📦 一键导出剪映剪辑包 (带声MP4 + SRT + FCPXML)`**，导出完成后可直接在画布试听带声成片，并展示 `05_post_package/` 路径一键复制打开。

---

## 四、实施顺序
1. **环境就绪**：下载 `kokoro-multi-lang-v1_1`（~330 MB）至 D 盘 `models/tts/` 并建 D 盘独立 `sherpa-onnx` 虚拟环境 + 1 句中文实测验证；
2. **后端 TDD**：在 `PromptAssistant_H3_Kit` 新增 `post_package.py`（纯函数 SRT + FCPXML 生成器）与 `bridge_routes.py` 两个新路由 + 全量 pytest；
3. **前端 TDD**：扩展 `comfyBridge.ts` 与 `DirectorCanvasBoard.vue` + 全量 vitest / tsc / build；
4. **双端验收推送**：隐私扫描 0 命中，推送 `origin/main`。
