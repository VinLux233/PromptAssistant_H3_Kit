# PromptAssistant_H3_Kit

**PromptAssistant_H3_Kit** 是面向 MiniMax-H3 单镜影视工作流的独立开源轻量工具包（**MIT License**），与前端策划工具 [`Prompt_assistant`](https://github.com/VinLux233/Prompt_assistant) 解耦。  
本仓库**仅包含纯文本代码、JSON 契约、ComfyUI 离线解析节点、4 套原子工作流与独立后处理脚本**，绝不打包 ComfyUI 本体、Tela 二进制或任何模型权重文件。

---

## AI 智能体一键部署（跨任意电脑通用）

将本仓库克隆到任意装有 ComfyUI 的 Windows / Linux / macOS 电脑后，你可以直接把下面这段标准提示词复制给任意本地 AI 编码智能体（如 **Cursor / Claude Code / Antigravity**），由它自动完成只读体检、定档与安全部署：

```text
请帮我在这台电脑上部署当前仓库 PromptAssistant_H3_Kit：
1. 先只读运行 `python setup/preflight_check.py --json`（如已知 ComfyUI 路径可附加 `--comfyui-root <路径>` 与 `--models-dir <路径>`），解析本机 GPU 显存、系统内存、推荐档位（flagship_24g / balanced_16g / entry_8g）、缺失模型体积、磁盘盈余与虚拟内存状态，并向我汇报体检结论。
2. 严禁修改或重装 ComfyUI 的 torch / cuda / numpy 核心依赖，严禁把模型权重或输出目录放到小容量系统盘 SSD。
3. 经我确认目标 ComfyUI 路径后，先运行 `setup/install_deps.bat <COMFYUI_ROOT> --dry-run`（Linux/macOS 用 `install_deps.sh`）核对无误再执行安装。
4. 仅列出当前档位缺失的官方模型下载地址与放置目录（依据 `setup/models_manifest.json`），经我确认后再协助下载；若定档为 `entry_8g` 且页面文件不足 32–48 GB，请提醒我手动调整虚拟内存，不要擅自改系统注册表。
```

---

## 3 步快速上手

### 第 1 步：安装 ComfyUI 插件与工作流（零核心依赖改动）
本工具包严禁修改或重装 ComfyUI 的 `torch` / `cuda` / `numpy` 环境。先使用 `--dry-run` 预览，再执行安全拷贝（或加 `--link` 创建软链接/目录联接）：

```powershell
# Windows（预览 -> 拷贝安装）
.\setup\install_deps.bat "<COMFYUI_ROOT>" --dry-run
.\setup\install_deps.bat "<COMFYUI_ROOT>"

# 若希望随仓库同步更新，可改用目录联接（Junction）：
.\setup\install_deps.bat "<COMFYUI_ROOT>" --link
```

```bash
# Linux / macOS
./setup/install_deps.sh "<COMFYUI_ROOT>" --dry-run
./setup/install_deps.sh "<COMFYUI_ROOT>"
```

安装完成后，会在 `<COMFYUI_ROOT>` 写入两处文件：
- `custom_nodes/director_json_parser/`（7 个离线节点 + 只读前端预览扩展）
- `user/default/workflows/Director_H3_Kit/`（5 套即拖即用工作流 JSON）

### 第 2 步：按硬件档位准备模型（强烈建议 SSD 装程序 + HDD 放模型与项目）
查阅 [setup/models_manifest.json](setup/models_manifest.json)，按你的显卡显存档位从官方仓库下载对应权重，并放置到 ComfyUI 模型目录（建议将 `models/`、缓存与项目渲染目录放在大容量机械硬盘 HDD 上，避免耗尽系统盘 SSD）：

| 硬件档位 (`hardware_tier`) | 显存 / 内存要求 | 视觉参考上限 | 推荐默认规格 | 关键防坑约束 |
| :--- | :--- | :---: | :---: | :--- |
| **`flagship_24g`** | 24GB VRAM / 64GB RAM | `<= 9` 张 | `1152×640 @ 124f` | INT8 权重可全驻留显存，支持 `pdd_8step` / `turbo_4step` |
| **`balanced_16g`** | 16GB VRAM / 48GB RAM | `<= 9` 张 | `896×512 @ 107f` | 推荐 `pdd_8step` + 块卸载；生图可选 `FLUX.1-schnell` |
| **`entry_8g`** | 8GB VRAM / 32GB RAM | **`<= 3` 张** | `768×448 @ 73f` | 需配置 **32–48 GB 虚拟内存**，**禁止 `accel_cache_only`** |

### 第 3 步：运行全链路（前端策划 → ComfyUI 生成 → 2K 超分与粗剪）
1. 在 `Prompt_assistant` 的「🎬 导演工作台」完成创意共创、剧本、资产与分镜编排，点击「导出可读 ZIP」并解压至本地项目文件夹（如 `./my_project/`）。
2. 重启/刷新 ComfyUI，依次运行 `Director_H3_Kit/` 中的原子工作流：
   - **视觉资产双轨抽卡**（均共用 `DirectorManifestBrowser` → `DirectorAssetPicker` → `DirectorAssetSaver`，自动建目录、跳过 `voice` 并按资产名递增落盘）：
     - **`01_asset_gen.json`（标准高精默认轨 · MiniMax-H3-Image INT8）**：2048px 高细节定妆，与 H3 Ref2VA 共享 `qwen3vl_32b` 编码器，零额外模型依赖。
     - **`01b_asset_gen_zimage_fast.json`（可选极速抽卡轨 · Z-Image-Turbo BF16）**：8 步 `res_multistep / simple` + `AuraFlow shift=3`，3090 Ti 实测约 **18.7s/张**、RAM 峰值约 24.5 GiB，适合高频多版抽卡探索（需在 `setup/models_manifest.json` 选装可选 Z-Image-Turbo 扩展权重）。
   - **`03_h3_ref2va.json`**（或 **`02_h3_fl2va.json`**）：`DirectorShotPicker` 原生支持 `ALL_SEQUENTIAL` 一键按序串行跑完全部镜头，归档至 `03_previz/` 或 `04_final_shots/` 并自动触发粗剪预览。
   - **`04_rough_cut.json`**：随时按清单顺序手动重拼 `06_export/rough_cut_preview.mp4`。

> **3090 Ti 实测工程提示（T3.1）**：使用 `01_asset_gen.json`（`MiniMax-H3-Image` INT8）连续批量出图时，建议采用单张队列并及时释放显存（Unload Models / Free Memory），避免在 24GB 显存下触发 Windows WDDM 共享显存换页导致后续单张耗时激增；高频快速试稿优先选用 `01b_asset_gen_zimage_fast.json`。
3. 需要交付 2K 超分与音画淡入淡出粗剪时，运行离线后处理批脚本：

```powershell
# 先 dry-run 预览完整命令链（零副作用）
python post/run_upscale_and_roughcut.py --project-root ./my_project --stage final --dry-run

# 实际执行 2K 超分（auto 在无 Tela 超分权重时自动降级为 ffmpeg_lanczos 长边 2048 + CRF 16）+ 0.35s 音画淡入淡出
python post/run_upscale_and_roughcut.py --project-root ./my_project --stage final --upscale-backend auto --crossfade-sec 0.35
```

---

## 仓库目录与核心组件

```text
PromptAssistant_H3_Kit/
├── schema/project_manifest.v1_1.schema.json    # 跨端冻结的 v1.1 清单契约
├── custom_nodes/director_json_parser/          # ComfyUI 离线解析插件（零网络端口）
│   ├── manifest_core.py                        # 纯离线解析、路径安全校验与磁盘真相校验库
│   ├── nodes.py                                # 7 个 ComfyUI 自定义节点
│   └── web/manifest_browser_preview.js         # 只读摘要面板与下拉联动脚本
├── workflows/                                  # 5 套原子工作流 JSON（零绝对盘符路径）
│   ├── 01_asset_gen.json                       # MiniMax-H3-Image 标准高精默认轨
│   ├── 01b_asset_gen_zimage_fast.json          # Z-Image-Turbo 可选极速抽卡轨
│   ├── 02_h3_fl2va.json
│   ├── 03_h3_ref2va.json
│   └── 04_rough_cut.json
├── post/run_upscale_and_roughcut.py            # 2K 超分 + xfade/acrossfade 离线批处理脚本
├── setup/                                      # 安装脚本（.bat/.sh）与三档硬件模型清单
└── tests/                                      # pytest 全套单元测试与 9 份跨端共用夹具
```

### 7 个 ComfyUI 自定义节点
1. `DirectorManifestBrowser`：读取并校验 `project_manifest.json`，支持 `auto_create_dirs` 自动建齐项目目录，并向前端推送资产/分轨镜头下拉列表及 `prompt_zh` 中文预览字典。
2. `DirectorAssetPicker`：自动跳过 `type == "voice"`，按 ID 或索引选择视觉资产；支持节点内原词预览、一键拉取覆盖、`prompt_append` 追加、`zh_to_en_mode`（默认 `"off"` 纯离线直通）及 `save_override_to_manifest`（修改中文仅写回 `prompt_zh`，绝不破坏原英文 `prompt`）。
3. `DirectorAssetSaver`：按 `<project_root>/01_assets/_candidates/<asset_id>/<asset_id>_0001.png` 递增落盘，可选同步定版。
4. `DirectorShotPicker`：支持 `ALL / Ref2VA / FL2VA` 过滤、`previz / final` 阶段切换、原生 `OUTPUT_IS_LIST`（`ALL_SEQUENTIAL` / `SINGLE_SHOT`）逐镜串行执行，以及节点内微调与 `zh_to_en_mode`（多镜批跑自动开启防误伤护栏）。
5. `DirectorLoadRefImage`：直接从项目目录读取 `ref_asset_paths_json` 指向的定版参考图，无需拷贝至 ComfyUI 全局 `input/`。
6. `DirectorVideoArchive`：从 `VHS_VideoCombine` 输出中优先提取 `-audio.mp4` 并以干净单 `.mp4` 后缀归档至项目目录。
7. `DirectorRoughCutPreview`：支持 `INPUT_IS_LIST`，严格按 `manifest["clips"]` 原始顺序拼接成片至 `06_export/rough_cut_preview.mp4`。

### 可选节点内中译英配置（默认 `"off"` 纯离线）
- `DirectorAssetPicker` 与 `DirectorShotPicker` 默认 `zh_to_en_mode = "off"`：**100% 纯离线零网络请求**，直接将中文/英文原词直通给本机 Qwen3 编码器；若清单为「纯中文敏捷包」（`prompt` 为空）则自动回退读取 `prompt_zh`。
- 如需在节点内将现场修改的中文自动编译为英文，可将 `zh_to_en_mode` 切为 `"translate_via_llm"` 并设置以下环境变量（支持本机 Ollama 或任意 OpenAI 兼容接口；未配置或网络异常时自动脱敏记录警告并温和回退原文，绝不阻断出图）：
  - `DIRECTOR_LLM_BASE_URL`：接口基地址（如本机 Ollama `http://127.0.0.1:11434/v1`）
  - `DIRECTOR_LLM_API_KEY`：API 密钥（本机 Ollama 可留空；严禁写入清单或工作流 JSON）
  - `DIRECTOR_LLM_MODEL`：模型名（默认 `qwen2.5:7b`）
- **双轨翻译策略**：
  - `DirectorAssetPicker`（`prompt_kind="asset"`）：编译为单段流畅的电影级英文生图自然段，不含 H3 视频三段标签。
  - `DirectorShotPicker`（`prompt_kind="shot_h3_ir"`）：严格保留 MiniMax-H3 三段式结构（`integrated_multimodal_description:` / `overall_soundscape:` / `non_diegetic_music:`）、`[Shot N]`、`(S1)/(S2)`、资产 ID 及引号内中文台词原文；若模型输出破坏结构则自动回退原文。

---

## 本地开发与测试

```powershell
uv run --with pytest pytest -v
```

---

## 上游组件协议与商用合规说明

> **免责声明**：本仓库自身代码与 JSON 契约采用 **MIT License** 开源，不包含任何上游二进制或模型权重。以下协议摘要仅供参考，**实际商用与分发请务必以各上游官方仓库最新 LICENSE 原文为准**。

| 组件 / 权重 | 所属关系 | 协议类型 | 合规说明 |
| :--- | :--- | :--- | :--- |
| **PromptAssistant_H3_Kit**（本仓库） | 本项目 | **MIT** | 纯文本插件/脚本/契约，允许自由修改与商用 |
| **ComfyUI** | 外部独立安装 | **GPL-3.0** | 严禁打包进本仓库；用户自行安装运行 |
| **MiniMax-H3 底座与 VAE** | 外部官方下载 | **MiniMax 社区协议** | 请核对 MiniMaxAI 官方模型仓库的商用与衍生条款 |
| **MiniMax-H3 PDD 加速权重** | 外部官方下载 | **Apache-2.0** | 宽松开源协议，需保留版权与声明 |
| **Tela 独立推理引擎（可选）** | 外部独立安装 | **BUSL-1.1** | 商业源码许可（存在免费营收上限），严禁打包进本仓库 |
| **FLUX.1 [schnell]（可选生图替代）** | 外部官方下载 | **Apache-2.0** | 商用友好生图底座；本仓库不内置任何非商用默认权重 |
