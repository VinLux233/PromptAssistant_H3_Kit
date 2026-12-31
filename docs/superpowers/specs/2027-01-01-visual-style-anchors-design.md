# 全片视觉风格锚点（Style Anchors ×2）与多图分工防串图设计文档

- **日期**：2027-01-01
- **核心痛点**：创作者在概念工作台确认了第一张角色/场景特写的高水准画风后，后续生成**角色三视图**、**道具**或**其他场景**时，仅靠文字画风锁无法像素级继承材质、笔触与色彩氛围；若直接把特写图当普通参考图传入，又容易把原图的构图和杂乱背景带串。
- **方案选型**：采用 **方案 C（两阶段）** 的第一阶段——零下载、零训练，直接在概念工作台落地 **双槽视觉风格锚点（1 张材质笔触 + 1 张色彩氛围）+ 官方多图分工协议**，驱动本机 `FLUX.2 [dev]`（最多 6 图参考）与 `MiniMax-H3`（最多 4 图参考）；未来长篇连载时，画廊中按此协议产出的高一致定稿图可直接作为 LoRA 训练集。

---

## 一、目标、非目标与防坑约束

- **目标（Goals）**：
  1. 在 **🎨 概念工作台** 支持将任意画廊图一键设为 **`🖌 材质笔触锚点（槽位 1）`** 或 **`🎨 色彩氛围锚点（槽位 2）`**，按概念库目录持久化保存；
  2. 提供 **3 种多图分工生成模式**，彻底解决“带参考图就串构图/串背景”：
     - **`🏞 新场景 / 道具` (`new_scene`)**：严格继承锚点图的媒介、材质肌理与色彩打光，**完全弃用锚点图的主体与构图**，重画全新场景/道具；
     - **`👤 角色三视图` (`character_turnaround`)**：继承锚点图的材质与配色，锁定主体参考图（如角色定妆脸）的五官发型，**彻底剥离锚点图环境背景**，在纯净中性棚拍底上输出正/侧/背全身三视图；
     - **`🎭 自由演进` (`free_evolve`)**：自然融合风格锚点与所有参考图。
  3. **自动防错联动**：
     - 设为画风锚点或开启锚点锁时，若当前引擎为不支持参考图的 `Z-Image-Turbo`，自动切换为 **`🏆 FLUX.2 [dev]`** 并给出明确提示；
     - 从导演台/无限画板通过资产工坊联动进入概念工作台时，按资产类型自动预选分工模式（`character` → `👤 角色三视图`，`scene/prop` → `🏞 新场景/道具`）。
- **非目标（Non-Goals）**：
  - 本期不改动 ComfyUI 后端代码、不下载新权重、不需要重启 ComfyUI（100% 复用现有 `/director_bridge/generate_concept` 的 `ref_rel_paths` 多图参考能力）；
  - 本期不实现 LoRA 本地训练脚本（留作方案 C 第二阶段按需开启）。
- **反目标（Anti-Goals）**：
  - 不允许把用户手动挂的“角色面部参考图”挤掉——锚点图占前 1～2 位，主体/面部参考图紧随其后并按编号清晰写入分工指令。

---

## 二、核心数据结构与纯函数契约（`Prompt_assistant`）

### 2.1 `src/director/conceptBridge.ts`
- 新增类型与持久化函数：
  - `StyleAnchorSlot = "texture" | "color"`
  - `StyleTargetMode = "new_scene" | "character_turnaround" | "free_evolve"`
  - `StyleAnchorRef = { conceptId: string; relPath: string }`
  - `StyleAnchorsState = { enabled: boolean; texture: StyleAnchorRef | null; color: StyleAnchorRef | null; targetMode: StyleTargetMode }`
  - `loadStyleAnchors(conceptRoot, storage?)` / `saveStyleAnchors(conceptRoot, state, storage?)`（按 `conceptRoot` 分桶存 `localStorage`）。

### 2.2 `src/director/modelPromptCompiler.ts`
- 新增纯函数 **`composeStyleAnchorExecution(input)`**：
  - 输入：`{ basePrompt, engine, anchors, subjectRefRelPaths, targetMode }`
  - 输出：`{ finalPrompt: string; finalRefRelPaths: string[]; anchorCount: number }`
  - 行为：
    1. 若 `!anchors.enabled` 或引擎不支持参考图（`z_image_turbo`）或双槽均为空：原样透传 `basePrompt` 与 `subjectRefRelPaths`；
    2. 否则按顺序组装去重参考图列表：`[texture?.relPath, color?.relPath, ...subjectRefRelPaths]`（截断至引擎上限 `maxRefs`）；
    3. 根据实际存在的槽位（仅材质 / 仅色彩 / 材质+色彩）与是否有主体参考图，生成精确引用 `Image 1` / `Image 2` / `Image 3+` 的英文分工前置指令，拼接到 `basePrompt` 之前。

### 2.3 `src/director/ConceptStudio.vue`
- **右侧详情栏**：新增双按钮 **`🖌 设为材质锚点`** / **`🎨 设为色彩锚点`**（高亮显示当前图是否已绑定某槽位）；
- **左侧控制栏**：新增紧凑 **`🔒 全片画风锚点（最多 2 张）`** 区块：
  - 开关勾选 + 2 个带缩略图与清除按钮的锚点槽位（`材质笔触`、`色彩氛围`）；
  - 3 选 1 分工模式胶囊（`🏞 新场景/道具`、`👤 角色三视图`、`🎭 自由演进`）；
  - 点击「🚀 立即出图」时自动经 `composeStyleAnchorExecution` 合成最终 `prompt` 与 `refRelPaths`。
