import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

function findTargetNodes(sourceNode, targetType) {
  const graph = sourceNode?.graph || app.graph;
  if (!graph) {
    return [];
  }

  const linked = [];
  const manifestOut = sourceNode?.outputs?.[0];
  if (manifestOut && Array.isArray(manifestOut.links)) {
    for (const linkId of manifestOut.links) {
      const link = graph.links?.[linkId];
      if (!link) continue;
      const target = graph.getNodeById?.(link.target_id);
      if (target && target.type === targetType) {
        linked.push(target);
      }
    }
  }
  if (linked.length > 0) {
    return linked;
  }

  return (graph._nodes || []).filter((n) => n && n.type === targetType);
}

function stripChoicePrefix(value) {
  const s = String(value || "").trim().replace(/^\[\d+\/\d+\]\s*/, "");
  if (s.includes(" | ")) return s.split(" | ")[0].trim();
  if (s.includes(" [")) return s.split(" [")[0].trim();
  return s;
}

function unwrapSinglePayload(raw) {
  return Array.isArray(raw) ? raw[0] : raw;
}

function ensurePromptPreviewWidgets(node, mode) {
  if (!node || !Array.isArray(node.widgets)) {
    return null;
  }

  let previewWidget = node.widgets.find((w) => w && w.name === "manifest_prompt_preview");
  if (!previewWidget) {
    previewWidget = ComfyWidgets["STRING"](
      node,
      "manifest_prompt_preview",
      ["STRING", { multiline: true }],
      app
    ).widget;
    if (previewWidget.inputEl) {
      previewWidget.inputEl.readOnly = true;
      previewWidget.inputEl.style.opacity = "0.85";
      previewWidget.inputEl.placeholder = "运行 ManifestBrowser 后将在此实时显示所选原词";
    }
    previewWidget.serialize = false;
  }

  const buttonName = "📋 拉取原词到覆盖框";
  let pullBtn = node.widgets.find((w) => w && w.name === buttonName);
  if (!pullBtn && typeof node.addWidget === "function") {
    pullBtn = node.addWidget("button", buttonName, null, () => {
      const overrideWidget = node.widgets?.find((w) => w && w.name === "prompt_override");
      const baseText =
        typeof node._directorCurrentBasePrompt === "string" && node._directorCurrentBasePrompt
          ? node._directorCurrentBasePrompt
          : String(previewWidget?.value || "");
      if (overrideWidget && baseText) {
        overrideWidget.value = baseText;
        overrideWidget.callback?.(baseText);
        node.setSize?.(node.computeSize());
        node.setDirtyCanvas?.(true, true);
      }
    });
    pullBtn.serialize = false;
  }

  bindPromptPreviewHooks(node, mode);
  return previewWidget;
}

function resolveSelectedId(node, idWidgetName, choicesList, promptMap) {
  const idWidget = node.widgets?.find((w) => w && w.name === idWidgetName);
  const rawChoice = stripChoicePrefix(idWidget?.value);
  if (rawChoice) {
    return rawChoice;
  }

  const idxWidget = node.widgets?.find((w) => w && w.name === "index");
  const idx = Number.isInteger(idxWidget?.value) ? idxWidget.value : Number(idxWidget?.value || 0);

  if (Array.isArray(choicesList)) {
    const nonEmpty = choicesList.filter((c) => typeof c === "string" && c.trim() !== "");
    if (idx >= 0 && idx < nonEmpty.length) {
      return stripChoicePrefix(nonEmpty[idx]);
    }
  }
  if (promptMap && typeof promptMap === "object") {
    const keys = Object.keys(promptMap);
    if (idx >= 0 && idx < keys.length) {
      return keys[idx];
    }
  }
  return "";
}

function refreshPromptPreview(node, mode) {
  const previewWidget = ensurePromptPreviewWidgets(node, mode);
  if (!previewWidget) {
    return;
  }

  let promptMap = null;
  let idWidgetName = "asset_id";
  let choicesList = null;

  if (mode === "asset") {
    promptMap = node._directorAssetPrompts;
    idWidgetName = "asset_id";
    choicesList = node._directorAssetChoices;
  } else {
    promptMap = node._directorClipPrompts;
    idWidgetName = "clip_id";
    const trackWidget = node.widgets?.find((w) => w && w.name === "track_filter");
    const track = trackWidget?.value || "ALL";
    const byTrack = node._directorClipChoicesByTrack;
    if (byTrack && typeof byTrack === "object" && Array.isArray(byTrack[track])) {
      choicesList = byTrack[track];
    } else {
      choicesList = node._directorAllClipChoices;
    }
  }

  if (!promptMap || typeof promptMap !== "object") {
    return;
  }

  const selectedId = resolveSelectedId(node, idWidgetName, choicesList, promptMap);
  const basePrompt = selectedId && Object.prototype.hasOwnProperty.call(promptMap, selectedId)
    ? String(promptMap[selectedId] || "")
    : "";

  node._directorCurrentBasePrompt = basePrompt;
  previewWidget.value = basePrompt;
  node.setSize?.(node.computeSize());
  node.setDirtyCanvas?.(true, true);
}

function bindPromptPreviewHooks(node, mode) {
  if (!node || node._directorPromptHooksBound || !Array.isArray(node.widgets)) {
    return;
  }
  const watchNames = mode === "asset" ? ["asset_id", "index"] : ["clip_id", "index"];
  for (const name of watchNames) {
    const widget = node.widgets.find((w) => w && w.name === name);
    if (!widget) continue;
    const origCallback = widget.callback;
    widget.callback = function () {
      const res = origCallback?.apply(this, arguments);
      refreshPromptPreview(node, mode);
      return res;
    };
  }
  node._directorPromptHooksBound = true;
}

function applyComboChoices(node, widgetName, choices) {
  if (!node || !Array.isArray(node.widgets) || !Array.isArray(choices) || choices.length === 0) {
    return;
  }
  const widget = node.widgets.find((w) => w && w.name === widgetName);
  if (!widget) {
    return;
  }

  widget.type = "combo";
  widget.options = { ...(widget.options || {}), values: choices };

  const current = typeof widget.value === "string" ? widget.value.trim() : "";
  if (choices.includes(current)) {
    widget.value = current;
  } else if (current) {
    const rawId = stripChoicePrefix(current);
    const matched = choices.find((c) => c && stripChoicePrefix(c) === rawId);
    widget.value = matched ?? choices[0] ?? "";
  } else {
    widget.value = choices[0] ?? "";
  }

  node.setSize?.(node.computeSize());
  node.setDirtyCanvas?.(true, true);
}

function syncShotPickerDropdown(picker) {
  const byTrack = picker?._directorClipChoicesByTrack;
  const trackWidget = picker?.widgets?.find((w) => w && w.name === "track_filter");
  const track = trackWidget?.value || "ALL";
  // Strictly use the track-specific list so FL2VA clips never bleed into Ref2VA (and vice versa).
  let choices = null;
  if (byTrack && typeof byTrack === "object") {
    if (Array.isArray(byTrack[track])) {
      choices = byTrack[track];
    } else {
      choices = [""];
    }
  } else if (Array.isArray(picker?._directorAllClipChoices)) {
    choices = picker._directorAllClipChoices;
  }
  if (Array.isArray(choices) && choices.length > 0) {
    applyComboChoices(picker, "clip_id", choices);
  }
  refreshPromptPreview(picker, "clip");
}

function bindTrackFilterSync(picker) {
  if (!picker || picker._directorTrackHooked || !Array.isArray(picker.widgets)) {
    return;
  }
  const trackWidget = picker.widgets.find((w) => w && w.name === "track_filter");
  if (!trackWidget) {
    return;
  }
  const origCallback = trackWidget.callback;
  trackWidget.callback = function () {
    const res = origCallback?.apply(this, arguments);
    syncShotPickerDropdown(picker);
    return res;
  };
  picker._directorTrackHooked = true;
}

app.registerExtension({
  name: "DirectorJSON.ManifestBrowserPreview",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name === "DirectorAssetPicker" || nodeData.name === "DirectorShotPicker") {
      const mode = nodeData.name === "DirectorAssetPicker" ? "asset" : "clip";
      const origOnNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        const res = origOnNodeCreated?.apply(this, arguments);
        ensurePromptPreviewWidgets(this, mode);
        return res;
      };

      const origOnExecuted = nodeType.prototype.onExecuted;
      nodeType.prototype.onExecuted = function (message) {
        origOnExecuted?.apply(this, arguments);
        const previewWidget = ensurePromptPreviewWidgets(this, mode);
        if (previewWidget && Array.isArray(message?.base_prompt) && message.base_prompt.length > 0) {
          const baseText = String(message.base_prompt[0] || "");
          this._directorCurrentBasePrompt = baseText;
          previewWidget.value = baseText;
          this.setSize?.(this.computeSize());
          this.setDirtyCanvas?.(true, true);
        }
      };
      return;
    }

    if (nodeData.name !== "DirectorManifestBrowser") {
      return;
    }

    const origOnExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      origOnExecuted?.apply(this, arguments);

      const summary = Array.isArray(message?.summary) ? message.summary.join("\n") : "";
      let previewWidget = this.widgets?.find((w) => w.name === "manifest_summary_preview");
      if (!previewWidget) {
        previewWidget = ComfyWidgets["STRING"](
          this,
          "manifest_summary_preview",
          ["STRING", { multiline: true }],
          app
        ).widget;
        previewWidget.inputEl.readOnly = true;
        previewWidget.inputEl.style.opacity = "0.85";
        previewWidget.serialize = false;
      }

      previewWidget.value = summary;
      this.setSize(this.computeSize());

      const assetPrompts = unwrapSinglePayload(message?.asset_prompts);
      if (
        (Array.isArray(message?.asset_choices) && message.asset_choices.length > 0) ||
        (assetPrompts && typeof assetPrompts === "object")
      ) {
        for (const picker of findTargetNodes(this, "DirectorAssetPicker")) {
          if (Array.isArray(message?.asset_choices) && message.asset_choices.length > 0) {
            picker._directorAssetChoices = message.asset_choices;
            applyComboChoices(picker, "asset_id", message.asset_choices);
          }
          if (assetPrompts && typeof assetPrompts === "object") {
            picker._directorAssetPrompts = assetPrompts;
          }
          ensurePromptPreviewWidgets(picker, "asset");
          refreshPromptPreview(picker, "asset");
        }
      }

      const byTrack = unwrapSinglePayload(message?.clip_choices_by_track);
      const allClips = message?.clip_choices;
      const clipPrompts = unwrapSinglePayload(message?.clip_prompts);
      if (
        (byTrack && typeof byTrack === "object") ||
        (Array.isArray(allClips) && allClips.length > 0) ||
        (clipPrompts && typeof clipPrompts === "object")
      ) {
        for (const picker of findTargetNodes(this, "DirectorShotPicker")) {
          picker._directorClipChoicesByTrack = byTrack;
          picker._directorAllClipChoices = allClips;
          if (clipPrompts && typeof clipPrompts === "object") {
            picker._directorClipPrompts = clipPrompts;
          }
          ensurePromptPreviewWidgets(picker, "clip");
          bindTrackFilterSync(picker);
          syncShotPickerDropdown(picker);
        }
      }
    };
  },
});
