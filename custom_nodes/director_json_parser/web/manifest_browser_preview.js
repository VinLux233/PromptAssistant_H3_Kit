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

      if (Array.isArray(message?.asset_choices) && message.asset_choices.length > 0) {
        for (const picker of findTargetNodes(this, "DirectorAssetPicker")) {
          applyComboChoices(picker, "asset_id", message.asset_choices);
        }
      }

      const rawByTrack = message?.clip_choices_by_track;
      const byTrack = Array.isArray(rawByTrack) ? rawByTrack[0] : rawByTrack;
      const allClips = message?.clip_choices;
      if ((byTrack && typeof byTrack === "object") || (Array.isArray(allClips) && allClips.length > 0)) {
        for (const picker of findTargetNodes(this, "DirectorShotPicker")) {
          picker._directorClipChoicesByTrack = byTrack;
          picker._directorAllClipChoices = allClips;
          bindTrackFilterSync(picker);
          syncShotPickerDropdown(picker);
        }
      }
    };
  },
});
