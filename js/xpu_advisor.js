import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const GUARD_KEY = "__xpu_advisor_initialized__";
const GLOBAL_MUTE_STORAGE_KEY = "comfyui_xpu_advisor_muted_global_v1";
const WF_MUTE_STORAGE_KEY = "comfyui_xpu_advisor_muted_workflows_v1";

const SEVERITY_COLORS = {
    error: { bg: "#3b171b", border: "#d9534f", pill: "#d9534f", text: "#ffd6d6" },
    warn: { bg: "#3a2b10", border: "#f0ad4e", pill: "#f0ad4e", text: "#ffe8bd" },
    info: { bg: "#13293d", border: "#4da3ff", pill: "#4da3ff", text: "#d6ebff" },
};

const MEMORY_MUTE_FALLBACK = {
    global: {},
    workflows: {},
};

function readStorageJson(key, fallback) {
    try {
        const raw = window.localStorage?.getItem(key);
        if (!raw) {
            return fallback;
        }
        const parsed = JSON.parse(raw);
        return parsed && typeof parsed === "object" ? parsed : fallback;
    } catch {
        return fallback;
    }
}

function writeStorageJson(key, value) {
    try {
        window.localStorage?.setItem(key, JSON.stringify(value));
    } catch {
        // Ignore storage quota/privacy mode errors; in-memory fallback remains active.
    }
}

function getWorkflowContext() {
    const activeWf = app?.extensionManager?.workflow?.activeWorkflow;
    const rawPath = activeWf?.path || activeWf?.key || activeWf?.filename;
    if (rawPath && String(rawPath).trim()) {
        const key = `wf:${String(rawPath).trim()}`;
        const label = String(activeWf?.filename || rawPath).split(/[\\/]/).pop() || key;
        return { key, label };
    }
    const graphId = app?.graph?.id;
    if (graphId != null && String(graphId).trim()) {
        const s = String(graphId).trim();
        return { key: `graph:${s}`, label: `Workflow ${s.slice(0, 8)}` };
    }
    return { key: "graph:default", label: "Current Workflow" };
}

const MuteStore = {
    _loadGlobal() {
        const data = readStorageJson(GLOBAL_MUTE_STORAGE_KEY, null);
        if (data) {
            MEMORY_MUTE_FALLBACK.global = data;
        }
        return MEMORY_MUTE_FALLBACK.global;
    },
    _saveGlobal(data) {
        MEMORY_MUTE_FALLBACK.global = data;
        writeStorageJson(GLOBAL_MUTE_STORAGE_KEY, data);
    },
    _loadWorkflows() {
        const data = readStorageJson(WF_MUTE_STORAGE_KEY, null);
        if (data) {
            MEMORY_MUTE_FALLBACK.workflows = data;
        }
        return MEMORY_MUTE_FALLBACK.workflows;
    },
    _saveWorkflows(data) {
        MEMORY_MUTE_FALLBACK.workflows = data;
        writeStorageJson(WF_MUTE_STORAGE_KEY, data);
    },
    isMuted(ruleId, wfKey = getWorkflowContext().key) {
        if (!ruleId) {
            return false;
        }
        const globalMap = this._loadGlobal();
        if (Object.prototype.hasOwnProperty.call(globalMap, ruleId)) {
            return true;
        }
        const wfMap = this._loadWorkflows();
        const wfRules = wfMap[wfKey]?.rules;
        return Boolean(wfRules && Object.prototype.hasOwnProperty.call(wfRules, ruleId));
    },
    muteGlobal(item) {
        if (!item?.id) {
            return;
        }
        const globalMap = { ...this._loadGlobal() };
        globalMap[item.id] = {
            id: item.id,
            title: item.title || item.id,
            severity: item.severity || "info",
            scope: item.scope || "env",
            mutedAt: new Date().toISOString(),
        };
        this._saveGlobal(globalMap);
    },
    muteWorkflow(item, wfKey = getWorkflowContext().key, wfLabel = getWorkflowContext().label) {
        if (!item?.id) {
            return;
        }
        const wfMap = { ...this._loadWorkflows() };
        const prev = wfMap[wfKey] || { label: wfLabel, rules: {} };
        wfMap[wfKey] = {
            label: wfLabel || prev.label || "Current Workflow",
            rules: {
                ...(prev.rules || {}),
                [item.id]: {
                    id: item.id,
                    title: item.title || item.id,
                    severity: item.severity || "info",
                    scope: item.scope || "env",
                    mutedAt: new Date().toISOString(),
                },
            },
        };
        this._saveWorkflows(wfMap);
    },
    unmuteGlobal(ruleId) {
        const globalMap = { ...this._loadGlobal() };
        delete globalMap[ruleId];
        this._saveGlobal(globalMap);
    },
    unmuteWorkflow(ruleId, wfKey = getWorkflowContext().key) {
        const wfMap = { ...this._loadWorkflows() };
        const entry = wfMap[wfKey];
        if (!entry?.rules) {
            return;
        }
        const nextRules = { ...entry.rules };
        delete nextRules[ruleId];
        if (Object.keys(nextRules).length === 0) {
            delete wfMap[wfKey];
        } else {
            wfMap[wfKey] = { ...entry, rules: nextRules };
        }
        this._saveWorkflows(wfMap);
    },
    resetWorkflow(wfKey = getWorkflowContext().key) {
        const wfMap = { ...this._loadWorkflows() };
        delete wfMap[wfKey];
        this._saveWorkflows(wfMap);
    },
    resetGlobal() {
        this._saveGlobal({});
    },
    resetAll() {
        this._saveGlobal({});
        this._saveWorkflows({});
    },
    listIgnored(wfKey = getWorkflowContext().key) {
        const globalList = Object.values(this._loadGlobal());
        const wfEntry = this._loadWorkflows()[wfKey];
        const workflowList = Object.values(wfEntry?.rules || {});
        return {
            global: globalList,
            workflow: workflowList,
            totalCount: globalList.length + workflowList.length,
        };
    },
};

function filterActiveItems(items, wfKey = getWorkflowContext().key) {
    if (!Array.isArray(items)) {
        return [];
    }
    return items.filter((item) => !MuteStore.isMuted(item?.id, wfKey));
}

function apiFetch(path, options = {}) {
    if (api && typeof api.fetchApi === "function") {
        return api.fetchApi(path, options);
    }
    return fetch(path, options);
}

function fetchAdvisorSnapshot() {
    try {
        if (app?.graph && typeof app.graph.serialize === "function") {
            const wf = app.graph.serialize();
            return apiFetch("/xpu_advisor/status", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ workflow: wf }),
            });
        }
    } catch {
        // Fall back to GET if canvas graph is not ready yet.
    }
    return apiFetch("/xpu_advisor/status");
}

function pushToast(item) {
    const toast = app?.extensionManager?.toast;
    if (!toast) {
        return;
    }
    const severity = item.severity || "info";
    const rawTitle = item.title || "Advisory";
    const summary =
        rawTitle.startsWith("[XPU Advisor]") || rawTitle.startsWith("XPU Advisor")
            ? rawTitle
            : `[XPU Advisor] ${rawTitle}`;
    const ctxParts = [];
    if (item.node_label) {
        ctxParts.push(`Node ${item.node_label}`);
    }
    if (item.target_object) {
        ctxParts.push(`Model ${item.target_object}`);
    }
    const ctxPrefix = ctxParts.length > 0 ? `[${ctxParts.join(" | ")}] ` : "";
    const detail = `${ctxPrefix}${item.tip || ""}`;
    const life = severity === "error" ? 14000 : severity === "warn" ? 10000 : 7000;

    if (typeof toast.add === "function") {
        toast.add({ severity, summary, detail, life });
    } else if (typeof toast.addAlert === "function") {
        toast.addAlert(`${summary}: ${detail}`);
    }
}

function focusNodeOnCanvas(rawNodeId, modal) {
    if (!rawNodeId || !app?.graph || !app?.canvas) {
        return false;
    }
    const strId = String(rawNodeId);
    let node =
        app.graph.getNodeById(strId) ||
        app.graph.getNodeById(Number(strId));
    if (!node && strId.includes(":")) {
        const rootId = strId.split(":")[0];
        node =
            app.graph.getNodeById(rootId) ||
            app.graph.getNodeById(Number(rootId));
    }
    if (!node) {
        return false;
    }
    if (typeof app.canvas.selectNode === "function") {
        app.canvas.selectNode(node, false);
    }
    if (typeof app.canvas.centerOnNode === "function") {
        app.canvas.centerOnNode(node);
    }
    modal?.close();
    return true;
}

function el(tag, style = {}, text = "") {
    const node = document.createElement(tag);
    Object.assign(node.style, style);
    if (text) {
        node.textContent = text;
    }
    return node;
}

class AdvisorModal {
    constructor() {
        this.overlay = null;
        this.body = null;
        this.ignoredToggleBtn = null;
        this.showIgnoredPanel = false;
        this.lastSnap = null;
        this.onSnapshotChange = null;
    }

    close() {
        if (this.overlay) {
            this.overlay.style.display = "none";
        }
    }

    ensureDom() {
        if (this.overlay) {
            return;
        }
        const overlay = el("div", {
            position: "fixed",
            inset: "0",
            background: "rgba(0, 0, 0, 0.55)",
            zIndex: "9999",
            display: "none",
            alignItems: "center",
            justifyContent: "center",
            fontFamily: "system-ui, -apple-system, Segoe UI, Roboto, sans-serif",
        });
        overlay.addEventListener("click", (e) => {
            if (e.target === overlay) {
                this.close();
            }
        });

        const dialog = el("div", {
            width: "min(760px, 92vw)",
            maxHeight: "84vh",
            background: "#1c1e24",
            color: "#e6e8ee",
            border: "1px solid #353945",
            borderRadius: "10px",
            boxShadow: "0 18px 48px rgba(0, 0, 0, 0.55)",
            display: "flex",
            flexDirection: "column",
            overflow: "hidden",
        });

        const header = el("div", {
            padding: "12px 16px",
            borderBottom: "1px solid #2e323d",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "8px",
        });
        header.appendChild(el("strong", { fontSize: "15px" }, "ComfyUI XPU Advisor"));

        const actions = el("div", { display: "flex", gap: "8px" });
        const makeBtn = (label, onClick) => {
            const btn = el("button", {
                padding: "5px 10px",
                borderRadius: "6px",
                border: "1px solid #444a57",
                background: "#2a2e38",
                color: "#e6e8ee",
                cursor: "pointer",
                fontSize: "12px",
            }, label);
            btn.addEventListener("click", onClick);
            return btn;
        };

        actions.appendChild(makeBtn("Refresh", () => this.refresh()));
        actions.appendChild(makeBtn("Reload JSON", () => this.reloadRules()));
        actions.appendChild(makeBtn("Clear Alerts", () => this.clearAlerts()));
        this.ignoredToggleBtn = makeBtn("Ignored (0)", () => {
            this.showIgnoredPanel = !this.showIgnoredPanel;
            if (this.lastSnap) {
                this.render(this.lastSnap);
            }
        });
        actions.appendChild(this.ignoredToggleBtn);
        actions.appendChild(makeBtn("Close", () => this.close()));
        header.appendChild(actions);

        const body = el("div", {
            padding: "14px 16px",
            overflowY: "auto",
            display: "flex",
            flexDirection: "column",
            gap: "12px",
        });

        dialog.appendChild(header);
        dialog.appendChild(body);
        overlay.appendChild(dialog);
        document.body.appendChild(overlay);
        this.overlay = overlay;
        this.body = body;
    }

    async open() {
        this.ensureDom();
        this.overlay.style.display = "flex";
        await this.refresh();
    }

    async refresh() {
        try {
            const resp = await fetchAdvisorSnapshot();
            if (resp.ok) {
                const snap = await resp.json();
                this.render(snap);
                this.onSnapshotChange?.(snap);
            }
        } catch (err) {
            console.warn("[XPUAdvisor] Refresh failed:", err);
        }
    }

    async reloadRules() {
        const resp = await apiFetch("/xpu_advisor/reload", { method: "POST" });
        if (resp.ok) {
            const snap = await resp.json();
            this.render(snap);
            this.onSnapshotChange?.(snap);
            pushToast({
                severity: "info",
                title: "XPU Advisor: rules.json reloaded",
                tip: `Loaded ${snap.rules_count} active rules.`,
            });
        }
    }

    async clearAlerts() {
        const resp = await apiFetch("/xpu_advisor/clear", { method: "POST" });
        if (resp.ok) {
            const snap = await resp.json();
            this.render(snap);
            this.onSnapshotChange?.(snap);
        }
    }

    render(snap) {
        if (!this.body) {
            return;
        }
        this.lastSnap = snap;
        const wfCtx = getWorkflowContext();
        const ignoredState = MuteStore.listIgnored(wfCtx.key);
        if (this.ignoredToggleBtn) {
            this.ignoredToggleBtn.textContent = `Ignored (${ignoredState.totalCount})`;
            this.ignoredToggleBtn.style.borderColor = this.showIgnoredPanel ? "#4da3ff" : "#444a57";
            this.ignoredToggleBtn.style.background = this.showIgnoredPanel ? "#1d2f44" : "#2a2e38";
        }

        this.body.replaceChildren();
        const env = snap.env || {};

        const rerenderAndNotify = () => {
            this.render(snap);
            this.onSnapshotChange?.(snap);
        };

        const summaryBox = el("div", {
            background: "#23262f",
            border: "1px solid #323746",
            borderRadius: "8px",
            padding: "10px 12px",
            fontSize: "12px",
            lineHeight: "1.6",
        });
        summaryBox.appendChild(
            el("div", { fontWeight: "600", marginBottom: "4px" }, `GPU: ${env.device_name || "No XPU detected"}`)
        );
        const vramText =
            env.total_vram_mb != null
                ? `${env.free_vram_mb} MB free / ${env.total_vram_mb} MB total`
                : "VRAM N/A";
        const sharedText = env.shared_vram_mb != null ? ` | Shared: ${env.shared_vram_mb} MB` : "";
        summaryBox.appendChild(
            el(
                "div",
                { color: "#b9c0ce" },
                `PyTorch: ${env.torch_version || "N/A"} | Python: ${env.python_version || "N/A"} | ${vramText}${sharedText}`
            )
        );
        summaryBox.appendChild(
            el(
                "div",
                { color: "#b9c0ce" },
                `DynamicVRAM: ${env.dynamic_vram_enabled ? "ON" : "OFF"} | --reserve-vram: ${
                    env.reserve_vram_gb != null ? `${env.reserve_vram_gb} GB` : "default"
                } | Attn: ${env.attn_backend || "torch"} | omni_xpu_kernel: ${
                    env.omni_kernel_version || "not installed"
                }`
            )
        );
        summaryBox.appendChild(
            el(
                "div",
                { color: "#8e96a6", fontSize: "11px", marginTop: "4px" },
                "Passive checks: startup environment, workflow nodes, and live ComfyUI logs (active VBAR/PCIe monitor is off by default; opt-in via XPU_ADVISOR_RUNTIME_MONITOR=1)."
            )
        );
        this.body.appendChild(summaryBox);

        if (this.showIgnoredPanel) {
            const ignoredBox = el("div", {
                background: "#161920",
                border: "1px solid #3c4658",
                borderRadius: "8px",
                padding: "10px 12px",
                fontSize: "12px",
                display: "flex",
                flexDirection: "column",
                gap: "8px",
            });
            const makeActionBtn = (label, onClick, style = {}) => {
                const btn = el("button", {
                    padding: "3px 8px",
                    borderRadius: "5px",
                    border: "1px solid #444a57",
                    background: "#262b36",
                    color: "#e6e8ee",
                    cursor: "pointer",
                    fontSize: "11px",
                    ...style,
                }, label);
                btn.addEventListener("click", onClick);
                return btn;
            };

            const panelHeader = el("div", {
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: "8px",
                flexWrap: "wrap",
            });
            panelHeader.appendChild(
                el("strong", { fontSize: "12px", color: "#d6ebff" }, "Ignored Advisory Types")
            );
            const panelActions = el("div", { display: "flex", gap: "6px" });
            panelActions.appendChild(
                makeActionBtn("Reset All to Default", () => {
                    MuteStore.resetAll();
                    rerenderAndNotify();
                }, { borderColor: "#664949", background: "#352225" })
            );
            panelActions.appendChild(
                makeActionBtn("Done", () => {
                    this.showIgnoredPanel = false;
                    rerenderAndNotify();
                })
            );
            panelHeader.appendChild(panelActions);
            ignoredBox.appendChild(panelHeader);

            const renderIgnoreGroup = (groupTitle, items, onClearGroup, onRestoreItem) => {
                const groupHeader = el("div", {
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    fontSize: "11px",
                    color: "#b9c0ce",
                    marginTop: "2px",
                });
                groupHeader.appendChild(el("span", { fontWeight: "600" }, `${groupTitle} (${items.length})`));
                if (items.length > 0) {
                    groupHeader.appendChild(makeActionBtn("Clear", onClearGroup));
                }
                ignoredBox.appendChild(groupHeader);

                if (items.length === 0) {
                    ignoredBox.appendChild(
                        el("div", { fontSize: "11px", color: "#767e8f" }, "None ignored.")
                    );
                    return;
                }
                for (const entry of items) {
                    const row = el("div", {
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: "8px",
                        background: "#20242e",
                        border: "1px solid #2f3545",
                        borderRadius: "6px",
                        padding: "5px 8px",
                    });
                    const info = el("div", {
                        display: "flex",
                        flexDirection: "column",
                        gap: "2px",
                        minWidth: "0",
                    });
                    info.appendChild(el("span", { color: "#e6e8ee", fontSize: "11px" }, entry.title || entry.id));
                    info.appendChild(
                        el("code", { color: "#8e96a6", fontSize: "10px" }, entry.id)
                    );
                    row.appendChild(info);
                    row.appendChild(
                        makeActionBtn("Restore", () => onRestoreItem(entry.id), {
                            flexShrink: "0",
                            borderColor: "#3f5d7d",
                            background: "#1b2e43",
                        })
                    );
                    ignoredBox.appendChild(row);
                }
            };

            renderIgnoreGroup(
                `This Workflow (${wfCtx.label})`,
                ignoredState.workflow,
                () => {
                    MuteStore.resetWorkflow(wfCtx.key);
                    rerenderAndNotify();
                },
                (ruleId) => {
                    MuteStore.unmuteWorkflow(ruleId, wfCtx.key);
                    rerenderAndNotify();
                }
            );
            renderIgnoreGroup(
                "Global (All Workflows)",
                ignoredState.global,
                () => {
                    MuteStore.resetGlobal();
                    rerenderAndNotify();
                },
                (ruleId) => {
                    MuteStore.unmuteGlobal(ruleId);
                    rerenderAndNotify();
                }
            );
            this.body.appendChild(ignoredBox);
        }

        const appendSection = (heading, rawItems, emptyText) => {
            const items = filterActiveItems(rawItems, wfCtx.key);
            const hiddenCount = Array.isArray(rawItems) ? rawItems.length - items.length : 0;
            const headingLabel = hiddenCount > 0 ? `${heading} (${hiddenCount} ignored)` : heading;
            this.body.appendChild(el("div", { fontWeight: "600", fontSize: "13px" }, headingLabel));
            if (items.length === 0) {
                this.body.appendChild(el("div", { fontSize: "12px", color: "#8e96a6" }, emptyText));
                return;
            }
            for (const item of items) {
                const palette = SEVERITY_COLORS[item.severity] || SEVERITY_COLORS.info;
                const card = el("div", {
                    background: palette.bg,
                    border: `1px solid ${palette.border}`,
                    borderRadius: "8px",
                    padding: "9px 11px",
                    fontSize: "12px",
                });
                const titleRow = el("div", {
                    display: "flex",
                    alignItems: "center",
                    gap: "8px",
                    marginBottom: "4px",
                });
                const badge = el(
                    "span",
                    {
                        background: palette.pill,
                        color: "#111",
                        borderRadius: "4px",
                        padding: "1px 6px",
                        fontSize: "10px",
                        fontWeight: "700",
                        textTransform: "uppercase",
                    },
                    item.severity || "info"
                );
                titleRow.appendChild(badge);
                const prefix = item.timestamp ? `[${item.timestamp}] ` : "";
                titleRow.appendChild(el("strong", { color: palette.text }, `${prefix}${item.title}`));
                card.appendChild(titleRow);

                if (item.node_label || item.target_object) {
                    const metaRow = el("div", {
                        display: "flex",
                        flexWrap: "wrap",
                        gap: "6px",
                        marginBottom: "6px",
                        fontSize: "11px",
                    });
                    if (item.node_label) {
                        const nodeChip = el(
                            item.node_id ? "button" : "span",
                            {
                                background: "rgba(255, 255, 255, 0.08)",
                                border: "1px solid rgba(255, 255, 255, 0.18)",
                                color: "#e6e8ee",
                                borderRadius: "4px",
                                padding: "2px 7px",
                                fontSize: "11px",
                                cursor: item.node_id ? "pointer" : "default",
                            },
                            `Node: ${item.node_label}`
                        );
                        if (item.node_id) {
                            nodeChip.title = "Click to locate node on canvas";
                            nodeChip.addEventListener("click", () => {
                                focusNodeOnCanvas(item.node_id, this);
                            });
                        }
                        metaRow.appendChild(nodeChip);
                    }
                    if (item.target_object) {
                        const objChip = el(
                            "span",
                            {
                                background: "rgba(255, 255, 255, 0.08)",
                                border: "1px solid rgba(255, 255, 255, 0.18)",
                                color: "#d6ebff",
                                borderRadius: "4px",
                                padding: "2px 7px",
                                fontSize: "11px",
                                fontFamily: "ui-monospace, SFMono-Regular, Consolas, monospace",
                            },
                            `Model / Object: ${item.target_object}`
                        );
                        metaRow.appendChild(objChip);
                    }
                    card.appendChild(metaRow);
                }

                card.appendChild(el("div", { color: "#e6e8ee", lineHeight: "1.45" }, item.tip || ""));
                if (item.id) {
                    const cardActions = el("div", {
                        display: "flex",
                        justifyContent: "flex-end",
                        gap: "6px",
                        marginTop: "7px",
                    });
                    const makeMuteBtn = (label, tooltip, onClick) => {
                        const btn = el("button", {
                            padding: "2px 8px",
                            borderRadius: "4px",
                            border: "1px solid rgba(255, 255, 255, 0.2)",
                            background: "rgba(0, 0, 0, 0.24)",
                            color: "#cfd5e2",
                            cursor: "pointer",
                            fontSize: "11px",
                        }, label);
                        btn.title = tooltip;
                        btn.addEventListener("click", onClick);
                        return btn;
                    };
                    cardActions.appendChild(
                        makeMuteBtn(
                            "Ignore in flow",
                            `Hide all '${item.id}' advisories in this workflow`,
                            () => {
                                MuteStore.muteWorkflow(item, wfCtx.key, wfCtx.label);
                                rerenderAndNotify();
                            }
                        )
                    );
                    cardActions.appendChild(
                        makeMuteBtn(
                            "Ignore globally",
                            `Hide all '${item.id}' advisories across all workflows`,
                            () => {
                                MuteStore.muteGlobal(item);
                                rerenderAndNotify();
                            }
                        )
                    );
                    card.appendChild(cardActions);
                }
                this.body.appendChild(card);
            }
        };

        appendSection("Environment & Configuration", snap.advisories, "Environment looks healthy.");
        appendSection("Workflow Node Audit", snap.workflow_advisories, "No unoptimized or CUDA-hardcoded nodes found in this workflow.");
        appendSection("Live Runtime Alerts", snap.runtime_alerts, "No runtime issues detected yet.");
    }
}

async function mountBadge(modal) {
    const labelFor = (snap) => {
        const wfKey = getWorkflowContext().key;
        const items = filterActiveItems([
            ...(snap?.advisories || []),
            ...(snap?.workflow_advisories || []),
            ...(snap?.runtime_alerts || []),
        ], wfKey);
        const important = items.filter((i) => i.severity === "error" || i.severity === "warn");
        return important.length > 0 ? `XPU Advisor (${important.length})` : "XPU Advisor";
    };

    if (app?.menu?.settingsGroup?.element) {
        const btn = el("button", {
            cursor: "pointer",
        }, "XPU Advisor");
        btn.className = "comfyui-button comfyui-menu-mobile-collapse";
        btn.title = "ComfyUI XPU Advisor — live Intel Arc hints & alerts";
        btn.addEventListener("click", () => modal.open());
        app.menu.settingsGroup.element.before(btn);
        return (snap) => {
            const text = labelFor(snap);
            btn.title = text;
            btn.textContent = text;
        };
    }

    const pill = el("button", {
        position: "fixed",
        right: "14px",
        bottom: "14px",
        zIndex: "9000",
        padding: "6px 11px",
        borderRadius: "999px",
        border: "1px solid #3c4252",
        background: "#1c1e24",
        color: "#e6e8ee",
        cursor: "pointer",
        fontSize: "12px",
        boxShadow: "0 4px 16px rgba(0,0,0,0.4)",
    }, "XPU Advisor");
    pill.addEventListener("click", () => modal.open());
    document.body.appendChild(pill);
    return (snap) => {
        pill.textContent = labelFor(snap);
    };
}

app.registerExtension({
    name: "XPUAdvisor.LiveMonitor",
    async setup() {
        if (window[GUARD_KEY]) {
            return;
        }
        window[GUARD_KEY] = true;

        const modal = new AdvisorModal();
        const updateBadge = await mountBadge(modal);
        let latestSnap = null;
        modal.onSnapshotChange = (snap) => {
            latestSnap = snap;
            updateBadge(snap);
        };

        api.addEventListener("xpu_advisor.alert", (event) => {
            const alert = event?.detail;
            if (!alert) {
                return;
            }
            const wfKey = getWorkflowContext().key;
            if (alert.toast && !MuteStore.isMuted(alert.id, wfKey)) {
                pushToast(alert);
            }
            if (latestSnap) {
                latestSnap.runtime_alerts = [alert, ...(latestSnap.runtime_alerts || [])].slice(0, 50);
                updateBadge(latestSnap);
            }
            if (modal.overlay && modal.overlay.style.display === "flex") {
                modal.refresh();
            }
        });

        const seenEnvToasts = new Set();

        const syncStatus = async () => {
            try {
                const resp = await fetchAdvisorSnapshot();
                if (!resp.ok) {
                    return;
                }
                const snap = await resp.json();
                latestSnap = snap;
                updateBadge(snap);
                const wfKey = getWorkflowContext().key;
                for (const item of [...(snap.advisories || []), ...(snap.workflow_advisories || [])]) {
                    const toastKey = `${wfKey}:${item.id}:${item.node_id || ""}`;
                    if (item.toast && !MuteStore.isMuted(item.id, wfKey) && !seenEnvToasts.has(toastKey)) {
                        seenEnvToasts.add(toastKey);
                        pushToast(item);
                    }
                }
                if (modal.overlay && modal.overlay.style.display === "flex") {
                    modal.render(snap);
                }
            } catch (err) {
                console.warn("[XPUAdvisor] Status sync failed:", err);
            }
        };

        this._syncAdvisorStatus = syncStatus;

        api.addEventListener("execution_success", () => {
            syncStatus();
        });
        api.addEventListener("execution_error", () => {
            syncStatus();
        });

        await syncStatus();
    },
    async afterConfigureGraph() {
        if (typeof this._syncAdvisorStatus === "function") {
            setTimeout(() => this._syncAdvisorStatus(), 250);
        }
    },
});
