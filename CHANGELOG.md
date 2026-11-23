# Changelog

All notable changes to **ComfyUI-XPU-Advisor** are documented in this file.

## [0.1.8] - 2026-11-22

### Added
- **Per-rule ignore & restore controls in UI (`js/xpu_advisor.js`):**
  - Added **`Ignore in flow`** and **`Ignore globally`** buttons to every advisory card (persisted in browser `localStorage` via `MuteStore`), immediately updating active sections, suppressing muted toasts, and excluding ignored rules from the `XPU Advisor (N)` top-bar counter.
  - Added the **`Ignored (M)`** toggleable management panel in the Advisor modal to inspect flow-specific vs. global ignores, restore individual rules, clear flow/global groups, or **`Reset All to Default`**.
- **Broader generic CUDA & slow-fallback detection (`rules.py`, `rules.json`):**
  - Added `exclude_class_pattern` support in `evaluate_workflow` so workflow rules can match any node safely without false positives on prompt/text nodes.
  - Added `wf_cuda_only_node_class` (`toast: false`) for NVIDIA-only node classes (`SageAttention`, `FlashAttn`, `FlashAttention`, `xFormers`, `TensorRT`, `RTXVideoSuperResolution`).
  - Added `log_cpu_fallback_slow` (`toast: false`) to catch logged CPU fallbacks (`falling back to cpu`, `running on cpu`, `xformers not available`, `flash_attn not available`) with active node context.

### Changed
- Generalized `wf_node_device_cuda` (`toast: false`) to catch exact `cuda` / `cuda:0` widget values on any non-prompt node instead of restricting to a small list of vision classes.
- Expanded `log_cuda_only_runtime` (`CUDA is not available`, `NVIDIA GPU.*required`, `torch.cuda.*`) and `log_omnixpu_fallback` (`[OmniXPU] third-party adapter .* skipped`).
- Expanded unit tests in `tests/test_advisor.py` (`25` passing tests).

## [0.1.7] - 2026-11-22

### Changed
- Rewrote all `rules.json` titles and tips into plain, actionable English (removing internal jargon).
- Added `env_win_no_reserve_vram` (`info`, passive without toast) recommending `--reserve-vram 1` (dedicated) or `--reserve-vram 2` (display GPU) on Windows.
- Made `wf_gguf_loader` and `wf_fp8_diffusion_in_workflow` passive (`toast: false`) so hints stay cleanly inside `XPU Advisor (N)` rather than popping intrusive UI toasts.
- Prefixed real popup toasts with `[XPU Advisor]` and clearly noted passive-check behavior in the UI modal.

## [0.1.6] - 2026-11-16

### Added
- Declarative **Workflow Node Audit** (`scope: "workflow"`) scanning UI graphs, subgraphs, and API prompts for `UnetLoaderGGUF` / `CLIPLoaderGGUF`, `CUDAExecutionProvider` / `TensorrtExecutionProvider`, CUDA-hardcoded vision nodes, CUDA-only attention/compile nodes, FP8 loaders, and full-batch video upscales.
- Refined DynamicVRAM headroom checks and runtime VMM/PCIe anomaly rules (`XPU_ADVISOR_RUNTIME_MONITOR=1` opt-in).

## [0.1.5] - 2026-11-16

### Added
- Node ID, `class_type`, title, and model filename tracking on log and environment findings, with clickable node chips in the modal to focus nodes on the ComfyUI canvas.
- Detection for Wan 2.2 running in slow 20-step mode when the 4-step LightX2V LoRA group is bypassed (`log_wan22_standard_no_lora`).

## [0.1.4] - 2026-11-16

### Changed
- Switched frontend calls to direct `api.fetchApi` and cleaned environment variable reads via `os.getenv`.

## [0.1.3] - 2026-11-16

### Changed
- Promoted missing `omni_xpu_kernel` and inactive `comfy_kitchen` XPU backend alerts to UI toasts when XPU is available.

## [0.1.2] - 2026-11-16

### Changed
- Generalized advisor metadata and startup rules for both Linux (`intel/llm-scaler` OmniXPU) and Windows (`ComfyUI-Intel-Arc-XPU`).

## [0.1.1] - 2026-11-16

### Added
- Windows WDDM Shared GPU Memory spill detection (`env_shared_vram_spill_no_dyn`, `env_shared_vram_spill_dyn`), `--disable-pinned-memory` warning, BMG `OMNI_ATTN_BACKEND=cute` hint, and FP8 diffusion quantization rules (`env_fp8_diffusion_loaded`, `log_fp8_emulated_ops`).
- Configured automated Comfy Registry publishing on `pyproject.toml` updates.

## [0.1.0] - 2026-11-15

### Added
- Initial release of **ComfyUI-XPU-Advisor** with declarative JSON rule engine (`rules.json`, `rules.py`), live log observer (`advisor.py`), top-bar badge and drawer UI (`js/xpu_advisor.js`), `XPUAdvisorReport` node, unit tests, and GitHub Actions CI.
