"""Deterministic rule evaluator and environment snapshot collector."""

from __future__ import annotations

import ctypes
import importlib.metadata
import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any, Sequence


DEFAULT_RULES_PATH = Path(__file__).with_name("rules.json")


class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return "N/A"


def load_rules(rules_path: Path | None = None) -> list[dict[str, Any]]:
    """Load rules from rules.json and pre-compile any regex patterns."""
    path = Path(rules_path) if rules_path is not None else DEFAULT_RULES_PATH
    payload = json.loads(path.read_text(encoding="utf-8"))
    rules = payload.get("rules", [])
    compiled: list[dict[str, Any]] = []
    for raw in rules:
        rule = dict(raw)
        pattern = rule.get("pattern")
        if pattern:
            rule["_compiled_pattern"] = re.compile(pattern, re.IGNORECASE)
        cls_pat = rule.get("class_pattern")
        if cls_pat:
            rule["_compiled_class_pattern"] = re.compile(cls_pat, re.IGNORECASE)
        excl_cls_pat = rule.get("exclude_class_pattern")
        if excl_cls_pat:
            rule["_compiled_exclude_class_pattern"] = re.compile(excl_cls_pat, re.IGNORECASE)
        val_pat = rule.get("value_pattern")
        if val_pat:
            rule["_compiled_value_pattern"] = re.compile(val_pat, re.IGNORECASE)
        compiled.append(rule)
    return compiled


def _package_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _detect_custom_nodes(custom_nodes_dirs: list[Path] | None = None) -> dict[str, bool]:
    dirs = list(custom_nodes_dirs or [])
    if not dirs:
        folder_paths = sys.modules.get("folder_paths")
        getter = getattr(folder_paths, "get_folder_paths", None)
        if callable(getter):
            try:
                dirs = [Path(p) for p in getter("custom_nodes")]
            except Exception:
                dirs = []
    if not dirs:
        dirs = [Path(__file__).resolve().parent.parent]

    omnixpu_present = False
    legacy_present = False
    for base in dirs:
        if not base.is_dir():
            continue
        if (base / "ComfyUI-Intel-Arc-XPU").exists() or (base / "ComfyUI-OmniXPU").exists():
            omnixpu_present = True
        if (base / "comfyui-xpu-backend").exists():
            legacy_present = True

    if "ComfyUI-OmniXPU" in sys.modules:
        omnixpu_present = True
    return {
        "omnixpu_extension_present": omnixpu_present,
        "has_legacy_xpu_backend": legacy_present,
    }


def _is_fp8_dtype(dtype: Any, torch_mod: Any) -> bool:
    fp8_types = tuple(
        t for t in (
            getattr(torch_mod, "float8_e4m3fn", None),
            getattr(torch_mod, "float8_e5m2", None),
        )
        if t is not None
    )
    return dtype in fp8_types if fp8_types else False


def _detect_loaded_fp8_models(torch_mod: Any) -> tuple[bool, str]:
    """Detect loaded diffusion models whose weights rely on emulated FP8."""
    mm = sys.modules.get("comfy.model_management")
    loaded_list = getattr(mm, "current_loaded_models", None)
    if not loaded_list or torch_mod is None:
        return False, ""

    names: list[str] = []
    skip_markers = ("CLIP", "TEModel", "TextEncoder", "VAE", "Autoencoder")
    for entry in loaded_list:
        try:
            if callable(getattr(entry, "is_dead", None)) and entry.is_dead():
                continue
            patcher = getattr(entry, "model", None)
            inner = getattr(patcher, "model", None)
            if inner is None:
                continue
            cls_name = type(inner).__name__
            if any(marker.lower() in cls_name.lower() for marker in skip_markers):
                continue
            diff_mod = getattr(inner, "diffusion_model", inner)
            is_fp8 = False
            for param in diff_mod.parameters():
                layout = str(getattr(param, "_layout_cls", ""))
                if _is_fp8_dtype(getattr(param, "dtype", None), torch_mod) or "fp8" in layout.lower() or "float8" in layout.lower():
                    is_fp8 = True
                    break
            if is_fp8 and cls_name not in names:
                names.append(cls_name)
        except Exception:
            continue

    return bool(names), ", ".join(names)


def _read_windows_shared_vram_mb() -> float | None:
    """Read this process's Windows WDDM Shared GPU Memory usage in MB via PDH."""
    if sys.platform != "win32":
        return None
    try:
        from ctypes import wintypes

        class _PdhCounterItemW(ctypes.Structure):
            _fields_ = [
                ("szName", wintypes.LPWSTR),
                ("status", wintypes.DWORD),
                ("val", ctypes.c_double),
            ]

        pdh = ctypes.WinDLL("pdh")
        query = wintypes.HANDLE()
        counter = wintypes.HANDLE()
        if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0:
            return None
        try:
            counter_path = rf"\GPU Process Memory(pid_{os.getpid()}_*)\Shared Usage"
            if pdh.PdhAddEnglishCounterW(query, counter_path, 0, ctypes.byref(counter)) != 0:
                return None
            if pdh.PdhCollectQueryData(query) != 0:
                return None
            sz = wintypes.DWORD(0)
            cnt = wintypes.DWORD(0)
            pdh.PdhGetFormattedCounterArrayW(
                counter, 0x200, ctypes.byref(sz), ctypes.byref(cnt), None
            )
            if sz.value == 0:
                return 0.0
            buf = (ctypes.c_byte * sz.value)()
            if pdh.PdhGetFormattedCounterArrayW(
                counter, 0x200, ctypes.byref(sz), ctypes.byref(cnt), buf
            ) != 0:
                return None
            arr = ctypes.cast(buf, ctypes.POINTER(_PdhCounterItemW))
            peak_bytes = max(
                (
                    float(arr[i].val)
                    for i in range(cnt.value)
                    if arr[i].status in (0, 1)
                ),
                default=0.0,
            )
            return round(peak_bytes / (1024 * 1024), 1)
        finally:
            pdh.PdhCloseQuery(query)
    except Exception:
        return None


class _WindowsGpuEngineSampler:
    """Persistent Windows PDH sampler for per-process GPU Copy vs Compute/3D utilization."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pdh: Any = None
        self._query: Any = None
        self._counter: Any = None
        self._primed = False

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def _close_locked(self) -> None:
        if self._pdh is not None and self._query is not None:
            try:
                self._pdh.PdhCloseQuery(self._query)
            except Exception:
                pass
        self._query = None
        self._counter = None
        self._primed = False

    def read(self) -> dict[str, float] | None:
        if sys.platform != "win32":
            return None
        with self._lock:
            try:
                from ctypes import wintypes

                class _PdhCounterItemW(ctypes.Structure):
                    _fields_ = [
                        ("szName", wintypes.LPWSTR),
                        ("status", wintypes.DWORD),
                        ("val", ctypes.c_double),
                    ]

                if self._pdh is None:
                    self._pdh = ctypes.WinDLL("pdh")
                pdh = self._pdh

                if self._query is None:
                    query = wintypes.HANDLE()
                    counter = wintypes.HANDLE()
                    if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0:
                        return None
                    counter_path = rf"\GPU Engine(pid_{os.getpid()}_*)\Utilization Percentage"
                    if pdh.PdhAddEnglishCounterW(query, counter_path, 0, ctypes.byref(counter)) != 0:
                        pdh.PdhCloseQuery(query)
                        return None
                    self._query = query
                    self._counter = counter
                    self._primed = False

                if pdh.PdhCollectQueryData(self._query) != 0:
                    self._close_locked()
                    return None

                if not self._primed:
                    self._primed = True
                    return None

                sz = wintypes.DWORD(0)
                cnt = wintypes.DWORD(0)
                pdh.PdhGetFormattedCounterArrayW(
                    self._counter, 0x200, ctypes.byref(sz), ctypes.byref(cnt), None
                )
                if sz.value == 0:
                    return None
                buf = (ctypes.c_byte * sz.value)()
                if pdh.PdhGetFormattedCounterArrayW(
                    self._counter, 0x200, ctypes.byref(sz), ctypes.byref(cnt), buf
                ) != 0:
                    self._close_locked()
                    return None

                arr = ctypes.cast(buf, ctypes.POINTER(_PdhCounterItemW))
                copy_peak = 0.0
                compute_peak = 0.0
                found_any = False
                for i in range(cnt.value):
                    if arr[i].status not in (0, 1):
                        continue
                    name = str(arr[i].szName or "")
                    val = max(0.0, min(100.0, float(arr[i].val)))
                    lower = name.lower()
                    if "engtype_copy" in lower:
                        found_any = True
                        if val > copy_peak:
                            copy_peak = val
                    elif "engtype_compute" in lower or "engtype_3d" in lower:
                        found_any = True
                        if val > compute_peak:
                            compute_peak = val

                if not found_any:
                    return None
                return {
                    "copy_pct": round(copy_peak, 1),
                    "compute_pct": round(compute_peak, 1),
                }
            except Exception:
                self._close_locked()
                return None


_GPU_ENGINE_SAMPLER = _WindowsGpuEngineSampler()


def _read_windows_gpu_engine_utilization() -> dict[str, float] | None:
    """Read per-process Windows GPU Copy vs Compute/3D utilization percentages via PDH."""
    return _GPU_ENGINE_SAMPLER.read()


def read_aimdo_runtime_stats() -> dict[str, Any] | None:
    """Read optional AIMDO VMM counters and VRAM accounting totals safely."""
    control = sys.modules.get("comfy_aimdo.control")
    if control is None:
        try:
            import comfy_aimdo.control as control  # noqa: WPS433
        except Exception:
            control = None
    if control is None:
        return None

    model_vbar = sys.modules.get("comfy_aimdo.model_vbar")
    if model_vbar is None:
        try:
            import comfy_aimdo.model_vbar as model_vbar  # noqa: WPS433
        except Exception:
            model_vbar = None

    result: dict[str, Any] = {}

    get_total = getattr(control, "get_total_vram_usage", None)
    if callable(get_total):
        try:
            total_b = get_total()
            if isinstance(total_b, (int, float)) and total_b >= 0:
                result["aimdo_total_vram_mb"] = round(float(total_b) / (1024 * 1024), 1)
        except Exception:
            pass

    vbars_fn = getattr(model_vbar, "vbars_analyze", None) if model_vbar is not None else None
    if callable(vbars_fn):
        try:
            vbar_b = vbars_fn()
            if isinstance(vbar_b, (int, float)) and vbar_b >= 0:
                result["aimdo_vbar_resident_mb"] = round(float(vbar_b) / (1024 * 1024), 1)
        except Exception:
            pass

    get_vmm = getattr(control, "get_xpu_vmm_stats", None)
    if callable(get_vmm):
        try:
            raw_vmm = get_vmm()
            if isinstance(raw_vmm, dict) and raw_vmm:
                result["vmm_stats"] = {
                    "map_bytes": int(raw_vmm.get("map_bytes", 0)),
                    "unmap_bytes": int(raw_vmm.get("unmap_bytes", 0)),
                    "physical_release_calls": int(raw_vmm.get("physical_release_calls", 0)),
                    "map_calls": int(raw_vmm.get("map_calls", 0)),
                    "unmap_calls": int(raw_vmm.get("unmap_calls", 0)),
                }
        except Exception:
            pass

    return result or None


def collect_runtime_telemetry(timestamp: float | None = None) -> dict[str, Any]:
    """Collect a lightweight runtime telemetry sample for active execution monitoring."""
    sample: dict[str, Any] = {
        "timestamp": timestamp,
        "platform": sys.platform,
        "xpu_available": False,
        "total_vram_mb": None,
        "free_vram_mb": None,
        "free_vram_ratio": None,
        "reserved_vram_mb": None,
        "shared_vram_mb": None,
        "dynamic_vram_enabled": False,
        "reserve_vram_gb": None,
        "gpu_copy_pct": None,
        "gpu_compute_pct": None,
        "aimdo_total_vram_mb": None,
        "aimdo_vbar_resident_mb": None,
        "vmm_stats": None,
    }

    cli_args = sys.modules.get("comfy.cli_args")
    args = getattr(cli_args, "args", None)
    if args is not None:
        sample["dynamic_vram_enabled"] = bool(getattr(args, "enable_dynamic_vram", False))
        raw_reserve = getattr(args, "reserve_vram", None)
        sample["reserve_vram_gb"] = float(raw_reserve) if raw_reserve is not None else None

    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        try:
            import torch as torch_mod  # noqa: WPS433
        except Exception:
            torch_mod = None

    if torch_mod is not None:
        xpu = getattr(torch_mod, "xpu", None)
        try:
            xpu_ok = bool(xpu is not None and xpu.is_available())
        except Exception:
            xpu_ok = False
        sample["xpu_available"] = xpu_ok
        if xpu_ok:
            try:
                idx = xpu.current_device()
                free_b, total_b = xpu.mem_get_info(idx)
                sample["free_vram_mb"] = round(free_b / (1024 * 1024), 1)
                sample["total_vram_mb"] = round(total_b / (1024 * 1024), 1)
                if total_b > 0:
                    sample["free_vram_ratio"] = round(free_b / total_b, 4)
                sample["reserved_vram_mb"] = round(xpu.memory_reserved(idx) / (1024 * 1024), 1)
            except Exception:
                pass
            sample["shared_vram_mb"] = _read_windows_shared_vram_mb()
            gpu_util = _read_windows_gpu_engine_utilization()
            if gpu_util is not None:
                sample["gpu_copy_pct"] = gpu_util["copy_pct"]
                sample["gpu_compute_pct"] = gpu_util["compute_pct"]
            aimdo_stats = read_aimdo_runtime_stats()
            if aimdo_stats is not None:
                sample["aimdo_total_vram_mb"] = aimdo_stats.get("aimdo_total_vram_mb")
                sample["aimdo_vbar_resident_mb"] = aimdo_stats.get("aimdo_vbar_resident_mb")
                sample["vmm_stats"] = aimdo_stats.get("vmm_stats")

    return sample


def collect_environment(custom_nodes_dirs: list[Path] | None = None) -> dict[str, Any]:
    """Inspect current Python, PyTorch XPU, CLI flags, VRAM, and packages safely."""
    py_ver = f"{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}"
    snapshot: dict[str, Any] = {
        "platform": sys.platform,
        "python_version": py_ver,
        "torch_version": None,
        "xpu_available": False,
        "device_name": None,
        "total_vram_mb": None,
        "free_vram_mb": None,
        "free_vram_ratio": None,
        "reserved_vram_mb": None,
        "shared_vram_mb": None,
        "dynamic_vram_enabled": False,
        "reserve_vram_gb": None,
        "disable_pinned_memory": False,
        "attn_backend": os.getenv("OMNI_ATTN_BACKEND", "torch"),
        "omnixpu_enable": os.getenv("OMNIXPU_ENABLE", "1"),
        "omni_kernel_version": _package_version("omni-xpu-kernel"),
        "omni_xpu_target": None,
        "aimdo_xpu_version": _package_version("comfy-aimdo-xpu-runtime"),
        "kitchen_xpu_version": _package_version("comfy-kitchen-xpu-runtime"),
        "kitchen_xpu_available": False,
        "has_loaded_fp8_diffusion": False,
        "loaded_fp8_model_names": "",
    }

    snapshot.update(_detect_custom_nodes(custom_nodes_dirs))

    cli_args = sys.modules.get("comfy.cli_args")
    args = getattr(cli_args, "args", None)
    if args is not None:
        snapshot["dynamic_vram_enabled"] = bool(getattr(args, "enable_dynamic_vram", False))
        raw_reserve = getattr(args, "reserve_vram", None)
        snapshot["reserve_vram_gb"] = float(raw_reserve) if raw_reserve is not None else None
        snapshot["disable_pinned_memory"] = bool(getattr(args, "disable_pinned_memory", False))

    omni_mod = sys.modules.get("omni_xpu_kernel")
    if omni_mod is not None:
        target = getattr(omni_mod, "__xpu_target__", None)
        snapshot["omni_xpu_target"] = str(target) if target is not None else None

    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        try:
            import torch as torch_mod  # noqa: WPS433
        except Exception:
            torch_mod = None

    if torch_mod is not None:
        snapshot["torch_version"] = str(getattr(torch_mod, "__version__", ""))
        xpu = getattr(torch_mod, "xpu", None)
        try:
            xpu_ok = bool(xpu is not None and xpu.is_available())
        except Exception:
            xpu_ok = False
        snapshot["xpu_available"] = xpu_ok
        if xpu_ok:
            try:
                idx = xpu.current_device()
                snapshot["device_name"] = str(xpu.get_device_name(idx))
                free_b, total_b = xpu.mem_get_info(idx)
                snapshot["free_vram_mb"] = round(free_b / (1024 * 1024), 1)
                snapshot["total_vram_mb"] = round(total_b / (1024 * 1024), 1)
                if total_b > 0:
                    snapshot["free_vram_ratio"] = round(free_b / total_b, 4)
                snapshot["reserved_vram_mb"] = round(xpu.memory_reserved(idx) / (1024 * 1024), 1)
                snapshot["shared_vram_mb"] = _read_windows_shared_vram_mb()
            except Exception:
                pass

    kitchen_mod = sys.modules.get("comfy_kitchen")
    if kitchen_mod is None:
        try:
            import comfy_kitchen as kitchen_mod  # noqa: WPS433
        except Exception:
            kitchen_mod = None
    if kitchen_mod is not None and hasattr(kitchen_mod, "list_backends"):
        try:
            xpu_backend = kitchen_mod.list_backends().get("xpu", {})
            snapshot["kitchen_xpu_available"] = bool(
                xpu_backend.get("available") and not xpu_backend.get("disabled")
            )
        except Exception:
            pass

    has_fp8, fp8_names = _detect_loaded_fp8_models(torch_mod)
    snapshot["has_loaded_fp8_diffusion"] = has_fp8
    snapshot["loaded_fp8_model_names"] = fp8_names

    return snapshot


def _matches_condition(actual: Any, expected: Any) -> bool:
    if not isinstance(expected, dict):
        return actual == expected

    for op, target in expected.items():
        if op == "is_null":
            if (actual is None) is not bool(target):
                return False
        elif op == "eq":
            if actual != target:
                return False
        elif op == "ne":
            if actual == target:
                return False
        elif op == "lt":
            if actual is None or not (actual < target):
                return False
        elif op == "lte":
            if actual is None or not (actual <= target):
                return False
        elif op == "gt":
            if actual is None or not (actual > target):
                return False
        elif op == "gte":
            if actual is None or not (actual >= target):
                return False
        elif op == "prefix":
            if not isinstance(actual, str) or not actual.startswith(str(target)):
                return False
        elif op == "not_prefix":
            if actual is not None and isinstance(actual, str) and actual.startswith(str(target)):
                return False
        elif op == "contains":
            if actual is None or str(target) not in str(actual):
                return False
        elif op == "in":
            if actual not in target:
                return False
        elif op == "not_in":
            if actual in target:
                return False
        else:
            return False
    return True


def conditions_match(when: dict[str, Any], snapshot: dict[str, Any]) -> bool:
    """Return True if every field condition in ``when`` holds on ``snapshot``."""
    return all(_matches_condition(snapshot.get(field), spec) for field, spec in when.items())


def render_finding(rule: dict[str, Any], snapshot: dict[str, Any], raw_message: str = "") -> dict[str, Any]:
    """Materialize a UI-friendly advisory dict from a rule and snapshot."""
    fmt_ctx = _SafeFormatDict({
        k: ("N/A" if v is None else v) for k, v in snapshot.items()
    })
    fmt_ctx["log_message"] = raw_message
    title = str(rule.get("title", rule.get("id", "XPU Advisory"))).format_map(fmt_ctx)
    tip = str(rule.get("tip", "")).format_map(fmt_ctx)
    return {
        "id": rule["id"],
        "scope": rule.get("scope", "env"),
        "severity": rule.get("severity", "info"),
        "toast": bool(rule.get("toast", False)),
        "title": title,
        "tip": tip,
    }


def evaluate_environment(
    snapshot: dict[str, Any],
    rules: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate all ``scope == 'env'`` rules respecting exclusive_group precedence."""
    findings: list[dict[str, Any]] = []
    seen_groups: set[str] = set()
    for rule in rules:
        if rule.get("scope") != "env":
            continue
        group = rule.get("exclusive_group")
        if group and group in seen_groups:
            continue
        if conditions_match(rule.get("when", {}), snapshot):
            if group:
                seen_groups.add(group)
            findings.append(render_finding(rule, snapshot))
    return findings


def match_log_message(
    message: str,
    snapshot: dict[str, Any],
    rules: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate all ``scope == 'log'`` rules against a log line."""
    findings: list[dict[str, Any]] = []
    seen_groups: set[str] = set()
    for rule in rules:
        if rule.get("scope") != "log":
            continue
        group = rule.get("exclusive_group")
        if group and group in seen_groups:
            continue
        compiled = rule.get("_compiled_pattern")
        if compiled is None or not compiled.search(message):
            continue
        if conditions_match(rule.get("when", {}), snapshot):
            if group:
                seen_groups.add(group)
            finding = render_finding(rule, snapshot, raw_message=message)
            finding["cooldown_seconds"] = float(rule.get("cooldown_seconds", 60))
            finding["matched_log"] = message.strip()[:400]
            findings.append(finding)
    return findings


_RE_WF_MODEL_FILE = re.compile(
    r"([A-Za-z0-9_.\-\\/]+?\.(?:safetensors|ckpt|gguf|pt|pth|bin|sft|onnx))\b",
    re.IGNORECASE,
)
_SKIP_UI_NODE_TYPES = {"Note", "MarkdownNote", "Reroute", "PrimitiveNode"}


def _clean_basename(raw_val: str) -> str:
    cleaned = str(raw_val).strip().strip("'\"")
    if not cleaned:
        return ""
    return cleaned.replace("\\", "/").rsplit("/", 1)[-1]


def _flatten_widget_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, (str, int, float, bool)):
        s = str(obj).strip()
        if s:
            out.append(s)
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_flatten_widget_strings(item))
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_flatten_widget_strings(v))
    return out


def extract_workflow_nodes(workflow_data: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Normalize active nodes from either Frontend UI workflow JSON (including subgraphs) or API prompt JSON."""
    if not isinstance(workflow_data, dict):
        return []

    nodes_out: list[dict[str, Any]] = []

    # Case 1: Frontend UI workflow format ({"nodes": [...], "definitions": {"subgraphs": [...]}})
    if isinstance(workflow_data.get("nodes"), list):
        def _collect_ui_nodes(ui_nodes: list[Any], sg_prefix: str = "") -> None:
            for item in ui_nodes:
                if not isinstance(item, dict):
                    continue
                mode = item.get("mode", 0)
                if mode in (2, 4):  # Muted or Bypassed
                    continue
                ctype = str(item.get("type") or "").strip()
                if not ctype or ctype in _SKIP_UI_NODE_TYPES:
                    continue
                raw_id = str(item.get("id") or "")
                title = str(item.get("title") or "").strip()
                label_prefix = f"#{raw_id}" if not sg_prefix else f"#{raw_id} [{sg_prefix}]"
                if title and title != ctype:
                    node_label = f"{label_prefix} · {ctype} ({title})"
                else:
                    node_label = f"{label_prefix} · {ctype}"

                vals = _flatten_widget_strings(item.get("widgets_values"))
                values_text = " | ".join(vals)
                model_files: list[str] = []
                for v in vals:
                    for m in _RE_WF_MODEL_FILE.findall(v):
                        b = _clean_basename(m)
                        if b and b not in model_files:
                            model_files.append(b)

                nodes_out.append({
                    "node_id": raw_id,
                    "class_type": ctype,
                    "title": title,
                    "node_label": node_label,
                    "values_text": values_text,
                    "model_files": model_files,
                })

        _collect_ui_nodes(workflow_data["nodes"])
        defs = workflow_data.get("definitions")
        subgraphs = defs.get("subgraphs") if isinstance(defs, dict) else None
        if isinstance(subgraphs, list):
            for sg in subgraphs:
                if isinstance(sg, dict) and isinstance(sg.get("nodes"), list):
                    sg_name = str(sg.get("name") or "Subgraph").strip()
                    _collect_ui_nodes(sg["nodes"], sg_prefix=sg_name)
        return nodes_out

    # Case 2: API prompt format ({"prompt": {id: {"class_type": ..., "inputs": ...}}} or direct dict)
    prompt_graph = workflow_data.get("prompt") if isinstance(workflow_data.get("prompt"), dict) else workflow_data
    if not isinstance(prompt_graph, dict):
        return []

    for raw_id, spec in prompt_graph.items():
        if not isinstance(spec, dict) or "class_type" not in spec:
            continue
        ctype = str(spec.get("class_type") or "").strip()
        if not ctype or ctype in _SKIP_UI_NODE_TYPES:
            continue
        node_id = str(raw_id)
        meta = spec.get("_meta") if isinstance(spec.get("_meta"), dict) else {}
        title = str(meta.get("title") or "").strip()
        if title and title != ctype:
            node_label = f"#{node_id} · {ctype} ({title})"
        else:
            node_label = f"#{node_id} · {ctype}"

        inputs = spec.get("inputs") if isinstance(spec.get("inputs"), dict) else {}
        scalar_vals = [
            str(v).strip()
            for v in inputs.values()
            if isinstance(v, (str, int, float, bool)) and str(v).strip()
        ]
        values_text = " | ".join(scalar_vals)
        model_files = []
        for v in scalar_vals:
            for m in _RE_WF_MODEL_FILE.findall(v):
                b = _clean_basename(m)
                if b and b not in model_files:
                    model_files.append(b)

        nodes_out.append({
            "node_id": node_id,
            "class_type": ctype,
            "title": title,
            "node_label": node_label,
            "values_text": values_text,
            "model_files": model_files,
        })

    return nodes_out


def evaluate_workflow(
    workflow_data: dict[str, Any] | None,
    snapshot: dict[str, Any],
    rules: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate all ``scope == 'workflow'`` rules against active workflow nodes."""
    wf_nodes = extract_workflow_nodes(workflow_data)
    if not wf_nodes:
        return []

    findings: list[dict[str, Any]] = []
    seen_node_rules: set[tuple[str, str]] = set()

    for rule in rules:
        if rule.get("scope") != "workflow":
            continue
        if not conditions_match(rule.get("when", {}), snapshot):
            continue
        cls_re = rule.get("_compiled_class_pattern")
        excl_cls_re = rule.get("_compiled_exclude_class_pattern")
        val_re = rule.get("_compiled_value_pattern")
        if cls_re is None and val_re is None:
            continue

        for node in wf_nodes:
            if cls_re is not None and not cls_re.search(node["class_type"]):
                continue
            if excl_cls_re is not None and excl_cls_re.search(node["class_type"]):
                continue
            val_match = None
            if val_re is not None:
                val_match = val_re.search(node["values_text"])
                if not val_match:
                    continue

            dedup_key = (rule["id"], node["node_id"])
            if dedup_key in seen_node_rules:
                continue
            seen_node_rules.add(dedup_key)

            if val_match:
                matched_val = (
                    val_match.group(1)
                    if val_match.lastindex and val_match.group(1)
                    else val_match.group(0)
                )
            else:
                matched_val = ""
            target_obj = (
                ", ".join(node["model_files"])
                if node["model_files"]
                else (matched_val or node["class_type"])
            )

            merged_ctx = {
                **snapshot,
                "class_type": node["class_type"],
                "node_id": node["node_id"],
                "node_label": node["node_label"],
                "matched_value": matched_val,
                "target_object": target_obj,
            }
            finding = render_finding(rule, merged_ctx)
            finding["node_id"] = node["node_id"]
            finding["node_label"] = node["node_label"]
            finding["target_object"] = target_obj
            findings.append(finding)

    return findings


def _compute_vmm_window_metrics(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute VMM map/unmap churn rates across consecutive samples in the rolling window."""
    intervals: list[tuple[float, float, float, float, bool]] = []
    for prev, curr in zip(samples, samples[1:]):
        prev_vmm = prev.get("vmm_stats")
        curr_vmm = curr.get("vmm_stats")
        t0 = prev.get("timestamp")
        t1 = curr.get("timestamp")
        if not isinstance(prev_vmm, dict) or not isinstance(curr_vmm, dict):
            continue
        if t0 is None or t1 is None:
            continue
        dt = float(t1) - float(t0)
        if dt < 0.5:
            continue

        d_map = max(0, int(curr_vmm.get("map_bytes", 0)) - int(prev_vmm.get("map_bytes", 0)))
        d_unmap = max(0, int(curr_vmm.get("unmap_bytes", 0)) - int(prev_vmm.get("unmap_bytes", 0)))
        d_rel = max(
            0,
            int(curr_vmm.get("physical_release_calls", 0))
            - int(prev_vmm.get("physical_release_calls", 0)),
        )
        map_mb_s = (d_map / (1024 * 1024)) / dt
        unmap_mb_s = (d_unmap / (1024 * 1024)) / dt
        churn_mb_s = map_mb_s + unmap_mb_s
        rel_s = d_rel / dt
        is_thrash = unmap_mb_s >= 64.0 and (map_mb_s >= 64.0 or rel_s >= 0.5) and churn_mb_s >= 192.0
        intervals.append((map_mb_s, unmap_mb_s, churn_mb_s, rel_s, is_thrash))

    if not intervals:
        return {
            "vmm_map_mb_s": None,
            "vmm_unmap_mb_s": None,
            "vmm_churn_mb_s": None,
            "vmm_release_rate_s": None,
            "vmm_thrashing_active": False,
        }

    recent = intervals[-4:]
    latest_map, latest_unmap, latest_churn, latest_rel, _ = recent[-1]
    thrash_hits = sum(1 for item in recent if item[4])
    return {
        "vmm_map_mb_s": round(latest_map, 1),
        "vmm_unmap_mb_s": round(latest_unmap, 1),
        "vmm_churn_mb_s": round(latest_churn, 1),
        "vmm_release_rate_s": round(latest_rel, 2),
        "vmm_thrashing_active": thrash_hits >= 2,
    }


def _compute_copy_compute_metrics(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Detect sustained PDH Copy activity paired with low or sawtooth Compute utilization."""
    pairs = [
        (float(s["gpu_copy_pct"]), float(s["gpu_compute_pct"]))
        for s in samples[-4:]
        if s.get("gpu_copy_pct") is not None and s.get("gpu_compute_pct") is not None
    ]
    if len(pairs) < 3:
        latest = samples[-1]
        return {
            "gpu_copy_pct": latest.get("gpu_copy_pct"),
            "gpu_compute_pct": latest.get("gpu_compute_pct"),
            "avg_copy_pct": None,
            "avg_compute_pct": None,
            "copy_compute_thrashing": False,
        }

    copies = [c for c, _ in pairs]
    computes = [g for _, g in pairs]
    avg_copy = round(sum(copies) / len(copies), 1)
    avg_compute = round(sum(computes) / len(computes), 1)
    min_compute = min(computes)
    max_compute = max(computes)

    high_copy_count = sum(1 for c in copies if c >= 25.0)
    low_compute = avg_compute <= 45.0
    compute_sawtooth = (max_compute - min_compute >= 35.0) and (min_compute <= 25.0)
    copy_dominates = (avg_copy >= 20.0) and (avg_copy > avg_compute)

    return {
        "gpu_copy_pct": round(copies[-1], 1),
        "gpu_compute_pct": round(computes[-1], 1),
        "avg_copy_pct": avg_copy,
        "avg_compute_pct": avg_compute,
        "copy_compute_thrashing": (
            high_copy_count >= 2 and (low_compute or compute_sawtooth or copy_dominates)
        ),
    }


def _compute_aimdo_budget_metrics(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Check whether AIMDO total VRAM usage exceeds torch_reserved + vbar_resident by a wide margin."""
    latest = samples[-1]
    gaps: list[tuple[float, float, float]] = []
    for s in samples[-2:]:
        aimdo_total = s.get("aimdo_total_vram_mb")
        reserved = s.get("reserved_vram_mb")
        vbar = s.get("aimdo_vbar_resident_mb")
        total_vram = s.get("total_vram_mb")
        if aimdo_total is None or reserved is None or vbar is None or not total_vram:
            continue
        expected = round(float(reserved) + float(vbar), 1)
        untracked = round(max(0.0, float(aimdo_total) - expected), 1)
        gap_ratio = round(untracked / float(total_vram), 4)
        gaps.append((expected, untracked, gap_ratio))

    if not gaps:
        return {
            "aimdo_total_vram_mb": latest.get("aimdo_total_vram_mb"),
            "aimdo_vbar_resident_mb": latest.get("aimdo_vbar_resident_mb"),
            "expected_vram_mb": None,
            "aimdo_untracked_mb": None,
            "aimdo_gap_ratio": None,
            "aimdo_budget_mismatch": False,
        }

    expected, untracked, gap_ratio = gaps[-1]
    sustained_mismatch = len(gaps) >= 2 and all(g[1] >= 2048.0 and g[2] >= 0.10 for g in gaps)
    return {
        "aimdo_total_vram_mb": latest.get("aimdo_total_vram_mb"),
        "aimdo_vbar_resident_mb": latest.get("aimdo_vbar_resident_mb"),
        "expected_vram_mb": expected,
        "aimdo_untracked_mb": untracked,
        "aimdo_gap_ratio": gap_ratio,
        "aimdo_budget_mismatch": sustained_mismatch,
    }


def compute_runtime_metrics(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Derive windowed PCIe Copy/Compute and VMM thrashing metrics from runtime samples."""
    if not samples:
        return {}
    latest = dict(samples[-1])
    free_ratio = latest.get("free_vram_ratio")
    if free_ratio is None and latest.get("free_vram_mb") is not None and latest.get("total_vram_mb"):
        total_mb = float(latest["total_vram_mb"])
        if total_mb > 0:
            free_ratio = round(float(latest["free_vram_mb"]) / total_mb, 4)
            latest["free_vram_ratio"] = free_ratio

    latest["free_vram_pct"] = round(float(free_ratio) * 100.0, 1) if free_ratio is not None else None
    vmm_metrics = _compute_vmm_window_metrics(samples)
    copy_metrics = _compute_copy_compute_metrics(samples)
    budget_metrics = _compute_aimdo_budget_metrics(samples)

    merged = {
        **latest,
        **vmm_metrics,
        **copy_metrics,
        **budget_metrics,
    }
    merged["streaming_pressure_active"] = bool(
        merged.get("vmm_thrashing_active") or merged.get("copy_compute_thrashing")
    )
    return merged


def evaluate_runtime(
    runtime_snapshot: dict[str, Any],
    rules: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate all ``scope == 'runtime'`` rules against derived runtime metrics."""
    if not runtime_snapshot:
        return []
    findings: list[dict[str, Any]] = []
    seen_groups: set[str] = set()
    for rule in rules:
        if rule.get("scope") != "runtime":
            continue
        group = rule.get("exclusive_group")
        if group and group in seen_groups:
            continue
        if conditions_match(rule.get("when", {}), runtime_snapshot):
            if group:
                seen_groups.add(group)
            finding = render_finding(rule, runtime_snapshot)
            finding["cooldown_seconds"] = float(rule.get("cooldown_seconds", 120))
            findings.append(finding)
    return findings
