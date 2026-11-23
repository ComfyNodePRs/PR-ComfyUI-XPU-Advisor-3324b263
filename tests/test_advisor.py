"""Unit tests for ComfyUI-XPU-Advisor JSON rules and runtime observer."""

from __future__ import annotations

import builtins
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import rules as rules_mod
from advisor import XPUAdvisor
from rules import (
    _read_windows_gpu_engine_utilization,
    collect_runtime_telemetry,
    evaluate_environment,
    evaluate_workflow,
    load_rules,
    match_log_message,
    read_aimdo_runtime_stats,
)


def _base_env(**overrides):
    env = {
        "platform": "win32",
        "python_version": "3.13.12",
        "torch_version": "2.13.0+xpu",
        "xpu_available": True,
        "device_name": "Intel(R) Arc(TM) Pro B70 Graphics",
        "total_vram_mb": 32768.0,
        "free_vram_mb": 20000.0,
        "free_vram_ratio": 0.61,
        "reserved_vram_mb": 1000.0,
        "shared_vram_mb": 120.0,
        "dynamic_vram_enabled": True,
        "reserve_vram_gb": 1.0,
        "disable_pinned_memory": False,
        "attn_backend": "cute",
        "omnixpu_enable": "1",
        "omni_kernel_version": "0.2.0b3+torch213.bmg",
        "omni_xpu_target": "bmg",
        "aimdo_xpu_version": "0.6.0",
        "kitchen_xpu_version": "0.2.41",
        "kitchen_xpu_available": True,
        "omnixpu_extension_present": True,
        "has_legacy_xpu_backend": False,
        "has_loaded_fp8_diffusion": False,
        "loaded_fp8_model_names": "",
    }
    env.update(overrides)
    return env


class AdvisorRulesTest(unittest.TestCase):
    def setUp(self):
        self.rules = load_rules()

    def test_healthy_environment_has_zero_advisories(self):
        findings = evaluate_environment(_base_env(), self.rules)
        self.assertEqual(findings, [])

    def test_stock_xpu_environment_flags_missing_omnixpu_and_dynamic_vram(self):
        env = _base_env(
            omnixpu_extension_present=False,
            omni_kernel_version=None,
            kitchen_xpu_available=False,
            dynamic_vram_enabled=False,
        )
        findings = evaluate_environment(env, self.rules)
        by_id = {f["id"]: f for f in findings}
        self.assertIn("env_missing_omnixpu_extension", by_id)
        self.assertTrue(by_id["env_missing_omnixpu_extension"]["toast"])
        self.assertIn("env_dynamic_vram_disabled", by_id)
        self.assertNotIn("env_missing_omni_kernel", by_id)
        self.assertNotIn("env_kitchen_xpu_unavailable", by_id)

    def test_missing_kitchen_xpu_fires_when_kernel_exists(self):
        env = _base_env(kitchen_xpu_available=False)
        findings = evaluate_environment(env, self.rules)
        by_id = {f["id"]: f for f in findings}
        self.assertIn("env_kitchen_xpu_unavailable", by_id)
        self.assertTrue(by_id["env_kitchen_xpu_unavailable"]["toast"])

    def test_registry_without_binaries_flags_missing_kernel(self):
        env = _base_env(omnixpu_extension_present=True, omni_kernel_version=None)
        ids = {f["id"] for f in evaluate_environment(env, self.rules)}
        self.assertIn("env_missing_omni_kernel", ids)

    def test_oom_rule_precedence_without_dynamic_vram(self):
        env = _base_env(dynamic_vram_enabled=False)
        hits = match_log_message("RuntimeError: XPU out of memory", env, self.rules)
        self.assertEqual([h["id"] for h in hits], ["log_oom_no_dynamic_vram"])

    def test_oom_rule_precedence_with_dynamic_vram_without_reserve(self):
        env = _base_env(dynamic_vram_enabled=True, reserve_vram_gb=None)
        hits = match_log_message("Allocation on device 0 would exceed allowed memory", env, self.rules)
        self.assertEqual([h["id"] for h in hits], ["log_oom_low_reserve_vram"])

    def test_oom_rule_precedence_with_reserve(self):
        env = _base_env(dynamic_vram_enabled=True, reserve_vram_gb=4.0)
        hits = match_log_message("RuntimeError: XPU out of memory", env, self.rules)
        self.assertEqual([h["id"] for h in hits], ["log_oom_general"])

    def test_cuda_attention_and_omnixpu_fallback_rules(self):
        env = _base_env()
        h1 = match_log_message(
            "Attention backend 'comfy kitchen attention' is unavailable; using PyTorch attention.",
            env,
            self.rules,
        )
        h2 = match_log_message(
            "[OmniXPU] DynamicVRAM boundary trim conflict (test); falling back to stock ComfyUI loader",
            env,
            self.rules,
        )
        self.assertEqual([h["id"] for h in h1], ["log_cuda_attention_backend"])
        self.assertEqual([h["id"] for h in h2], ["log_omnixpu_fallback"])

    def test_advisor_cooldown_and_websocket_emission(self):
        now = [100.0]
        events = []
        advisor = XPUAdvisor(
            emitter=lambda name, payload: events.append((name, payload)),
            clock=lambda: now[0],
        )
        env = _base_env(dynamic_vram_enabled=False)
        first = advisor.process_log_message("XPU out of memory", env_override=env)
        second = advisor.process_log_message("XPU out of memory", env_override=env)
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 0)
        now[0] = 200.0
        third = advisor.process_log_message("XPU out of memory", env_override=env)
        self.assertEqual(len(third), 1)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0][0], "xpu_advisor.alert")


    def test_fp8_diffusion_detection_and_log_rule(self):
        env = _base_env(
            has_loaded_fp8_diffusion=True,
            loaded_fp8_model_names="MiniMaxH3",
        )
        findings = evaluate_environment(env, self.rules)
        fp8_items = [f for f in findings if f["id"] == "env_fp8_diffusion_loaded"]
        self.assertEqual(len(fp8_items), 1)
        self.assertIn("MiniMaxH3", fp8_items[0]["title"])
        self.assertFalse(fp8_items[0]["toast"])

        hits = match_log_message("Selected mixed precision dtype float8_e4m3fn", _base_env(), self.rules)
        self.assertEqual([h["id"] for h in hits], ["log_fp8_emulated_ops"])

    def test_shared_vram_spill_pinned_memory_and_bmg_torch_rules(self):
        no_dyn_ids = {
            f["id"]
            for f in evaluate_environment(
                _base_env(dynamic_vram_enabled=False, shared_vram_mb=1500.0), self.rules
            )
        }
        self.assertIn("env_shared_vram_spill_no_dyn", no_dyn_ids)
        self.assertNotIn("env_shared_vram_spill_dyn", no_dyn_ids)

        dyn_ids = {
            f["id"]
            for f in evaluate_environment(
                _base_env(
                    shared_vram_mb=900.0,
                    disable_pinned_memory=True,
                    attn_backend="torch",
                    omni_xpu_target="bmg",
                ),
                self.rules,
            )
        }
        self.assertIn("env_shared_vram_spill_dyn", dyn_ids)
        self.assertIn("env_disable_pinned_memory", dyn_ids)
        self.assertIn("env_bmg_attn_torch", dyn_ids)

    def test_linux_xpu_environment_rules_work_without_windows_counters(self):
        linux_env = _base_env(
            platform="linux",
            torch_version="2.12.1+xpu",
            shared_vram_mb=None,
            attn_backend="torch",
            dynamic_vram_enabled=False,
        )
        ids = {f["id"] for f in evaluate_environment(linux_env, self.rules)}
        self.assertIn("env_dynamic_vram_disabled", ids)
        self.assertIn("env_bmg_attn_torch", ids)
        self.assertNotIn("env_torch_version_mismatch", ids)
        self.assertNotIn("env_shared_vram_spill_no_dyn", ids)

    def test_node_and_model_context_and_wan22_no_lora_alert(self):
        emitted = []
        advisor = XPUAdvisor(emitter=lambda ev, data: emitted.append((ev, data)))
        advisor.record_prompt(
            {
                "prompt": {
                    "37": {
                        "class_type": "UNETLoader",
                        "inputs": {
                            "unet_name": "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors",
                            "weight_dtype": "default",
                        },
                        "_meta": {"title": "Load Diffusion Model"},
                    }
                }
            }
        )
        env = _base_env()
        advisor.process_log_message(
            "Model storage policy: fast_disk=True paths=['C:\\\\ComfyUI\\\\models\\\\wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors']",
            env_override=env,
            active_node_id="37",
        )
        advisor.process_log_message(
            "Requested to load WAN21",
            env_override=env,
            active_node_id="37",
        )
        alerts = advisor.process_log_message(
            "Model WAN21 prepared for dynamic VRAM loading. 13628MB Staged. 0 patches attached.",
            env_override=env,
            active_node_id="37",
        )
        self.assertEqual(len(alerts), 1)
        alert = alerts[0]
        self.assertEqual(alert["id"], "log_wan22_standard_no_lora")
        self.assertEqual(alert["node_id"], "37")
        self.assertEqual(alert["node_label"], "#37 · UNETLoader (Load Diffusion Model)")
        self.assertEqual(
            alert["target_object"],
            "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors (WAN21)",
        )

        fp8_env = _base_env(has_loaded_fp8_diffusion=True, loaded_fp8_model_names="WAN21")
        with advisor._lock:
            node_id, node_label, target_obj = advisor._enrich_fp8_context_locked(fp8_env)
        self.assertEqual(node_id, "37")
        self.assertEqual(node_label, "#37 · UNETLoader (Load Diffusion Model)")
        self.assertEqual(
            target_obj,
            "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors (WAN21)",
        )
        self.assertEqual(
            fp8_env["loaded_fp8_model_names"],
            "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors (WAN21)",
        )

    def test_workflow_node_audit_rules_detect_cuda_and_gguf(self):
        ui_workflow = {
            "nodes": [
                {
                    "id": 226,
                    "type": "UnetLoaderGGUF",
                    "mode": 0,
                    "widgets_values": ["Wan2.2-I2V-A14B-HighNoise-Q3_K_S.gguf"],
                },
                {
                    "id": 227,
                    "type": "UnetLoaderGGUF",
                    "mode": 4,  # Bypassed -> should be ignored
                    "widgets_values": ["Wan2.2-I2V-A14B-LowNoise-Q3_K_S.gguf"],
                },
            ],
            "definitions": {
                "subgraphs": [
                    {
                        "name": "Character Replace",
                        "nodes": [
                            {
                                "id": 328,
                                "type": "OnnxDetectionModelLoader",
                                "mode": 0,
                                "widgets_values": [
                                    "vitpose-l-wholebody.onnx",
                                    "yolov10m.onnx",
                                    "CUDAExecutionProvider",
                                ],
                            },
                            {
                                "id": 324,
                                "type": "DownloadAndLoadSAM2Model",
                                "mode": 0,
                                "widgets_values": [
                                    "sam2.1_hiera_base_plus.safetensors",
                                    "video",
                                    "cuda",
                                    "fp16",
                                ],
                            },
                        ],
                    }
                ]
            },
        }
        findings = evaluate_workflow(ui_workflow, _base_env(), self.rules)
        by_rule_node = {(f["id"], f["node_id"]): f for f in findings}
        self.assertIn(("wf_gguf_loader", "226"), by_rule_node)
        self.assertNotIn(("wf_gguf_loader", "227"), by_rule_node)
        self.assertIn(("wf_onnx_cuda_provider", "328"), by_rule_node)
        self.assertIn(("wf_node_device_cuda", "324"), by_rule_node)
        self.assertEqual(by_rule_node[("wf_node_device_cuda", "324")]["target_object"], "sam2.1_hiera_base_plus.safetensors")
        self.assertEqual(
            by_rule_node[("wf_gguf_loader", "226")]["target_object"],
            "Wan2.2-I2V-A14B-HighNoise-Q3_K_S.gguf",
        )
        self.assertFalse(by_rule_node[("wf_gguf_loader", "226")]["toast"])
        self.assertIn(".safetensors", by_rule_node[("wf_gguf_loader", "226")]["tip"])
        self.assertIn("int8_convrot", by_rule_node[("wf_gguf_loader", "226")]["tip"])

    def test_generic_cuda_device_and_attention_without_prompt_false_positives(self):
        wf = {
            "prompt": {
                "1": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {"text": "cuda"},
                },
                "2": {
                    "class_type": "AnyThirdPartyCustomNode",
                    "inputs": {"device": "cuda:0", "precision": "fp16"},
                },
                "3": {
                    "class_type": "CustomFlashAttentionPatch",
                    "inputs": {"mode": "enabled"},
                },
            }
        }
        findings = evaluate_workflow(wf, _base_env(), self.rules)
        by_rule_node = {(f["id"], f["node_id"]): f for f in findings}
        # Prompt nodes must never trigger CUDA device warnings even when text == "cuda".
        self.assertNotIn(("wf_node_device_cuda", "1"), by_rule_node)
        # Arbitrary non-prompt nodes with cuda / cuda:0 device widgets are caught.
        self.assertIn(("wf_node_device_cuda", "2"), by_rule_node)
        self.assertEqual(by_rule_node[("wf_node_device_cuda", "2")]["target_object"], "cuda:0")
        self.assertFalse(by_rule_node[("wf_node_device_cuda", "2")]["toast"])
        # Generic CUDA-only node classes are flagged passively without toasts.
        self.assertIn(("wf_cuda_only_node_class", "3"), by_rule_node)
        self.assertFalse(by_rule_node[("wf_cuda_only_node_class", "3")]["toast"])

    def test_generic_cuda_and_cpu_fallback_log_rules(self):
        env = _base_env()
        cuda_hits = match_log_message("AssertionError: CUDA is not available on this system", env, self.rules)
        self.assertEqual([h["id"] for h in cuda_hits], ["log_cuda_only_runtime"])

        cpu_hits = match_log_message("xformers is not available, falling back to CPU", env, self.rules)
        self.assertEqual([h["id"] for h in cpu_hits], ["log_cpu_fallback_slow"])
        self.assertFalse(cpu_hits[0]["toast"])

        adapter_hits = match_log_message("[OmniXPU] third-party adapter Ref2VA-VSA skipped: mock failure", env, self.rules)
        self.assertEqual([h["id"] for h in adapter_hits], ["log_omnixpu_fallback"])

    def test_workflow_fp8_loader_panel_tip_without_toast(self):
        wf = {
            "prompt": {
                "10": {
                    "class_type": "UNETLoader",
                    "inputs": {
                        "unet_name": "flux1-dev-fp8.safetensors",
                        "weight_dtype": "fp8_e4m3fn",
                    },
                }
            }
        }
        findings = evaluate_workflow(wf, _base_env(), self.rules)
        fp8 = [f for f in findings if f["id"] == "wf_fp8_diffusion_in_workflow"]
        self.assertEqual(len(fp8), 1)
        self.assertFalse(fp8[0]["toast"])
        self.assertIn("int8_convrot", fp8[0]["tip"])
        self.assertIn("flux1-dev-fp8.safetensors", fp8[0]["tip"])

    def test_windows_no_reserve_vram_gentle_info_rule(self):
        win_findings = evaluate_environment(_base_env(reserve_vram_gb=None), self.rules)
        by_id = {f["id"]: f for f in win_findings}
        self.assertIn("env_win_no_reserve_vram", by_id)
        item = by_id["env_win_no_reserve_vram"]
        self.assertEqual(item["severity"], "info")
        self.assertFalse(item["toast"])
        self.assertIn("--reserve-vram 1", item["tip"])
        self.assertIn("--reserve-vram 2", item["tip"])

        linux_ids = {
            f["id"]
            for f in evaluate_environment(_base_env(platform="linux", reserve_vram_gb=None), self.rules)
        }
        self.assertNotIn("env_win_no_reserve_vram", linux_ids)

    def test_plain_language_rules_and_fp8_exclusive_group_intact(self):
        by_id = {r["id"]: r for r in self.rules}
        self.assertEqual(len(self.rules), 36)
        self.assertEqual(by_id["env_fp8_diffusion_loaded"].get("exclusive_group"), "fp8_quant")
        self.assertEqual(by_id["log_fp8_emulated_ops"].get("exclusive_group"), "fp8_quant")

        for rule_id in (
            "env_missing_omnixpu_extension",
            "env_missing_omni_kernel",
            "env_kitchen_xpu_unavailable",
            "env_bmg_attn_torch",
        ):
            self.assertIn("https://github.com/wildersa/ComfyUI-Intel-Arc-XPU", by_id[rule_id]["tip"])

        banned_jargon = (
            "VMM map/unmap churn",
            "sawtooth Compute",
            "VBAR/allocator",
            "D2H/H2D",
            "emulates FP8 via dequantization",
            "dequantize block-by-block",
        )
        for rule in self.rules:
            self.assertTrue(rule["title"].strip())
            self.assertTrue(rule["tip"].strip())
            combined = f"{rule['title']} {rule['tip']}"
            for phrase in banned_jargon:
                self.assertNotIn(phrase, combined)

    def test_vmm_thrashing_with_free_vram_vs_one_shot_load(self):
        now = [100.0]
        events = []
        advisor = XPUAdvisor(
            emitter=lambda name, payload: events.append((name, payload)),
            clock=lambda: now[0],
        )

        # One-shot model load (only map_bytes increases, unmap_bytes stays 0) -> no thrashing
        mb = 1024 * 1024
        t0 = {
            "xpu_available": True,
            "total_vram_mb": 32768.0,
            "free_vram_mb": 16384.0,
            "free_vram_ratio": 0.50,
            "reserved_vram_mb": 6000.0,
            "reserve_vram_gb": 2.0,
            "vmm_stats": {"map_bytes": 0, "unmap_bytes": 0, "physical_release_calls": 0},
        }
        t1_load = {
            **t0,
            "free_vram_mb": 10240.0,
            "free_vram_ratio": 0.3125,
            "vmm_stats": {"map_bytes": 6000 * mb, "unmap_bytes": 0, "physical_release_calls": 0},
        }
        self.assertEqual(advisor.sample_runtime(telemetry_override=t0), [])
        now[0] += 2.5
        self.assertEqual(advisor.sample_runtime(telemetry_override=t1_load), [])

        # Two consecutive churn intervals (map + unmap + physical release) while 31% VRAM is free
        now[0] += 2.5
        t2_churn = {
            **t1_load,
            "vmm_stats": {
                "map_bytes": 7024 * mb,
                "unmap_bytes": 1024 * mb,
                "physical_release_calls": 16,
            },
        }
        self.assertEqual(advisor.sample_runtime(telemetry_override=t2_churn), [])

        now[0] += 2.5
        t3_churn = {
            **t1_load,
            "vmm_stats": {
                "map_bytes": 8048 * mb,
                "unmap_bytes": 2048 * mb,
                "physical_release_calls": 32,
            },
        }
        alerts = advisor.sample_runtime(telemetry_override=t3_churn)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["id"], "rt_vmm_thrashing_idle_vram")
        self.assertEqual(alerts[0]["severity"], "warn")
        self.assertTrue(alerts[0]["toast"])
        self.assertEqual(events[0][0], "xpu_advisor.alert")

    def test_genuine_full_vram_streaming_separates_from_idle_vram_thrashing(self):
        now = [100.0]
        advisor = XPUAdvisor(clock=lambda: now[0])
        mb = 1024 * 1024
        base = {
            "xpu_available": True,
            "total_vram_mb": 32768.0,
            "free_vram_mb": 2048.0,
            "free_vram_ratio": 0.0625,  # Genuine VRAM saturation (< 20%)
            "reserved_vram_mb": 28000.0,
            "gpu_copy_pct": 62.0,
            "gpu_compute_pct": 35.0,
        }
        advisor.sample_runtime(
            telemetry_override={
                **base,
                "vmm_stats": {"map_bytes": 1000 * mb, "unmap_bytes": 500 * mb, "physical_release_calls": 5},
            }
        )
        now[0] += 2.5
        advisor.sample_runtime(
            telemetry_override={
                **base,
                "vmm_stats": {"map_bytes": 2000 * mb, "unmap_bytes": 1500 * mb, "physical_release_calls": 20},
            }
        )
        now[0] += 2.5
        alerts = advisor.sample_runtime(
            telemetry_override={
                **base,
                "vmm_stats": {"map_bytes": 3000 * mb, "unmap_bytes": 2500 * mb, "physical_release_calls": 35},
            }
        )
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["id"], "rt_vram_pressure_streaming")
        self.assertEqual(alerts[0]["severity"], "info")
        self.assertFalse(alerts[0]["toast"])

    def test_pdh_copy_vs_compute_sawtooth_and_cooldown_dedup(self):
        now = [10.0]
        events = []
        advisor = XPUAdvisor(
            emitter=lambda name, payload: events.append((name, payload)),
            clock=lambda: now[0],
        )
        advisor.record_prompt(
            {
                "prompt": {
                    "12": {
                        "class_type": "KSampler",
                        "inputs": {},
                        "_meta": {"title": "Main Sampler"},
                    }
                }
            }
        )

        # Single initial Copy spike followed by healthy high Compute -> no alert
        healthy_seq = [
            (75.0, 10.0),
            (3.0, 94.0),
            (2.0, 96.0),
            (1.0, 95.0),
        ]
        for copy_pct, comp_pct in healthy_seq:
            now[0] += 2.5
            res = advisor.sample_runtime(
                telemetry_override={
                    "xpu_available": True,
                    "total_vram_mb": 32768.0,
                    "free_vram_mb": 12000.0,
                    "free_vram_ratio": 0.3662,
                    "gpu_copy_pct": copy_pct,
                    "gpu_compute_pct": comp_pct,
                },
                active_node_id="12",
            )
            self.assertEqual(res, [])

        # Reset window and feed Copy-vs-Compute sawtooth while 37% VRAM sits free
        advisor.clear_runtime_alerts()
        sawtooth_seq = [
            (55.0, 12.0),
            (38.0, 72.0),
            (60.0, 14.0),
        ]
        fired = []
        for copy_pct, comp_pct in sawtooth_seq:
            now[0] += 2.5
            fired.extend(
                advisor.sample_runtime(
                    telemetry_override={
                        "xpu_available": True,
                        "total_vram_mb": 32768.0,
                        "free_vram_mb": 12000.0,
                        "free_vram_ratio": 0.3662,
                        "gpu_copy_pct": copy_pct,
                        "gpu_compute_pct": comp_pct,
                    },
                    active_node_id="12",
                )
            )
        self.assertEqual(len(fired), 1)
        self.assertEqual(fired[0]["id"], "rt_pcie_copy_compute_idle_vram")
        self.assertEqual(fired[0]["node_id"], "12")
        self.assertEqual(fired[0]["node_label"], "#12 · KSampler (Main Sampler)")

        # Interval gating (< 2.0s) and cooldown (< 120s) both prevent duplicate emission
        now[0] += 0.5
        self.assertEqual(
            advisor.sample_runtime(
                telemetry_override={
                    "xpu_available": True,
                    "total_vram_mb": 32768.0,
                    "free_vram_mb": 12000.0,
                    "free_vram_ratio": 0.3662,
                    "gpu_copy_pct": 65.0,
                    "gpu_compute_pct": 10.0,
                }
            ),
            [],
        )
        now[0] += 10.0
        self.assertEqual(
            advisor.sample_runtime(
                telemetry_override={
                    "xpu_available": True,
                    "total_vram_mb": 32768.0,
                    "free_vram_mb": 12000.0,
                    "free_vram_ratio": 0.3662,
                    "gpu_copy_pct": 65.0,
                    "gpu_compute_pct": 10.0,
                }
            ),
            [],
        )

        # After 120s cooldown expires, alert may fire again
        now[0] += 125.0
        re_fired = advisor.sample_runtime(
            telemetry_override={
                "xpu_available": True,
                "total_vram_mb": 32768.0,
                "free_vram_mb": 12000.0,
                "free_vram_ratio": 0.3662,
                "gpu_copy_pct": 65.0,
                "gpu_compute_pct": 10.0,
            }
        )
        self.assertEqual(len(re_fired), 1)
        self.assertEqual(len(events), 2)

    def test_aimdo_budget_mismatch_detection(self):
        now = [50.0]
        advisor = XPUAdvisor(clock=lambda: now[0])
        sample = {
            "xpu_available": True,
            "total_vram_mb": 32768.0,
            "free_vram_mb": 10000.0,
            "free_vram_ratio": 0.3052,
            "reserved_vram_mb": 6000.0,
            "aimdo_vbar_resident_mb": 8000.0,
            "aimdo_total_vram_mb": 22000.0,  # 8000 MB gap over reserved+vbar
        }
        self.assertEqual(advisor.sample_runtime(telemetry_override=sample), [])
        now[0] += 2.5
        alerts = advisor.sample_runtime(telemetry_override=sample)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["id"], "rt_aimdo_budget_mismatch")
        self.assertEqual(alerts[0]["severity"], "warn")

    def test_non_windows_and_missing_aimdo_fallbacks(self):
        with mock.patch.object(rules_mod.sys, "platform", "linux"):
            self.assertIsNone(_read_windows_gpu_engine_utilization())

        real_import = builtins.__import__

        def _blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name.startswith("comfy_aimdo"):
                raise ImportError("comfy_aimdo not installed")
            return real_import(name, globals, locals, fromlist, level)

        saved_mods = {
            k: sys.modules.pop(k)
            for k in list(sys.modules)
            if k == "comfy_aimdo" or k.startswith("comfy_aimdo.")
        }
        try:
            with mock.patch("builtins.__import__", side_effect=_blocked_import):
                self.assertIsNone(read_aimdo_runtime_stats())
                snap = collect_runtime_telemetry(timestamp=1.0)
                self.assertIsNone(snap["vmm_stats"])
                self.assertIsNone(snap["aimdo_total_vram_mb"])
        finally:
            sys.modules.update(saved_mods)

    def test_runtime_monitor_disabled_by_default_and_opt_in(self):
        advisor = XPUAdvisor()
        with mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("XPU_ADVISOR_RUNTIME_MONITOR", None)
            self.assertFalse(advisor.start_runtime_monitor())
            self.assertIsNone(advisor._monitor_thread)

        with mock.patch.dict("os.environ", {"XPU_ADVISOR_RUNTIME_MONITOR": "1"}):
            try:
                self.assertTrue(advisor.start_runtime_monitor(interval_seconds=5.0))
                self.assertIsNotNone(advisor._monitor_thread)
                self.assertTrue(advisor._monitor_thread.is_alive())
            finally:
                advisor.stop_runtime_monitor()


if __name__ == "__main__":
    unittest.main()
