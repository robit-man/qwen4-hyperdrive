"""Memory-planning regressions without loading a model or running a CUDA job."""
import ast
import math
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch


RUNTIME = (Path(__file__).resolve().parents[1] / "setup.sh").read_text().split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
TREE = ast.parse(RUNTIME)
MIB = 1024 * 1024


def functions(*names, **overrides):
    scope = dict(os=os, Path=Path, math=math, re=re, struct=struct, shlex=shlex,
                 subprocess=subprocess, time=time, MIB=MIB, CONTEXT_STEP=1024, L=4)
    nodes = [node for node in TREE.body if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "hyperdrive.py", "exec"), scope)
    scope.update(overrides)
    return scope


class ContextTests(unittest.TestCase):
    def test_persistent_prompt_cache_preserves_the_qualified_memory_plan(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as directory:
            scope = functions("persistent_prompt_plan", "argument", "change_arg",
                              ROOT=Path(directory),
                              available_ram=lambda: 62439,
                              capture=lambda _: "--cache-disk PATH --slot-save-path PATH",
                              shutil=SimpleNamespace(disk_usage=lambda _: SimpleNamespace(free=500 * 1024 * MIB)))
            original = {"argv": ["server", "--cache-ram", "1024"], "context": 1048576,
                        "estimate": {"host_mib": 58373}, "ram_reserve_mib": 3206}
            plan = scope["persistent_prompt_plan"](original)
            self.assertEqual(plan["context"], original["context"])
            self.assertEqual(plan["estimate"], original["estimate"])
            self.assertEqual(plan["prompt_cache"]["disk_mib"], 32768)
            self.assertEqual(plan["prompt_cache"]["ram_mib"], 1024)
            self.assertIn("--slot-save-path", plan["argv"])
            self.assertNotIn("--cache-disk", original["argv"])
            self.assertEqual((Path(directory) / "prompt-cache").stat().st_mode & 0o777, 0o700)
            scope["available_ram"] = lambda: 61369
            pressured = scope["persistent_prompt_plan"](original)
            self.assertEqual(pressured["context"], original["context"])
            self.assertEqual(pressured["ram_reserve_mib"], original["ram_reserve_mib"])
            self.assertEqual(pressured["prompt_cache"]["ram_mib"], 640)
            self.assertEqual(pressured["estimate"]["host_mib"], 57989)

            scope["capture"] = lambda _: "older engine"
            self.assertIs(scope["persistent_prompt_plan"](original), original)
            scope["capture"] = lambda _: "--cache-disk PATH --slot-save-path PATH"
            scope["shutil"] = SimpleNamespace(disk_usage=lambda _: SimpleNamespace(free=512 * MIB))
            self.assertIs(scope["persistent_prompt_plan"](original), original)

    def test_restart_checkpoint_is_saved_only_when_idle_and_restored_only_for_matching_state(self):
        import hashlib
        import json
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            binary, model = folder / "server", folder / "model.gguf"
            binary.write_bytes(b"engine")
            model.write_bytes(b"weights")
            calls = []
            busy = False

            def request(port, path, payload=None, timeout=None):
                calls.append(path)
                if path == "/slots":
                    return [{"id": 0, "is_processing": busy}]
                if "action=save" in path:
                    (folder / payload["filename"]).write_bytes(b"checkpoint")
                    return {"n_saved": 2048}
                return {"n_restored": 2048}

            scope = functions("save_restart_checkpoint", "restore_restart_checkpoint",
                              "restart_checkpoint_key", "argument",
                              hashlib=hashlib, json=json, request=request,
                              available_ram=lambda: 16000,
                              read_json=lambda p, default: json.loads(p.read_text()) if p.exists() else default,
                              atomic_json=lambda p, v: p.write_text(json.dumps(v)),
                              shutil=SimpleNamespace(disk_usage=lambda _: SimpleNamespace(free=100000 * MIB)))
            plan = {"argv": [str(binary), "-m", str(model), "-ctk", "q8_0", "-ctv", "q8_0"],
                    "estimate": {"host_mib": 30000}, "ram_reserve_mib": 3200,
                    "prompt_cache": {"slot_dir": str(folder), "slot_max_mib": 2048}}
            scope["save_restart_checkpoint"](17381, plan, 1048576)
            self.assertTrue((folder / "slot.bin").exists())
            self.assertEqual(scope["restore_restart_checkpoint"](17381, plan, 1048576), 2048)
            self.assertEqual(scope["restore_restart_checkpoint"](17381, plan, 32768), 0)
            busy = True
            scope["save_restart_checkpoint"](17381, plan, 1048576)
            self.assertEqual(calls.count("/slots/0?action=save"), 1)
            self.assertEqual(calls.count("/slots/0?action=restore"), 1)
            model.write_bytes(b"new weights")
            self.assertEqual(scope["restore_restart_checkpoint"](17381, plan, 1048576), 0)

    def test_vision_projector_is_pinned_to_supported_target(self):
        downloads = []
        def download(*args, **kwargs):
            downloads.append((args, kwargs))
            return "/models/mmproj.gguf"
        scope = functions("vision_profile", "argument", download=download,
                          gguf_context_limit=lambda *a, **k: ("qwen4exp", 1048576))
        profile = {"argv": ["server", "-m", "/models/Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf"]}
        result = scope["vision_profile"](profile)
        self.assertEqual(result["argv"][-3:], ["--mmproj", "/models/mmproj.gguf", "--no-mmproj-offload"])
        self.assertEqual(downloads[0][1]["pinned_size"], 902822528)
        self.assertEqual(len(downloads[0][1]["pinned_sha256"]), 64)
        self.assertNotIn("--mmproj", profile["argv"])
        self.assertIs(scope["vision_profile"](result), result)
        unknown = {"argv": ["server", "-m", "/models/other.gguf"]}
        self.assertIs(scope["vision_profile"](unknown), unknown)
        self.assertEqual(len(downloads), 1)

    def test_vision_projector_memory_is_budgeted(self):
        scope = functions("estimate_context", "argument", "estimator_args",
                          subprocess=type("Subprocess", (), {"run": staticmethod(lambda *a, **k:
                              subprocess.CompletedProcess([], 0, "Host 18000 13000 2000\n", ""))}),
                          shared_gpu_memory=lambda: False, model_size_mib=lambda _: 862)
        record = {"argv": ["server", "-m", "target"], "profile": {"backend": "cpu"}}
        estimate = scope["estimate_context"]
        text = estimate(record, "fit", 1048576, {}, 1024, 33876)["host_mib"]
        vision = estimate(dict(record, argv=[*record["argv"], "--mmproj", "projector", "--no-mmproj-offload"]),
                          "fit", 1048576, {}, 1024, 33876)["host_mib"]
        self.assertEqual(vision - text, 862 + 2048)

    def test_pinned_q8_mtp_budget_requires_verified_model_and_geometry(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "draft.gguf"
            path.write_bytes(b"known draft")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            scope = functions("verified_q8_mtp_draft", "argument", "sha256_file", hashlib=hashlib,
                              DRAFTERS={"mtp-q4": ("repo", "rev", "filename", path.stat().st_size, digest)})
            args = ["server", "--spec-type", "ngram-mod,draft-mtp", "--spec-draft-type-k", "q8_0",
                    "--spec-draft-type-v", "q8_0", "-np", "1", "-b", "1024", "-ub", "512"]
            check = scope["verified_q8_mtp_draft"]
            self.assertTrue(check(args, str(path)))
            self.assertFalse(check([*args, "--spec-draft-n-max", "12"], str(path)))
            path.write_bytes(b"unknown MTP")
            self.assertFalse(check(args, str(path)))

    def test_verified_draft_budget_retains_full_allocation_and_margin(self):
        scope = functions("estimate_context", "argument", "estimator_args",
                          subprocess=type("Subprocess", (), {"run": staticmethod(lambda *a, **k:
                              subprocess.CompletedProcess([], 0, "Host 18809 13668 1939\n", ""))}),
                          shared_gpu_memory=lambda: False, model_size_mib=lambda _: 1037)
        record = {"argv": ["server", "-m", "target", "--spec-type", "draft-mtp", "-md", "draft",
                           "--cache-ram", "1024"], "profile": {"backend": "cpu"}}
        estimate = scope["estimate_context"]
        unverified = estimate(record, "fit", 1048576, {}, 1024, 33876)["host_mib"]
        verified = estimate(dict(record, verified_q8_mtp_draft=True), "fit", 1048576, {}, 1024, 33876)["host_mib"]
        self.assertEqual(unverified - verified, 8192 + 1024 - 1360 - 2048)
        self.assertEqual(verified, 33876 + 13668 + 1939 + 1024 + 512 + 1037 + 1360 + 2048)

    def test_context_grows_with_available_ram_and_respects_manual_cap(self):
        memory = {"total_mib": 65536, "available_mib": 56000}
        scope = functions("context_plan", "argument", "reserve_mib", "change_arg",
                          gguf_context_limit=lambda _: 1048576,
                          estimator_binary=lambda _: "fit",
                          memory_snapshot=lambda: dict(memory),
                          model_size_mib=lambda _: 34000,
                          estimate_context=lambda *args: {
                              "host_mib": 35000 + args[2] // 8, "gpu_mib": {}})
        profile = {"argv": ["server", "-m", "model", "-ngl", "0"],
                   "profile": {"backend": "cpu"}}
        small = scope["context_plan"](profile, "auto", "auto", "auto")
        memory["available_mib"] = 62000
        large = scope["context_plan"](profile, "auto", "auto", "auto")
        cap = scope["context_plan"](profile, 32768, "auto", "auto")
        self.assertGreater(small["context"], 32768)
        self.assertGreater(large["context"], small["context"])
        self.assertEqual(large["ram_reserve_mib"], 3277)
        self.assertLessEqual(large["estimate"]["host_mib"] + 3277, memory["available_mib"])
        self.assertGreater(35000 + (large["context"] + 1024) // 8 + 3277, memory["available_mib"])
        self.assertEqual(cap["context"], 32768)
        memory["available_mib"] = 36000
        with self.assertRaisesRegex(RuntimeError, "Insufficient memory"):
            scope["context_plan"](profile, "auto", "auto", "auto")

    def test_cgroup_ancestor_limits_and_reclaimable_pages(self):
        files = {
            "/proc/meminfo": "MemTotal: 65536000 kB\nMemAvailable: 61440000 kB\n",
            "/proc/self/cgroup": "0::/user.slice/test.service\n",
            "/sys/fs/cgroup/user.slice/test.service/memory.current": str(12 * 1024 * MIB),
            "/sys/fs/cgroup/user.slice/test.service/memory.stat": f"inactive_file {2 * 1024 * MIB}\n",
            "/sys/fs/cgroup/user.slice/test.service/memory.max": str(24 * 1024 * MIB),
            "/sys/fs/cgroup/user.slice/test.service/memory.high": "max",
            "/sys/fs/cgroup/user.slice/memory.current": str(16 * 1024 * MIB),
            "/sys/fs/cgroup/user.slice/memory.stat": f"inactive_file {1024 * MIB}\n",
            "/sys/fs/cgroup/user.slice/memory.max": str(20 * 1024 * MIB),
            "/sys/fs/cgroup/user.slice/memory.high": "max",
        }

        def read(path, *args, **kwargs):
            if str(path) not in files:
                raise FileNotFoundError(path)
            return files[str(path)]

        with patch.object(Path, "read_text", read):
            self.assertEqual(functions("memory_snapshot")["memory_snapshot"](),
                             {"total_mib": 20 * 1024, "available_mib": 5 * 1024})

    def test_real_gguf_layout_reads_model_context_regardless_of_metadata_order(self):
        def string(value):
            data = value.encode()
            return struct.pack("<Q", len(data)) + data

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.gguf"
            entries = [
                string("tokenizer.tokens") + struct.pack("<IIQ", 9, 8, 2) + string("a") + string("b"),
                string("qwen4moe.context_length") + struct.pack("<II", 4, 1048576),
                string("general.architecture") + struct.pack("<I", 8) + string("qwen4moe"),
            ]
            path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)) + b"".join(entries))
            self.assertEqual(functions("gguf_context_limit")["gguf_context_limit"](path), 1048576)

    def test_estimate_counts_missing_model_weights_prompt_cache_and_context(self):
        def fake_run(command, **kwargs):
            self.assertIn("--fit-print", command)
            self.assertIn("-ctk", command)
            self.assertNotIn("--cache-ram", command)
            return subprocess.CompletedProcess(command, 0, "Host 32000 8000 256\n", "")

        scope = functions("estimate_context", "argument", "estimator_args",
                          subprocess=type("Subprocess", (), {"run": staticmethod(fake_run)}),
                          shared_gpu_memory=lambda: False)
        record = {"argv": ["server", "-m", "model", "-ctk", "q8_0", "-ctv", "q8_0",
                           "-c", "32768", "-ngl", "0", "--cache-ram", "1024"],
                  "profile": {"backend": "cpu"}}
        plan = scope["estimate_context"](record, "fit", 65536, {}, 1024, 34000)
        self.assertEqual(plan, {"host_mib": 34000 + 8000 + 256 + 1024 + 512, "gpu_mib": {}})

    def test_real_server_context_is_used_instead_of_the_requested_value(self):
        class Process:
            def poll(self):
                return None
        process = Process()
        def get(port, path, timeout):
            if path == "/health":
                return {"status": "ok"}
            if path == "/props":
                return {"default_generation_settings": {"n_ctx": 65536}}
            raise AssertionError(path)

        scope = functions("start", "change_arg", "argument", free_port=lambda port: port,
                          available_ram=lambda: 6000, request=get,
                          completion=lambda *a: {"generation_settings": {"n_ctx": 65536}},
                          stop_process=lambda p: None, json=__import__("json"))
        with patch.object(subprocess, "Popen", return_value=process):
            actual = scope["start"](["server", "-c", "131072"], 17381, 131072, ram_floor=3000)
        self.assertEqual(actual.actual_context, 65536)

    def test_prefill_counters_measure_new_prompt_work_without_resetting_cache(self):
        counters = ("prompt_tokens_total", "prompt_seconds_total",
                    "tokens_predicted_total", "tokens_predicted_seconds_total")
        delta = functions("prefill_delta", PREFILL_COUNTERS=counters)["prefill_delta"]
        before = dict(zip(counters, (1000, 20, 800, 40)))
        after = dict(zip(counters, (1800, 30, 850, 45)), n_tokens_max=12000)
        result = delta(before, after)
        self.assertEqual(result["processed_prompt_tokens"], 800)
        self.assertEqual(result["prefill_tokens_per_second"], 80)
        self.assertEqual(result["generated_tokens"], 50)
        self.assertEqual(result["context_high_water"], 12000)
        with self.assertRaisesRegex(RuntimeError, "counters reset"):
            delta(after, before)

    def test_automatic_context_replans_after_previous_worker_releases_memory(self):
        small = {"context": 593920, "native_context": 1048576,
                 "memory": {"available_mib": 47731, "total_mib": 64108}}
        full = {"context": 1048576, "native_context": 1048576,
                "memory": {"available_mib": 62401, "total_mib": 64108}}
        with patch.object(time, "monotonic", return_value=0):
            from unittest.mock import Mock
            planner = Mock(side_effect=[small, full])
            scope = functions("context_plan_for_start", context_plan=planner,
                              available_ram=lambda: 62401)
            result = scope["context_plan_for_start"]({}, "auto", "auto", "auto")
            self.assertEqual(result, full)
            self.assertEqual(planner.call_count, 2)

    def test_explicit_context_does_not_wait_for_memory_recovery(self):
        plan = {"context": 32768, "native_context": 1048576}
        scope = functions("context_plan_for_start", context_plan=lambda *args: plan,
                          available_ram=lambda: self.fail("explicit context should not be re-planned"))
        self.assertEqual(scope["context_plan_for_start"]({}, 32768, "auto", "auto"), plan)

    def test_memory_change_between_plan_and_load_refuses_the_stale_plan(self):
        scope = functions("plan_fits_now", available_ram=lambda: 42000,
                          device_memory=lambda _: {})
        plan = {"estimate": {"host_mib": 41000, "gpu_mib": {}},
                "ram_reserve_mib": 3277, "devices": {}, "vram_reserve_mib": {}}
        self.assertFalse(scope["plan_fits_now"](plan, "server"))
        scope["available_ram"] = lambda: 45000
        self.assertTrue(scope["plan_fits_now"](plan, "server"))

    def test_device_memory_is_checked_per_gpu(self):
        memory = {"total_mib": 65536, "available_mib": 60000}
        devices = {"CUDA0": {"total_mib": 16384, "available_mib": 10000},
                   "CUDA1": {"total_mib": 16384, "available_mib": 14000}}
        scope = functions("context_plan", "argument", "reserve_mib", "change_arg",
                          gguf_context_limit=lambda _: 262144,
                          estimator_binary=lambda _: "fit",
                          memory_snapshot=lambda: memory,
                          model_size_mib=lambda _: 34000,
                          device_memory=lambda _: devices,
                          estimate_context=lambda *args: {
                              "host_mib": 30000, "gpu_mib": {"CUDA0": args[2] // 10, "CUDA1": 1000}})
        profile = {"argv": ["server", "-m", "model", "-ngl", "auto"],
                   "profile": {"backend": "cuda"}}
        plan = scope["context_plan"](profile, "auto", "auto", "auto")
        self.assertLessEqual(plan["estimate"]["gpu_mib"]["CUDA0"] + 1024, 10000)
        self.assertGreater((plan["context"] + 1024) // 10 + 1024, 10000)


if __name__ == "__main__":
    unittest.main()
