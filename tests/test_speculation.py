"""Check that proposal tuning leaves the target and serving context intact."""
import hashlib
import json
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
from types import SimpleNamespace
from test_context_plan import functions


class SpeculationTests(unittest.TestCase):
    def test_exact_hybrid_keeps_target_sampler_and_context(self):
        original = {"argv": ["stock", "-m", "target.gguf", "-c", "1048576", "-t", "4",
                              "-ctk", "q8_0", "-ctv", "q8_0", "--spec-type", "none"],
                    "context": 1048576, "profile": {"backend": "cpu", "spec": "none"}}
        scope = functions("speculation_profile", "exact_hybrid_profile")
        candidate = scope["exact_hybrid_profile"](original, "exact", "mtp.gguf")
        self.assertEqual(candidate["argv"][:11], ["exact", *original["argv"][1:11]])
        self.assertEqual(candidate["context"], 1048576)
        self.assertEqual(candidate["profile"]["spec"], "exact-hybrid")
        self.assertIn("ngram-mod,draft-mtp", candidate["argv"])
        self.assertNotIn("--temp", candidate["argv"])
        self.assertNotIn("--top-k", candidate["argv"])
        self.assertEqual(original["argv"][0], "stock")

    def test_proposal_changes_preserve_full_target_and_runtime_controls(self):
        profile = {
            "argv": ["server", "-m", "target.gguf", "-c", "1048576", "-ngl", "0",
                     "-ctk", "q8_0", "-ctv", "q8_0", "-t", "4",
                     "--spec-type", "ngram-mod", "--spec-ngram-mod-n-match", "12",
                     "--spec-draft-backend-sampling", "--lazy-mode", "auto"],
            "profile": {"backend": "cpu", "spec": "ngram", "label": "Q4_K_M"},
            "context": 1048576,
        }
        scope = functions("speculation_profile")
        result = scope["speculation_profile"](profile, "mtp-q4", 2, "draft.gguf")
        self.assertEqual(result["argv"], [
            "server", "-m", "target.gguf", "-c", "1048576", "-ngl", "0",
            "-ctk", "q8_0", "-ctv", "q8_0", "-t", "4", "--lazy-mode", "auto",
            "--spec-type", "draft-mtp", "-md", "draft.gguf", "--spec-draft-ngl", "0",
            "--spec-draft-n-max", "2", "--spec-draft-sampling", "greedy"])
        self.assertEqual(result["context"], profile["context"])
        self.assertEqual(result["profile"]["label"], "Q4_K_M")
        self.assertEqual(profile["profile"]["spec"], "ngram")

    def test_candidate_must_match_tokens_context_and_performance_gates(self):
        wins = functions("speculation_wins")["speculation_wins"]
        baseline = dict(status="done", exact_match=True, context=1048576,
                        decode_tps=10.0, wall_tps=5.0)
        improved = dict(baseline, decode_tps=11.0)
        self.assertTrue(wins(improved, baseline))
        for change in (dict(exact_match=False), dict(context=32768),
                       dict(decode_tps=10.1), dict(wall_tps=4.0), dict(status="failed")):
            with self.subTest(change=change):
                self.assertFalse(wins(dict(improved, **change), baseline))

    def test_greedy_speedup_cannot_hide_normal_sampling_regression(self):
        wins = functions("speculation_wins")["speculation_wins"]
        baseline = dict(status="done", exact_match=True, context=1048576,
                        decode_tps=10.0, wall_tps=5.0, sampled_exact_match=True,
                        sampled_decode_tps=10.0, sampled_wall_tps=5.0)
        improved = dict(baseline, decode_tps=16.0, sampled_decode_tps=12.0)
        self.assertTrue(wins(improved, baseline))
        for change in (dict(sampled_decode_tps=8.97), dict(sampled_exact_match=False),
                       dict(sampled_wall_tps=4.0)):
            with self.subTest(change=change):
                self.assertFalse(wins(dict(improved, **change), baseline))

    def test_normal_sampling_screen_uses_server_defaults_and_cached_turn(self):
        calls = []

        def request(port, route, payload, timeout):
            calls.append(payload)
            return {"tokens": list(range(64)), "content": " result",
                    "timings": {"predicted_n": 64, "predicted_ms": 4000}}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scope = functions("speculation_trial", json=json, STATE=root, LOGS=root,
                              RAM_RESERVE="auto", VRAM_RESERVE="auto", free_port=lambda: 17381,
                              read_json=lambda *args: {},
                              context_plan=lambda *args: {"argv": ["server"], "context": 1048576,
                                                          "ram_reserve_mib": 3206},
                              start=lambda *args, **kwargs: SimpleNamespace(actual_context=1048576),
                              stop_process=lambda process: None, request=request)
            record = {"profile": {"backend": "cpu"}, "argv": ["server"]}
            result = scope["speculation_trial"](record, [("planning", "prompt")],
                                                  check_sampled=True, context_limit=1048576)
            self.assertEqual(result["status"], "done")
            self.assertEqual(result["sampled_decode_tps"], 16.0)
            self.assertEqual(calls[0]["temperature"], 0)
            self.assertNotIn("temperature", calls[1])
            self.assertNotIn("top_k", calls[1])
            self.assertFalse(calls[1]["cache_prompt"])
            self.assertTrue(calls[2]["cache_prompt"])
            self.assertTrue(calls[2]["prompt"].startswith("prompt result"))

    def test_existing_greedy_only_profile_is_revalidated_before_retention(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            saved = {"argv": ["ngram"], "profile": {"spec": "ngram"}, "context": 32768}
            (root / "profiles.json").write_text(json.dumps([saved]))
            (root / "settings.json").write_text(json.dumps({"context": "auto"}))

            def trial(record, prompts, reference, check, context, check_sampled):
                kind = record["profile"]["spec"]
                result = {"status": "done", "context": context, "profile": record["profile"],
                          "decode_tps": 10.0, "wall_tps": 6.0, "exact_match": True,
                          "accepted": 0, "log": "trial.log", "quality": {},
                          "measurements": [{"name": "case", "tokens": [1]}], "sampled_measurements": []}
                if check_sampled:
                    result.update(sampled_decode_tps=10.0, sampled_wall_tps=6.0,
                                  sampled_exact_match=(kind == "none"),
                                  sampled_measurements=[{"name": "case-sampled-0", "tokens": [2]}])
                return result

            def unavailable(*args, **kwargs):
                raise OSError("optional draft unavailable")

            scope = functions("qualify_speculation", "speculation_wins", "argument", json=json, STATE=root, ROOT=root,
                              SPECULATION_STATUS=root / "status.json", SPECULATION_VERSION=4, TARGET_DECODE_TPS=30,
                              SPECULATION_PROMPTS=[("case", "prompt")], SPECULATION_HELD=[("case", "held")],
                              DRAFTERS={name: ("repo", "rev", "file", 1, "digest") for name in ("mtp-q4", "dflash2-q4")},
                              speculation_fingerprint=lambda record: record["profile"]["spec"],
                              read_json=lambda path, default=None: json.loads(path.read_text()) if path.exists() else default,
                              atomic_json=lambda path, data: path.write_text(json.dumps(data)),
                              speculation_profile=lambda record, kind, *args: {**record, "argv": [kind], "profile": {"spec": kind}},
                              speculation_trial=trial, context_plan=lambda *args: {"context": 1048576},
                              exact_cpu_executable=lambda: None, download=unavailable)
            scope["qualify_speculation"]()
            profiles = json.loads((root / "profiles.json").read_text())
            self.assertEqual(profiles[0]["profile"]["spec"], "none")
            status = json.loads((root / "status.json").read_text())
            self.assertTrue(status["full_context_verified"])
            self.assertTrue(any(t.get("status") == "rejected" for t in status["trials"]))

    def test_validated_fallback_survives_optional_search_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "status.json"
            profile = {"backend": "cpu", "spec": "none"}
            record = {"profile": profile, "argv": ["server", "-m", "target"],
                      "speculation_qualification": 4, "speculation_sampled_decode_tps": 10.7}
            path.write_text(json.dumps({"phase": "failed", "profile_key": "same", "error": "timed out",
                                       "trials": [{"status": "done", "profile": profile, "context": 1048576,
                                                   "exact_match": True, "sampled_exact_match": True}]}))
            scope = functions("maybe_qualify_speculation", "qualified_speculation_context",
                              SPECULATION_VERSION=4, SPECULATION_STATUS=path,
                              argument=lambda *args: "target", gguf_context_limit=lambda *args, **kwargs: ("qwen4exp", 1048576),
                              speculation_fingerprint=lambda record: "same",
                              read_json=lambda path, default=None: json.loads(path.read_text()),
                              atomic_json=lambda path, data: path.write_text(json.dumps(data)))
            scope["maybe_qualify_speculation"]([record], {})
            status = json.loads(path.read_text())
            self.assertEqual(status["phase"], "partial")
            self.assertEqual(status["qualified_context"], 1048576)
            self.assertEqual(status["error"], "timed out")


class DFlashMetadataTests(unittest.TestCase):
    def test_missing_feature_tap_preserves_original_tensor_payload(self):
        def string(value):
            encoded = value.encode()
            return struct.pack("<Q", len(encoded)) + encoded

        entries = (string("general.architecture") + struct.pack("<I", 8) + string("dflash")
                   + string("dflash.context_length") + struct.pack("<II", 4, 1048576)
                   + string("general.alignment") + struct.pack("<II", 4, 32))
        tensor = string("output.weight") + struct.pack("<I Q I Q", 1, 16, 0, 0)
        header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 3) + entries + tensor
        payload = bytes(range(64))
        content = header + bytes(-len(header) % 32) + payload
        scope = functions("gguf_context_limit", "prepare_qwen4_dflash", "read_json",
                          "atomic_json", "sha256_file", json=json, shutil=shutil, hashlib=hashlib)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "draft.gguf"
            source.write_bytes(content)
            digest = hashlib.sha256(content).hexdigest()
            corrected = Path(scope["prepare_qwen4_dflash"](source, digest))
            layout = scope["gguf_context_limit"](corrected, layout=True)
            self.assertEqual(layout["feature_tap"], "attn_input")
            self.assertEqual(layout["metadata_count"], 4)
            self.assertEqual(corrected.read_bytes()[layout["data_offset"]:], payload)
            self.assertEqual(source.read_bytes(), content)
            self.assertEqual(scope["prepare_qwen4_dflash"](source, digest), str(corrected))
            self.assertEqual(scope["prepare_qwen4_dflash"](corrected, digest), str(corrected))
