"""Check that the saved profile only changes after measured quality-preserving gains."""
import ast
from pathlib import Path
import tempfile
import unittest


SETUP = (Path(__file__).resolve().parents[1] / "setup.sh").read_text()
RUNTIME = SETUP.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]


class PrefillTuningTests(unittest.TestCase):
    def test_candidate_requires_a_repeat_win_and_preserved_capability(self):
        import os
        with tempfile.TemporaryDirectory() as directory:
            saved = {
                "argv": ["server", "-c", "32768", "-b", "256", "-ub", "128", "-tb", "8", "--cpu-mask-batch", "0xff"],
                "profile": {"backend": "cpu", "batch": 256, "ubatch": 128},
                "context": 32768, "score": 8, "quality": {"tool": True},
            }
            calls = []
            def trial(record, check=False):
                batch = record["profile"]["batch"]
                threads = record["profile"].get("batch_threads", 8)
                calls.append((batch, threads, check))
                score = {256: 4, 512: 5, 1024: 6}[batch]
                # The fastest candidate fails the tool check. The second
                # batch setting is reproducibly faster and retains capability.
                return dict(record, score=score, benchmark_version=2,
                            quality={"tool": batch != 1024} if check else None)
            written = []
            namespace = {"os": os, "P": 4, "L": 8, "PMASK": "0x55", "LMASK": "0xff",
                         "CTX": None, "ROOT": Path(directory), "trial": trial,
                         "read_json": lambda *args: {}, "atomic_json": lambda *args: written.append(args)}
            names = {"retune_prefill", "change_arg", "preserves"}
            functions = [node for node in ast.parse(RUNTIME).body
                         if isinstance(node, ast.FunctionDef) and node.name in names]
            exec(compile(ast.Module(body=functions, type_ignores=[]), "runtime.py", "exec"), namespace)
            profiles = namespace["retune_prefill"]([saved])
            self.assertEqual(profiles[0]["profile"]["batch"], 512)
            self.assertIn((1024, 8, True), calls)
            self.assertEqual(profiles[1], saved)
            self.assertEqual(written[0][1]["winner"], profiles[0])
            self.assertIn((256, 4, False), calls)
            self.assertEqual(namespace["retune_prefill"](profiles), profiles)


if __name__ == "__main__":
    unittest.main()
