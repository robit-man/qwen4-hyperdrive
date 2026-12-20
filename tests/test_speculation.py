"""Check that proposal tuning leaves the target and serving context intact."""
import unittest
from test_context_plan import functions


class SpeculationTests(unittest.TestCase):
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
