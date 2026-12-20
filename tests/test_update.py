"""Exercise the real staged installer and release transitions without a model."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch


SETUP = Path(__file__).resolve().parents[1] / "setup.sh"
UPDATER = SETUP.read_text().split("<<'UPDATER_PY'\n", 1)[1].split("\nUPDATER_PY\n", 1)[0]


class UpdateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        home = self.root / "home"
        home.mkdir()
        self.env = {**os.environ, "HOME": str(home)}
        self.stage = self.root / "stage"
        subprocess.run(["bash", str(SETUP)], check=True,
                       env={**self.env, "HYPERDRIVE_STAGE_DIR": str(self.stage)})
        self.assertEqual(list(home.iterdir()), [])
        with patch.dict(os.environ, self.env):
            namespace = {"__name__": "hyperdrive_update"}
            exec(compile(UPDATER, "update.py", "exec"), namespace)
        self.u = namespace
        self.state = self.u["STATE"]
        self.u["RELEASES"].mkdir(parents=True)
        with contextlib.redirect_stdout(io.StringIO()):
            self.u["install_local"](self.stage)
        self.previous = self.u["CURRENT"].resolve()
        self.status = self.u["read_json"](self.u["STATUS"])
        self.status["installed_revision"] = "a" * 40
        self.revision = "b" * 40
        self.candidate = self.u["RELEASES"] / self.revision
        shutil.copytree(self.previous, self.candidate)
        with (self.candidate / "hyperdrive.py").open("a") as file:
            file.write("\n# new runtime\n")
        self.u["latest_revision"] = lambda: self.revision
        self.u["stage"] = lambda revision: self.u["RELEASES"] / revision
        self.u["service_state"] = lambda: ("active", 23)
        self.u["generation_ready"] = lambda release: False
        self.u["idle"] = lambda pid: True
        self.restarts = []
        self.u["request_restart"] = self.restarts.append
        self.real_wait_release = self.u["wait_release"]
        self.u["wait_release"] = lambda release, **kwargs: True
        self.u["active_runtime_matches"] = lambda release: release == self.previous.name

    def run_check(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.u["check"](self.status)

    def test_busy_service_defers_then_activates(self):
        self.u["idle"] = lambda pid: False
        self.run_check()
        self.assertEqual(self.status["phase"], "waiting for inference to be idle")
        self.assertEqual(self.u["CURRENT"].resolve(), self.previous)
        self.assertEqual(self.restarts, [])
        self.u["idle"] = lambda pid: True
        self.run_check()
        self.assertEqual(self.u["CURRENT"].resolve(), self.candidate)
        self.assertEqual(self.restarts, [23])
        self.assertEqual(self.status["installed_revision"], self.revision)

    def test_backend_preparation_rechecks_inference_idle_before_restart(self):
        (self.state / "profiles.json").write_text(json.dumps([{"profile": {"backend": "cpu"}}]))
        checked = []
        self.u["prepare_updated_backend"] = lambda candidate: checked.append(candidate)
        idle_states = iter([True, False])
        self.u["idle"] = lambda pid: next(idle_states)
        self.run_check()
        self.assertEqual(checked, [self.candidate])
        self.assertEqual(self.status["phase"], "waiting for inference to be idle")
        self.assertEqual(self.restarts, [])
        self.assertEqual(self.u["CURRENT"].resolve(), self.previous)

    def test_unchanged_runtime_preserves_generation_and_settings(self):
        settings = self.state / "settings.json"
        settings.write_text('{"port":17382,"context":131072}')
        shutil.copy2(self.previous / "hyperdrive.py", self.candidate / "hyperdrive.py")
        self.run_check()
        self.assertEqual(self.restarts, [])
        self.assertEqual(self.u["CURRENT"].resolve(), self.previous)
        self.assertEqual(self.status["installed_revision"], self.revision)
        self.assertEqual(json.loads(settings.read_text())["context"], 131072)

    def test_failed_generation_restores_previous_and_skips_same_revision(self):
        self.u["wait_release"] = lambda release, **kwargs: release == self.previous.name
        self.run_check()
        self.assertEqual(self.u["CURRENT"].resolve(), self.previous)
        self.assertEqual(self.status["failed_revision"], self.revision)
        self.assertTrue(self.status["rollback_ready"])
        self.assertEqual(self.restarts, [23, 23])
        self.run_check()
        self.assertEqual(self.restarts, [23, 23])

    def test_stopped_service_is_left_stopped_and_validated_on_start(self):
        self.u["service_state"] = lambda: ("inactive", 0)
        self.run_check()
        self.assertTrue(self.status["awaiting_startup"])
        self.assertEqual(self.restarts, [])
        self.u["service_state"] = lambda: ("active", 24)
        self.run_check()
        self.assertFalse(self.status["awaiting_startup"])
        self.assertEqual(self.status["installed_revision"], self.revision)

    def test_launcher_update_does_not_restart_inference(self):
        shutil.copy2(self.previous / "hyperdrive.py", self.candidate / "hyperdrive.py")
        with (self.candidate / "bin/qwen4ctl").open("a") as file:
            file.write("\n# new launcher\n")
        self.run_check()
        self.assertEqual(self.u["CURRENT"].resolve(), self.candidate)
        self.assertEqual(self.restarts, [])
        # A launcher-only generation still uses the same runtime bytes.
        digest = hashlib.sha256((self.previous / "hyperdrive.py").read_bytes()).hexdigest()
        (self.state / "active.json").write_text(json.dumps({"runtime_digest": digest}))
        namespace = {"__name__": "hyperdrive_update"}
        with patch.dict(os.environ, self.env):
            exec(compile(UPDATER, "update.py", "exec"), namespace)
        self.assertTrue(namespace["active_runtime_matches"](self.candidate.name))

    def test_activation_recovers_when_previous_runtime_becomes_ready_late(self):
        observations = iter([False, True])
        self.u["active_runtime_matches"] = lambda release: next(observations)
        self.u["generation_ready"] = lambda release: bool(self.restarts)
        with patch.object(self.u["time"], "sleep"):
            result = self.real_wait_release(self.revision, previous_release=self.previous.name)
        self.assertTrue(result)
        self.assertEqual(self.restarts, [23])

    def test_late_ready_previous_runtime_with_work_defers_activation(self):
        self.u["idle"] = lambda pid: False
        result = self.real_wait_release(self.revision, previous_release=self.previous.name)
        self.assertEqual(result, "busy")
        self.assertEqual(self.restarts, [])

    def test_idle_check_detects_work_between_samples(self):
        values = {"requests_processing": 0, "requests_deferred": 0,
                  "prompt_tokens_total": 50, "tokens_predicted_total": 50}
        namespace = {"__name__": "hyperdrive_update"}
        with patch.dict(os.environ, self.env):
            exec(compile(UPDATER, "update.py", "exec"), namespace)
        namespace["service_state"] = lambda: ("active", 23)
        with patch.object(namespace["time"], "sleep"), \
             patch.dict(namespace, {"server_metrics": lambda: values}):
            self.assertTrue(namespace["idle"](23))
        samples = iter([values, {**values, "prompt_tokens_total": 51}])
        with patch.object(namespace["time"], "sleep"), \
             patch.dict(namespace, {"server_metrics": lambda: next(samples)}):
            self.assertFalse(namespace["idle"](23))


if __name__ == "__main__":
    unittest.main()
