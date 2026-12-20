"""Exercise client setup without downloading a model or changing a system service."""
import ast
import errno
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SETUP = (ROOT / "setup.sh").read_text()


class ClientTests(unittest.TestCase):
    def test_client_reuses_a_healthy_runtime_before_starting_systemd(self):
        runtime = SETUP.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        names = {"ready_runtime", "client_runtime"}
        functions = [node for node in ast.parse(runtime).body
                     if isinstance(node, ast.FunctionDef) and node.name in names]
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            active = {"port": 17381, "context": 1048576}
            settings = {"port": 17381}
            started = []
            namespace = {
                "STATE": state, "SERVICE": "qwen4-hyperdrive.service",
                "subprocess": subprocess,
                "read_json": lambda path: settings if path.name == "settings.json" else active,
                "request": lambda *args, **kwargs: {"status": "ok"},
                "run": started.append,
                "wait_ready": lambda: active,
            }
            exec(compile(ast.Module(body=functions, type_ignores=[]), "hyperdrive.py", "exec"), namespace)
            with patch.object(subprocess, "run") as systemctl:
                self.assertEqual(namespace["client_runtime"](), active)
                systemctl.assert_not_called()
            self.assertEqual(started, [])

            namespace["request"] = lambda *args, **kwargs: {"status": "loading"}
            with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 3)):
                self.assertEqual(namespace["client_runtime"](), active)
            self.assertEqual(started, [["sudo", "systemctl", "start", namespace["SERVICE"]]])

    def test_both_npm_clients_are_installed_in_the_user_prefix(self):
        functions = SETUP[SETUP.index("ensure_npm() {"):SETUP.index('\nif [[ -z "$STAGE_ONLY" ]]; then\ninstall_agent_clients\n')]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / "home"
            state = home / ".local/share/qwen4-hyperdrive"
            local_bin = home / ".local/bin"
            fake = root / "bin"
            state.mkdir(parents=True)
            local_bin.mkdir()
            fake.mkdir()
            log = root / "npm.log"
            (fake / "node").write_text("#!/bin/sh\nexit 0\n")
            (fake / "npm").write_text("""#!/bin/sh
if [ "$1" = "--version" ]; then echo 11; exit 0; fi
printf '%s\\n' "$*" >> "$TEST_NPM_LOG"
case "$*" in
    *'@opencode/cli@latest') exit 1 ;;
    *'freehand-local@latest')
        printf '#!/bin/sh\\necho freehand-ready\\n' > "$HOME/.local/bin/freehand"
        chmod +x "$HOME/.local/bin/freehand"
        ;;
esac
""")
            for command in ("node", "npm"):
                (fake / command).chmod(0o755)
            env = {**os.environ, "HOME": str(home), "STATE": str(state),
                   "PATH": f"{fake}:/usr/bin:/bin", "TEST_NPM_LOG": str(log)}
            done = subprocess.run(
                ["bash", "-euc", functions + "\ninstall_agent_clients"],
                env=env, capture_output=True, text=True, check=True,
            )
            self.assertEqual(log.read_text().splitlines(), [
                f"install --global --prefix {home}/.local --no-audit --no-fund --ignore-scripts=false --include=optional @opencode/cli@latest",
                f"install --global --prefix {home}/.local --no-audit --no-fund --ignore-scripts=false --include=optional freehand-local@latest",
            ])
            self.assertEqual((state / "agent-node-bin").read_text().strip(), str(fake))
            self.assertIn("freehand is ready.", done.stdout)

    def test_opencode_repairs_uninitialized_native_binary_and_preserves_foreign_executable(self):
        runtime = SETUP.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        functions = [node for node in ast.parse(runtime).body if isinstance(node, ast.FunctionDef)
                     and node.name in {"opencode_help", "ensure_opencode"}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / "home"
            state = home / ".local/share/qwen4-hyperdrive"
            local = home / ".local/bin"
            local.mkdir(parents=True)
            package = home / ".local/lib/node_modules/@opencode/cli/package.json"
            package.parent.mkdir(parents=True)
            package.write_text("{}")
            stub = local / "opencode"
            # The published npm placeholder is executable-marked text with no
            # interpreter. Bash interprets it, but Python execve returns ENOEXEC.
            payload = 'echo "postinstall script was not run" >&2\nexit 1\n'
            stub.write_text(payload)
            stub.chmod(0o755)
            with self.assertRaises(OSError) as error:
                subprocess.run([str(stub), "--help"], check=True)
            self.assertEqual(error.exception.errno, errno.ENOEXEC)
            fake = root / "bin"
            fake.mkdir()
            npm_log = root / "npm.log"
            npm = fake / "npm"
            npm.write_text('''#!/bin/sh
printf '%s\\n' "$*" >> "$TEST_NPM_LOG"
action=$1
while [ "$#" -gt 0 ]; do
    if [ "$1" = "--prefix" ]; then shift; prefix=$1; fi
    shift
done
if [ "$action" = rebuild ] && [ "$TEST_FAIL_REBUILD" = yes ]; then exit 1; fi
mkdir -p "$prefix/bin"
printf '#!/bin/sh\\necho OpenCode --standalone --model\\n' > "$prefix/bin/opencode"
chmod +x "$prefix/bin/opencode"
''')
            npm.chmod(0o755)
            namespace = {"STATE": state, "HOME": home, "Path": Path, "os": os, "fcntl": fcntl,
                         "shutil": shutil, "sys": sys, "subprocess": subprocess}
            exec(compile(ast.Module(body=functions, type_ignores=[]), "hyperdrive.py", "exec"), namespace)
            with patch.dict(os.environ, {"PATH": f"{fake}:/usr/bin:/bin", "TEST_NPM_LOG": str(npm_log),
                                         "TEST_FAIL_REBUILD": "no"}):
                executable, help_text = namespace["ensure_opencode"]()
                self.assertEqual(executable, str(stub))
                self.assertIn("--standalone", help_text)
                self.assertIn("rebuild --global", npm_log.read_text())
                self.assertIn("--ignore-scripts=false --include=optional", npm_log.read_text())
                namespace["ensure_opencode"]()
                self.assertEqual(len(npm_log.read_text().splitlines()), 1)

                # Simulate an incompatible foreign executable obstructing npm.
                stub.write_text(payload)
                os.environ["TEST_FAIL_REBUILD"] = "yes"
                executable, help_text = namespace["ensure_opencode"]()
                self.assertEqual(executable, str(state / "agent-clients/bin/opencode"))
                self.assertIn("--model", help_text)
                self.assertEqual(stub.read_text(), payload)
                self.assertIn("install --global", npm_log.read_text())

    def test_freehand_launcher_uses_ready_endpoint_and_context(self):
        runtime = SETUP.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        tree = ast.parse(runtime)
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in {"freehand_client", "client_output_budget", "client_executable"}]
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            project = state / "project"
            project.mkdir()
            launched = []
            namespace = {
                "STATE": state, "HOME": state, "sys": sys, "os": os,
                "shutil": type("Lookup", (), {"which": staticmethod(lambda name: "/user/bin/" + name)}),
                "client_runtime": lambda: {"port": 17382, "context": 16384},
                "read_json": lambda path, default: default,
                "atomic_json": lambda path, data: path.write_text(json.dumps(data)),
            }
            exec(compile(ast.Module(body=functions, type_ignores=[]), "hyperdrive.py", "exec"), namespace)
            budget = namespace["client_output_budget"]
            self.assertEqual([budget(ctx) for ctx in (4096, 32768, 65536, 1048576)],
                             [1024, 8192, 16384, 32768])
            self.assertEqual(namespace["client_executable"]("freehand"), "/user/bin/freehand")
            installed = state / ".local/bin/freehand"
            installed.parent.mkdir(parents=True)
            installed.write_text("#!/bin/sh\n")
            installed.chmod(0o755)
            cwd = Path.cwd()
            try:
                with patch.object(sys, "argv", ["hyperdrive.py", "freehand", str(project), "-p", "hello"]), \
                     patch.object(os, "execvpe", side_effect=lambda *args: launched.append(args)):
                    namespace["freehand_client"]()
                self.assertEqual(Path.cwd(), project)
            finally:
                os.chdir(cwd)
            config_dir = state / "client-config/freehand"
            config = json.loads((config_dir / "config.json").read_text())
            self.assertEqual(config["context_window"], 16384)
            self.assertEqual(config["max_output_tokens"], 4096)
            self.assertEqual(config["model_options"]["qwen4"]["context_window"], 16384)
            self.assertEqual(launched[0][0], str(installed))
            self.assertEqual(launched[0][1], [
                str(installed), "--provider", "openai-chat", "--api-base",
                "http://127.0.0.1:17382/v1", "--model", "qwen4", "-p", "hello",
            ])
            self.assertEqual(launched[0][2]["FREEHAND_HOME"], str(config_dir))


if __name__ == "__main__":
    unittest.main()
