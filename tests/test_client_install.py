"""Exercise client setup without downloading a model or changing a system service."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SETUP = (ROOT / "setup.sh").read_text()


class ClientTests(unittest.TestCase):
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
                f"install --global --prefix {home}/.local --no-audit --no-fund @opencode/cli@latest",
                f"install --global --prefix {home}/.local --no-audit --no-fund freehand-local@latest",
            ])
            self.assertEqual((state / "agent-node-bin").read_text().strip(), str(fake))
            self.assertIn("freehand is ready.", done.stdout)

    def test_freehand_launcher_uses_ready_endpoint_and_context(self):
        runtime = SETUP.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        tree = ast.parse(runtime)
        function = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "freehand_client")
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            project = state / "project"
            project.mkdir()
            launched = []
            namespace = {
                "STATE": state, "sys": sys, "os": os,
                "shutil": type("Lookup", (), {"which": staticmethod(lambda name: "/user/bin/" + name)}),
                "client_runtime": lambda: {"port": 17382, "context": 16384},
                "read_json": lambda path, default: default,
                "atomic_json": lambda path, data: path.write_text(json.dumps(data)),
            }
            exec(compile(ast.Module(body=[function], type_ignores=[]), "hyperdrive.py", "exec"), namespace)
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
            self.assertEqual(launched[0][0], "/user/bin/freehand")
            self.assertEqual(launched[0][1], [
                "/user/bin/freehand", "--provider", "openai-chat", "--api-base",
                "http://127.0.0.1:17382/v1", "--model", "qwen4", "-p", "hello",
            ])
            self.assertEqual(launched[0][2]["FREEHAND_HOME"], str(config_dir))


if __name__ == "__main__":
    unittest.main()
