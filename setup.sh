(
set -Eeuo pipefail
umask 077

# ============================================================
# QWEN4 HYPERDRIVE — PERSISTENT DEPLOYMENT
# ============================================================

export ROOT="$HOME/.cache/qwen4-hyperdrive"
export STATE="$HOME/.local/share/qwen4-hyperdrive"
export REF="${REF:-b13504}"
export PORT="${PORT:-17381}"
export CTX="${CTX:-32768}"
export BACKEND="${BACKEND:-auto}"
export RETUNE="${RETUNE:-0}"
export TRY_QUANTS="${TRY_QUANTS:-1}"
export AUTO_DRIVER="${AUTO_DRIVER:-1}"
export BENCH_TOKENS="${BENCH_TOKENS:-96}"
export MODEL="${MODEL:-}"
export PATH="$HOME/.local/bin:$HOME/.opencode/bin:$PATH"

SERVICE=qwen4-hyperdrive.service

[[ "$EUID" != 0 ]] || {
    echo "Run this as your normal user, not root."
    exit 1
}

mkdir -p "$ROOT/models" "$ROOT/logs" "$STATE" "$HOME/.local/bin"

# ============================================================
# BASIC DEPENDENCIES
# ============================================================

MISSING=()

for p in python3 curl ca-certificates acl pciutils xz-utils; do
    dpkg-query -W -f='${Status}' "$p" 2>/dev/null |
        grep -q 'install ok installed' || MISSING+=("$p")
done

if ((${#MISSING[@]})); then
    sudo apt-get update
    sudo apt-get install -y "${MISSING[@]}"
fi

# Install the npm clients before the lengthy model download. Keep the client
# runtime and npm global installation writable by the invoking user.
ensure_npm() {
    if command -v node >/dev/null && command -v npm >/dev/null &&
        node -e 'process.exit(Number(process.versions.node.split(".")[0]) < 18 ? 1 : 0)' &&
        npm --version >/dev/null 2>&1; then
        dirname "$(readlink -f "$(command -v node)")" > "$STATE/agent-node-bin"
        return
    fi

    local arch checksum release node_dir tmp archive
    case "$(uname -m)" in
        x86_64)
            arch=x64
            checksum=41cd79bb7877c81605a9e68ec4c91547774f46a40c67a17e34d7179ef11729df
            ;;
        aarch64|arm64)
            arch=arm64
            checksum=e7adfca03d9173276114a6f2219df1a7d25e1bfd6bbd771d3f839118a2053094
            ;;
        *)
            echo "No managed Node build for $(uname -m)." >&2
            return 1
            ;;
    esac
    release="node-v24.14.0-linux-$arch"
    node_dir="$STATE/$release"
    if ! "$node_dir/bin/node" --version >/dev/null 2>&1; then
        echo "Installing Node.js and npm for local agent clients..."
        tmp=$(mktemp -d "$STATE/.node-install.XXXXXX") || return 1
        archive="$tmp/$release.tar.xz"
        if ! curl --retry 3 --connect-timeout 20 --max-time 300 -fsSL \
            "https://nodejs.org/dist/v24.14.0/$release.tar.xz" -o "$archive" ||
            ! printf '%s  %s\n' "$checksum" "$archive" | sha256sum --check --status ||
            ! tar -xJf "$archive" -C "$tmp" ||
            ! "$tmp/$release/bin/node" --version >/dev/null 2>&1; then
            rm -rf "$tmp"
            echo "Managed Node.js installation failed." >&2
            return 1
        fi
        if [[ -e "$node_dir" ]]; then
            mv "$node_dir" "$node_dir.previous.$(date +%s)" || return 1
        fi
        mv "$tmp/$release" "$node_dir" || return 1
        rm -rf "$tmp"
    fi
    export PATH="$node_dir/bin:$PATH"
    printf '%s\n' "$node_dir/bin" > "$STATE/agent-node-bin"
    local command
    for command in node npm npx; do
        if [[ ! -e "$HOME/.local/bin/$command" && ! -L "$HOME/.local/bin/$command" ]]; then
            ln -s "$node_dir/bin/$command" "$HOME/.local/bin/$command" || return 1
        fi
    done
    npm --version >/dev/null
}

install_agent_clients() {
    if ! ensure_npm; then
        echo "npm unavailable; API service setup will continue." >&2
        return
    fi
    local package command
    for package in '@opencode/cli' freehand-local; do
        case "$package" in
            '@opencode/cli') command=opencode ;;
            freehand-local) command=freehand ;;
        esac
        if npm install --global --prefix "$HOME/.local" --no-audit --no-fund "$package@latest" &&
            "$HOME/.local/bin/$command" --version; then
            echo "$command is ready."
        else
            echo "$package installation or startup failed; API service setup will continue." >&2
        fi
    done
    hash -r
}

install_agent_clients

# Stop only our existing managed service, if installed.
if systemctl is-active --quiet "$SERVICE"; then
    sudo systemctl stop "$SERVICE"
fi

# ============================================================
# PERSISTENT INSTALLER / AUTOTUNER / SERVICE RUNTIME
# ============================================================

cat > "$STATE/hyperdrive.py" <<'PY'
#!/usr/bin/env python3

import os
import sys
import json
import time
import math
import re
import signal
import socket
import shutil
import hashlib
import pathlib
import subprocess
import urllib.request

from pathlib import Path

HOME = Path.home()
ROOT = HOME / ".cache/qwen4-hyperdrive"
STATE = HOME / ".local/share/qwen4-hyperdrive"
MODELS = ROOT / "models"
LOGS = ROOT / "logs"

SERVICE = "qwen4-hyperdrive.service"

os.environ["PATH"] = (
    f"{HOME}/.local/bin:{HOME}/.opencode/bin:"
    + os.environ["PATH"]
)
node_bin_file = STATE / "agent-node-bin"
if node_bin_file.is_file():
    node_bin = node_bin_file.read_text().strip()
    if node_bin and Path(node_bin).is_dir():
        os.environ["PATH"] = f"{node_bin}:" + os.environ["PATH"]

REF = os.getenv("REF", "b13504")
SRC = ROOT / f"llama.cpp-{REF}"

CPU_BIN = ROOT / f"build-{REF}-cpu/bin/llama-server"
GPU_BIN = ROOT / f"build-{REF}-cuda/bin/llama-server"

CTX = int(os.getenv("CTX", "32768"))
BENCH = int(os.getenv("BENCH_TOKENS", "96"))

CPUS = sorted(os.sched_getaffinity(0))
CORES = {}

for cpu in CPUS:
    p = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")

    try:
        key = (
            (p / "physical_package_id").read_text().strip(),
            (p / "core_id").read_text().strip()
        )
    except OSError:
        key = (0, cpu)

    CORES.setdefault(key, cpu)

P = len(CORES)
L = len(CPUS)

PMASK = hex(sum(1 << x for x in CORES.values()))
LMASK = hex(sum(1 << x for x in CPUS))

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = str(L)

OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({})
)

RESULTS = []


def run(args, **kw):
    return subprocess.run(
        [str(x) for x in args],
        check=True, **kw
    )


def capture(args):
    return subprocess.check_output(
        [str(x) for x in args],
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30
    ).strip()


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def apt(packages):
    missing = []

    for package in packages:
        result = subprocess.run(
            ["dpkg-query", "-W", "-f=${Status}", package],
            capture_output=True, text=True
        )

        if "install ok installed" not in result.stdout:
            missing.append(package)

    if missing:
        run(["sudo", "apt-get", "update"])
        run(["sudo", "apt-get", "install", "-y"] + missing)


def available_ram():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024

    return 65536


def valid_gguf(path):
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


# ============================================================
# RESUMABLE MODEL DOWNLOADS
# Fixes HTTP/2 CANCEL / curl error 92.
# ============================================================

def remote_metadata(repo, filename):
    folder = str(Path(filename).parent)

    url = f"https://huggingface.co/api/models/{repo}/tree/main"

    if folder != ".":
        url += "/" + folder

    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            entries = json.load(response)

        entry = next(
            x for x in entries
            if x.get("path") == filename
        )

        lfs = entry.get("lfs") or {}
        digest = lfs.get("oid") or lfs.get("sha256")

        return (
            int(entry["size"]),
            digest if digest and len(digest) == 64 else None
        )

    except Exception:
        return None, None


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            data = f.read(16 * 1024 * 1024)

            if not data:
                break

            digest.update(data)

    return digest.hexdigest()


def download(repo, filename, gb):
    dst = MODELS / Path(filename).name
    part = dst.with_suffix(".gguf.part")

    if valid_gguf(dst):
        print(f"Reusing completed model: {dst}")
        return str(dst)

    expected, digest = remote_metadata(repo, filename)

    existing = part.stat().st_size if part.exists() else 0

    required = max(
        0,
        (expected or int(gb * 1e9)) - existing
    ) + 1024**3

    if shutil.disk_usage(MODELS).free < required:
        raise RuntimeError(f"Insufficient storage for {dst.name}")

    url = (
        f"https://huggingface.co/{repo}"
        f"/resolve/main/{filename}"
    )

    print(f"\nModel: {dst.name}")

    if existing:
        print(
            f"Resuming existing partial download: "
            f"{existing / 1024**3:.2f} GiB"
        )

    completed = False

    for attempt in range(1, 21):

        if expected and part.exists():
            size = part.stat().st_size

            if size == expected:
                completed = True
                break

            if size > expected:
                raise RuntimeError(
                    "Partial file exceeds remote size; "
                    "preserving it for inspection."
                )

        result = subprocess.run([
            "curl",
            "--http1.1",
            "--fail",
            "--location",
            "--connect-timeout", "30",
            "--speed-limit", "1024",
            "--speed-time", "90",
            "--continue-at", "-",
            "--output", str(part),
            url
        ])

        if result.returncode == 0:
            if not expected or part.stat().st_size == expected:
                completed = True
                break

        print(
            f"Transfer interrupted, curl={result.returncode}. "
            f"Resume attempt {attempt}/20.",
            flush=True
        )

        time.sleep(min(attempt * 3, 30))

    if not completed:
        raise RuntimeError(
            f"Download incomplete. Partial file retained: {part}"
        )

    if not valid_gguf(part):
        raise RuntimeError("Invalid GGUF header")

    if digest:
        print("Verifying model SHA-256...")

        if sha256_file(part) != digest:
            raise RuntimeError(
                "Checksum mismatch; partial file retained."
            )

    part.replace(dst)

    print(f"Model ready: {dst}")

    return str(dst)


def original_model():
    explicit = os.getenv("MODEL")

    if explicit:
        if not valid_gguf(explicit):
            raise RuntimeError("MODEL is not a readable GGUF")

        return explicit

    if shutil.which("ollama"):
        try:
            env = dict(
                os.environ,
                OLLAMA_HOST="127.0.0.1:11434"
            )

            name = "robit/qwen4-35b-a3b-obliterated"

            show = subprocess.check_output(
                ["ollama", "show", "--modelfile", name],
                env=env,
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=15
            )

            model = next(
                x[5:].strip().strip('"')
                for x in show.splitlines()
                if x.startswith("FROM ")
            )

            subprocess.run(
                ["ollama", "stop", name],
                env=env,
                capture_output=True,
                timeout=30
            )

            p = Path(model)

            if p.is_absolute() and not os.access(p, os.R_OK):
                user = capture(["id", "-un"])

                for directory in reversed(p.parents):
                    if directory != Path("/") and \
                       not os.access(directory, os.X_OK):

                        run([
                            "sudo", "setfacl",
                            "-m", f"u:{user}:--x",
                            directory
                        ])

                run([
                    "sudo", "setfacl",
                    "-m", f"u:{user}:r--", p
                ])

            if valid_gguf(p):
                print(f"Reusing Ollama model: {p}")
                return str(p)

        except Exception:
            pass

    return download(
        "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED",
        "gguf/Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf",
        35.5
    )


# ============================================================
# BUILD ONLY IF NECESSARY
# ============================================================

def build(kind, nvcc=None):

    directory = ROOT / f"build-{REF}-{kind}"
    binary = directory / "bin/llama-server"

    if os.access(binary, os.X_OK):
        print(f"Reusing compiled backend: {binary}")
        return str(binary)

    apt([
        "build-essential", "cmake", "ninja-build",
        "git", "pkg-config", "libopenblas-dev",
        "libcurl4-openssl-dev", "ccache", "zstd"
    ])

    if not (SRC / ".git").exists():
        run([
            "git", "clone", "--depth", "1",
            "--branch", REF,
            "https://github.com/ggml-org/llama.cpp.git",
            SRC
        ])

    args = [
        "cmake", "-S", str(SRC),
        "-B", str(directory),
        "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_NATIVE=ON",
        "-DGGML_OPENMP=ON",
        "-DGGML_BLAS=ON",
        "-DGGML_BLAS_VENDOR=OpenBLAS",
        "-DGGML_LLAMAFILE=ON",
        "-DGGML_CCACHE=ON",
        "-DLLAMA_BUILD_TESTS=OFF"
    ]

    if kind == "cpu":
        args += [
            "-DGGML_CUDA=OFF",
            "-DGGML_CPU_REPACK=ON"
        ]

    else:
        args += [
            "-DGGML_CUDA=ON",
            "-DGGML_CPU_REPACK=OFF",
            f"-DCMAKE_CUDA_COMPILER={nvcc}"
        ]

        try:
            caps = capture([
                "nvidia-smi",
                "--query-gpu=compute_cap",
                "--format=csv,noheader"
            ])

            arch = ";".join(sorted({
                x.strip().replace(".", "")
                for x in caps.splitlines()
            }))

            if re.fullmatch(r"\d+(;\d+)*", arch):
                args.append(
                    f"-DCMAKE_CUDA_ARCHITECTURES={arch}"
                )

        except Exception:
            pass

    try:
        run(args + ["-DGGML_LTO=ON"])
        run([
            "cmake", "--build", directory,
            "--target", "llama-server", "llama-bench",
            "-j", str(L)
        ])

    except subprocess.CalledProcessError:
        run(args + ["-DGGML_LTO=OFF"])
        run([
            "cmake", "--build", directory,
            "--target", "llama-server", "llama-bench",
            "-j", str(L)
        ])

    return str(binary)


def cuda_backend():
    if os.getenv("BACKEND", "auto") == "cpu":
        return None

    def driver_ok():
        try:
            return "GPU " in capture(["nvidia-smi", "-L"])
        except Exception:
            return False

    try:
        pci = capture(["lspci", "-n"])
    except Exception:
        pci = ""

    detected = driver_ok() or re.search(
        r" (0300|0302|0380): 10de:", pci
    )

    if not detected:
        print("No NVIDIA hardware. CPU-only deployment.")
        return None

    try:
        if not driver_ok() and \
           os.getenv("AUTO_DRIVER", "1") == "1":

            release = Path("/etc/os-release").read_text()

            if "ID=ubuntu" in release:
                apt(["ubuntu-drivers-common"])
                run(["sudo", "ubuntu-drivers", "install"])
            else:
                apt(["nvidia-driver"])

        if not driver_ok():
            print("NVIDIA driver unavailable; CPU fallback.")
            return None

        nvcc = shutil.which("nvcc")

        if not nvcc and Path("/usr/local/cuda/bin/nvcc").exists():
            nvcc = "/usr/local/cuda/bin/nvcc"

        if not nvcc:
            apt(["nvidia-cuda-toolkit"])
            nvcc = shutil.which("nvcc")

        if not nvcc:
            return None

        binary = build("cuda", nvcc)

        if "CUDA" in capture([binary, "--list-devices"]):
            return binary

    except Exception as exc:
        print(f"CUDA setup failed: {exc}")

    return None


# ============================================================
# HTTP / PROCESS / SERVER UTILITIES
# ============================================================

def request(port, path, payload=None, timeout=900):
    data = None if payload is None else json.dumps(payload).encode()

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers={"Content-Type": "application/json"}
    )

    with OPENER.open(req, timeout=timeout) as response:
        return json.load(response)


def free_port(port=0):
    with socket.socket() as s:
        s.setsockopt(
            socket.SOL_SOCKET,
            socket.SO_REUSEADDR, 1
        )
        s.bind(("127.0.0.1", port))
        return s.getsockname()[1]


def stop_process(p):
    if p and p.poll() is None:
        p.terminate()

        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def change_arg(args, flag, value):
    args = list(args)

    if flag in args:
        args[args.index(flag) + 1] = str(value)
    else:
        args += [flag, str(value)]

    return args


def completion(port, prompt, n):
    result = request(port, "/completion", {
        "prompt": prompt,
        "n_predict": n,
        "temperature": 0,
        "seed": 42,
        "cache_prompt": False,
        "ignore_eos": True,
        "stream": False
    })

    if "error" in result:
        raise RuntimeError(result["error"])

    return result


def start(args, port, context, log=None):
    free_port(port)

    cmd = change_arg(args, "--port", port)
    cmd = change_arg(cmd, "--host", "127.0.0.1")
    cmd = change_arg(cmd, "-c", context)

    if log:
        log.write(json.dumps(cmd) + "\n")
        log.flush()
    else:
        print(json.dumps(cmd), flush=True)

    p = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=log if log else None,
        stderr=subprocess.STDOUT
    )

    try:
        deadline = time.monotonic() + 900

        while time.monotonic() < deadline:

            if p.poll() is not None:
                raise RuntimeError(
                    f"Server exited: {p.returncode}"
                )

            if available_ram() < 768:
                raise RuntimeError("Critical memory pressure")

            try:
                health = request(
                    port, "/health", timeout=2
                )

                if health.get("status") == "ok":
                    break

            except Exception:
                pass

            time.sleep(2)

        else:
            raise RuntimeError("Server startup timed out")

        # Verify actual inference, not just HTTP health.
        completion(port, "2 + 2 =", 4)

        return p

    except BaseException:
        stop_process(p)
        raise


# ============================================================
# PRESERVE PREVIOUSLY QUALIFIED BENCHMARKS
# ============================================================

def existing_profiles():
    if os.getenv("RETUNE", "0") == "1":
        return []

    records = []
    saved = read_json(ROOT / "winner.json", {}) or {}

    for key in ("winner", "fallback", "reference"):
        record = saved.get(key)

        if not record:
            continue

        try:
            record = dict(record)
            args = record.get("argv")

            if not args:
                with open(record["log"]) as f:
                    args = json.loads(f.readline())

            record["argv"] = args

            if os.access(args[0], os.X_OK) and \
               valid_gguf(args[args.index("-m") + 1]):

                records.append(record)

        except Exception:
            pass

    records += read_json(
        STATE / "profiles.json", []
    ) or []

    result = []
    seen = set()

    for r in records:
        try:
            args = r["argv"]
            model = args[args.index("-m") + 1]

            if not os.access(args[0], os.X_OK):
                continue

            if not valid_gguf(model):
                continue

            if os.getenv("BACKEND") == "cpu" and \
               r["profile"].get("backend") != "cpu":
                continue

            sig = tuple(args)

            if sig not in seen:
                seen.add(sig)
                result.append(r)

        except Exception:
            pass

    return result


# ============================================================
# FRESH / PARTIAL INSTALL AUTOTUNER
# ============================================================

def make_profile(
    model, label="Q4_K_M", backend="cpu",
    threads=P, spec="none", ctx=32768,
    kv="q8_0", fa="on", lazy="auto",
    batch=256, ubatch=128
):
    meta = dict(
        model=model, label=label, backend=backend,
        threads=threads, spec=spec, ctx=ctx,
        kv=kv, fa=fa, lazy=lazy,
        batch=batch, ubatch=ubatch
    )

    binary = CPU_BIN if backend == "cpu" else GPU_BIN

    args = [
        str(binary),
        "-m", model,
        "--alias", "qwen4",
        "-c", str(ctx),
        "-np", "1",
        "-t", str(threads),
        "-tb", str(L),
        "-b", str(batch),
        "-ub", str(ubatch),
        "-ctk", kv,
        "-ctv", kv,
        "-fa", fa,
        "--load-mode", "mmap",
        "--lazy-mode", lazy,
        "--cache-ram", "1024",
        "--ctx-checkpoints", "8",
        "--jinja",
        "--metrics",
        "--host", "127.0.0.1",
        "--port", "17381"
    ]

    if backend == "cpu":
        args += ["-ngl", "0", "--fit", "off"]

        if threads == P:
            args += [
                "--cpu-mask", PMASK,
                "--cpu-strict", "1",
                "--cpu-mask-batch", LMASK
            ]

    elif backend == "cuda-cache":
        args += [
            "--moe-cache-fit",
            "--fit-target", "1024"
        ]

        args = change_arg(
            args, "--load-mode", "auto"
        )

    else:
        args += [
            "-ngl", "auto",
            "--fit", "on",
            "--fit-target", "1024"
        ]

    if spec.startswith("mtp-"):
        args += [
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", spec.split("-")[1]
        ]

    elif spec == "ngram":
        args += [
            "--spec-type", "ngram-mod",
            "--spec-ngram-mod-n-match", "12",
            "--spec-ngram-mod-n-min", "8",
            "--spec-ngram-mod-n-max", "16"
        ]

    elif spec == "ngram-long":
        args += [
            "--spec-type", "ngram-mod",
            "--spec-ngram-mod-n-match", "24",
            "--spec-ngram-mod-n-min", "48",
            "--spec-ngram-mod-n-max", "64"
        ]

    elif spec == "hybrid":
        args += [
            "--spec-type", "draft-mtp,ngram-mod",
            "--spec-draft-n-max", "1",
            "--spec-ngram-mod-n-match", "12",
            "--spec-ngram-mod-n-min", "8",
            "--spec-ngram-mod-n-max", "16"
        ]

    else:
        args += ["--spec-type", "none"]

    return {
        "profile": meta,
        "argv": args,
        "context": ctx
    }


def vary(record, **kw):
    return make_profile(**dict(record["profile"], **kw))


QUESTIONS = [
    (
        "python",
        "What is sum(x*x for x in range(1,8) if x%2==1)? "
        "Reply with only the integer.",
        "84"
    ),
    (
        "mutation",
        "Python: a=[1,2,3]; b=a; b[1:]=[4,5]; "
        "print(sum(a)). Only the integer.",
        "10"
    ),
    (
        "sql",
        "A SQL column contains NULL,2,2. "
        "COUNT(DISTINCT column) equals what? Only the integer.",
        "1"
    ),
    (
        "http",
        "An If-None-Match conditional HTTP GET matches "
        "the current ETag. Only the HTTP status code.",
        "304"
    ),
    (
        "logic",
        "A takes 3 minutes, B takes 5, C takes 2. "
        "C depends on A; B runs independently. "
        "Minimum completion time? Only the integer.",
        "5"
    )
]


def chat(port, prompt, **extra):
    body = {
        "model": "qwen4",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0,
        "max_tokens": 160,
        "chat_template_kwargs": {
            "enable_thinking": False
        }
    }

    body.update(extra)

    return request(
        port, "/v1/chat/completions", body
    )["choices"][0]["message"]


def quality(port):
    checks = {}

    for name, question, answer in QUESTIONS:
        try:
            response = chat(port, question)
            output = (response.get("content") or "").strip()
            checks[name] = output.strip("`").strip() == answer

        except Exception:
            checks[name] = False

    try:
        response = chat(
            port,
            "Call lookup_record with id 42.",
            tools=[{
                "type": "function",
                "function": {
                    "name": "lookup_record",
                    "description": "Read a record by id",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "integer"}
                        },
                        "required": ["id"]
                    }
                }
            }],
            tool_choice="auto"
        )

        call = response["tool_calls"][0]["function"]

        checks["tool"] = (
            call["name"] == "lookup_record" and
            json.loads(call["arguments"]).get("id") == 42
        )

    except Exception:
        checks["tool"] = False

    print(f"Quality: {checks}")
    return checks


def preserves(ref, candidate):
    return all(
        not v or candidate.get(k, False)
        for k, v in ref.items()
    )


def trial(record, check=False):
    p = None
    port = free_port()
    path = LOGS / f"qualify-{time.time_ns()}.log"

    print("\nPROFILE:", record["profile"])

    try:
        with path.open("w") as log:
            p = start(
                record["argv"], port,
                record["context"], log
            )

            prompts = [
                "Explain the architecture of a distributed "
                "append-only storage engine in detail.",
                (
                    "def normalize(value):\n"
                    "    return str(value).strip().lower()\n\n"
                ) * 10 +
                "Continue with Python functions for validating "
                "and serializing database records."
            ]

            rates = []
            measurements = []

            for prompt in prompts:
                result = completion(port, prompt, BENCH)
                timing = result["timings"]

                rate = timing["predicted_per_second"]

                if rate <= 0 or \
                   timing["predicted_n"] < BENCH - 1:
                    raise RuntimeError(
                        "Incomplete generation"
                    )

                rates.append(rate)
                measurements.append(timing)

                print(
                    f"Decode: {rate:.2f} TPS | "
                    f"Prefill: "
                    f"{timing['prompt_per_second']:.2f} TPS"
                )

            r = dict(record)
            r["score"] = math.sqrt(rates[0] * rates[1])
            r["log"] = str(path)
            r["quality"] = quality(port) if check else None
            r["measurements"] = measurements

            RESULTS.append(r)

            with (LOGS / "service-benchmarks.jsonl").open("a") as f:
                f.write(json.dumps(r) + "\n")

            print(f"Combined: {r['score']:.2f} TPS")

            return r

    except Exception as exc:
        print(f"Profile rejected: {exc}")
        print(f"Log: {path}")
        return None

    finally:
        stop_process(p)


def best(records):
    return max(
        (r for r in records if r),
        key=lambda r: r["score"],
        default=None
    )


def fresh_install():
    print(f"CPU: {P} cores / {L} threads")

    build("cpu")
    gpu = cuda_backend()

    model = original_model()

    reference = None

    for context in sorted(
        {min(CTX, 32768), 8192, 4096},
        reverse=True
    ):
        if context > CTX:
            continue

        reference = trial(
            make_profile(model, ctx=context),
            check=True
        )

        if reference:
            break

    if not reference:
        reference = trial(
            make_profile(
                model, ctx=4096,
                kv="f16", fa="off"
            ),
            check=True
        )

    if not reference:
        raise RuntimeError(
            "Reference model could not initialize"
        )

    candidates = [reference]

    if P != L:
        candidates.append(
            trial(vary(reference, threads=L))
        )

    if P > 2:
        candidates.append(
            trial(vary(reference, threads=P-1))
        )

    if gpu:
        candidates += [
            trial(vary(reference, backend="cuda")),
            trial(vary(reference, backend="cuda-cache"))
        ]

    hardware = best(candidates)

    for spec in (
        "mtp-1", "mtp-2", "mtp-3",
        "ngram", "ngram-long", "hybrid"
    ):
        candidates.append(
            trial(vary(hardware, spec=spec))
        )

    tuned = best(candidates)

    for change in (
        {"lazy": "off"},
        {"lazy": "on"},
        {"kv": "q4_0"},
        {"batch": 512, "ubatch": 256}
    ):
        candidates.append(
            trial(vary(tuned, **change))
        )

    winner = reference

    ranked = sorted(
        (r for r in candidates if r),
        key=lambda r: r["score"],
        reverse=True
    )

    for candidate in ranked[:3]:
        if candidate["score"] <= winner["score"]:
            continue

        checked = trial(candidate, check=True)

        if checked and \
           checked["score"] > winner["score"] and \
           preserves(
               reference["quality"],
               checked["quality"]
           ):

            winner = checked
            break

    original = winner

    # Compare conservative imatrix quantizations only if
    # the baseline capability checks are reliable.
    if os.getenv("TRY_QUANTS", "1") == "1" and \
       sum(reference["quality"].values()) >= 5 and \
       reference["quality"].get("tool"):

        repo = (
            "mradermacher/"
            "Qwen4-35B-A3B-OBLITERATED-i1-GGUF"
        )

        for quant, gb in (
            ("i1-Q4_K_S", 34.8),
            ("i1-IQ4_XS", 31.1)
        ):
            try:
                path = download(
                    repo,
                    f"Qwen4-35B-A3B-OBLITERATED.{quant}.gguf",
                    gb
                )

                candidate = vary(
                    original,
                    model=path, label=quant
                )

                result = best([
                    trial(candidate),
                    trial(vary(candidate, spec="none"))
                ])

                minimum = max(
                    winner["score"],
                    original["score"] * 1.08
                )

                if result and result["score"] > minimum:
                    checked = trial(result, check=True)

                    if checked and \
                       checked["score"] >= minimum and \
                       preserves(
                           reference["quality"],
                           checked["quality"]
                       ):

                        winner = checked

            except Exception as exc:
                print(f"Alternative quant skipped: {exc}")

    atomic_json(ROOT / "winner.json", {
        "winner": winner,
        "fallback": original,
        "reference": reference
    })

    print("\nWINNING PROFILE")
    print(json.dumps(winner["profile"], indent=2))
    print(f"Qualified TPS: {winner['score']:.2f}")

    return [winner, original, reference]


# ============================================================
# PREPARE SERVICE CONFIGURATION
# ============================================================

def prepare():
    profiles = existing_profiles()

    if profiles:
        print("\nExisting qualified installation found.")

        for r in profiles:
            print(
                r["profile"].get("label"),
                r["profile"].get("backend"),
                r.get("score", "unknown"),
                "TPS"
            )

    else:
        profiles = fresh_install()

    atomic_json(STATE / "profiles.json", profiles)

    preferred = int(os.getenv("PORT", "17381"))

    assert 1024 <= preferred <= 65535
    assert 4096 <= CTX <= 1048576

    port = None

    for candidate in range(
        preferred, min(preferred + 100, 65536)
    ):
        try:
            port = free_port(candidate)
            break
        except OSError:
            pass

    if port is None:
        raise RuntimeError("No free port found")

    if port != preferred:
        print(
            f"Port {preferred} occupied; "
            f"selected {port} instead."
        )

    atomic_json(STATE / "settings.json", {
        "port": port,
        "context": CTX
    })

    print(f"Persistent API port: {port}")


# ============================================================
# SYSTEMD SERVICE RUNTIME
# ============================================================

def serve():
    settings = read_json(STATE / "settings.json")
    profiles = read_json(STATE / "profiles.json")

    port = settings["port"]
    requested = settings["context"]

    active = STATE / "active.json"
    active.unlink(missing_ok=True)

    def interrupted(signum, frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)

    tried = set()

    for record in profiles:
        contexts = list(dict.fromkeys([
            requested,
            min(requested, record.get("context", requested)),
            min(requested, 8192),
            4096
        ]))

        for ctx in contexts:
            p = None

            signature = (
                tuple(record["argv"]), ctx
            )

            if signature in tried:
                continue

            tried.add(signature)

            try:
                p = start(
                    record["argv"], port, ctx
                )

                atomic_json(active, {
                    "port": port,
                    "context": ctx,
                    "profile": record["profile"],
                    "benchmark_tps": record.get("score")
                })

                print(
                    f"READY http://127.0.0.1:{port}/v1 "
                    f"context={ctx}",
                    flush=True
                )

                low = 0

                while p.poll() is None:
                    low = (
                        low + 1
                        if available_ram() < 768
                        else 0
                    )

                    if low >= 3:
                        raise RuntimeError(
                            "Critical RAM pressure"
                        )

                    time.sleep(2)

                print(
                    "Inference process exited. "
                    "Trying fallback profile."
                )

                break

            except KeyboardInterrupt:
                return

            except Exception as exc:
                print(f"Service fallback: {exc}")

            finally:
                active.unlink(missing_ok=True)
                stop_process(p)

    raise SystemExit(1)


def wait_ready(timeout=900):
    settings = read_json(STATE / "settings.json")
    port = settings["port"]
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        try:
            active = read_json(STATE / "active.json")

            if active and \
               active.get("port") == port and \
               request(port, "/health", timeout=2).get("status") == "ok":

                return active

        except Exception:
            pass

        time.sleep(2)

    raise RuntimeError(
        "Server not ready. Inspect qwen4ctl logs."
    )


# ============================================================
# OPENCODE CLIENT LAUNCHER
# ============================================================

def client_runtime():
    status = subprocess.run(
        ["systemctl", "is-active", "--quiet", SERVICE]
    )

    if status.returncode != 0:
        run(["sudo", "systemctl", "start", SERVICE])

    return wait_ready()


def client():
    active = client_runtime()

    port = active["port"]
    ctx = active["context"]
    output = min(8192, ctx // 4)

    project = (
        sys.argv[2]
        if len(sys.argv) > 2
        else os.getcwd()
    )

    endpoint = f"http://127.0.0.1:{port}/v1"

    opencode = shutil.which("opencode")

    if not opencode:
        raise RuntimeError("OpenCode is not installed")

    help_result = subprocess.run(
        [opencode, "--help"],
        capture_output=True,
        text=True
    )

    help_text = (
        help_result.stdout + help_result.stderr
    )

    env = dict(os.environ)

    if "--standalone" in help_text:
        # Isolated global config: do not overwrite existing
        # OpenCode installations or project configuration.
        config_dir = STATE / "client-config/opencode"
        config_dir.mkdir(parents=True, exist_ok=True)

        config = {
            "model": "qwenhyperdrive/qwen4",
            "providers": {
                "qwenhyperdrive": {
                    "name": "Qwen4 Hyperdrive",
                    "package":
                        "@opencode/ai/providers/openai-compatible",
                    "settings": {
                        "baseURL": endpoint
                    },
                    "models": {
                        "qwen4": {
                            "name": "Qwen4 Obliterated",
                            "modelID": "qwen4",
                            "capabilities": {
                                "tools": True,
                                "input": ["text"],
                                "output": ["text"]
                            },
                            "limit": {
                                "context": ctx,
                                "output": output
                            }
                        }
                    }
                }
            }
        }

        atomic_json(
            config_dir / "opencode.json", config
        )

        env["XDG_CONFIG_HOME"] = str(
            STATE / "client-config"
        )

        args = [
            opencode, "--standalone", project
        ]

        if "--model" in help_text:
            args += [
                "--model", "qwenhyperdrive/qwen4"
            ]

    else:
        config = {
            "model": "qwenhyperdrive/qwen4",
            "small_model": "qwenhyperdrive/qwen4",
            "provider": {
                "qwenhyperdrive": {
                    "npm": "@ai-sdk/openai-compatible",
                    "options": {
                        "baseURL": endpoint,
                        "apiKey": "local"
                    },
                    "models": {
                        "qwen4": {
                            "name": "Qwen4 Obliterated",
                            "tool_call": True,
                            "limit": {
                                "context": ctx,
                                "output": output
                            }
                        }
                    }
                }
            }
        }

        env["OPENCODE_CONFIG_CONTENT"] = json.dumps(config)

        args = [
            opencode, project,
            "--model", "qwenhyperdrive/qwen4"
        ]

    print(f"OpenCode local endpoint: {endpoint}")
    print(f"Context: {ctx}")
    print("Model: qwenhyperdrive/qwen4")
    print("Use /models if an existing project overrides the default.")

    os.execvpe(args[0], args, env)

def freehand_client():
    active = client_runtime()
    port = active["port"]
    ctx = active["context"]
    endpoint = f"http://127.0.0.1:{port}/v1"
    freehand = shutil.which("freehand")
    if not freehand:
        raise RuntimeError("Freehand is not installed. Rerun setup to repair the npm client.")

    # Keep the Hyperdrive connection and sessions separate from personal Freehand settings.
    home = STATE / "client-config/freehand"
    home.mkdir(parents=True, exist_ok=True)
    config_file = home / "config.json"
    config = read_json(config_file, {} if not config_file.exists() else None)
    if not isinstance(config, dict):
        raise RuntimeError(f"Invalid Freehand configuration: {config_file}")
    config.update({
        "provider": "openai-chat", "api_base": endpoint, "model": "qwen4",
        "auth": "none", "context_window": ctx, "max_output_tokens": min(8192, ctx // 4)
    })
    options = config.setdefault("model_options", {})
    if not isinstance(options, dict) or not isinstance(options.setdefault("qwen4", {}), dict):
        raise RuntimeError(f"Invalid Freehand model options: {config_file}")
    options["qwen4"].update(context_window=ctx, max_output_tokens=min(8192, ctx // 4))
    atomic_json(config_file, config)

    args = sys.argv[2:]
    if args and not args[0].startswith("-"):
        os.chdir(args.pop(0))
    env = dict(os.environ, FREEHAND_HOME=str(home))
    print(f"Freehand local endpoint: {endpoint} (context {ctx})", flush=True)
    os.execvpe(freehand, [freehand, "--provider", "openai-chat",
                        "--api-base", endpoint, "--model", "qwen4", *args], env)


# ============================================================
# MAIN
# ============================================================

mode = sys.argv[1]

if mode == "prepare":
    prepare()

elif mode == "serve":
    serve()

elif mode == "client":
    client()

elif mode == "freehand":
    freehand_client()

elif mode == "ready":
    print(json.dumps(
        wait_ready(int(sys.argv[2]) if len(sys.argv) > 2 else 900),
        indent=2
    ))

elif mode == "endpoint":
    settings = read_json(STATE / "settings.json")
    print(f"http://127.0.0.1:{settings['port']}")

else:
    raise SystemExit("Unknown command")
PY

chmod 700 "$STATE/hyperdrive.py"

# ============================================================
# RESUME INSTALLATION / REUSE PREVIOUS RESULTS
# ============================================================

python3 -u "$STATE/hyperdrive.py" prepare

# ============================================================
# INSTALL PERSISTENT SYSTEM SERVICE
# ============================================================

sudo tee /etc/systemd/system/qwen4-hyperdrive.service >/dev/null <<EOF
[Unit]
Description=Qwen4 Hyperdrive Local AI Inference
After=local-fs.target

[Service]
Type=simple
User=$(id -un)
WorkingDirectory=$HOME
Environment="HOME=$HOME"
Environment="OPENBLAS_NUM_THREADS=1"
Environment="PYTHONUNBUFFERED=1"
ExecStart=/usr/bin/python3 "$STATE/hyperdrive.py" serve
Restart=on-failure
RestartSec=5
TimeoutStopSec=30
KillMode=control-group

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable qwen4-hyperdrive.service
sudo systemctl restart qwen4-hyperdrive.service

# ============================================================
# INSTALL EASY FUTURE COMMANDS
# ============================================================

cat > "$HOME/.local/bin/qwen4-code" <<'EOF'
#!/usr/bin/env bash
set -e
exec python3 "$HOME/.local/share/qwen4-hyperdrive/hyperdrive.py" client "$@"
EOF

cat > "$HOME/.local/bin/qwen4-freehand" <<'EOF'
#!/usr/bin/env bash
set -e
exec python3 "$HOME/.local/share/qwen4-hyperdrive/hyperdrive.py" freehand "$@"
EOF

cat > "$HOME/.local/bin/qwen4ctl" <<'EOF'
#!/usr/bin/env bash
set -e

SERVICE="qwen4-hyperdrive.service"
RUNTIME="$HOME/.local/share/qwen4-hyperdrive/hyperdrive.py"

case "${1:-status}" in
    start)
        sudo systemctl start "$SERVICE"
        ;;
    stop)
        sudo systemctl stop "$SERVICE"
        ;;
    restart)
        sudo systemctl restart "$SERVICE"
        ;;
    status)
        systemctl status "$SERVICE" --no-pager
        ;;
    logs)
        sudo journalctl -u "$SERVICE" -f
        ;;
    enable)
        sudo systemctl enable --now "$SERVICE"
        ;;
    disable)
        sudo systemctl disable --now "$SERVICE"
        ;;
    health)
        URL="$(python3 "$RUNTIME" endpoint)"
        curl --noproxy '*' -fsS "$URL/health"
        echo
        ;;
    metrics)
        URL="$(python3 "$RUNTIME" endpoint)"
        curl --noproxy '*' -fsS "$URL/metrics"
        ;;
    endpoint)
        python3 "$RUNTIME" endpoint
        ;;
    profile)
        cat "$HOME/.local/share/qwen4-hyperdrive/active.json"
        ;;
    *)
        echo "Usage: qwen4ctl {start|stop|restart|status|logs|enable|disable|health|metrics|endpoint|profile}"
        exit 1
        ;;
esac
EOF

chmod +x "$HOME/.local/bin/qwen4-code"
chmod +x "$HOME/.local/bin/qwen4ctl"
chmod +x "$HOME/.local/bin/qwen4-freehand"

# ============================================================
# WAIT FOR SERVICE TO BE INFERENCE-READY
# ============================================================

echo
echo "Waiting for the system service to load Qwen4..."

if python3 "$STATE/hyperdrive.py" ready 900; then
    echo "Inference service successfully qualified."
    if [[ -x "$HOME/.local/bin/freehand" ]]; then
        if "$HOME/.local/bin/freehand" login hyperdrive; then
            echo "Freehand's default connection is the active Hyperdrive model."
        else
            echo "Freehand connection registration failed; API service remains usable." >&2
        fi
    fi
else
    echo "Service not ready yet. Inspect the logs below."
fi

URL="$(python3 "$STATE/hyperdrive.py" endpoint)"

cat <<EOF

============================================================
            QWEN4 HYPERDRIVE — DEPLOYMENT COMPLETE
============================================================

Persistent API:    $URL/v1
Web interface:     $URL
Health:            $URL/health
Metrics:           $URL/metrics

OPENCode
------------------------------------------------------------
Start in current directory:
    ~/.local/bin/qwen4-code

Start in a specific project:
    ~/.local/bin/qwen4-code /path/to/project

If ~/.local/bin is already in PATH:
    qwen4-code

FREEHAND
------------------------------------------------------------
Start in current directory:
    ~/.local/bin/qwen4-freehand

Start in a specific project:
    ~/.local/bin/qwen4-freehand /path/to/project

SERVICE MANAGEMENT
------------------------------------------------------------
    qwen4ctl start
    qwen4ctl stop
    qwen4ctl restart
    qwen4ctl status
    qwen4ctl logs
    qwen4ctl health
    qwen4ctl metrics
    qwen4ctl profile
    qwen4ctl endpoint
    qwen4ctl enable
    qwen4ctl disable

SYSTEMD EQUIVALENTS
------------------------------------------------------------
    sudo systemctl start qwen4-hyperdrive
    sudo systemctl restart qwen4-hyperdrive
    sudo journalctl -u qwen4-hyperdrive -f

BENCHMARK RESULTS
------------------------------------------------------------
    $ROOT/winner.json
    $ROOT/logs/service-benchmarks.jsonl

Automatic startup: ENABLED
Automatic recovery: ENABLED
Network exposure: LOOPBACK ONLY
============================================================

EOF
)
