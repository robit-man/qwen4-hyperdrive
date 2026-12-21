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
export CTX="${CTX:-auto}"
export RAM_RESERVE_MIB="${RAM_RESERVE_MIB:-auto}"
export VRAM_RESERVE_MIB="${VRAM_RESERVE_MIB:-auto}"
export BACKEND="${BACKEND:-auto}"
export RETUNE="${RETUNE:-0}"
export RETUNE_PREFILL="${RETUNE_PREFILL:-1}"
export TRY_QUANTS="${TRY_QUANTS:-0}"
export OPTIMIZE_SPECULATION="${OPTIMIZE_SPECULATION:-1}"
export AUTO_DRIVER="${AUTO_DRIVER:-1}"
export BENCH_TOKENS="${BENCH_TOKENS:-96}"
export MODEL="${MODEL:-}"
export PATH="$HOME/.local/bin:$HOME/.opencode/bin:$PATH"

SERVICE=qwen4-hyperdrive.service
STAGE_ONLY=${HYPERDRIVE_STAGE_DIR:-}

[[ "$EUID" != 0 || -n "$STAGE_ONLY" ]] || {
    echo "Run this as your normal user, not root."
    exit 1
}

if [[ -n "$STAGE_ONLY" ]]; then
    DEPLOY_DIR=$STAGE_ONLY
else
    mkdir -p "$ROOT/models" "$ROOT/logs" "$STATE" "$HOME/.local/bin"
    DEPLOY_DIR=$(mktemp -d "$STATE/.deploy.XXXXXX")
    trap 'rm -rf "$DEPLOY_DIR"' EXIT
fi
mkdir -p "$DEPLOY_DIR/bin"

# ============================================================
# BASIC DEPENDENCIES
# ============================================================

if [[ -z "$STAGE_ONLY" ]]; then
    MISSING=()

    for p in python3 curl ca-certificates acl pciutils xz-utils git; do
        dpkg-query -W -f='${Status}' "$p" 2>/dev/null |
            grep -q 'install ok installed' || MISSING+=("$p")
    done

    if ((${#MISSING[@]})); then
        sudo apt-get update
        sudo apt-get install -y "${MISSING[@]}"
    fi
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
        if npm install --global --prefix "$HOME/.local" --no-audit --no-fund \
            --ignore-scripts=false --include=optional "$package@latest" &&
            python3 -c 'import subprocess, sys
try:
    sys.exit(subprocess.run([sys.argv[1], "--version"], timeout=20).returncode)
except (OSError, subprocess.TimeoutExpired) as exc:
    sys.exit(str(exc))' \
                "$HOME/.local/bin/$command"; then
            echo "$command is ready."
        else
            echo "$package installation or startup failed; API service setup will continue." >&2
        fi
    done
    hash -r
}

if [[ -z "$STAGE_ONLY" ]]; then
install_agent_clients

# Pause the updater while a manual installation owns the runtime.
if systemctl is-active --quiet qwen4-hyperdrive-update.timer; then
    sudo systemctl stop qwen4-hyperdrive-update.timer
fi
if systemctl is-active --quiet qwen4-hyperdrive-update.service; then
    sudo systemctl stop qwen4-hyperdrive-update.service
fi

# Stop only our existing managed service, if installed.
if systemctl is-active --quiet "$SERVICE"; then
    sudo systemctl stop "$SERVICE"
fi
fi

# ============================================================
# PERSISTENT INSTALLER / AUTOTUNER / SERVICE RUNTIME
# ============================================================

cat > "$DEPLOY_DIR/hyperdrive.py" <<'PY'
#!/usr/bin/env python3

import os
import sys
import fcntl
import json
import time
import math
import re
import signal
import socket
import shutil
import hashlib
import shlex
import struct
import tempfile
import pathlib
import subprocess
import urllib.request

from pathlib import Path

HOME = Path.home()
ROOT = HOME / ".cache/qwen4-hyperdrive"
STATE = HOME / ".local/share/qwen4-hyperdrive"
RUNTIME_PATH = Path(__file__).resolve()
RUNTIME_RELEASE = RUNTIME_PATH.parent.name
RUNTIME_DIGEST = hashlib.sha256(RUNTIME_PATH.read_bytes()).hexdigest()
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

CTX_SETTING = os.getenv("CTX", "auto").strip().lower()
CTX = None if CTX_SETTING in ("auto", "0", "") else int(CTX_SETTING)
if CTX is not None and CTX < 4096:
    raise ValueError("CTX must be auto or at least 4096 tokens")
RAM_RESERVE = os.getenv("RAM_RESERVE_MIB", "auto")
VRAM_RESERVE = os.getenv("VRAM_RESERVE_MIB", "auto")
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


MIB = 1024 * 1024
CONTEXT_STEP = 1024


def memory_snapshot():
    """Use available physical memory and the effective memory limits of this process."""
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        parts = line.split()
        if parts and parts[0] in ("MemTotal:", "MemAvailable:"):
            values[parts[0]] = int(parts[1]) * 1024
    total, available = values["MemTotal:"], values["MemAvailable:"]
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        if fields[0] == "0":
            root = Path("/sys/fs/cgroup")
            limits, usage, reclaim = ("memory.max", "memory.high"), "memory.current", "inactive_file"
        elif "memory" in fields[1].split(","):
            root = Path("/sys/fs/cgroup/memory")
            limits, usage, reclaim = ("memory.limit_in_bytes",), "memory.usage_in_bytes", "total_inactive_file"
        else:
            continue
        group = root / fields[2].lstrip("/")
        for directory in (group, *group.parents):
            if directory != root and root not in directory.parents:
                break
            try:
                used = int((directory / usage).read_text())
            except (OSError, ValueError):
                continue
            try:
                stats = dict(line.split() for line in (directory / "memory.stat").read_text().splitlines())
                reclaimable = min(used, int(stats.get(reclaim, 0)))
            except (OSError, ValueError):
                reclaimable = 0
            for limit_name in limits:
                try:
                    limit = int((directory / limit_name).read_text())
                except (OSError, ValueError):
                    continue
                if limit <= 0 or limit >= 2**60:
                    continue
                total = min(total, limit)
                available = min(available, max(0, limit - used + reclaimable))
    return {"total_mib": total // MIB, "available_mib": min(total, available) // MIB}


def available_ram():
    return memory_snapshot()["available_mib"]


def reserve_mib(setting, total, minimum):
    if str(setting).lower() == "auto":
        return max(minimum, math.ceil(total * .05))
    value = int(setting)
    if value < 256:
        raise ValueError("Memory reserve must be auto or at least 256 MiB")
    return value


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


def download(repo, filename, gb, revision="main", pinned_size=None, pinned_sha256=None):
    basename = Path(filename).name
    dst = MODELS / (f"{pinned_sha256[:12]}-{basename}" if pinned_sha256 else basename)
    part = dst.with_suffix(".gguf.part")

    if valid_gguf(dst):
        if pinned_sha256 and (dst.stat().st_size != pinned_size or sha256_file(dst) != pinned_sha256):
            raise RuntimeError(f"Pinned asset cache failed checksum: {dst}")
        print(f"Reusing completed model: {dst}")
        return str(dst)

    expected, digest = (pinned_size, pinned_sha256) if pinned_sha256 else remote_metadata(repo, filename)

    existing = part.stat().st_size if part.exists() else 0

    required = max(
        0,
        (expected or int(gb * 1e9)) - existing
    ) + 1024**3

    if shutil.disk_usage(MODELS).free < required:
        raise RuntimeError(f"Insufficient storage for {dst.name}")

    url = (
        f"https://huggingface.co/{repo}"
        f"/resolve/{revision}/{filename}"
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

def build_dependencies():
    apt([
        "build-essential", "cmake", "ninja-build",
        "git", "pkg-config", "libopenblas-dev",
        "libcurl4-openssl-dev", "ccache", "zstd"
    ])


def build(kind, nvcc=None):

    directory = ROOT / f"build-{REF}-{kind}"
    binary = directory / "bin/llama-server"

    if os.access(binary, os.X_OK):
        print(f"Reusing compiled backend: {binary}")
        return str(binary)

    build_dependencies()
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
            "--target", "llama-server", "llama-bench", "llama-fit-params",
            "-j", str(L)
        ])

    except subprocess.CalledProcessError:
        run(args + ["-DGGML_LTO=OFF"])
        run([
            "cmake", "--build", directory,
            "--target", "llama-server", "llama-bench", "llama-fit-params",
            "-j", str(L)
        ])

    return str(binary)


# This backend is kept separate from stock llama.cpp. The patch set is
# immutable so a future installer update cannot silently change the engine.
EXACT_PATCH_REVISION = "c9489591d3925225bd36eda874fe5abe83adbf21"
EXACT_LLAMA_COMMIT = "53e4a1aa6f88a40e9046d23f43b28e9d6c32b8ee"
EXACT_PATCHES = {
    "llama-b13504-exact-verification.patch": "710dcb1c3eeed5768d4258d9890d7313a90bc8aec8a0803447e7d8a203b6bd68",
    "llama-b13504-mtp-updates-only.patch": "c14cd8cde03b690f1519fbb99ef8cd33499dc1ec4ee0d7f85559ffbc56ef01aa",
    "llama-b13504-lazy-cpu-kv.patch": "c28f1b866a4053183e670f72e96a9c709c23ccd46c426ef0f1fa51b6b12b29d7",
}
EXACT_BACKEND = ROOT / "build-b13504-cpu-exact-v1"


def exact_cpu_supported():
    return (REF == "b13504" and os.uname().machine == "x86_64"
            and "avx2" in Path("/proc/cpuinfo").read_text().split())


def exact_cpu_executable():
    wrapper = EXACT_BACKEND / "qualified-bin/llama-server"
    marker = read_json(EXACT_BACKEND / "backend.json", {}) or {}
    if (marker.get("patches") == EXACT_PATCHES and os.access(wrapper, os.X_OK)
            and os.access(wrapper.with_name("llama-fit-params"), os.X_OK)
            and os.access(EXACT_BACKEND / "bin/llama-server", os.X_OK)
            and os.access(EXACT_BACKEND / "bin/llama-fit-params", os.X_OK)):
        return str(wrapper)
    return None


def exact_cpu_wrappers(directory):
    flags = ("EXACT_VERIFY", "PAIR_Q4", "PAIR_Q6", "PAIR_F32", "QUAD_Q4", "QUAD_Q6", "MANY_Q6",
             "STATIC_EXPERTS", "Q4_DIRECT_LAYOUT", "SUFFIX_DRAFT", "INDEXED_SUFFIX", "MTP_CACHE_ONLY",
             "MTP_CACHE_KEYS_ONLY", "LAZY_CPU_KV_ZERO")
    environment = {f"HYPERDRIVE_{name}": "1" for name in flags}
    environment.update(HYPERDRIVE_MTP_VOCAB="32768", HYPERDRIVE_VERIFY_THREADS=str(L),
                       LD_LIBRARY_PATH=str(directory / "bin"))
    wrappers = directory / "qualified-bin"
    wrappers.mkdir(parents=True, exist_ok=True)
    for name in ("llama-server", "llama-fit-params"):
        content = "#!/bin/sh\nset -eu\n" + "".join(
            f"export {key}={shlex.quote(value)}\n" for key, value in environment.items())
        content += f'exec {shlex.quote(str(directory / "bin" / name))} "$@"\n'
        wrapper = wrappers / name
        temporary = wrapper.with_suffix(".tmp")
        temporary.write_text(content)
        temporary.chmod(0o700)
        temporary.replace(wrapper)
    atomic_json(directory / "backend.json", {"patches": EXACT_PATCHES, "source_commit": EXACT_LLAMA_COMMIT})
    return str(wrappers / "llama-server")


def build_exact_cpu():
    found = exact_cpu_executable()
    if found:
        return found
    if not exact_cpu_supported():
        return None
    build_dependencies()
    build("cpu")
    if not (SRC / ".git").exists():
        run(["git", "clone", "--depth", "1", "--branch", REF,
             "https://github.com/ggml-org/llama.cpp.git", SRC])
    if capture(["git", "-C", SRC, "rev-parse", "HEAD"]) != EXACT_LLAMA_COMMIT:
        raise RuntimeError("Stock source does not match the pinned exact CPU patch set")
    source = ROOT / "llama.cpp-b13504-exact-v1"
    if not source.exists():
        with tempfile.TemporaryDirectory(prefix=".exact-source-", dir=ROOT) as name:
            checkout = Path(name) / "source"
            run(["git", "clone", "--local", "--no-checkout", SRC, checkout])
            run(["git", "-C", checkout, "checkout", "--detach", EXACT_LLAMA_COMMIT])
            for filename, digest in EXACT_PATCHES.items():
                patch = Path(name) / filename
                url = f"https://raw.githubusercontent.com/robit-man/qwen4-hyperdrive/{EXACT_PATCH_REVISION}/research/{filename}"
                with OPENER.open(url, timeout=60) as response:
                    patch.write_bytes(response.read())
                if sha256_file(patch) != digest:
                    raise RuntimeError(f"Exact CPU patch integrity failed: {filename}")
                run(["git", "-C", checkout, "apply", "--check", patch])
                run(["git", "-C", checkout, "apply", patch])
            checkout.rename(source)
    print("Building the locally optimized exact CPU backend", flush=True)
    args = ["cmake", "-S", str(source), "-B", str(EXACT_BACKEND), "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON", "-DGGML_OPENMP=ON",
            "-DGGML_BLAS=ON", "-DGGML_BLAS_VENDOR=OpenBLAS", "-DGGML_LLAMAFILE=ON",
            "-DGGML_CCACHE=ON", "-DLLAMA_BUILD_TESTS=OFF", "-DGGML_CUDA=OFF", "-DGGML_CPU_REPACK=ON"]
    jobs = max(1, min(L, 8, available_ram() // 2048))
    compile_args = ["cmake", "--build", str(EXACT_BACKEND), "--target", "llama-server", "llama-fit-params",
                    "-j", str(jobs)]
    try:
        run(args + ["-DGGML_LTO=ON"])
        run(compile_args)
    except subprocess.CalledProcessError:
        run(args + ["-DGGML_LTO=OFF"])
        run(compile_args)
    return exact_cpu_wrappers(EXACT_BACKEND)


def prepare_exact_cpu(profiles=None):
    profiles = profiles or read_json(STATE / "profiles.json", [])
    settings = read_json(STATE / "settings.json", {}) or {}
    if (not profiles or profiles[0]["profile"].get("backend") != "cpu"
            or not settings.get("optimize_speculation", True) or not exact_cpu_supported()):
        return None
    try:
        model = argument(profiles[0]["argv"], "-m", None)
        if gguf_context_limit(model, return_arch=True)[0] != "qwen4exp":
            return None
        return build_exact_cpu()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Exact CPU backend unavailable; retaining stock support: {exc}", flush=True)
        return None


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


def stop_process(p, timeout=15):
    if p and p.poll() is None:
        p.terminate()

        try:
            p.wait(timeout=timeout)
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


# Read the model's context ceiling directly from GGUF metadata. Tensor data
# and tokenizer arrays are skipped, so this does not load model weights.
def gguf_context_limit(model, return_arch=False, layout=False):
    widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4,
              7: 1, 10: 8, 11: 8, 12: 8}
    with open(model, "rb") as handle:
        size = os.fstat(handle.fileno()).st_size

        def read(n):
            value = handle.read(n)
            if len(value) != n:
                raise ValueError("Truncated GGUF metadata")
            return value

        def skip(n):
            if n < 0 or handle.tell() + n > size:
                raise ValueError("Invalid GGUF metadata length")
            handle.seek(n, os.SEEK_CUR)

        def number(fmt):
            return struct.unpack("<" + fmt, read(struct.calcsize(fmt)))[0]

        def string(keep=False):
            length = number("Q")
            if keep:
                if length > 65536:
                    raise ValueError("Oversized GGUF metadata key")
                return read(length).decode("utf-8")
            skip(length)

        if read(4) != b"GGUF" or number("I") not in (2, 3):
            raise ValueError("Unsupported GGUF metadata format")
        tensor_count = number("Q")
        count = number("Q")
        architecture = None
        contexts = {}
        alignment = 32
        feature_tap = None
        for _ in range(count):
            key, kind = string(True), number("I")
            if key == "general.architecture" and kind == 8:
                architecture = string(True)
            elif layout and key == "general.alignment" and kind == 4:
                alignment = number("I")
            elif layout and key == "dflash.target_feature_tap" and kind == 8:
                feature_tap = string(True)
            elif key.endswith(".context_length") and kind in (4, 5, 10, 11):
                contexts[key] = number({4: "I", 5: "i", 10: "Q", 11: "q"}[kind])
            elif kind == 8:
                string()
            elif kind == 9:
                element, length = number("I"), number("Q")
                if element == 8:
                    for _ in range(length):
                        string()
                elif element in widths:
                    skip(widths[element] * length)
                else:
                    raise ValueError("Unknown GGUF array element type")
            elif kind in widths:
                skip(widths[kind])
            else:
                raise ValueError("Unknown GGUF metadata type")
            if not layout and architecture and contexts.get(architecture + ".context_length"):
                return (architecture, contexts[architecture + ".context_length"]) if return_arch else contexts[architecture + ".context_length"]
        if layout:
            if alignment <= 0 or alignment > 65536 or alignment & (alignment - 1):
                raise ValueError("Invalid GGUF tensor alignment")
            metadata_end = handle.tell()
            for _ in range(tensor_count):
                string()
                dimensions = number("I")
                if not 1 <= dimensions <= 4:
                    raise ValueError("Invalid GGUF tensor rank")
                skip(dimensions * 8 + 4 + 8)
            descriptor_end = handle.tell()
            data_offset = (descriptor_end + alignment - 1) // alignment * alignment
            if data_offset > size:
                raise ValueError("Invalid GGUF data offset")
            return {"architecture": architecture, "metadata_count": count, "metadata_end": metadata_end,
                    "descriptor_end": descriptor_end, "alignment": alignment, "data_offset": data_offset,
                    "feature_tap": feature_tap}
    raise ValueError("Model does not declare a native context length")


def model_size_mib(model):
    path = Path(model)
    match = re.fullmatch(r"(.+)-([0-9]{5})-of-([0-9]{5})\.gguf", path.name)
    if match:
        prefix, _, count = match.groups()
        files = [path.with_name(f"{prefix}-{index:05d}-of-{count}.gguf")
                 for index in range(1, int(count) + 1)]
    else:
        files = [path]
    return math.ceil(sum(file.stat().st_size for file in files) / MIB)


def argument(args, flag, default):
    return args[args.index(flag) + 1] if flag in args else default


def vision_profile(record):
    """Provision the original Qwen4 vision encoder for the supported target family."""
    args = record["argv"]
    if argument(args, "--mmproj", argument(args, "-mm", None)):
        return record
    model = argument(args, "-m", "")
    if "qwen4-35b-a3b" not in Path(model).name.lower():
        return record
    architecture, _ = gguf_context_limit(model, return_arch=True)
    if architecture != "qwen4exp":
        return record
    # The publisher retained the original Qwen4 vision/video encoder in BF16.
    # Pin its source revision, complete byte length and content digest.
    projector = download(
        "gfejer/Qwen4-35B-A3B-abliterated-GGUF",
        "mmproj-Qwen4-35B-A3B-abliterated-BF16.gguf", 0.903,
        revision="1dc9f4cfbb1a35757bcc03a17954fecb0ef3ac7c",
        pinned_size=902822528,
        pinned_sha256="d9810d453903a689fa68c62777933ddff7c0d0f82f26edf73916fa07c381a4f5",
    )
    # Keep projector memory in the host budget, including on discrete GPUs.
    return dict(record, argv=[*args, "--mmproj", projector, "--no-mmproj-offload"])


def estimator_binary(server):
    tool = Path(server).with_name("llama-fit-params")
    if not os.access(tool, os.X_OK):
        # Existing installations built only the server and benchmark tools.
        run(["cmake", "--build", str(tool.parent.parent),
             "--target", "llama-fit-params", "-j", str(min(L, 4))])
    if not os.access(tool, os.X_OK):
        raise RuntimeError("Could not build llama.cpp's no-allocation memory estimator")
    return str(tool)


def estimator_args(args, ctx):
    # Server-only settings such as prompt caching and HTTP flags are budgeted
    # separately. The engine estimates the actual model, KV and graph buffers.
    flags = ("-m", "-np", "-t", "-tb", "-b", "-ub", "-ctk", "-ctv", "-fa",
             "--load-mode", "--lazy-mode")
    out = []
    for flag in flags:
        if flag in args:
            out += [flag, argument(args, flag, "")]
    return out + ["-c", str(ctx)]


def device_memory(binary):
    result = subprocess.run([binary, "--list-devices"], capture_output=True, text=True,
                            timeout=30, check=True)
    devices = {}
    for line in (result.stdout + result.stderr).splitlines():
        match = re.fullmatch(r"\s*(\S+): .*?\((\d+) MiB, (\d+) MiB free\)\s*", line)
        if match:
            name, total, free = match.groups()
            if int(total) > 0:
                devices[name] = {"total_mib": int(total), "available_mib": int(free)}
    return devices


def shared_gpu_memory():
    # Tegra CUDA allocations use the same physical RAM as the CPU.
    if Path("/etc/nv_tegra_release").exists():
        return True
    try:
        return b"nvidia,tegra" in Path("/proc/device-tree/compatible").read_bytes()
    except OSError:
        return False


def estimate_context(record, tool, ctx, devices, gpu_margin, model_mib):
    args = record["argv"]
    backend = record["profile"]["backend"]
    command = estimator_args(args, ctx)
    if backend == "cpu":
        placement = ["-ngl", "0"]
    else:
        # The native fitter resolves layer placement against current device
        # memory for this explicit context. The print mode itself does not fit.
        fit = subprocess.run([tool, *command, "-ngl", "auto", "--fit-target", str(gpu_margin)],
                              text=True, capture_output=True, timeout=120)
        if fit.returncode:
            return None
        line = next((line for line in fit.stdout.splitlines() if line.startswith("-c ")), None)
        if line is None:
            raise RuntimeError("llama-fit-params returned no fitted placement")
        placement = shlex.split(line)
        if argument(placement, "-c", "") != str(ctx) or "-ngl" not in placement:
            return None
        # The explicit fitted context is already present in command.
        at = placement.index("-c")
        del placement[at:at + 2]
    result = subprocess.run([tool, *command, *placement, "--fit", "off", "--fit-print", "on"],
                            text=True, capture_output=True, timeout=120)
    if result.returncode:
        print(f"Context estimate rejected {ctx:,} tokens: {result.stderr[-500:]}", flush=True)
        return None
    rows = {}
    for line in result.stdout.splitlines():
        match = re.fullmatch(r"(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s*", line)
        if match:
            name, model, kv, compute = match.groups()
            rows[name] = (int(model), int(kv), int(compute))
    if "Host" not in rows:
        raise RuntimeError("llama-fit-params did not return the host allocation estimate")

    host_model, host_kv, host_compute = rows.pop("Host")
    # Include any lazily loaded/model-mapped weights omitted by the estimator's
    # resident buffer breakdown. Account for the configured server prompt
    # cache, bookkeeping, and an extra compute/KV budget for MTP draft state.
    missing_weights = max(0, model_mib - host_model - sum(row[0] for row in rows.values()))
    host_model += missing_weights
    if backend == "cuda-cache":
        host_model = max(host_model, model_mib)
    speculative = argument(args, "--spec-type", "none")
    draft_model = argument(args, "-md", argument(args, "--spec-draft-model", None))
    extra = 2 if "draft-mtp" in speculative and not draft_model else 1
    cache = int(argument(args, "--cache-ram", 0))
    if cache < 0:
        raise RuntimeError("An unlimited prompt RAM cache cannot be included in a bounded context plan")
    host = host_model + extra * (host_kv + host_compute) + cache + 512
    projector = argument(args, "--mmproj", argument(args, "-mm", None))
    if projector:
        # llama-fit-params estimates the text model only. Reserve the full
        # projector weights and 2 GiB for image preprocessing and the vision graph.
        host += model_size_mib(projector) + 2048
    if draft_model:
        # Our pinned DFlash2 head has five 2x128 KV-head layers; MTP has
        # one Qwen4 block with 2x256 heads plus the sparse attention indexer.
        # Bound the full-context F16 draft KV even when sliding attention
        # lowers actual allocation. The draft always resides on the CPU.
        draft_bytes_per_token = 5120 if "dflash" in speculative else 8192
        draft_overhead = 1024
        if record.get("verified_q8_mtp_draft"):
            # The pinned single-block MTP uses 1088 bytes of Q8 K/V and 272
            # bytes of Q8 indexer keys per token. Its full-context native
            # compute reservation was 970 MiB. Retain 2 GiB of additional
            # space for compute, bookkeeping and graph growth.
            draft_bytes_per_token = 1360
            draft_overhead = 2048
        host += model_size_mib(draft_model) + math.ceil(ctx * draft_bytes_per_token / MIB) + draft_overhead
    gpu = {name: model + extra * (kv + compute) for name, (model, kv, compute) in rows.items() if model + kv + compute}
    if any(name not in devices for name in gpu):
        return None
    if shared_gpu_memory():
        host += sum(gpu.values())
    return {"host_mib": host, "gpu_mib": gpu}


def context_plan(record, requested, ram_setting, vram_setting):
    args = record["argv"]
    record = dict(record, verified_q8_mtp_draft=False)
    draft = argument(args, "-md", argument(args, "--spec-draft-model", None))
    if draft:
        record["verified_q8_mtp_draft"] = verified_q8_mtp_draft(args, draft)
    model = argument(args, "-m", None)
    native = gguf_context_limit(model)
    ceiling = native if requested is None or requested == "auto" else min(native, int(requested))
    if ceiling < 1:
        raise ValueError("Invalid model context ceiling")
    tool = estimator_binary(args[0])
    memory = memory_snapshot()
    ram_margin = reserve_mib(ram_setting, memory["total_mib"], 2048)
    devices = device_memory(args[0]) if record["profile"]["backend"] != "cpu" else {}
    if record["profile"]["backend"] != "cpu" and not devices:
        raise RuntimeError("No device memory telemetry available for this CUDA profile")
    margins = {name: reserve_mib(vram_setting, spec["total_mib"], 1024)
               for name, spec in devices.items()}
    gpu_margin = max(margins.values(), default=1024)
    model_mib = model_size_mib(model)
    measurements = {}

    def fits(ctx):
        if ctx not in measurements:
            measurements[ctx] = estimate_context(record, tool, ctx, devices, gpu_margin, model_mib)
        estimate = measurements[ctx]
        return (estimate is not None and estimate["host_mib"] + ram_margin <= memory["available_mib"]
                and all(used + margins[name] <= devices[name]["available_mib"]
                        for name, used in estimate["gpu_mib"].items()))

    # Search the native context range without allocating the model or KV
    # cache. Recheck the selected size directly, rather than extrapolating an
    # estimated number of bytes per token for hybrid attention architectures.
    minimum = min(4096, ceiling)
    if not fits(minimum):
        raise RuntimeError(f"Insufficient memory for {minimum:,} tokens with a {ram_margin} MiB RAM reserve")
    if fits(ceiling):
        chosen = ceiling
    else:
        low = math.ceil(minimum / CONTEXT_STEP)
        high = ceiling // CONTEXT_STEP
        chosen = minimum
        while low <= high:
            mid = (low + high) // 2
            context = mid * CONTEXT_STEP
            if context < ceiling and fits(context):
                chosen = context
                low = mid + 1
            else:
                high = mid - 1
    estimate = measurements[chosen]
    print(f"Context plan: {chosen:,}/{native:,} tokens, estimated host {estimate['host_mib']} MiB, "
          f"available {memory['available_mib']} MiB, reserve {ram_margin} MiB", flush=True)
    adjusted = change_arg(args, "--fit-target", gpu_margin) if devices else list(args)
    if "--cache-prompt" not in adjusted and "--no-cache-prompt" not in adjusted:
        adjusted.append("--cache-prompt")
    return {"context": chosen, "native_context": native, "requested_context": requested,
            "ram_reserve_mib": ram_margin, "vram_reserve_mib": margins, "memory": memory,
            "devices": devices, "estimate": estimate, "argv": adjusted}


def context_plan_for_start(record, requested, ram_setting, vram_setting):
    plan = context_plan(record, requested, ram_setting, vram_setting)
    if requested != "auto" or plan["context"] >= plan["native_context"]:
        return plan

    # Context estimation may overlap teardown of a previous inference worker.
    # Recheck a material increase in available RAM before committing to the
    # smaller automatic context. Explicit context limits remain authoritative.
    original_available = plan["memory"]["available_mib"]
    threshold_mib = max(512, plan["memory"]["total_mib"] // 100)
    deadline = time.monotonic() + 6
    while True:
        if available_ram() >= original_available + threshold_mib:
            refreshed = context_plan(record, requested, ram_setting, vram_setting)
            return refreshed if refreshed["context"] > plan["context"] else plan
        if time.monotonic() >= deadline:
            return plan
        time.sleep(1)


def persistent_prompt_plan(plan):
    """Keep compatible prompt states on local storage without lowering the context."""
    args = plan["argv"]
    if int(argument(args, "--cache-ram", 0)) <= 0:
        return plan
    try:
        help_text = capture([args[0], "--help"])
        if "--cache-disk" not in help_text:
            return plan
        free_mib = shutil.disk_usage(ROOT).free // MIB
        quota = min(32768, free_mib // 8)
        if quota < 1024:
            return plan
        cache_root = ROOT / "prompt-cache"
        disk = cache_root / "entries"
        disk.mkdir(parents=True, exist_ok=True, mode=0o700)
        cache_root.chmod(0o700)
        disk.chmod(0o700)
        adjusted = change_arg(args, "--cache-disk", disk)
        adjusted = change_arg(adjusted, "--cache-disk-max-size", quota)
        ram = int(argument(args, "--cache-ram", 0))
        estimate = dict(plan["estimate"])
        # Retain the qualified context and model placement if reclaimable
        # checkpoint writes have temporarily reduced available RAM.
        shortfall = estimate["host_mib"] + plan["ram_reserve_mib"] + 128 - available_ram()
        reduction = min(max(0, ram - 256), max(0, math.ceil(shortfall / 128) * 128))
        if reduction:
            ram -= reduction
            estimate["host_mib"] -= reduction
            adjusted = change_arg(adjusted, "--cache-ram", ram)
        cache = {"disk_mib": quota, "ram_mib": ram}
        # Native RAM-to-disk eviction skips states larger than its RAM budget.
        # A separate single-slot snapshot protects those long, idle contexts
        # during a graceful supervisor restart. Leave room for the full state.
        if "--slot-save-path" in help_text and free_mib >= plan["estimate"]["host_mib"] + 4096:
            slot = cache_root / "restart"
            slot.mkdir(exist_ok=True, mode=0o700)
            slot.chmod(0o700)
            for stale in slot.glob("pending-*.bin"):
                stale.unlink(missing_ok=True)
            adjusted = change_arg(adjusted, "--slot-save-path", str(slot) + "/")
            cache.update(slot_dir=str(slot), slot_max_mib=quota)
        return dict(plan, argv=adjusted, estimate=estimate, prompt_cache=cache)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Persistent prompt cache unavailable: {exc}", flush=True)
        return plan


def restart_checkpoint_key(args, context):
    """Only restore a state created by the same engine, weights and context layout."""
    ignored = {"--cache-disk", "--cache-disk-max-size", "--cache-disk-min-tokens",
               "--cache-ram", "--slot-save-path", "--port", "--host"}
    kept = []
    skip = False
    for arg in args:
        if skip:
            skip = False
        elif arg in ignored:
            skip = True
        else:
            kept.append(arg)
    paths = [args[0], argument(args, "-m", None),
             argument(args, "--mmproj", argument(args, "-mm", None)),
             argument(args, "-md", argument(args, "--spec-draft-model", None))]
    assets = []
    for raw in paths:
        if raw:
            path = Path(raw).resolve()
            stat = path.stat()
            assets.append((str(path), stat.st_size, stat.st_mtime_ns, stat.st_ino))
    return hashlib.sha256(json.dumps([kept, context, assets]).encode()).hexdigest()


def save_restart_checkpoint(port, plan, context):
    cache = plan.get("prompt_cache", {})
    if not cache.get("slot_dir"):
        return
    folder = Path(cache["slot_dir"])
    pending = folder / f"pending-{os.getpid()}.bin"
    try:
        slots = request(port, "/slots", timeout=3)
        if not isinstance(slots, list) or len(slots) != 1 or slots[0].get("is_processing"):
            return
        if shutil.disk_usage(folder).free // MIB < plan["estimate"]["host_mib"] + 4096:
            return
        result = request(port, f"/slots/{slots[0]['id']}?action=save",
                         {"filename": pending.name}, timeout=90)
        size = pending.stat().st_size
        tokens = int(result.get("n_saved", 0))
        if tokens < 1024 or not 0 < size <= cache["slot_max_mib"] * MIB:
            print(f"Restart checkpoint skipped: {tokens} tokens, {size // MIB} MiB", flush=True)
            return
        key = restart_checkpoint_key(plan["argv"], context)
        os.replace(pending, folder / "slot.bin")
        atomic_json(folder / "slot.json", {"key": key, "size": size, "tokens": tokens})
        print(f"Saved restart checkpoint: {tokens:,} tokens, {size / MIB:.1f} MiB", flush=True)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"Restart checkpoint save unavailable: {exc}", flush=True)
    finally:
        try:
            pending.unlink(missing_ok=True)
        except OSError:
            pass


def restore_restart_checkpoint(port, plan, context):
    cache = plan.get("prompt_cache", {})
    if not cache.get("slot_dir"):
        return 0
    folder = Path(cache["slot_dir"])
    try:
        meta = read_json(folder / "slot.json", {}) or {}
        path = folder / "slot.bin"
        if not isinstance(meta, dict) or not path.is_file() or meta.get("key") != restart_checkpoint_key(plan["argv"], context):
            return 0
        if path.stat().st_size != meta.get("size"):
            return 0
        # Restoring hybrid checkpoints can require temporary host buffers.
        if available_ram() < plan["ram_reserve_mib"] + math.ceil(meta["size"] / MIB):
            return 0
        slots = request(port, "/slots", timeout=3)
        if not isinstance(slots, list) or len(slots) != 1 or slots[0].get("is_processing"):
            return 0
        result = request(port, f"/slots/{slots[0]['id']}?action=restore",
                         {"filename": path.name}, timeout=90)
        tokens = int(result.get("n_restored", 0))
        if tokens:
            print(f"Restored restart checkpoint: {tokens:,} tokens", flush=True)
        return tokens
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"Restart checkpoint restore unavailable: {exc}", flush=True)
        return 0


def plan_fits_now(plan, binary):
    if available_ram() < plan["estimate"]["host_mib"] + plan["ram_reserve_mib"]:
        return False
    if plan["devices"]:
        live = device_memory(binary)
        return all(
            name in live and live[name]["available_mib"] >= used + plan["vram_reserve_mib"][name]
            for name, used in plan["estimate"]["gpu_mib"].items()
        )
    return True


def wait_for_plan_memory(plan, binary, seconds=15):
    deadline = time.monotonic() + seconds
    while not plan_fits_now(plan, binary):
        if time.monotonic() >= deadline:
            return False
        time.sleep(1)
    return True


def completion(port, prompt, n, cache_prompt=False):
    result = request(port, "/completion", {
        "prompt": prompt,
        "n_predict": n,
        "temperature": 0,
        "seed": 42,
        "cache_prompt": cache_prompt,
        "ignore_eos": True,
        "stream": False
    })

    if "error" in result:
        raise RuntimeError(result["error"])

    return result


def start(args, port, context, log=None, ram_floor=768, memory_plan=None):
    free_port(port)
    if memory_plan and not plan_fits_now(memory_plan, args[0]):
        raise RuntimeError("Available memory changed since context planning; retry a smaller context")
    if available_ram() < ram_floor:
        raise RuntimeError(f"Available RAM is below the {ram_floor} MiB reserve")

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

            if available_ram() < ram_floor:
                raise RuntimeError(f"Memory pressure: below {ram_floor} MiB RAM reserve")

            try:
                health = request(
                    port, "/health", timeout=1
                )

                if health.get("status") == "ok":
                    break

            except Exception:
                pass

            time.sleep(.5)

        else:
            raise RuntimeError("Server startup timed out")

        # Verify actual inference and obtain the context exposed to API clients.
        result = completion(port, "2 + 2 =", 4)
        props = request(port, "/props", timeout=5)
        p.vision_enabled = props.get("modalities", {}).get("vision") is True
        if argument(cmd, "--mmproj", argument(cmd, "-mm", None)) and not p.vision_enabled:
            raise RuntimeError("The configured vision projector did not enable image input")
        actual = props.get("default_generation_settings", {}).get("n_ctx")
        if not isinstance(actual, int) or actual <= 0:
            actual = result.get("generation_settings", {}).get("n_ctx")
        if not isinstance(actual, int) or actual <= 0:
            raise RuntimeError("Server did not report its active context size")
        if actual > context + CONTEXT_STEP - 1:
            raise RuntimeError(f"Server context {actual:,} exceeds the measured plan of {context:,}")
        p.actual_context = actual
        if available_ram() < ram_floor:
            raise RuntimeError(f"Inference exceeds {ram_floor} MiB RAM reserve")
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
    batch=256, ubatch=128, batch_threads=L
):
    meta = dict(
        model=model, label=label, backend=backend,
        threads=threads, spec=spec, ctx=ctx,
        kv=kv, fa=fa, lazy=lazy,
        batch=batch, ubatch=ubatch, batch_threads=batch_threads
    )

    binary = CPU_BIN if backend == "cpu" else GPU_BIN

    args = [
        str(binary),
        "-m", model,
        "--alias", "qwen4",
        "-c", str(ctx),
        "-np", "1",
        "-t", str(threads),
        "-tb", str(batch_threads),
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
        "--cache-prompt",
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
                "--cpu-mask-batch", PMASK if batch_threads == P else LMASK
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
        plan = context_plan(record, record["context"], RAM_RESERVE, VRAM_RESERVE)
        with path.open("w") as log:
            p = start(plan["argv"], port, plan["context"], log,
                      ram_floor=plan["ram_reserve_mib"], memory_plan=plan)

            # Representative cold prompt and two successive turns with a
            # substantial shared prefix and newly appended tool output.
            listing = "\n".join(
                f"record_{i:02d}: path=src/module_{i:02d}.py, status=modified, "
                f"lines={12 + i}, warnings={i % 3}"
                for i in range(32)
            )
            bulk = ("Review the following repository inventory and propose "
                    "an implementation plan for validating its records.\n" + listing)
            prompts = [
                ("Explain the architecture of a distributed "
                 "append-only storage engine in detail.", False),
                (bulk, True),
                (bulk + "\nThe next tool returned three failed checks: "
                 "missing fields, duplicate identifiers, and invalid dates. "
                 "Explain how to investigate and fix each failure.", True),
            ]

            rates = []
            measurements = []

            for prompt, cache in prompts:
                started = time.monotonic()
                result = completion(port, prompt, BENCH, cache_prompt=cache)
                elapsed = time.monotonic() - started
                timing = result["timings"]
                rate = timing["predicted_per_second"]

                if rate <= 0 or timing["predicted_n"] < BENCH - 1:
                    raise RuntimeError("Incomplete generation")

                rates.append(rate)
                measurements.append(dict(timing, wall_seconds=elapsed, cache_prompt=cache))

                print(
                    f"Decode: {rate:.2f} TPS | "
                    f"Prefill: {timing['prompt_per_second']:.2f} TPS | "
                    f"Cached: {timing.get('cache_n', 0)} tokens | "
                    f"Wall: {elapsed:.2f}s"
                )

            r = dict(record)
            r["context"] = p.actual_context
            r["profile"] = dict(record["profile"], ctx=p.actual_context)
            r["argv"] = change_arg(record["argv"], "-c", p.actual_context)
            r["memory_plan"] = plan
            r["benchmark_version"] = 2
            r["decode_tps"] = math.exp(sum(math.log(rate) for rate in rates) / len(rates))
            r["score"] = sum(timing["predicted_n"] for timing in measurements) / sum(
                timing["wall_seconds"] for timing in measurements)
            r["score_kind"] = "end_to_end_generated_tps"
            r["log"] = str(path)
            r["quality"] = quality(port) if check else None
            r["measurements"] = measurements

            RESULTS.append(r)

            with (LOGS / "service-benchmarks.jsonl").open("a") as f:
                f.write(json.dumps(r) + "\n")

            print(f"End-to-end: {r['score']:.2f} generated TPS | Decode: {r['decode_tps']:.2f} TPS")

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

    # Compare performance at a bounded benchmark size. Serving chooses the
    # full memory-fit context separately after selecting a qualified profile.
    benchmark_context = min(CTX or 32768, 32768)
    for context in sorted(
        {benchmark_context, 8192, 4096},
        reverse=True
    ):
        if context > benchmark_context:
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

    # Detached Qwen4 draft heads are qualified separately against an exact
    # non-speculative reference. The base GGUF need not include MTP tensors.
    for spec in ("ngram", "ngram-long"):
        candidates.append(
            trial(vary(hardware, spec=spec))
        )

    tuned = best(candidates)

    for change in (
        {"lazy": "off"},
        {"lazy": "on"},
        {"batch": 512, "ubatch": 256},
        {"batch": 1024, "ubatch": 512},
        {"batch_threads": P}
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
    if os.getenv("TRY_QUANTS", "0") == "1" and \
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
    print(f"Qualified end-to-end TPS: {winner['score']:.2f}")

    return [winner, original, reference]


# ============================================================
# PREPARE SERVICE CONFIGURATION
# ============================================================

def retune_prefill(profiles):
    # Requalify existing weights and engine once with the prefill-aware
    # workloads. Preserve the saved profile flags and change only batching.
    saved = profiles[0]
    if saved.get("benchmark_version") == 2 or os.getenv("RETUNE_PREFILL", "1") != "1":
        return profiles
    print("\nMeasuring prefill and cached-turn throughput on the installed model.")
    context = min(saved["context"], CTX or 32768, 32768)
    original = dict(saved, context=context, argv=change_arg(saved["argv"], "-c", context))
    baseline = trial(original, check=True)
    if not baseline or not preserves(saved.get("quality") or {}, baseline["quality"]):
        print("Baseline could not be requalified; retaining the saved profile.")
        return profiles

    def batch_variant(**changes):
        args = list(original["argv"])
        for name, flag in (("batch", "-b"), ("ubatch", "-ub"), ("batch_threads", "-tb")):
            if name in changes:
                args = change_arg(args, flag, changes[name])
        if "batch_threads" in changes and "--cpu-mask-batch" in args:
            args = change_arg(args, "--cpu-mask-batch", PMASK if changes["batch_threads"] == P else LMASK)
        return dict(original, argv=args, profile=dict(original["profile"], **changes))

    variants = [batch_variant(batch=512, ubatch=256), batch_variant(batch=1024, ubatch=512)]
    if P != L and original["profile"].get("backend") == "cpu":
        threads = L if original["profile"].get("batch_threads", L) == P else P
        variants.append(batch_variant(batch_threads=threads))
    seen = {tuple(original["argv"])}
    candidates = []
    for variant in variants:
        signature = tuple(variant["argv"])
        if signature not in seen:
            seen.add(signature)
            result = trial(variant)
            if result and result["context"] == baseline["context"]:
                candidates.append(result)
    winner = baseline
    for candidate in sorted(candidates, key=lambda r: r["score"], reverse=True):
        if candidate["score"] < baseline["score"] * 1.03:
            break
        checked = trial(candidate, check=True)
        if checked and checked["context"] == baseline["context"] and \
           checked["score"] >= baseline["score"] * 1.03 and \
           preserves(baseline["quality"], checked["quality"]):
            winner = checked
            break
    print(f"Prefill-aware qualification: {baseline['score']:.2f} -> {winner['score']:.2f} generated TPS")
    # Retain the original qualified artifacts as fallbacks without changing
    # the full automatically fitted serving context or the downloaded model.
    updated = [winner] + [r for r in profiles if r["argv"] != winner["argv"]]
    previous = read_json(ROOT / "winner.json", {}) or {}
    atomic_json(ROOT / "winner.json", {**previous, "winner": winner,
                                      "fallback": saved, "reference": previous.get("reference") or saved})
    return updated


def prepare():
    profiles = existing_profiles()

    if profiles:
        print("\nExisting qualified installation found.")
        profiles = retune_prefill(profiles)

        for r in profiles:
            print(
                r["profile"].get("label"),
                r["profile"].get("backend"),
                r.get("score", "unknown"),
                r.get("score_kind", "decode TPS")
            )

    else:
        profiles = fresh_install()

    atomic_json(STATE / "profiles.json", profiles)
    if os.getenv("OPTIMIZE_SPECULATION", "1") == "1":
        prepare_exact_cpu(profiles)

    preferred = int(os.getenv("PORT", "17381"))

    assert 1024 <= preferred <= 65535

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

    # Old benchmark profiles can use an existing backend built without the
    # estimator. Build it during setup so a service restart needs no compiler.
    for binary in dict.fromkeys(record["argv"][0] for record in profiles):
        estimator_binary(binary)
    atomic_json(STATE / "settings.json", {
        "port": port,
        "context": CTX if CTX is not None else "auto",
        "ram_reserve_mib": RAM_RESERVE,
        "vram_reserve_mib": VRAM_RESERVE,
        "optimize_speculation": os.getenv("OPTIMIZE_SPECULATION", "1") == "1"
    })

    print(f"Persistent API port: {port}, context cap: {CTX if CTX is not None else 'auto'}")


# ============================================================
# SPECULATIVE DECODING QUALIFICATION
# ============================================================

SPECULATION_VERSION = 5
TARGET_DECODE_TPS = 30.0
SPECULATION_STATUS = STATE / "speculation-qualification.json"
DRAFTERS = {
    "dflash2-q4": ("unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
                   "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf", 240357440,
                   "6105d5449d575c797247cd624b72fe8c36f5507d371285ce1036a902edb8b4ca"),
    "mtp-q4": ("ggml-org/Qwen4-35B-A3B-GGUF", "3491e7cd686ae33d406931faf76db98fc6cb9c06",
               "mtp-Qwen4-35B-A3B-Q4_0.gguf", 1087188640,
               "a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57"),
}


def verified_q8_mtp_draft(args, draft):
    if ("draft-mtp" not in argument(args, "--spec-type", "none")
            or argument(args, "--spec-draft-type-k", "") != "q8_0"
            or argument(args, "--spec-draft-type-v", "") != "q8_0"
            or int(argument(args, "-np", 1)) != 1
            or int(argument(args, "-b", 1024)) > 1024
            or int(argument(args, "-ub", 512)) > 512
            or int(argument(args, "--spec-draft-n-max", 6)) > 6
            or int(argument(args, "--spec-ngram-mod-n-max", 63)) > 63):
        return False
    _, _, _, size, digest = DRAFTERS["mtp-q4"]
    path = Path(draft)
    return path.stat().st_size == size and sha256_file(path) == digest

SPECULATION_PROMPTS = (
    ("prose", "Explain how a distributed append-only event log handles a failed node and a network partition. Include a concrete example.\n"),
    ("code", "Write a Python function that reads an iterable of JSON strings, validates required keys id and status, collects the invalid records with line numbers, and returns the valid records. Include type annotations and a short example.\n```python\n"),
    ("reasoning", "A small repair shop has two technicians and three jobs. A takes 4 hours, B takes 2 hours, C takes 3 hours and requires A to finish first. Both technicians can work independently. Explain the minimum makespan, then extend the reasoning to a 1-hour interruption in technician availability.\n"),
    ("editing", "Add error handling to the following code without changing its return format. Return the complete function.\n```python\nimport json\n\ndef read_records(lines):\n    records = []\n    for line in lines:\n        record = json.loads(line)\n        if record.get('status') == 'active':\n            records.append(record)\n    return records\n```\n"),
)
SPECULATION_HELD = (
    ("editing", "Refactor this function to process input incrementally, preserve record order and surface malformed input. Explain the tradeoffs.\n```python\ndef read_rows(path):\n    with open(path) as f:\n        return [line.strip().split(',') for line in f]\n```\n"),
    ("planning", "Explain how to investigate a service that intermittently times out after a deployment. Provide an ordered diagnostic plan and describe what evidence would rule each cause in or out.\n"),
)


def prepare_qwen4_dflash(source, pinned_digest):
    """Repair the missing feature tap in a pinned RadixArk-family draft conversion."""
    source = Path(source)
    layout = gguf_context_limit(source, layout=True)
    if layout["architecture"] != "dflash":
        raise ValueError("Expected a DFlash draft GGUF")
    if layout["feature_tap"] is not None:
        return str(source)
    destination = source.with_name(source.stem + "-attn.gguf")
    receipt = destination.with_suffix(".json")
    existing = read_json(receipt, {}) or {}
    if destination.is_file() and existing.get("source_sha256") == pinned_digest and \
            existing.get("sha256") == sha256_file(destination):
        return str(destination)
    # The draft was trained using the target's mixed attention input, as
    # documented by llama.cpp PR 33695. Preserve every tensor offset relative
    # to its data section and copy all original tensor bytes verbatim.
    key = b"dflash.target_feature_tap"
    value = b"attn_input"
    entry = struct.pack("<Q", len(key)) + key + struct.pack("<IQ", 8, len(value)) + value
    temporary = destination.with_suffix(".part")
    with source.open("rb") as original, temporary.open("wb") as output:
        header = original.read(24)
        output.write(header[:16] + struct.pack("<Q", layout["metadata_count"] + 1))
        output.write(original.read(layout["metadata_end"] - 24))
        output.write(entry)
        output.write(original.read(layout["descriptor_end"] - layout["metadata_end"]))
        padding = -output.tell() % layout["alignment"]
        output.write(bytes(padding))
        original.seek(layout["data_offset"])
        shutil.copyfileobj(original, output, 8 * MIB)
    if gguf_context_limit(temporary, layout=True)["feature_tap"] != "attn_input":
        raise RuntimeError("Could not verify DFlash draft metadata")
    temporary.replace(destination)
    atomic_json(receipt, {"source_sha256": pinned_digest, "sha256": sha256_file(destination),
                          "feature_tap": "attn_input"})
    return str(destination)


def speculation_profile(record, kind, tokens=0, draft=None):
    # Keep the qualified engine, target weights, target KV precision, compute
    # geometry and other flags. Only the proposal mechanism changes.
    removed = {"-md", "--model-draft"}
    switches = {"--spec-draft-cpu-moe", "--spec-draft-backend-sampling",
                "--no-spec-draft-backend-sampling", "--spec-default", "--spec-mtp"}
    args = []
    source = iter(record["argv"])
    for arg in source:
        if arg in switches:
            continue
        if arg.startswith("--spec-") or arg in removed:
            next(source, None)
        else:
            args.append(arg)
    profile = dict(record["profile"], spec=kind)
    profile.pop("draft_path", None)
    profile.pop("draft_tokens", None)
    if kind == "ngram-short":
        args += ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-match", "12",
                 "--spec-ngram-mod-n-min", "1", "--spec-ngram-mod-n-max", str(tokens)]
    elif kind == "ngram-multi":
        args += ["--spec-type", "ngram-map-k4v", "--spec-ngram-map-k4v-size-n", "8",
                 "--spec-ngram-map-k4v-size-m", str(tokens), "--spec-ngram-map-k4v-min-hits", "2"]
    elif draft:
        mode = "draft-dflash2" if kind.startswith("dflash2") else "draft-mtp"
        args += ["--spec-type", mode, "-md", draft, "--spec-draft-ngl", "0",
                 "--spec-draft-n-max", str(tokens), "--spec-draft-sampling", "greedy"]
        profile.update(draft_path=draft, draft_tokens=tokens)
    else:
        args += ["--spec-type", "none"]
    return dict(record, argv=args, profile=profile)


def exact_hybrid_profile(record, executable, draft, tokens=6):
    plain = speculation_profile(record, "none")
    args = plain["argv"][:-2]
    args[0] = executable
    args += ["--spec-type", "ngram-mod,draft-mtp", "-md", draft,
             "--spec-draft-ngl", "0", "--spec-draft-n-max", str(tokens), "--spec-draft-p-min", "0.6",
             "--spec-draft-override-tensor", "output\\.weight=CPU",
             "--spec-ngram-mod-n-match", "12", "--spec-ngram-mod-n-min", "1",
             "--spec-ngram-mod-n-max", "63", "--spec-draft-type-k", "q8_0", "--spec-draft-type-v", "q8_0"]
    profile = dict(plain["profile"], spec="exact-hybrid", exact_cpu_backend=True,
                   draft_path=draft, draft_tokens=tokens)
    return dict(plain, argv=args, profile=profile)


def exact_suffix_profile(record, executable):
    candidate = speculation_profile(record, "ngram-short", 63)
    candidate["argv"][0] = executable
    candidate["profile"].update(spec="exact-suffix", exact_cpu_backend=True)
    return candidate


def speculation_fingerprint(record):
    files = [Path(record["argv"][0]), Path(argument(record["argv"], "-m", ""))]
    identity = [(str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in files]
    return hashlib.sha256(json.dumps([SPECULATION_VERSION, record["argv"], identity]).encode()).hexdigest()


def speculation_trial(record, prompts, reference=None, check=False, context_limit=32768, check_sampled=False):
    process = None
    port = free_port()
    log_path = LOGS / f"speculation-{time.time_ns()}.log"
    receipt = {"profile": record["profile"], "argv": record["argv"], "log": str(log_path),
               "measurements": [], "sampled_measurements": [], "status": "failed"}
    try:
        settings = read_json(STATE / "settings.json", {}) or {}
        plan = context_plan(record, context_limit, settings.get("ram_reserve_mib", RAM_RESERVE),
                            settings.get("vram_reserve_mib", VRAM_RESERVE))
        with log_path.open("w") as log:
            process = start(plan["argv"], port, plan["context"], log,
                            ram_floor=plan["ram_reserve_mib"], memory_plan=plan)
            receipt["context"] = process.actual_context
            for name, prompt in prompts:
                started = time.monotonic()
                result = request(port, "/completion", {"prompt": prompt, "n_predict": 64,
                    "temperature": 0, "top_k": 1, "seed": 42, "ignore_eos": True,
                    "cache_prompt": False, "return_tokens": True}, timeout=180)
                elapsed = time.monotonic() - started
                timing, tokens = result["timings"], result["tokens"]
                if timing["predicted_n"] < 63 or len(tokens) != timing["predicted_n"]:
                    raise RuntimeError("Incomplete token-by-token qualification")
                exact = reference is None or tokens == reference[name]
                receipt["measurements"].append(dict(timing, name=name, wall_seconds=elapsed,
                                                    tokens=tokens, exact_match=exact))
            measurements = receipt["measurements"]
            generated = sum(m["predicted_n"] for m in measurements)
            receipt.update(status="done", decode_tps=generated / (sum(m["predicted_ms"] for m in measurements) / 1000),
                           wall_tps=generated / sum(m["wall_seconds"] for m in measurements),
                           exact_match=all(m["exact_match"] for m in measurements),
                           accepted=sum(m.get("draft_n_accepted", 0) for m in measurements),
                           quality=quality(port) if check else None)
            if check_sampled:
                # Use the server's normal sampling policy, with a fixed seed
                # for comparison. Measure a new request and its cached turn.
                for name, prompt in prompts:
                    turn_prompt = prompt
                    for turn in range(2):
                        case_name = f"{name}-sampled-{turn}"
                        started = time.monotonic()
                        result = request(port, "/completion", {"prompt": turn_prompt, "n_predict": 64,
                            "seed": 42, "ignore_eos": True, "cache_prompt": turn > 0,
                            "return_tokens": True}, timeout=180)
                        elapsed = time.monotonic() - started
                        timing, tokens = result["timings"], result["tokens"]
                        if timing["predicted_n"] < 63 or len(tokens) != timing["predicted_n"]:
                            raise RuntimeError("Incomplete normal-sampling qualification")
                        exact = reference is None or tokens == reference[case_name]
                        receipt["sampled_measurements"].append(dict(timing, name=case_name,
                            wall_seconds=elapsed, tokens=tokens, exact_match=exact))
                        turn_prompt += result["content"] + "\n\nProvide a concrete verification step.\n"
                sampled = receipt["sampled_measurements"]
                generated = sum(m["predicted_n"] for m in sampled)
                receipt.update(sampled_decode_tps=generated / (sum(m["predicted_ms"] for m in sampled) / 1000),
                               sampled_wall_tps=generated / sum(m["wall_seconds"] for m in sampled),
                               sampled_exact_match=all(m["exact_match"] for m in sampled))
    except Exception as exc:
        receipt["status"] = "failed"
        receipt["error"] = str(exc)
    finally:
        stop_process(process)
        with (LOGS / "speculation-benchmarks.jsonl").open("a") as file:
            file.write(json.dumps(receipt) + "\n")
        print(json.dumps({k: v for k, v in receipt.items()
                          if k not in ("argv", "measurements", "sampled_measurements")}), flush=True)
    return receipt


def speculation_wins(candidate, current):
    greedy_wins = (candidate.get("status") == "done" and candidate.get("exact_match")
            and candidate["context"] == current["context"]
            and candidate["decode_tps"] >= current["decode_tps"] * 1.03
            and candidate["wall_tps"] >= current["wall_tps"] * 0.97)
    if "sampled_decode_tps" in candidate or "sampled_decode_tps" in current:
        return (greedy_wins and candidate.get("sampled_exact_match")
                and "sampled_decode_tps" in current
                and candidate.get("sampled_decode_tps", 0) >= current["sampled_decode_tps"] * 1.03
                and candidate.get("sampled_wall_tps", 0) >= current["sampled_wall_tps"] * 0.97)
    return greedy_wins


def qualify_speculation():
    profiles = read_json(STATE / "profiles.json")
    saved = profiles[0]
    key = speculation_fingerprint(saved)
    status = {"version": SPECULATION_VERSION, "profile_key": key, "target_decode_tps": TARGET_DECODE_TPS,
              "phase": "running", "profile_first": True, "trials": []}
    atomic_json(SPECULATION_STATUS, status)
    settings = read_json(STATE / "settings.json")
    requested = settings.get("context", "auto")
    screen_context = min(32768, int(saved.get("context", 32768)))
    if str(requested).lower() != "auto":
        screen_context = min(screen_context, int(requested))

    def measure(record, prompts, reference=None, check=False, context_limit=screen_context, check_sampled=False):
        result = speculation_trial(record, prompts, reference, check, context_limit, check_sampled)
        status["trials"].append({k: v for k, v in result.items()
                                 if k not in ("argv", "measurements", "sampled_measurements")})
        atomic_json(SPECULATION_STATUS, status)
        return result

    def tokens(result):
        return {m["name"]: m["tokens"] for m in result["measurements"] + result["sampled_measurements"]}

    stock = next((record for record in profiles if not record["profile"].get("exact_cpu_backend")
                  and record["profile"].get("backend") == saved["profile"].get("backend")
                  and argument(record["argv"], "-m", None) == argument(saved["argv"], "-m", None)), saved)
    plain = speculation_profile(stock, "none")
    reference = measure(plain, SPECULATION_PROMPTS)
    if reference["status"] != "done":
        raise RuntimeError("Could not establish a non-speculative reference")
    oracle = tokens(reference)
    current = reference if list(saved["argv"]) == plain["argv"] else measure(saved, SPECULATION_PROMPTS, oracle)
    if current["status"] != "done":
        raise RuntimeError("Could not measure the installed profile")

    settings = read_json(STATE / "settings.json")
    requested = settings.get("context", "auto")
    ram = settings.get("ram_reserve_mib", "auto")
    vram = settings.get("vram_reserve_mib", "auto")
    serving_context = context_plan(saved, requested, ram, vram)["context"]

    # Qualify the existing speculative profile under the same policy as new
    # candidates. Previously installed greedy-only profiles may fail the
    # normal-sampling or cached-turn checks even when no new candidate wins.
    held_reference = measure(plain, SPECULATION_HELD, context_limit=serving_context, check_sampled=True)
    if held_reference["status"] != "done" or held_reference["context"] != serving_context:
        raise RuntimeError("Could not establish the full-context non-speculative reference")
    held_current = held_reference if saved["argv"] == plain["argv"] else measure(
        saved, SPECULATION_HELD, tokens(held_reference), context_limit=serving_context, check_sampled=True)

    def persist(record, held, checked_quality=None):
        qualified = dict(record, speculation_decode_tps=held["decode_tps"],
                         speculation_wall_tps=held["wall_tps"],
                         speculation_sampled_decode_tps=held["sampled_decode_tps"],
                         speculation_sampled_wall_tps=held["sampled_wall_tps"],
                         speculation_qualified_context=held["context"],
                         speculation_qualification=SPECULATION_VERSION, speculation_log=held["log"])
        if checked_quality is not None:
            qualified["quality"] = checked_quality
        if record["profile"].get("exact_cpu_backend"):
            qualified["minimum_context"] = held["context"]
        updated = [qualified] + [r for r in profiles if r["argv"] != qualified["argv"]]
        previous = read_json(ROOT / "winner.json", {}) or {}
        atomic_json(ROOT / "winner.json", {**previous, "winner": qualified, "fallback": saved})
        atomic_json(STATE / "profiles.json", updated)
        return qualified

    winner, winner_result, held_winner = saved, current, held_current
    if (held_current["status"] != "done" or held_current.get("context") != serving_context
            or not held_current.get("exact_match") or not held_current.get("sampled_exact_match")
            or held_current.get("sampled_decode_tps", 0) < held_reference["sampled_decode_tps"] * 0.97
            or held_current.get("sampled_wall_tps", 0) < held_reference["sampled_wall_tps"] * 0.97):
        status["trials"].append({"profile": saved["profile"], "status": "rejected",
                                 "error": "Installed profile failed full-context token parity, normal-sampling performance or readiness"})
        winner, winner_result, held_winner = plain, reference, held_reference
    winner = persist(winner, held_winner)
    status.update(full_context_verified=True, qualified_context=held_winner["context"],
                  qualified_sampled_decode_tps=held_winner["sampled_decode_tps"],
                  selected_profile=winner["profile"])
    atomic_json(SPECULATION_STATUS, status)

    # Screen the optimized native engine first. The target and ordinary
    # sampler remain authoritative, including for normal-sampling followups.
    executable = exact_cpu_executable()
    if executable and not winner["profile"].get("exact_cpu_backend"):
        try:
            repo, revision, filename, size, digest = DRAFTERS["mtp-q4"]
            draft = download(repo, filename, size / 1e9, revision=revision,
                             pinned_size=size, pinned_sha256=digest)
            candidate = exact_hybrid_profile(plain, executable, draft)
            if context_plan(candidate, requested, ram, vram)["context"] < serving_context:
                raise RuntimeError("Exact CPU candidate would reduce the fitted serving context")
            measured = measure(candidate, SPECULATION_PROMPTS, oracle, check=True)
            if (measured.get("accepted") and speculation_wins(measured, winner_result)
                    and preserves(saved.get("quality") or {}, measured.get("quality") or {})):
                held = measure(candidate, SPECULATION_HELD, tokens(held_reference),
                               context_limit=serving_context, check_sampled=True)
                if speculation_wins(held, held_winner):
                    winner_result, held_winner = measured, held
                    winner = persist(candidate, held, measured.get("quality"))
                    status.update(full_context_verified=True, qualified_context=held["context"],
                                  qualified_sampled_decode_tps=held["sampled_decode_tps"],
                                  selected_profile=winner["profile"])
                    atomic_json(SPECULATION_STATUS, status)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            status["trials"].append({"profile": "exact-hybrid", "status": "rejected", "error": str(exc)})
            atomic_json(SPECULATION_STATUS, status)

    candidates = [(plain, reference)]
    # Short model-free drafts reduce the expert-union cost identified in
    # Cascade. The external heads keep all final tokens target-verified.
    variants = [speculation_profile(stock, "ngram-short", 4),
                speculation_profile(stock, "ngram-multi", 4)]
    if executable:
        variants.insert(0, exact_suffix_profile(stock, executable))
    for name, lengths in (("mtp-q4", (1, 2)), ("dflash2-q4", (2, 4))):
        repo, revision, filename, size, digest = DRAFTERS[name]
        try:
            draft = download(repo, filename, size / 1e9, revision=revision,
                             pinned_size=size, pinned_sha256=digest)
            if name.startswith("dflash2"):
                draft = prepare_qwen4_dflash(draft, digest)
            elif executable:
                variants.insert(0, exact_hybrid_profile(stock, executable, draft, tokens=3))
            variants.extend(speculation_profile(stock, name, n, draft) for n in lengths)
        except Exception as exc:
            status["trials"].append({"profile": name, "status": "unavailable", "error": str(exc)})
            atomic_json(SPECULATION_STATUS, status)

    for variant in variants:
        measured = measure(variant, SPECULATION_PROMPTS, oracle)
        if not measured.get("accepted"):
            continue
        candidates.append((variant, measured))

    repeated_current = None
    for candidate, result in sorted(candidates, key=lambda r: r[1].get("decode_tps", 0), reverse=True):
        if candidate["argv"] == winner["argv"] or not speculation_wins(result, winner_result):
            continue
        try:
            if context_plan(candidate, requested, ram, vram)["context"] < serving_context:
                status["trials"].append({"profile": candidate["profile"], "status": "rejected", "error": "Serving context would shrink"})
                continue
        except (OSError, RuntimeError, ValueError) as exc:
            status["trials"].append({"profile": candidate["profile"], "status": "rejected", "error": str(exc)})
            continue
        if repeated_current is None:
            repeated_current = measure(winner, SPECULATION_PROMPTS, oracle, check=True)
        if repeated_current["status"] != "done":
            break
        repeat = measure(candidate, SPECULATION_PROMPTS, oracle, check=True)
        if (candidate["profile"]["spec"] != "none" and not repeat.get("accepted")) or not speculation_wins(repeat, repeated_current) or not preserves(saved.get("quality") or {}, repeat.get("quality") or {}) or \
           not preserves(repeated_current.get("quality") or {}, repeat.get("quality") or {}):
            continue
        held_candidate = measure(candidate, SPECULATION_HELD, tokens(held_reference), context_limit=serving_context, check_sampled=True)
        if not speculation_wins(held_candidate, held_winner):
            continue
        winner_result, held_winner = repeat, held_candidate
        winner = persist(candidate, held_candidate, repeat.get("quality"))
        break

    qualified = held_winner or winner_result
    status.update(phase="complete", profile_key=speculation_fingerprint(winner),
                  installed_decode_tps=current["decode_tps"], qualified_decode_tps=qualified["decode_tps"],
                  qualified_context=qualified["context"], full_context_verified=held_winner is not None,
                  qualified_sampled_decode_tps=qualified.get("sampled_decode_tps"),
                  decode_screen_target_reached=held_winner is not None and min(qualified["decode_tps"], winner_result["decode_tps"], qualified["sampled_decode_tps"]) >= TARGET_DECODE_TPS,
                  selected_profile=winner["profile"])
    atomic_json(SPECULATION_STATUS, status)


def qualified_speculation_context(record, status):
    if record.get("speculation_qualification") != SPECULATION_VERSION or record.get("speculation_sampled_decode_tps") is None:
        return None
    if record.get("speculation_qualified_context"):
        return record["speculation_qualified_context"]
    # Earlier receipts persisted the selected profile before the optional
    # search finished, but kept the full-context evidence in the trial list.
    return max((trial["context"] for trial in status.get("trials", [])
                if trial.get("status") == "done" and trial.get("profile") == record["profile"]
                and trial.get("exact_match") and trial.get("sampled_exact_match") and trial.get("context")),
               default=None)


def maybe_qualify_speculation(profiles, settings):
    record = profiles[0]
    if not settings.get("optimize_speculation", True) or record["profile"]["backend"] != "cpu":
        return
    model = argument(record["argv"], "-m", None)
    if gguf_context_limit(model, return_arch=True)[0] != "qwen4exp":
        return
    key = speculation_fingerprint(record)
    status = read_json(SPECULATION_STATUS, {}) or {}
    if status.get("profile_key") == key:
        if status.get("phase") in ("complete", "partial") and status.get("full_context_verified"):
            return
        if status.get("phase") == "failed":
            verified_context = qualified_speculation_context(record, status)
            if verified_context:
                atomic_json(SPECULATION_STATUS, {**status, "phase": "partial", "full_context_verified": True,
                            "qualified_context": verified_context, "selected_profile": record["profile"]})
                return
            if status.get("profile_first"):
                return
    atomic_json(SPECULATION_STATUS, {"version": SPECULATION_VERSION, "profile_key": key,
                                     "phase": "running", "profile_first": True, "target_decode_tps": TARGET_DECODE_TPS})
    # One bounded qualification per installed profile. The original model
    # and saved profiles survive timeouts or failed experiments. Run the
    # child and its inference workers in a separate process group.
    process = subprocess.Popen([sys.executable, str(RUNTIME_PATH), "speculation-qualify"], start_new_session=True)
    try:
        process.wait(timeout=720)
        if process.returncode:
            raise RuntimeError(f"Qualification exited with status {process.returncode}")
    except (subprocess.TimeoutExpired, RuntimeError) as exc:
        failure = str(exc)
    else:
        failure = None
    finally:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=15)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    if failure:
        status = read_json(SPECULATION_STATUS, {}) or {}
        selected = read_json(STATE / "profiles.json", profiles)[0]
        verified_context = qualified_speculation_context(selected, status)
        status.update(phase="partial" if verified_context else "failed", profile_key=speculation_fingerprint(selected), error=failure)
        if verified_context:
            status.update(full_context_verified=True, qualified_context=verified_context, selected_profile=selected["profile"])
        atomic_json(SPECULATION_STATUS, status)
        print(f"Speculation qualification deferred: {failure}", flush=True)


# ============================================================
# SYSTEMD SERVICE RUNTIME
# ============================================================

def serve():
    settings = read_json(STATE / "settings.json")
    profiles = read_json(STATE / "profiles.json")

    port = settings["port"]
    requested = settings.get("context", "auto")
    ram_setting = settings.get("ram_reserve_mib", "auto")
    vram_setting = settings.get("vram_reserve_mib", "auto")

    # A different supervisor may already own the configured listener. Check
    # before deleting its active record or doing memory-intensive qualification.
    free_port(port)
    active = STATE / "active.json"
    active.unlink(missing_ok=True)

    def interrupted(signum, frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)

    try:
        maybe_qualify_speculation(profiles, settings)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Speculation qualification unavailable: {exc}", flush=True)
    profiles = read_json(STATE / "profiles.json")
    tried = set()

    for record in profiles:
        try:
            record = vision_profile(record)
            plan = context_plan_for_start(record, requested, ram_setting, vram_setting)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            print(f"Context planning failed for {record['profile'].get('backend')}: {exc}", flush=True)
            continue
        chosen = plan["context"]
        qualified_minimum = record.get("minimum_context", 0)
        if requested not in (None, "auto"):
            qualified_minimum = min(qualified_minimum, int(requested))
        minimum = max(min(4096, chosen), qualified_minimum)
        if chosen < minimum and int(argument(record["argv"], "--cache-ram", 0)) > 256:
            try:
                if "--cache-disk" in capture([record["argv"][0], "--help"]):
                    smaller = dict(record, argv=change_arg(record["argv"], "--cache-ram", 256))
                    replanned = context_plan_for_start(smaller, requested, ram_setting, vram_setting)
                    if replanned["context"] >= minimum:
                        record, plan, chosen = smaller, replanned, replanned["context"]
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
                pass
        if chosen < minimum:
            print(f"Profile cannot retain its qualified {minimum:,}-token context; trying fallback", flush=True)
            continue
        contexts = list(dict.fromkeys([chosen, max(minimum, chosen * 3 // 4 // CONTEXT_STEP * CONTEXT_STEP),
                                      max(minimum, chosen // 2 // CONTEXT_STEP * CONTEXT_STEP),
                                      min(chosen, record.get("context", chosen)), min(chosen, 8192), minimum]))
        contexts = sorted((ctx for ctx in contexts if ctx >= minimum), reverse=True)

        for ctx in contexts:
            p = None
            attempt = None

            signature = (
                tuple(record["argv"]), ctx
            )

            if signature in tried:
                continue

            tried.add(signature)

            try:
                # Recheck memory before each retry: a competing process may
                # have consumed RAM since the previous model was stopped.
                attempt = plan if ctx == chosen else context_plan(record, ctx, ram_setting, vram_setting)
                attempt = persistent_prompt_plan(attempt)
                if not wait_for_plan_memory(attempt, record["argv"][0]):
                    attempt = persistent_prompt_plan(context_plan(record, ctx, ram_setting, vram_setting))
                if attempt["context"] < minimum:
                    raise RuntimeError("Memory recheck cannot retain the qualified context")
                p = start(attempt["argv"], port, attempt["context"],
                          ram_floor=attempt["ram_reserve_mib"], memory_plan=attempt)
                if attempt["devices"] and not shared_gpu_memory():
                    free_devices = device_memory(attempt["argv"][0])
                    for name, used in attempt["estimate"]["gpu_mib"].items():
                        if used and (name not in free_devices or
                                     free_devices[name]["available_mib"] < attempt["vram_reserve_mib"][name]):
                            raise RuntimeError(f"Device {name} is below its VRAM reserve")

                actual = p.actual_context
                if actual < minimum:
                    raise RuntimeError("Inference did not retain the profile's qualified context")
                restored = restore_restart_checkpoint(port, attempt, actual)
                atomic_json(active, {
                    "port": port,
                    "context": actual,
                    "vision": p.vision_enabled,
                    "profile": dict(record["profile"], ctx=actual),
                    "benchmark_tps": record.get("decode_tps", record.get("score")),
                    "benchmark_end_to_end_tps": record.get("score") if record.get("benchmark_version") == 2 else None,
                    "speculation_decode_tps": record.get("speculation_decode_tps"),
                    "speculation_wall_tps": record.get("speculation_wall_tps"),
                    "speculation_sampled_decode_tps": record.get("speculation_sampled_decode_tps"),
                    "speculation_sampled_wall_tps": record.get("speculation_sampled_wall_tps"),
                    "runtime_release": RUNTIME_RELEASE,
                    "runtime_digest": RUNTIME_DIGEST,
                    "context_plan": {key: value for key, value in attempt.items() if key != "argv"},
                    "prompt_cache": {**attempt.get("prompt_cache", {}), "restored_tokens": restored},
                    "available_ram_mib": available_ram()
                })

                print(
                    f"READY http://127.0.0.1:{port}/v1 "
                    f"context={actual}",
                    flush=True
                )

                low = 0

                while p.poll() is None:
                    low = (
                        low + 1
                        if available_ram() < attempt["ram_reserve_mib"]
                        else 0
                    )

                    if low >= 3:
                        raise RuntimeError(
                            "Sustained RAM pressure below the configured reserve"
                        )

                    time.sleep(2)

                raise RuntimeError(
                    f"Inference process exited with status {p.returncode}; trying a smaller context"
                )

            except KeyboardInterrupt:
                if p is not None and p.poll() is None and attempt is not None:
                    save_restart_checkpoint(port, attempt, p.actual_context)
                return

            except Exception as exc:
                print(f"Service fallback: {exc}")

            finally:
                active.unlink(missing_ok=True)
                stop_process(p, timeout=60 if attempt and attempt.get("prompt_cache") else 15)

    raise SystemExit(1)


def ready_runtime(port):
    active = read_json(STATE / "active.json")
    if not isinstance(active, dict) or active.get("port") != port or not active.get("context"):
        return None
    try:
        health = request(port, "/health", timeout=2)
        if isinstance(health, dict) and health.get("status") == "ok":
            return active
    except (OSError, ValueError):
        return None
    return None


def wait_ready(timeout=900):
    settings = read_json(STATE / "settings.json")
    port = settings["port"]
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        active = ready_runtime(port)
        if active:
            return active

        time.sleep(2)

    raise RuntimeError(
        "Server not ready. Inspect qwen4ctl logs."
    )


# Compare live prefill counters across an interval without changing or
# interrupting the active generation. The server counts processed prompt
# tokens here, while client usage reports the full prompt and cached prefix.
PREFILL_COUNTERS = ("prompt_tokens_total", "prompt_seconds_total",
                    "tokens_predicted_total", "tokens_predicted_seconds_total")


def prefill_counters(port):
    with OPENER.open(f"http://127.0.0.1:{port}/metrics", timeout=5) as response:
        text = response.read(1024 * 1024).decode()
    counters = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("llamacpp:"):
            key = parts[0][len("llamacpp:"):]
            if key in (*PREFILL_COUNTERS, "requests_processing", "requests_deferred", "n_tokens_max"):
                counters[key] = float(parts[1])
    if not all(key in counters for key in PREFILL_COUNTERS):
        raise RuntimeError("The server did not expose the expected prefill counters")
    return counters


def prefill_delta(before, after):
    result = {key: after[key] - before[key] for key in PREFILL_COUNTERS}
    if any(value < 0 for value in result.values()):
        raise RuntimeError("Server counters reset during the measurement; retry after it is ready")
    seconds = result["prompt_seconds_total"]
    return {"processed_prompt_tokens": int(result["prompt_tokens_total"]),
            "prefill_seconds": round(seconds, 3),
            "prefill_tokens_per_second": round(result["prompt_tokens_total"] / seconds, 2) if seconds else None,
            "generated_tokens": int(result["tokens_predicted_total"]),
            "decode_seconds": round(result["tokens_predicted_seconds_total"], 3),
            "context_high_water": int(after.get("n_tokens_max", 0)),
            "requests_processing": int(after.get("requests_processing", 0)),
            "requests_deferred": int(after.get("requests_deferred", 0))}


def report_prefill(seconds):
    if not math.isfinite(seconds) or not 0.5 <= seconds <= 300:
        raise ValueError("Sample interval must be 0.5–300 seconds")
    port = read_json(STATE / "settings.json")["port"]
    before = prefill_counters(port)
    time.sleep(seconds)
    result = prefill_delta(before, prefill_counters(port))
    print(json.dumps({"sample_seconds": seconds, **result}, indent=2))


# ============================================================
# OPENCODE CLIENT LAUNCHER
# ============================================================

def client_runtime():
    port = read_json(STATE / "settings.json")["port"]
    active = ready_runtime(port)
    if active:
        return active

    status = subprocess.run(
        ["systemctl", "is-active", "--quiet", SERVICE]
    )

    if status.returncode != 0:
        run(["sudo", "systemctl", "start", SERVICE])

    return wait_ready()


def client_output_budget(context):
    return min(32768, context // 4)


def client_executable(name):
    installed = HOME / ".local/bin" / name
    if installed.is_file() and os.access(installed, os.X_OK):
        return str(installed)
    return shutil.which(name)


def opencode_help():
    candidates = [HOME / ".local/bin/opencode", STATE / "agent-clients/bin/opencode"]
    candidates.extend(Path(directory) / "opencode" for directory in os.get_exec_path())
    for path in dict.fromkeys(candidates):
        if not path.is_file() or not os.access(path, os.X_OK):
            continue
        try:
            result = subprocess.run([str(path), "--help"], capture_output=True, text=True,
                                    errors="replace", timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            continue
        help_text = result.stdout + result.stderr
        if result.returncode == 0 and help_text.strip():
            return str(path), help_text
    return None


def ensure_opencode():
    ready = opencode_help()
    if ready:
        return ready

    # An npm installation can leave the executable-marked placeholder behind
    # if its native postinstall was disabled or failed. Repair it without
    # restarting the inference server or overwriting another client's binary.
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "opencode-install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ready = opencode_help()
        if ready:
            return ready
        npm = shutil.which("npm")
        if not npm:
            raise RuntimeError("OpenCode could not start and npm is unavailable. Run Hyperdrive setup to restore Node and npm.")

        common = ["--global", "--no-audit", "--no-fund", "--ignore-scripts=false", "--include=optional"]
        local = HOME / ".local"
        commands = []
        if (local / "lib/node_modules/@opencode/cli/package.json").is_file():
            commands.append([npm, "rebuild", *common, "--prefix", str(local), "@opencode/cli"])
        commands.append([npm, "install", *common, "--prefix", str(STATE / "agent-clients"),
                         "@opencode/cli@latest"])

        print("Repairing OpenCode's native executable…", flush=True)
        for command in commands:
            try:
                subprocess.run(command, timeout=600, check=True)
            except (OSError, subprocess.SubprocessError) as error:
                print(f"OpenCode installation attempt failed: {error}", file=sys.stderr)
                continue
            ready = opencode_help()
            if ready:
                return ready
        raise RuntimeError("OpenCode installation did not produce a usable native binary. See the npm installation errors above.")


def client():
    try:
        opencode, help_text = ensure_opencode()
    except RuntimeError as error:
        raise SystemExit(str(error)) from None

    active = client_runtime()

    port = active["port"]
    ctx = active["context"]
    output = client_output_budget(ctx)

    project = (
        sys.argv[2]
        if len(sys.argv) > 2
        else os.getcwd()
    )

    endpoint = f"http://127.0.0.1:{port}/v1"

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
    output = client_output_budget(ctx)
    endpoint = f"http://127.0.0.1:{port}/v1"
    freehand = client_executable("freehand")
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
        "auth": "none", "context_window": ctx, "max_output_tokens": output
    })
    options = config.setdefault("model_options", {})
    if not isinstance(options, dict) or not isinstance(options.setdefault("qwen4", {}), dict):
        raise RuntimeError(f"Invalid Freehand model options: {config_file}")
    options["qwen4"].update(context_window=ctx, max_output_tokens=output)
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

elif mode == "prepare-exact":
    prepare_exact_cpu()

elif mode == "serve":
    serve()

elif mode == "speculation-qualify":
    qualify_speculation()

elif mode == "client":
    client()

elif mode == "repair-opencode":
    try:
        executable, _ = ensure_opencode()
    except RuntimeError as error:
        raise SystemExit(str(error)) from None
    print(f"OpenCode is ready: {executable}")

elif mode == "freehand":
    freehand_client()

elif mode == "ready":
    print(json.dumps(
        wait_ready(int(sys.argv[2]) if len(sys.argv) > 2 else 900),
        indent=2
    ))

elif mode == "prefill":
    report_prefill(float(sys.argv[2]) if len(sys.argv) > 2 else 5.0)

elif mode == "endpoint":
    settings = read_json(STATE / "settings.json")
    print(f"http://127.0.0.1:{settings['port']}")

else:
    raise SystemExit("Unknown command")
PY

cat > "$DEPLOY_DIR/update.py" <<'UPDATER_PY'
#!/usr/bin/env python3
"""Install and update the user-owned Hyperdrive runtime as atomic generations."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request

HOME = Path.home()
STATE = HOME / ".local/share/qwen4-hyperdrive"
RELEASES = STATE / "releases"
CURRENT = STATE / "current"
STATUS = STATE / "update-status.json"
SERVICE = "qwen4-hyperdrive.service"
REPO = "https://github.com/robit-man/qwen4-hyperdrive.git"
RAW = "https://raw.githubusercontent.com/robit-man/qwen4-hyperdrive"
FILES = ("hyperdrive.py", "update.py", "bin/qwen4-code", "bin/qwen4-freehand", "bin/qwen4ctl")
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def save_status(status, **changes):
    status.update(changes, checked_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    temporary = STATUS.with_suffix(".tmp")
    temporary.write_text(json.dumps(status, indent=2) + "\n")
    temporary.replace(STATUS)
    print(json.dumps(status), flush=True)


def symlink(target, path):
    temporary = path.with_name(path.name + ".next")
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(target)
    temporary.replace(path)


def validate(directory):
    for name in FILES:
        path = directory / name
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"Release is missing {name}")
        if path.suffix == ".py":
            compile(path.read_bytes(), str(path), "exec")
        else:
            subprocess.run(["bash", "-n", str(path)], check=True)
        path.chmod(0o700)


def digest(directory):
    hash_ = hashlib.sha256()
    for name in FILES:
        hash_.update(name.encode() + b"\0")
        hash_.update(hashlib.sha256((directory / name).read_bytes()).digest())
    return hash_.hexdigest()


def activate(directory):
    symlink(directory, CURRENT)


def install_local(directory):
    validate(directory)
    release = RELEASES / ("local-" + digest(directory))
    if not release.exists():
        directory.rename(release)
    previous = CURRENT.resolve().name if CURRENT.is_symlink() else None
    activate(release)
    for name in ("hyperdrive.py", "update.py"):
        symlink(CURRENT / name, STATE / name)
    local_bin = HOME / ".local/bin"
    local_bin.mkdir(parents=True, exist_ok=True)
    for name in FILES[2:]:
        symlink(CURRENT / name, local_bin / Path(name).name)
    save_status({}, installed_revision=None, current_release=release.name,
                previous_release=previous, phase="installed locally")


def latest_revision():
    output = subprocess.check_output(
        ["git", "ls-remote", "--exit-code", REPO, "refs/heads/main"],
        text=True, timeout=60, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    ).strip()
    revision, ref = output.split()
    if ref != "refs/heads/main" or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise RuntimeError("Unexpected upstream revision")
    return revision


def stage(revision):
    release = RELEASES / revision
    if not release.is_dir():
        with tempfile.TemporaryDirectory(prefix=".update-", dir=STATE) as temporary:
            temporary = Path(temporary)
            installer = temporary / "setup.sh"
            subprocess.run(["curl", "-fsSL", "--retry", "2", "--connect-timeout", "15",
                            "--max-time", "120", f"{RAW}/{revision}/setup.sh", "-o", str(installer)], check=True)
            candidate = temporary / "release"
            subprocess.run(["bash", str(installer)], check=True, timeout=120,
                           env={**os.environ, "HYPERDRIVE_STAGE_DIR": str(candidate)})
            validate(candidate)
            candidate.rename(release)
    validate(release)
    return release


def service_state():
    result = subprocess.check_output(["systemctl", "show", SERVICE, "--property=ActiveState",
                                      "--property=MainPID"], text=True, timeout=10)
    properties = dict(line.split("=", 1) for line in result.splitlines() if "=" in line)
    return properties["ActiveState"], int(properties["MainPID"])


def server_metrics():
    active = read_json(STATE / "active.json")
    if not active:
        raise RuntimeError("Inference is starting")
    base = f"http://127.0.0.1:{int(active['port'])}"
    with OPENER.open(base + "/health", timeout=5) as response:
        if json.load(response).get("status") != "ok":
            raise RuntimeError("Inference is not ready")
    with OPENER.open(base + "/metrics", timeout=5) as response:
        lines = response.read(1024 * 1024).decode().splitlines()
    keys = ("requests_processing", "requests_deferred", "prompt_tokens_total", "tokens_predicted_total")
    values = {}
    for line in lines:
        fields = line.split()
        if len(fields) >= 2 and fields[0] in {"llamacpp:" + key for key in keys}:
            values[fields[0].split(":", 1)[1]] = float(fields[1])
    if set(values) != set(keys):
        raise RuntimeError("Inference metrics unavailable")
    return values


def idle(pid):
    try:
        first = server_metrics()
        if first["requests_processing"] or first["requests_deferred"]:
            return False
        time.sleep(15)
        return service_state() == ("active", pid) and first == server_metrics()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return False


def request_restart(pid):
    # The inference unit restarts cleanly on exit. Only signal the managed
    # supervisor as its own user; no elevated updater or sudo grant is needed.
    if pid and service_state() == ("active", pid):
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def active_runtime_matches(release):
    active = read_json(STATE / "active.json", {}) or {}
    expected = hashlib.sha256((RELEASES / release / "hyperdrive.py").read_bytes()).hexdigest()
    return active.get("runtime_digest") == expected


def generation_ready(release):
    try:
        if active_runtime_matches(release):
            server_metrics()
            return True
    except (OSError, ValueError, RuntimeError):
        pass
    return False


def wait_release(release, previous_release=None, requested_pid=None):
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        state, pid = service_state()
        if state == "inactive":
            return None  # The operator stopped the service.
        if state == "active":
            if generation_ready(release):
                return True
            # An activation can overlap startup of the previous runtime, when
            # active.json is temporarily absent. Recover once that specific
            # supervisor reports its old digest and is confirmed idle.
            if previous_release and pid != requested_pid and active_runtime_matches(previous_release):
                if not idle(pid):
                    return "busy"
                request_restart(pid)
                requested_pid = pid
        time.sleep(3)
    return False


def prune(status):
    keep = {CURRENT.resolve().name, status.get("previous_release"), status.get("pending_revision")}
    for directory in RELEASES.iterdir():
        if directory.is_dir() and directory.name not in keep:
            shutil.rmtree(directory)


def rollback(status):
    previous = RELEASES / status["previous_release"]
    save_status(status, phase="rolling back", failed_revision=status["pending_revision"],
                error="Updated inference did not become ready")
    activate(previous)
    state, pid = service_state()
    if state == "active" and not generation_ready(previous.name):
        request_restart(pid)
    restored = wait_release(previous.name)
    save_status(status, phase="rolled back", current_release=previous.name,
                pending_revision=None, rollback_ready=restored, awaiting_startup=False,
                installed_revision=status.get("previous_revision"))


def finish_update(status):
    revision = status["pending_revision"]
    candidate = RELEASES / revision
    state, pid = service_state()
    if status["restart_required"] and state == "active" and not generation_ready(revision):
        if active_runtime_matches(status["previous_release"]) and not idle(pid):
            # A recovered activation must also respect requests that arrived
            # since the last update attempt.
            save_status(status, phase="activating", error="Waiting for inference to be idle")
            return
    activate(candidate)
    verified = None
    if status["restart_required"] and state not in ("inactive", "failed"):
        requested_pid = None
        if state == "active" and not generation_ready(revision) and active_runtime_matches(status["previous_release"]):
            request_restart(pid)
            requested_pid = pid
        verified = wait_release(revision, previous_release=status["previous_release"], requested_pid=requested_pid)
    if verified == "busy":
        save_status(status, phase="activating", error="Waiting for inference to be idle")
        return
    if verified is False:
        rollback(status)
        return
    deferred = status["restart_required"] and verified is None
    save_status(status, installed_revision=revision, current_release=candidate.name,
                pending_revision=None, phase="awaiting startup" if deferred else "installed",
                awaiting_startup=deferred, failed_revision=None, error=None)
    prune(status)


def prepare_updated_backend(candidate):
    profiles = read_json(STATE / "profiles.json", [])
    if not profiles or profiles[0]["profile"].get("backend") != "cpu":
        return
    # Keep the existing endpoint available during the optional native build.
    try:
        process = subprocess.Popen(["nice", "-n", "10", sys.executable,
                                    str(candidate / "hyperdrive.py"), "prepare-exact"], start_new_session=True)
    except OSError as exc:
        print(f"Optional exact CPU build unavailable: {exc}", flush=True)
        return
    try:
        if process.wait(timeout=1500):
            print("Optional exact CPU build failed; retaining stock backend", flush=True)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        print("Optional exact CPU build timed out; retaining stock backend", flush=True)


def check(status):
    if status.get("phase") == "rolling back":
        rollback(status)
        return
    if status.get("phase") == "activating":
        finish_update(status)
        return
    if status.get("awaiting_startup"):
        state, _ = service_state()
        if state != "inactive":
            # A release installed while stopped is qualified on its first
            # subsequent startup, with the same rollback behavior.
            verified = wait_release(status["current_release"])
            if verified is False:
                save_status(status, pending_revision=status["installed_revision"],
                            installed_revision=status.get("previous_revision"), awaiting_startup=False)
                rollback(status)
                return
            if verified:
                save_status(status, phase="installed", awaiting_startup=False)
    revision = latest_revision()
    if status.get("installed_revision") == revision:
        save_status(status, phase="awaiting startup" if status.get("awaiting_startup") else "up to date",
                    pending_revision=None, error=None)
        return
    if status.get("failed_revision") == revision:
        save_status(status, phase="rolled back; waiting for a newer revision")
        return
    if status.get("awaiting_startup"):
        return
    candidate = stage(revision)
    previous = CURRENT.resolve()
    if digest(candidate) == digest(previous):
        save_status(status, installed_revision=revision, pending_revision=None,
                    phase="awaiting startup" if status.get("awaiting_startup") else "up to date", error=None)
        prune(status)
        return
    runtime_changed = (candidate / "hyperdrive.py").read_bytes() != (previous / "hyperdrive.py").read_bytes()
    state, pid = service_state()
    if runtime_changed and state not in ("inactive", "failed"):
        if state != "active" or not idle(pid):
            save_status(status, phase="waiting for inference to be idle", pending_revision=revision, error=None)
            prune(status)
            return
    if runtime_changed and (STATE / "profiles.json").is_file():
        save_status(status, phase="preparing optional CPU backend", pending_revision=revision, error=None)
        prepare_updated_backend(candidate)
        state, pid = service_state()
        if state not in ("inactive", "failed") and (state != "active" or not idle(pid)):
            save_status(status, phase="waiting for inference to be idle", pending_revision=revision, error=None)
            return
    save_status(status, phase="activating", pending_revision=revision, previous_release=previous.name,
                previous_revision=status.get("installed_revision"), restart_required=runtime_changed, error=None)
    finish_update(status)


def main():
    mode = sys.argv[1]
    if mode == "status":
        print(json.dumps(read_json(STATUS, {}), indent=2))
        return
    RELEASES.mkdir(parents=True, exist_ok=True)
    with (STATE / "update.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if mode == "install-local":
            install_local(Path(sys.argv[2]))
            return
        status = read_json(STATUS, {})
        try:
            if mode != "check":
                raise ValueError(f"Unknown update command {mode}")
            check(status)
        except Exception as exc:
            # Preserve an interrupted activation so the next check can finish
            # its validation or rollback instead of forgetting the transaction.
            save_status(status, error=str(exc))
            raise


if __name__ == "__main__":
    main()
UPDATER_PY

cat > "$DEPLOY_DIR/bin/qwen4-code" <<'EOF'
#!/usr/bin/env bash
set -e
exec python3 "$HOME/.local/share/qwen4-hyperdrive/hyperdrive.py" client "$@"
EOF

cat > "$DEPLOY_DIR/bin/qwen4-freehand" <<'EOF'
#!/usr/bin/env bash
set -e
exec python3 "$HOME/.local/share/qwen4-hyperdrive/hyperdrive.py" freehand "$@"
EOF

cat > "$DEPLOY_DIR/bin/qwen4ctl" <<'EOF'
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
    prefill)
        python3 "$RUNTIME" prefill "${2:-5}"
        ;;
    profile)
        cat "$HOME/.local/share/qwen4-hyperdrive/active.json"
        ;;
    update)
        sudo systemctl start qwen4-hyperdrive-update.service
        ;;
    update-status)
        python3 "$HOME/.local/share/qwen4-hyperdrive/update.py" status
        ;;
    optimize-status)
        cat "$HOME/.local/share/qwen4-hyperdrive/speculation-qualification.json"
        ;;
    update-enable)
        sudo systemctl enable --now qwen4-hyperdrive-update.timer
        ;;
    update-disable)
        sudo systemctl disable --now qwen4-hyperdrive-update.timer
        ;;
    *)
        echo "Usage: qwen4ctl {start|stop|restart|status|logs|enable|disable|health|metrics|prefill|endpoint|profile|update|update-status|optimize-status|update-enable|update-disable}"
        exit 1
        ;;
esac
EOF

chmod +x "$DEPLOY_DIR/bin/qwen4-code"
chmod +x "$DEPLOY_DIR/bin/qwen4ctl"
chmod +x "$DEPLOY_DIR/bin/qwen4-freehand"

chmod 700 "$DEPLOY_DIR/hyperdrive.py" "$DEPLOY_DIR/update.py"
if [[ -n "$STAGE_ONLY" ]]; then
    exit 0
fi
python3 "$DEPLOY_DIR/update.py" install-local "$DEPLOY_DIR"

if ! python3 "$STATE/hyperdrive.py" repair-opencode; then
    echo "OpenCode is not ready; qwen4-code will retry its repair on launch." >&2
fi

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
Restart=always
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

# The timer runs user-owned installer payloads, preserving model and settings.
sudo tee /etc/systemd/system/qwen4-hyperdrive-update.service >/dev/null <<EOF
[Unit]
Description=Qwen4 Hyperdrive repository update
After=network-online.target

[Service]
Type=oneshot
User=$(id -un)
WorkingDirectory=$HOME
Environment="HOME=$HOME"
Environment="PYTHONUNBUFFERED=1"
ExecStart=/usr/bin/python3 "$STATE/update.py" check
TimeoutStartSec=3000
EOF

sudo tee /etc/systemd/system/qwen4-hyperdrive-update.timer >/dev/null <<EOF
[Unit]
Description=Check for Hyperdrive updates

[Timer]
OnBootSec=2min
OnUnitInactiveSec=5min
RandomizedDelaySec=30s
Unit=qwen4-hyperdrive-update.service

[Install]
WantedBy=timers.target
EOF

sudo systemctl daemon-reload
if [[ "${AUTO_UPDATE:-1}" == 1 ]]; then
    sudo systemctl enable --now qwen4-hyperdrive-update.timer
else
    sudo systemctl disable --now qwen4-hyperdrive-update.timer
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
    qwen4ctl prefill 5
    qwen4ctl profile
    qwen4ctl endpoint
    qwen4ctl enable
    qwen4ctl disable
    qwen4ctl update
    qwen4ctl update-status
    qwen4ctl optimize-status
    qwen4ctl update-enable
    qwen4ctl update-disable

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
