# Qwen4 Hyperdrive

**Run Qwen4-35B-A3B locally on commodity hardware — with automatic inference optimization, a persistent API service, and OpenCode and Freehand integration.**

## Quickstart

Run on an Ubuntu/Debian machine as your normal user (not root):

```bash
curl -fsSL https://raw.githubusercontent.com/robit-man/qwen4-hyperdrive/main/setup.sh | bash
```

When installation and qualification finish, open any project in OpenCode or Freehand:

```bash
~/.local/bin/qwen4-code
~/.local/bin/qwen4-freehand
```

If `~/.local/bin` is on your `PATH`, simply run `qwen4-code` or `qwen4-freehand`.

The installer requests `sudo` when needed for packages, optional NVIDIA driver installation, and systemd setup. Review [setup.sh](setup.sh) before running it. The first installation can take considerable time, including a ~35.5 GB model download and multiple native inference benchmarks.

## What it does

Hyperdrive is a self-contained Bash bootstrap for a hardware-adaptive [llama.cpp](https://github.com/ggml-org/llama.cpp) deployment of [Qwen4-35B-A3B-OBLITERATED](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED). It is designed to extract useful performance even from older, inexpensive CPU-only machines.

- Detects physical CPU cores, logical threads and available memory.
- Compiles llama.cpp natively with OpenMP, OpenBLAS, CPU weight repacking, and optimized matrix kernels, with a link-time optimization fallback.
- On supported AVX2 CPU hosts, builds an independent, pinned exact-verification backend and screens hybrid and suffix proposals against the installed target. Native greedy and normal-sampling token equality, measured throughput, and fitted context govern selection. The original backend remains available for recovery.
- Detects NVIDIA hardware, attempts CUDA setup when applicable, and retains CPU inference as a fallback.
- Reuses existing model weights, Ollama blobs, compiled binaries and qualified benchmark profiles.
- Resumes interrupted GGUF downloads over HTTP/1.1, with retries and SHA-256 verification when remote checksum metadata is available.
- Benchmarks thread counts, batch sizes, embedding-table loading, KV-cache precision and speculative decoding configurations.
- Evaluates alternative importance-matrix GGUF quantizations when the reference capability checks are sufficient.
- Promotes a faster configuration only after its speedup and applicable capability checks reproduce.
- Installs a boot-enabled systemd service with automatic recovery and fallback profiles.
- Installs current OpenCode (`@opencode/cli`) and Freehand (`freehand-local`) directly from npm using a writable
  user-local prefix. Installs a verified Node.js runtime when Node or npm is missing or too old. Freehand
  automatically provisions its Python runtime and dependencies on first launch.
- Provides a local OpenAI-compatible endpoint, web UI, health check and metrics.

No dedicated GPU is required.

## Measured CPU-only performance

Initial qualification on a Shuttle system with an Intel Core i3-class CPU, **4 physical cores / 8 logical threads and 64 GB RAM**, using the original Q4_K_M model and a 32,768-token context. No CUDA device was available.

| Configuration | Prose decode | Code decode | Combined decode |
|---|---:|---:|---:|
| 3 threads, no speculation | 9.71 TPS | 9.66 TPS | 9.68 TPS |
| 4 threads, no speculation | 10.61 TPS | 10.52 TPS | 10.57 TPS |
| 8 threads, no speculation | 10.83 TPS | 10.55 TPS | 10.69 TPS |
| 8 threads, short n-gram speculation | 10.65 TPS | 16.36 TPS | 13.20 TPS |
| **8 threads, short n-gram, lazy loading off** | **10.70 TPS** | **16.43 TPS** | **13.26 TPS** |
| 8 threads, long n-gram speculation | 10.66 TPS | 3.61 TPS | 6.20 TPS |

The best observed short n-gram trial improved the combined decode score by approximately **24%**, and coding throughput by approximately **56%** relative to the eight-thread non-speculative reference.

Peak measured prompt processing was **24.17 TPS** during a repeat trial. The combined decode score is the geometric mean of the prose and code workload rates, not aggregate multi-user throughput.

These are initial benchmark observations, not guaranteed rates or proof of full model-quality parity. Higher context occupancy, thermal limits, RAM bandwidth, different quantizations and speculative acceptance can change throughput substantially. On this machine, embedded MTP and hybrid MTP profiles aborted during initialization and were rejected. The initial exact-answer capability smoke tests were also inconclusive; the installer therefore retains the original weights rather than automatically switching to a lower-quality quantization.

## Requirements

| Component | Recommendation |
|---|---|
| Operating system | Ubuntu/Debian Linux with Bash, APT and systemd |
| Architecture | x86-64 tested; other architectures require qualification |
| Processor | Modern x86-64 CPU; native ISA detection, AVX2 preferred where available |
| RAM | 64 GB recommended for the original text model |
| Storage | SSD; allow at least 45 GB for the base model and build, preferably 115+ GB if testing both alternative quantizations |
| GPU | Optional NVIDIA GPU with a compatible driver/toolkit |
| Network | Internet for initial downloads and compilation dependencies |
| Access | A regular user account with `sudo` privileges |

Normal inference can run locally without an internet connection once the necessary artifacts are installed. OpenCode features or project integrations that use external services may still require connectivity.

## Installation options

Pass environment variables to Bash on the right side of the installer pipeline.

**CPU-only, original model, no alternative quantization downloads:**

```bash
curl -fsSL https://raw.githubusercontent.com/robit-man/qwen4-hyperdrive/main/setup.sh | BACKEND=cpu TRY_QUANTS=0 bash
```

**Request a 128K context and a custom port:**

```bash
curl -fsSL https://raw.githubusercontent.com/robit-man/qwen4-hyperdrive/main/setup.sh | CTX=131072 PORT=17381 bash
```

**Force a new qualification run while reusing downloaded weights:**

```bash
curl -fsSL https://raw.githubusercontent.com/robit-man/qwen4-hyperdrive/main/setup.sh | RETUNE=1 bash
```

| Variable | Default | Description |
|---|---|---|
| `BACKEND` | `auto` | Detect CUDA and compare available backends; use `cpu` to force CPU-only |
| `CTX` | `auto` | Automatically fit the native context to available memory; a number is an upper limit |
| `RAM_RESERVE_MIB` | `auto` | Keep 5% of effective host RAM free, at least 2048 MiB; override in MiB |
| `VRAM_RESERVE_MIB` | `auto` | Keep 5% of device VRAM free, at least 1024 MiB; override in MiB |
| `PORT` | `17381` | Preferred loopback port; installer searches nearby ports if occupied |
| `RETUNE` | `0` | Set to `1` to ignore saved profiles and rerun qualification |
| `RETUNE_PREFILL` | `1` | Requalify an older saved profile once with prefill-aware workloads; set `0` to skip |
| `AUTO_UPDATE` | `1` | Enable automatic updates to the Hyperdrive runtime and launchers |
| `TRY_QUANTS` | `0` | Keep the selected full target quantization. Set to `1` to explicitly permit alternative quants |
| `OPTIMIZE_SPECULATION` | `1` | Qualify available CPU proposal methods once per engine and target profile |
| `AUTO_DRIVER` | `1` | Allow automatic NVIDIA driver installation if relevant; `0` skips driver installation |
| `BENCH_TOKENS` | `96` | Generated tokens per benchmark workload |
| `MODEL` | auto | Explicit readable local GGUF path for a fresh or forced qualification |
| `REF` | `b13504` | llama.cpp source tag; use with `RETUNE=1` to qualify a different build |

By default the deployment reads the model's native context limit and measures host RAM (including cgroup limits)
and device memory. The pinned llama.cpp memory estimator calculates model, KV-cache and compute buffer requirements
without loading model weights. Hyperdrive searches for the largest fitting context within the model limit,
preserves the configured reserves and accounts for prompt-cache overhead. A numeric `CTX` sets a ceiling.
The service recalculates capacity on startup, including changes in occupied memory, and tries smaller contexts if
startup or sustained memory pressure requires it. The active context is verified through the server and reported to
both agent clients. Use `qwen4ctl profile` to see the actual context and memory plan.

The model advertises a maximum context of 1,048,576 tokens. Actual context capacity and decode throughput depend
on the machine, selected cache format and currently available memory.

A no-allocation test of the actual Qwen4 Q4_K_M GGUF with the pinned CPU estimator and Q8 KV cache
produced these plans for a simulated 64 GiB host. The server still checks the actual memory reservation when it starts.

| Available RAM before load | Automatic context | Estimated host memory | RAM reserve |
| --- | ---: | ---: | ---: |
| 55 GiB | 1,048,576 | 48.65 GiB | 3.20 GiB |
| 44 GiB | 459,776 | 40.79 GiB | 3.20 GiB |
| 40 GiB | 158,720 | 36.79 GiB | 3.20 GiB |

These are memory estimates, not long-context inference speed or quality measurements.

## OpenCode

Start from the current project directory:

```bash
qwen4-code
```

Or specify a project:

```bash
qwen4-code /path/to/project
```

The launcher waits for an inference-ready service, detects its active model context and configures the provider **`qwenhyperdrive/qwen4`**. It supports OpenCode's current standalone configuration as well as its legacy provider configuration. If your project overrides the default model, select the local model using `/models`.

OpenCode v2 uses a dedicated configuration directory rather than overwriting your existing global settings. Project-specific configuration still applies; global integrations in your normal OpenCode configuration are not automatically copied into the dedicated profile.

The installer enables OpenCode's native-binary postinstall and verifies that the executable actually starts. If a previous npm installation left an unusable executable, `qwen4-code` automatically rebuilds the installed OpenCode package. If that fails, it installs a working copy in Hyperdrive's managed client directory and launches it without restarting the inference service.

## Freehand

Start with the active local endpoint and model context:

```bash
qwen4-freehand
qwen4-freehand /path/to/project
qwen4-freehand -p "Summarize this project"
```

The launcher waits for the inference service, uses its OpenAI-compatible API and writes the active context window
to an isolated Freehand configuration under `~/.local/share/qwen4-hyperdrive/client-config/freehand`. Existing
personal Freehand settings and sessions remain available through the regular `freehand` command. The installer
also registers the ready Hyperdrive service as the default connection for bare `freehand`, retaining existing
saved connections. Freehand refreshes the advertised model and actual active context on subsequent launches.

If the commands are not found:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

## Service management

The installer deploys `qwen4-hyperdrive.service` as a systemd system service running under the installing user. It is enabled at boot and runs independently of the OpenCode terminal.

| Command | Action |
|---|---|
| `qwen4ctl start` | Start the service |
| `qwen4ctl stop` | Stop inference |
| `qwen4ctl restart` | Restart the service |
| `qwen4ctl status` | Display systemd status |
| `qwen4ctl logs` | Follow the service journal |
| `qwen4ctl health` | Check HTTP health |
| `qwen4ctl metrics` | Read inference metrics |
| `qwen4ctl prefill 5` | Measure processed prompt tokens, prefill time and decode over a 5-second interval |
| `qwen4ctl profile` | Display active model, context and qualified profile |
| `qwen4ctl endpoint` | Display actual server URL |
| `qwen4ctl enable` | Enable automatic startup and start the service |
| `qwen4ctl disable` | Disable automatic startup and stop the service |
| `qwen4ctl update` | Check the repository immediately |
| `qwen4ctl update-status` | Show installed revision, pending update or rollback details |
| `qwen4ctl optimize-status` | Show measured proposal qualification, rejection reasons and selected profile |
| `qwen4ctl update-enable` | Enable automatic repository updates |
| `qwen4ctl update-disable` | Disable automatic repository updates |

### Automatic repository updates

The initial installer enables `qwen4-hyperdrive-update.timer`, which checks the GitHub main branch at boot and roughly every five minutes. Each update is downloaded at its exact commit, checked for Python and shell syntax, and staged in a separate release directory. The update service runs as the installing user and retains the model, native engine build, settings and qualified profiles. It switches the runtime and launchers atomically. Changes to the inference runtime wait for an idle server with stable request and token counters, then restart the supervisor and verify the new release reaches inference readiness. If validation fails, the previous release is restored and the failed revision is recorded. An explicitly stopped server stays stopped, with validation deferred to its next startup.

Run `qwen4ctl update-status` to inspect the current revision and `journalctl -u qwen4-hyperdrive-update.service` for update logs. Current installations need one installer rerun to install the timer. Host package, systemd unit and native engine build changes still use the installer. Ordinary runtime and launcher updates no longer require reinstalling the model or manually rerunning setup.

### Prefill on the Intel Core i3 / 64 GiB Shuttle

The larger auto-sized context is reserved capacity. During each agent turn llama.cpp still processes the actual
uncached prompt suffix; prompt caching is enabled for the live service. A tool call that returns a large block of
text can cause a substantial new prefill on the four-core i3 even when the previous conversation is reused.
The qualification workloads now measure a cold prompt, substantial new tool output and a follow-up sharing the previous prompt prefix. They record actual wall time, decode rate, prefill rate and reused tokens.

Run `qwen4ctl prefill 5` during tool-heavy turns to sample the server's processed prompt-token count and prefill
time alongside decode and the context high watermark. Freehand also records each model call's total input
tokens, cached tokens and elapsed time in its session journal. A sudden rise in processed tokens with an
otherwise retained cached prefix indicates new tool output; low cached-token counts across successive requests
indicate prefix reprocessing. Long-context CPU throughput needs to be measured on the machine itself.

### Persistent prompt state

When the qualified native engine supports disk prompt caching, Hyperdrive uses a private, bounded cache on
local storage. The size is automatically limited to one eighth of available disk space and at most 32 GiB.
The existing RAM budget and qualified context size are preserved. Compatible prompts evicted from RAM
can be loaded from disk on later requests and after a restart.

An idle single-slot server can also save a restart checkpoint for a longer prompt that exceeds the RAM
cache limit. A subsequent startup restores it only when the model files, engine, context and inference
configuration match. Full-context snapshots are skipped when there is insufficient storage or RAM for
safe restoration. The active runtime profile reports the cache budget and restored token count.

On the first deployment, existing live inference completes before the automatic updater restarts the server.
The old runtime did not persist its prompt state, so that first restart may still require a cold prefill.

### CPU proposal qualification

For the full Qwen4 target, Hyperdrive can evaluate prompt-lookup proposals and pinned external MTP and DFlash2 heads. The target GGUF, expert routing, KV precision and qualified runtime controls are retained. Proposal downloads are revision and SHA-256 pinned. Candidates must produce the same greedy token sequence as the unspeculated target on the qualification panel, preserve the existing quality checks and improve measured committed-token throughput without materially reducing total generated throughput. Finalists are evaluated on different prompts at the full serving context, with greedy token equality and fixed-seed tests of the server’s normal sampling policy. The normal-sampling check includes a cached follow-up and must independently improve decode throughput while retaining matching output tokens. Existing speculative profiles are revalidated against the same full-context non-speculative reference, which remains available if the installed profile fails parity or materially slows normal sampling. The runtime retains the previous profile if a candidate fails or qualification times out. The bounded startup qualification can take up to 12 minutes once per target and engine profile. Set `OPTIMIZE_SPECULATION=0` when running the installer to skip it.

`qwen4ctl optimize-status` reports the qualification. Complete measured receipts are under `~/.cache/qwen4-hyperdrive/logs/speculation-benchmarks.jsonl`. A decode-screen result is only a component measurement. The 30 TPS engineering objective requires the actual deployed endpoint and independent autonomous-task checks. See [CPU research measurements](docs/cpu-research.md).

Equivalent native commands:

```bash
sudo systemctl restart qwen4-hyperdrive
systemctl status qwen4-hyperdrive
sudo journalctl -u qwen4-hyperdrive -f
```

## API

Default endpoint: **`http://127.0.0.1:17381/v1`**

The port can change automatically if the preferred port is unavailable. Get the actual URL with `qwen4ctl endpoint`.

| Path | Interface |
|---|---|
| `/` | Browser chat interface |
| `/v1/chat/completions` | OpenAI-compatible chat |
| `/v1/models` | Model discovery |
| `/completion` | Native llama.cpp completion API |
| `/health` | Readiness/health |
| `/metrics` | Prometheus-format metrics |

Example:

```bash
URL="$(qwen4ctl endpoint)"
curl --noproxy '*' -fsS "$URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4",
    "messages": [
      {"role": "user", "content": "Explain how a Bloom filter works."}
    ],
    "max_tokens": 256,
    "stream": false
  }'
```

The service binds to loopback by default. Do not expose the unauthenticated inference API directly to an untrusted network.

## Qualification strategy

1. **Provision:** reuse completed installations; discover CPU topology and NVIDIA devices; build missing backends.
2. **Acquire:** reuse existing GGUFs or Ollama blobs; otherwise download the original model using resumable transfers.
3. **Benchmark:** establish a non-speculative CPU reference, then compare permitted backends, threads, native MTP, n-gram and hybrid speculation, lazy loading, batch sizes and KV-cache formats. Profile selection uses generated tokens divided by total measured request wall time across cold and cached-turn workloads. Decode-only throughput remains available separately. Invalid or slower batch settings are rejected; old installations automatically requalify the existing model and engine once against larger batches and physical-core versus logical-thread prompt processing. A replacement must improve the measured score by at least 3% on both the initial trial and quality-checked repeat while preserving the saved reference checks.
4. **Qualify:** retest promising profiles against the reference capability checks. Consider imatrix variants only when the reference gate is sufficiently reliable, and require at least an 8% reproducible gain over the optimized original weights before selecting one.
5. **Deploy:** persist the winning profile and fallbacks, choose an available port, start the systemd service and verify actual inference.

The capability tests are limited smoke checks of exact-format answers and structured tool calls; they are not comprehensive model evaluations.

### Model candidates

| Artifact | Approximate size | Role |
|---|---:|---|
| Original Q4_K_M | 35.5 GB | Default / reference |
| i1-Q4_K_S | 34.8 GB | Balanced candidate |
| i1-IQ4_XS | 31.1 GB | More compact four-bit candidate |

The alternate weights come from [mradermacher's importance-matrix quantizations](https://huggingface.co/mradermacher/Qwen4-35B-A3B-OBLITERATED-i1-GGUF). They are not automatically preferred merely because they are smaller.

## Data and logs

| Location | Contents |
|---|---|
| `~/.cache/qwen4-hyperdrive/models/` | Downloaded GGUFs and resumable partial files |
| `~/.cache/qwen4-hyperdrive/build-*` | Native llama.cpp builds |
| `~/.cache/qwen4-hyperdrive/winner.json` | Qualified winner, original fallback and reference |
| `~/.cache/qwen4-hyperdrive/logs/service-benchmarks.jsonl` | Per-profile benchmark results |
| `~/.cache/qwen4-hyperdrive/logs/qualify-*.log` | Detailed qualification logs |
| `~/.local/share/qwen4-hyperdrive/` | Runtime, persistent profiles, settings and active state |
| `/etc/systemd/system/qwen4-hyperdrive.service` | Service definition |
| `~/.local/bin/qwen4-code`, `qwen4ctl` | Client and management launchers |
| `~/.local/share/qwen4-hyperdrive/releases/` | Staged and previous runtime generations |
| `~/.local/share/qwen4-hyperdrive/update-status.json` | Repository revision, update state and rollback outcome |

## Troubleshooting

- **Download interrupted:** rerun the installer. It retains partial downloads and attempts to resume them rather than downloading the whole model again.
- **MTP or another profile fails to initialize:** qualification rejects it and continues with other profiles. Native MTP support is dependent on the GGUF and llama.cpp build.
- **Service active but not ready:** run `qwen4ctl logs` and `qwen4ctl health`. Loading large weights takes time, and systemd process status alone does not guarantee inference readiness.
- **Insufficient RAM:** close other inference processes, use a smaller `CTX`, or allow the service to fall back to a smaller context. Do not assume that disk-backed paging will sustain interactive throughput.
- **A port is occupied:** the installer chooses a nearby available port; always use `qwen4ctl endpoint` rather than assuming the default.
- **Upgrading or rerunning:** successful profiles and model files are reused. The managed service is stopped while the installer prepares its new configuration.
- **CUDA driver requires reboot:** reboot when appropriate and rerun with `RETUNE=1` to test the newly available backend.
- **OpenCode selects another model:** use `/models` and select `qwenhyperdrive/qwen4`.

## Upstream projects

- [llama.cpp](https://github.com/ggml-org/llama.cpp) — inference and serving engine.
- [OBLITERATUS/Qwen4-35B-A3B-OBLITERATED](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) — default model.
- [mradermacher/Qwen4-35B-A3B-OBLITERATED-i1-GGUF](https://huggingface.co/mradermacher/Qwen4-35B-A3B-OBLITERATED-i1-GGUF) — alternate model quantizations.
- [OpenCode](https://opencode.ai/) — local coding-agent client.

Model artifacts and upstream software retain their respective licenses. Refer to their repositories and model cards for applicable terms.
