# Experimental exact CPU verification

The patch targets llama.cpp b13504 (`53e4a1aa6f88a40e9046d23f43b28e9d6c32b8ee`). It is an explicit research candidate. The ordinary installer continues to use the qualified engine and profiles.

The initial finding was a change in the full target's floating-point expert-router logits between single-token and batched evaluation. In the traced Qwen4 block, the router input was identical. The normal batch SGEMM path produced differences of up to 1.43e-6, and the hidden-state differences amplified in later blocks. Disabling that arithmetic only for verification and using the ordinary vector quantization and accumulation fixed the observed argmax divergence. The scoped implementation marks the target's matrix operations only when its server verifies a small, single-slot generation batch. Prompt processing and ordinary generation retain the original execution path.

The patch includes AVX2 paired Q6_K, Q4_K and F32 dot kernels that reuse weight decoding or loads across two independent activation rows and preserve each row's original accumulation and reduction. A narrow EAGLE-3 proposal architecture, a draft-only MTP output projection cap and an adaptive exact suffix lookup are also included as experiments. The target expert selection, full vocabulary, quantized weights and KV precision are retained.

## Build and test

From an independent llama.cpp checkout at the pinned commit, apply `llama-b13504-exact-verification.patch`. Compile with the original host's CPU options and BLAS configuration. The three `verify_*_pair` programs compare the new AVX2 kernels with stock vector kernels using deterministic inputs and bitwise result checks. Use the built GGML libraries and the source's `ggml/include`, `ggml/src` and `ggml/src/ggml-cpu` include directories when compiling these programs.

`verify_target.cpp` accepts a target GGUF, a directory containing four named prompt files and corresponding token-ID sequence files (`prose`, `code`, `reasoning`, `edit`), and a generation thread count. Keep the input token sequences immutable throughout the comparison. Its reports measure target evaluation time and compare the returned logits and argmax tokens against single-token evaluation at the same prefix. This is a verification capacity diagnostic. It supplies no draft acceptance or end-to-end generation result.

Set `HYPERDRIVE_EXACT_VERIFY=1` to request scoped verification in the experimental server and set `HYPERDRIVE_PAIR_Q4=1`, `HYPERDRIVE_PAIR_Q6=1` and `HYPERDRIVE_PAIR_F32=1` to enable the paired kernels. The `HYPERDRIVE_SUFFIX_DRAFT=1` experiment selects adaptive suffix proposals within the native n-gram mode. For the detached MTP head, `HYPERDRIVE_MTP_VOCAB` caps the draft projection only. The full target verifies every proposed token.

## Acceptance

The initial workstation tests passed 6,144 independent bitwise dot comparisons. On the same local CPU build, all 1,280 batched argmax comparisons with the full Qwen4 target passed after the arithmetic changes. A later screen exposed the importance of scoping these changes to verification and led to the current implementation. The candidate requires a fresh comparison against the deployed native engine, full serving context and independent long-horizon FreeHand results before promotion. See [CPU research measurements](../docs/cpu-research.md).
