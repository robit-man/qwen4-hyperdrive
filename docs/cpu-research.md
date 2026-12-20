# Full Qwen4 CPU acceleration

## Qualification target

The Shuttle qualification host has an Intel Core i3-10105F (four cores, eight threads, AVX2), approximately 64 GiB RAM, and no inference GPU. The installed target is `Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf` (35,521,091,808 bytes), running llama.cpp b13504 (`53e4a1aa6f88a40e9046d23f43b28e9d6c32b8ee`). Its active serving context is 1,048,576 tokens with Q8_0 K and V caches. All eight experts selected by the model are retained. The performance objective is 30 committed output tokens per second on this host, with independent long-horizon task completion and preserved fidelity.

## Measured results, December 19, 2026

The following are measured single-request mean committed decode rates. Short panels used 32,768 context and distinct prose, code, reasoning and, in later panels, editing prompts. Requests used the same target and greedy sampling. Equality means exact generated token IDs against the original native baseline. These are component measurements.

| Method | Decode TPS | Fidelity screen |
| --- | ---: | --- |
| Original native, no proposals, first panel | 10.25 | Reference |
| Installed native n-gram profile, first panel | 10.74 | Pass |
| External MTP, initial panel | 12.09 | Fail |
| DFlash2 Q4/Q8 | Below reference | Fail |
| Alternate AVX2 inference backend | 12.37 | Fail |
| Native no-repack | 10.63 | Fail |
| Portable AVX2 build, no speculation | 10.68 | Fail |
| Portable narrow EAGLE-3 drafter, two tokens | 9.85 | Fail |
| Portable MTP, 64k draft vocabulary | 12.57 | Fail |
| Original native, four-prompt panel | 10.50 | Reference |
| Native with private draft-graph-only changes, no speculation | 10.71 | Pass |
| Native narrow EAGLE-3, two tokens | 9.68 | Fail |
| Native MTP, 32k draft vocabulary | 13.11 | Fail |
| Native MTP, 64k draft vocabulary | 13.30 | Fail |

The original service was restored after each maintenance experiment. The independent idle memory bandwidth test measured 35.2 GB/s with four threads. A rough tensor inventory estimates 0.61 GB of active expert weight bytes and 1.64 GB of dense non-lookup weight bytes per token. Reuse across verified tokens is essential to exceed the bandwidth available to one-token decoding. This estimate omits activation and cache traffic and is not an empirical throughput guarantee.

The initial EAGLE-3 head is a separate, 37 MB published proposal model. Its narrower two-layer architecture was adapted to the pinned engine and its weights converted to GGUF for local experiments. A draft-alignment pilot collects features from the frozen full target on independent public code, prose and reasoning material. The proposal head is the only trainable component. The installed original engine, target and serving profile remain qualified. The initial workstation teacher had the same tensor inventory but a different tensor payload from Shuttle. Its draft-only pilot does not establish installed-target alignment. The pinned fresh Hugging Face artifact was later verified to match the actual installed tensor payload SHA256 `090d994eb9fa95fd99ed7727b13a77254b32ff60393a3e123913e77fc10239e8`.

### Scoped native verifier

On Shuttle, the original and scoped non-speculative five-prompt panels matched all committed tokens at 10.69 TPS. Scoped exact suffix lookup reached 13.27 TPS, including 23.22 TPS on an independent code-edit prompt with 136/136 proposals accepted. Detached MTP with a draft-only cap of 16,384 tokens and draft depth three reached 13.00 TPS. With 32,768 draft tokens it reached 14.36 TPS. All five cases in each arm matched the original output token IDs.

The teacher-forced raw target verification panel measured 10.31, 16.54, 22.41, 26.51 and 29.45 evaluated tokens/s at batch sizes 1, 2, 4, 8 and 16. All 1,280 batched target rows matched the single-token reference logits exactly across the entire 248,320-token vocabulary. These figures exclude proposal cost and rejected tokens. The raw batch rate is not the committed generation rate.

The first independent SWE-bench task was stopped after repeated environment failures. It generated 12,388 tokens in 1,382.6 seconds of measured decoding (8.96 TPS) with no task patch. The FreeHand npm launcher had allowed uv's isolated Python to shadow the operator's activated project environment. The general PATH propagation repair is available in FreeHand 0.1.23. A fresh independent task remains necessary. No experimental candidate has yet met the 30 TPS target.

## Reproducible evaluation

Record the target and engine identities, CPU and RAM topology, active context, threading and batch sizes, prompt and committed-token counts, decode and total elapsed time, actual proposed and accepted tokens, and token-ID comparisons. Keep failed and timed-out trials. Run short diagnostic trials while the endpoint is idle and restore the active service after them. For sustained speed, measure deployed `/metrics` committed tokens and prediction time across a completed normal FreeHand session. Submit an original public issue once without solution hints, retain the complete tool and completion receipt, and independently apply the held-out test patch after the model finishes. Preserve both required regression tests and existing passing tests. The SWE-bench Verified data revision for the task panel is `c104f840cc67f8b6eec6f759ebc8b2693d585d4a`.

## Research used

- [Cascade, utility-driven speculative decoding for mixture-of-experts](https://arxiv.org/abs/2506.20675) motivates screening draft depth against measured verification cost.
- [Expert bytes, kernel bandwidth and optimal draft length](https://arxiv.org/abs/2610.34440) describes the importance of expert-union reuse to MoE decoding throughput.
- [FR-Spec](https://arxiv.org/abs/2502.14856) motivates restricting only the proposal vocabulary; the verifier retains all output tokens.
- [DFlash](https://arxiv.org/abs/2602.06036) proposes block diffusion drafts, screened on the actual AVX2 host.
- [NarrowSpec](https://arxiv.org/abs/2611.23835) motivates narrower target-conditioned proposal heads.
- [Veltra public implementation](https://github.com/MrRetslav/veltra-public) and its [published narrow draft](https://huggingface.co/mrretslav/veltra-qwen4-35b-a3b-eagle3-v5/tree/010a758ad2fdd3d64445d0b98df970b853d53738) supplied a draft-only experiment. Its throughput figures use different hardware and target execution settings.
- [SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified) supplies independent real repository issues and regression tests.
