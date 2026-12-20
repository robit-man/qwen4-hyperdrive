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

### Wider exact verification and proposal alignment, December 20

The native V2 hybrid panel committed 16.34 TPS with exact tokens at 32,768 context. The separate suffix-only arm averaged 13.53 TPS, reaching 24.83 TPS on the code-edit case. V3 and V4 failed native 32/64-wide logit parity when OpenBLAS took over the matrix operations at its 32-row threshold. The scheduler's upgrade pass overrode an explicit CPU assignment. The V5 patch tags verifier operations before allocation and rejects them in the BLAS backend's support predicate. Native V5 matched all 1,920 batched target rows against the single-token reference across the entire 248,320-token vocabulary. The measured component throughput was 10.01, 15.97, 23.64, 28.34, 31.61, 33.99 and 36.68 evaluated TPS for groups of 1, 2, 4, 8, 16, 32 and 64. [Raw verification receipt](../research/receipts/shuttle-exact-verification-v5.jsonl).

The exact-target MTP proposal corpus comprises 268 immutable traces, with 53,142 training rows and 6,093 held-out rows across 29 files. The original frequency-screened head predicted 4,257/6,093 held-out argmax tokens correctly (69.87%). The first rank-128 calibration reduced held-out accuracy. The conservative rank-32 fit at step 275 improved the quantized head to 4,263/6,093 (69.97%), and on actual target-generated trajectories from 1,209/1,763 to 1,234/1,763. That difference is small and has not qualified deployment. The actual 1,048,576-context V5 five-prompt panel measured 10.54 TPS for the original native target, 13.70 TPS for indexed suffix lookup, and 16.86 TPS for the hybrid MTP plus suffix candidate. All committed token IDs matched the original full-context baseline. The indexed suffix code-edit case measured 29.08 TPS with 144/144 accepted proposals. The MTP-only local screen against the same-payload target measured 30.76 TPS for the original 32k proposal projection, 29.96 for a 16k frequency-mapped projection and 29.69 for the calibrated 16k projection. Both narrower projections were exact but slower than the published proposal head, so neither was promoted. [Full-context generation receipts](../research/receipts/shuttle-full-context-v5.json). Raw target throughput above 30 TPS establishes verification capacity. Sustained committed output and independent task completion remain the delivery gates.

### Native V7 comparison

V7 shares Q6_K decoding across up to 64 columns, preserves only the needed detached MTP cache writes during catch-up, and reserves recurrent rollback state for the full configured suffix span. Native Shuttle matched all 1,920 batched target rows across the complete vocabulary. The raw evaluated TPS for groups 1, 2, 4, 8, 16, 32 and 64 were 9.84, 16.03, 23.13, 27.60, 31.66, 34.66 and 36.48. Full-context indexed suffix averaged 13.02 committed TPS, including 26.56 on the code-edit case (144/144 accepted). The hybrid averaged 17.01 committed TPS, with 26.40 on the code-edit case (149/149 accepted). Both arms exactly matched all five original token sequences at the actual 1,048,576-token context allocation. V7's hybrid gain over V5's 16.86 TPS is small and the suffix arm is slower. Sustained 30 TPS remains unqualified. [Native oracle](../research/receipts/shuttle-exact-verification-v7.jsonl), [full-context generation](../research/receipts/shuttle-full-context-v7.json).

A strict static bigram proposal table trained only on independent exact-target traces yielded 478 correct argmax predictions among 591 held-out proposals (6.25% coverage). The workstation exact suffix and hybrid generation arms with the native corpus lookup measured 16.48 and 28.85 committed TPS versus 20.27 and 31.22 for the previous arms. The original proposal combination was retained. The pthread verifier and adaptive neural proposal budget also passed local exactness but failed to improve throughput.

### Lossless expert projection layout experiment

The workstation layout experiment concatenated 40 gate/up expert tensor pairs, preserving every original tensor byte and metadata field. The two GGUFs produced identical complete-vocabulary logit digests in all 28 comparisons across four frozen traces and batch sizes 1–64. Measured workstation component throughput was essentially unchanged at batch 1 (15.79 to 15.83 TPS), 4 (45.34 to 45.30) and 64 (80.15 to 80.14). Batch 16 improved from 59.31 to 66.21 evaluated TPS in this single paired run. The moderate-batch result warrants further screening. Native i3 and committed generation qualification remain pending. [Original](../research/receipts/workstation-expert-layout-original.jsonl), [fused](../research/receipts/workstation-expert-layout-fused.jsonl).

### Full-context autonomous task

The independent FreeHand run completed the original pytest issue `pytest-dev__pytest-10051` in 2,475.57 seconds. It produced 10,315 committed tokens in 1,150.05 decode seconds (8.97 TPS), with 17,962 processed prompt tokens in 1,289.10 prefill seconds. The candidate used the full 1,048,576-token allocated context and existing sampling settings. Across the session, the target accepted 6,531 of 11,597 draft tokens. The model made 29 model calls and 32 tool calls, wrote a source patch, regression test and changelog, and returned a completed result. Independent evaluation of the final source patch against the held-out regression and existing logging suite passed all 60 tests. The complete agent-authored patch also passed 60 logging tests in a separate checkout.

The agent inspected an adjacent newer pytest checkout containing the upstream fix and regression. Its completion demonstrates autonomous tool use in the available environment. An isolated SWE-bench qualification remains open. A redundant normal-service restart loop competed for CPU initially, and was stopped without altering the task or candidate instance. The recorded throughput includes that interval. [Task receipt](../research/receipts/shuttle-autonomous-pytest-10051.json), [agent patch](../research/receipts/shuttle-autonomous-pytest-10051.patch).

### Sparse indexer reuse screen

A workstation candidate shared pooled-key conversion across query tiles, paired F32 scoring across heads and omitted indexer query scoring when all pools were selected. All 12 short-prefix and three 5,384-token-prefix full-vocabulary digest comparisons matched the original. At the longer prefix, evaluated throughput moved from 13.84 to 14.14 TPS at batch 1, 46.60 to 45.25 at batch 8 and 64.00 to 59.77 at batch 64. Warmed prefill remained approximately 77 seconds. The candidate was rejected for mixed performance. [Measurements](../research/receipts/workstation-indexer-reuse-screen.json).

### Native default sampling and long-prefix safety

At the full serving context the native default-sampling and cached-turn screen measured 10.51 committed TPS for plain generation, 10.90 for the deployed n-gram profile, 12.70 for fixed hybrid and 12.64 for adaptive hybrid. Both experimental hybrid arms matched the original six seeded token sequences. The deployed stock n-gram arm matched four of six. A fixed hybrid was selected for a separate clean requests issue; its first attempt aborted during prefill before any completed model output or task edit.

The failure reproduced using an unrelated 2,200-token chat prompt. Quantized `token_embd.weight` received invalid row indices with FP16 negative-infinity bit patterns. A buffer trace identified the MTP pooled attention mask growing from 196,608 to 327,680 bytes while the token input lay 202,752 bytes from the mask base. The enlarged mask overwrote the token indices. The original cache-only and full-draft configurations both completed the exact same generic prompt. The research patch removes the unsafe keys-only optimization and retains the original cache-only path. The repaired native fixed-hybrid candidate subsequently completed the same 2,200-token prompt at the full 1,048,576-token context and returned the same 16-token seeded reply as plain generation. Plain request wall time was 109.40 seconds and the repaired hybrid took 132.25 seconds. This is a generic prefill safety regression and also records a wall-time slowdown. The independent task retry remains a separate qualification. [Sampled comparison](../research/receipts/shuttle-default-sampling-v8.json), [failed trial](../research/receipts/shuttle-clean-task-prefill-failure.json), [reproduction](../research/receipts/workstation-mtp-prefill-crash.json), [native repaired prefill regression](../research/receipts/shuttle-safe-long-prefill.json).

### Certified output-head screening

An offline AVX2 output-head experiment uses a packed midpoint of each quantized Q6_K weight bin and a conservative per-row interval bound. Original Q6_K dot products determine the exact scores of all rows whose upper bound can enter the top 20. A 1,024-token shortlist selected from independent training traces establishes an exact lower cutoff. The shortlist does not restrict the final candidate set. The component evaluates the full 248,320-row vocabulary and verifies every interval against the original dot product on 48 frozen target activations.

On Shuttle, the 5-bit midpoint screen matched every original top-20 token and its exact score, with zero invalid intervals and a 1.089x aggregate component speedup. The 4-bit midpoint with an exact shortlist also passed all 48 activations, with zero invalid intervals. Median head timing changed from 14.422 ms to 11.833 ms, with a 1.218x aggregate speedup and a median 2.011% of vocabulary rows evaluated at original precision. [Five-bit receipt](../research/receipts/shuttle-head-native-midpoint-k20.jsonl), [four-bit receipt](../research/receipts/shuttle-head-native-shortlist-k20.jsonl).

This experiment supplies only output-head component evidence. The packed screening copy adds memory. Serving integration would require a sampler-path eligibility check and full-logit fallback for configurations that need scores outside the top 20. No whole-model speed or seeded-trajectory gain is claimed, and the head remains outside the serving release.

### Compact proposal distillation

The 268 frozen target trajectories supplied 52,664 valid training sequence starts, 6,093 held-out target argmax labels, and 1,427 held-out autoregressive chain starts. A 128-dimensional recurrent head trained for 800 updates exported to a 2,576,716-byte Q8_0 proposal. It matched 1,005/6,093 target decisions (16.49%), with a mean verified chain of 0.163 over three draft positions. The 256-dimensional variant distilled a low-rank detached MTP latent representation, using training-only PCA and teacher output initialization. The best validation checkpoint was step 5,250 of 6,000 updates. Its 4,673,636-byte Q8_0 export predicted 1,862/6,093 target decisions (30.56%); its mean verified chain was 0.474. At confidence 0.8, it proposed on 1,575/6,093 positions, of which 1,051 matched. These are simulated quantized proposal-only results. The original detached MTP head screened at approximately 70% on the existing validation panel. The compact models have substantially lower acceptance.

A separate training-only reduced-rank logit projection of the teacher matched 1,949, 2,702, 3,098, 3,335 and 3,653 of the same 6,093 held-out target decisions at widths 128, 256, 384, 512 and 768. The original teacher restricted to the same observed 6,770-token proposal vocabulary matched 4,062. The larger widths raise the proposal storage requirement. The compression screen measures teacher decision retention on those inputs. [128-dimensional receipt](../research/receipts/workstation-tiny-proposal-128.json), [256-dimensional receipt](../research/receipts/workstation-tiny-proposal-distilled-256.json), [projection screen](../research/receipts/workstation-tiny-teacher-projection.jsonl).

The 256-dimensional head was also screened in the native engine on the Threadripper workstation using the same quantized target payload, a 32,768-token context, four generation threads, eight batch threads, and six normal-sampling requests including cached follow-ups. The experimental path replaces detached MTP catch-up and draft computation with the Q8_0 head when suffix lookup abstains. The original verifier and sampler retain full target authority. Plain generation measured 15.65 committed TPS, fixed detached hybrid 24.05, and compact hybrid 18.09. All 12 candidate output trajectories matched the six plain references. Mean request wall time was 5.68, 4.44 and 5.27 seconds respectively. The compact hybrid was rejected in favor of the existing fixed hybrid research candidate. [Workstation native screen](../research/receipts/workstation-tiny-native-sampling.jsonl).

### Block diffusion proposal rescreen

The earlier compact DFlash pilot used the pre-alignment workstation target payload. A new normal-sampling screen used the verified installed payload and the safe native verifier on the same Threadripper workstation, with the six cached-turn cases from the compact proposal experiment. Indexed suffix lookup was followed by detached DFlash2 proposals using the Q2 attention draft at depths four and sixteen and the Q4 attention draft at depth eight. All 18 candidate trajectories matched the original reference. The three arms committed 17.07, 13.27 and 11.69 TPS respectively, compared with 24.05 TPS for the existing fixed hybrid. They were rejected for lower throughput. [Block diffusion receipt](../research/receipts/workstation-full-target-dflash-normal.jsonl).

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
