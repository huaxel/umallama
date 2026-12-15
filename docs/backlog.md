# Feature backlog

**Updated:** 2026-12-15

Prioritized work on top of upstream `llama.cpp`, adapted from the Strix Halo and
local inference ecosystem (`strix-llama`, `Gufo`, `Strata`) and from our own
profiles. Every item is meant to stay candidate-PR ready and modular.

## Principles

1. **Candidate-PR ready:** upstream-compatible style, minimal diff, no invasive
   changes to core GGML tensor graphs.
2. **Modular decoupling:** storage tiering and agentic features live in
   `common/` or behind non-invasive hooks.
3. **Measured on AMD APU hardware:** Strix Halo / RDNA 3.5 / `gfx1151`, where
   unified memory and shared CPU/GPU address space yield disproportionate gains.

## Completed

| Item | Where | Verification |
| --- | --- | --- |
| Native BF16 KV-cache FlashAttention on RDNA 3/3.5/4 (`517ebcaf5`) | `ggml/src/ggml-cuda/fattn-tile*` | FlashAttention operator suite, 7732/7732 |
| Atomic agentic cancellation and slot rollback (`5e18a39e2`) | `tools/server/server-context.cpp`, `server-queue.cpp` | `test_slot_cancel_atomic_rollback` |
| Dynamic context-thresholded KV cache quantization (`09dcf4931`) | `llama_context_params.kv_quant_threshold`, `--kv-quant-threshold` | `test-arg-parser` |
| Asynchronous MoE expert overlap and prefetching (`bd6ad9c97`) | `src/llama-moe-residency.*`, `--moe-prefetch` | `test-moe-residency` |

## Active

Measurements and dead-end notes for each item live in its `TODO-*` file.

| Work | Leverage measured so far | Blocker or next step |
| --- | --- | --- |
| Vulkan `CONCAT_TAIL` elision on Qwen4 (`TODO-203cf75a`) | CONCAT 15.4 ms per 1024-token chunk, ~2.6% of prefill | the parked matcher targets a graph shape the rollback snapshot path never builds; diagnose the per-split optimize view before retouching the matcher |
| HC up-mix kernel (`TODO-2402bf8d`) | 1.9x HaloBox at the identical shape, 3.1% of prefill | self-contained kernel work |
| HC post-gate + RMS norm fold (`TODO-dbf1de36`) | the pair is 9.1% of a chunk; the fused kernel is capped at 2.2% | needs LDS staging of four streams and a fused-vs-unfused oracle first |
| ROCm decode: collapse the HC site per layer (`TODO-282b9e6c`) | 345 of 1141 dispatches per token remain | up/down GEMM epilogues broke numerics before; write the fused-vs-unfused numeric test first |
| Conv-window transpose (`TODO-d9e8a24a`) | blocked, not slow: `ggml-alloc` aliases `conv dst` with `cat` | allocator aliasing work, not a kernel change |
| Deep-context GTT cliff (`TODO-1a4a2deb`) | `pp4096` at d≥64K sometimes peaks 47-49 GiB GTT and is OOM-killed where 26-27 GiB runs succeed | sample `mem_info_gtt_used` on a quiet box, then bisect fusions and mmap |

Closed items are kept as records, including the negative results, so a rejected
idea is not re-measured: `project-todo list --all` shows them with their
measurements.
