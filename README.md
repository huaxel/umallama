# UmaLLama

UmaLLama is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) for
local LLM inference on AMD APU hardware: integrated GPUs, handhelds, and
systems with shared memory. It tracks upstream `llama.cpp` and adds persistent
KV caching, MoE memory management, and Vulkan optimizations for APUs.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Upstream: ggml-org/llama.cpp](https://img.shields.io/badge/upstream-ggml--org%2Fllama.cpp-orange.svg)](https://github.com/ggml-org/llama.cpp)

## Features

### Persistent SSD KV cache

The server can keep conversation state across restarts in a three-tier cache:
hot state in RAM, idle state in RAM until memory pressure pushes it to disk,
and cold state on disk. Checkpoints are scoped to the loaded model, build, and
cache settings. Kernel readahead (`posix_fadvise` on Linux, `readahead` on
macOS) overlaps disk I/O with CPU work.

A global system prompt cache keyed by prompt prefix tokens skips repeated
prompt evaluation across conversations, including recurrent state for hybrid
MoE/SSM models. Hybrid models also support restoring recurrent state without
attention cells through `llama_memory_seq_rm_attn_only`.

### Host-memory prompt cache

`--cache-ram` keeps an in-memory ring of serialized KV state for multiple
server slots. With `--parallel > 1`, idle slots accumulate divergent state and
longest-common-prefix matching hot-swaps between tasks. With a single slot,
the RAM round-trip is skipped and the in-memory checkpoint ring handles prefix
restores.

### MoE expert management

Four subsystems support models larger than physical RAM:

- Activation tracking via `/expert-stats`, `/expert-tracking`, and
  `llama_expert_stats_get`.
- `madvise`-based residency (`--moe-expert-residency`) keeps hot experts in
  RAM while cold experts stay in the mmap'd file.
- Host-RAM offload (`--cpu-moe`, `--n-cpu-moe`) routes MoE FFN weights to host
  memory while leaving attention on the GPU.
- Co-activation tracking persists a per-layer expert co-activation matrix to
  prewarm correlated experts together.

### User isolation

Requests can carry a `llama_user_id` to isolate checkpoints under a `u/`
namespace and enforce a per-user concurrency limit with HTTP 429 responses.
Server slots use affinity to keep a user's cached state on the same slot.

### Vulkan and APU optimizations

- DeepSeek-V4 Lightning Indexer with a cooperative-matrix prefill variant.
- DeepSeek-V4 hyper-connection fusion (`DSV4_HC_*`) and Qwen4 HC norm folding.
- Flash Attention scratch dequantization with a host-RAM safety check on UMA
  systems.
- Submission batching limits (`GGML_VK_NODES_PER_SUBMIT`,
  `GGML_VK_MAX_MB_PER_SUBMIT`).
- Optional short F32 `GET_ROWS` and wide `ARGMAX` workgroups.

### Models and utilities

DFlash speculative drafting support (including Laguna drafters), native
Laguna-S-2.1 support, `common::host_available_ram()`, and CPU ISA detection
used by the parent project's build scripts.

## Building

For the complete setup (runner scripts, GPU detection, benchmarks, GTT
configuration), use the [parent project](https://github.com/fewtarius/llama-ai):

```bash
git clone --recurse-submodules https://github.com/fewtarius/llama-ai.git
cd llama-ai
./scripts/rebuild.sh
```

To build the inference engine directly:

```bash
# Vulkan backend on Linux AMD APU/GPU
cmake -B build -DGGML_VULKAN=ON
cmake --build build --config Release -j$(nproc)
```

All standard `llama.cpp` build options are supported. UmaLLama adds no build
flags; its features are configured at runtime.

## Benchmarks

### Strix Halo (Nimo Axis N161)

Radeon 8060S, Vulkan backend. Speedup is cold `prompt_ms` divided by warm
`prompt_ms`, where the warm path restores the prefix from the SSD cache.
Additional results are in the
[parent project benchmarks](https://github.com/fewtarius/llama-ai#benchmarking).

| Model | Cold TTFT | Warm TTFT | Speedup | Gen t/s |
|-------|----------:|----------:|--------:|--------:|
| DeepSeek-V4-Flash-0731 UD-IQ3_XXS (256x8.4B MoE, Lightning Indexer) | 97.0s | 0.34s | **282x** | 6.3-17.5 |
| MiniMax-M2.7 Q2_K_XL (256x4.9B MoE) | 60.3s | 3.19s | **19x** | 12.0-17.2 |
| Qwen3-235B-A22B Thinking-2507 IQ2_M (235B-A22B MoE) | 100.5s | 1.04s | **96x** | 10.6-13.6 |
| Qwen3.5-122B-A10B Q5_K_M (122B-A10B MoE, Mamba hybrid) | 52.9s | 0.31s | **171x** | 9.5-10.6 |
| Qwen3.5-122B-A10B UD-Q4_K_XL (122B-A10B MoE, Mamba hybrid) | 53.5s | 0.28s | **189x** | 23.5-32.7 |
| gpt-oss-120b Q8_K_XL (120B MoE) | 25.0s | 0.24s | **104x** | 18.2-19.9 |
| Qwen3-Coder-Next Q8_K_XL (512x2.5B MoE, Mamba hybrid) | 48.5s | 0.22s | **221x** | 18.9-19.9 |
| Qwen3.6-35B-A3B Q8_K_XL (35B-A3B MoE, Mamba hybrid) | 20.5s | 0.14s | **149x** | 14.2-17.5 |
| GLM-4.7-Flash Q8_K_XL (64x2.6B MoE, MLA) | 85.5s | 0.18s | **478x** | 13.9-20.3 |
| gemma-4-26B-A4B Q5_K_M (26B-A4B MoE, sliding window) | 16.7s | 0.14s | **123x** | 14.0-14.7 |
| Qwen3.6-27B Q8_K_XL (27B dense, Mamba hybrid) | 85.3s | 0.36s | **238x** | 4.7-4.8 |
| Laguna-S-2.1 Q4_K_XL (256x4.5B MoE, DFlash target) | 50.0s | 0.48s | **104x** | 11.2-16.9 |
| gpt-oss-20b Q6_K_XL (20B MoE) | 11.1s | 0.10s | **112x** | 22.3-23.8 |

### Ayaneo Flip KB

Radeon 780M, 32 GB unified memory, Vulkan backend.

| Model | Cold TTFT | Warm TTFT | Speedup | Gen t/s |
|-------|----------:|----------:|--------:|--------:|
| gemma-4-26B Q5_K_M (26B, dense) | 63.8s | 0.46s | **138.4x** | 14-17 |
| gpt-oss-20b Q6_K_XL (20B, 3.6B active MoE) | 45.9s | 0.24s | **193.5x** | 25-31 |
| Qwen3.6-35B-A3B Q4_K_XL (35B, 3B active MoE) | 70.9s | 0.38s | **187.9x** | 19-24 |

## CLI flags

### SSD cache

| Flag | Default | Description |
|------|---------|-------------|
| `--cache-ssd PATH` | off | Enable the SSD-backed KV cache |
| `--cache-ssd-checkpoints N` | 64 | Max checkpoints per slot |
| `--cache-ssd-max-cold N` | 0 | Max cold-tier checkpoints (0 = unlimited) |
| `--cache-ssd-max-conversations N` | 16 | Max conversation directories |
| `--cache-ssd-hot-ram N` | auto | Hot-tier RAM budget in MiB (0 = auto) |
| `--cache-ssd-warm-ram N` | auto | Warm-tier RAM budget in MiB (0 = auto) |
| `--cache-ssd-cold-maxsize N` | 0 | Global cold-tier size cap in MiB (0 = unlimited); exceeding it evicts oldest conversations |
| `--cache-ssd-no-fsync` | off | Skip fsync on checkpoint writes (benchmarking only; `LLAMA_ARG_NO_FSYNC=1`) |
| `--cache-ssd-system-prompts N` | 8 | Max global system prompt cache entries |
| `--cache-ssd-system-max-days N` | 30 | Expire system prompt entries unused for N days |

### Host-memory prompt cache

| Flag | Default | Description |
|------|---------|-------------|
| `--cache-ram N` | 8192 | Host prompt cache in MiB; `0` disables, `-1` unlimited |
| `--cache-idle-slots` | enabled | Save idle slots to the prompt cache on a new task |
| `--parallel N` | 1 | Number of server slots |

### User isolation

| Flag | Default | Description |
|------|---------|-------------|
| `--max-concurrent-per-user N` | 0 | Per-user slot cap (0 = unlimited) |

Pass `llama_user_id` in the request body (OpenAI SDK:
`extra_body={"llama_user_id": "..."}`). It must match
`^[a-zA-Z0-9\-_]+$` and be at most 512 characters.

### Vulkan tuning

| Flag | Default | Description |
|------|---------|-------------|
| `GGML_VK_NODES_PER_SUBMIT` | 64 | Submission node limit (overrides `GGML_VK_MAX_NODES_PER_SUBMIT`) |
| `GGML_VK_MAX_MB_PER_SUBMIT` | 8192 | Estimated submission traffic limit in MiB; `0` disables |
| `GGML_VK_NO_FA_SCRATCH_TRANSPOSE` | unset | Disable Flash Attention scratch packing |
| `GGML_VK_FA_SCRATCH_SAFETY_MB` | 1024 | Host RAM to leave free when growing Flash Attention scratch on UMA |
| `GGML_VK_FA_SCRATCH_FORCE` | unset | Bypass the UMA host-RAM check |
| `GGML_VK_FA_QTOK_FOLD_DISABLE` | unset | Disable GQA query-token folding |
| `GGML_VK_GET_ROWS_SHORT` | unset | Opt in to packed short F32 gathers (up to 32 columns, at least 4 indices) |
| `GGML_VK_ARGMAX_WIDE` | unset | Opt in to wider GPU argmax for 1-4 rows of at least 32,768 logits; ties may choose differently |

The two opt-in flags are enabled by setting the variable (even to `=0`) and
disabled by unsetting it and restarting. See
[measurements and reproduction](docs/patch-set-status.md#halobox-vulkan-workgroup-experiments).

### MoE expert residency and offload

| Flag | Default | Description |
|------|---------|-------------|
| `--moe-expert-residency` | disabled | Track MoE activations and use `madvise` to keep hot experts in RAM; requires `--load-mode mmap` |
| `--moe-resident-per-layer N` | 32 | Max hot experts per MoE layer |
| `--moe-prewarm-top-k N` | 16 | Experts to prewarm per layer at startup (0 disables) |
| `--moe-residency-debug [on\|off]` | off | Linux only; periodically sample physical residency with `mincore()` |
| `--moe-residency-debug-interval N` | 64 | Decodes between `mincore()` samples |
| `--cpu-moe` | disabled | Route all MoE FFN expert tensors to host RAM via `tensor_buft_overrides` |
| `--n-cpu-moe N` | 0 | Route only the first N MoE layers' experts to host RAM |

Environment equivalents: `LLAMA_ARG_MOE_EXPERT_RESIDENCY`,
`LLAMA_ARG_MOE_RESIDENT_PER_LAYER`, `LLAMA_ARG_MOE_PREWARM_TOP_K`,
`LLAMA_ARG_MOE_RESIDENCY_DEBUG`, `LLAMA_ARG_MOE_RESIDENCY_DEBUG_INTERVAL`,
`LLAMA_ARG_CPU_MOE`, `LLAMA_ARG_N_CPU_MOE`.

See [docs/moe-expert-residency.md](docs/moe-expert-residency.md) for details.

## MoE API

### HTTP endpoints

`GET /expert-stats` returns per-layer activation counts, frequencies, and token
counts. `POST /expert-tracking` enables or disables tracking and resets
counters:

```json
{"enabled": true, "reset": true}
```

### C API

```c
llama_expert_tracking_enable(ctx, true);

struct llama_expert_stats stats;
llama_expert_stats_get(ctx, /*layer=*/0, &stats);
llama_expert_stats_reset(ctx);

int32_t n_expert      = llama_model_n_expert(model);
int32_t n_expert_used = llama_model_n_expert_used(model);
```

```c
struct llama_moe_residency_config cfg = llama_moe_residency_config_default();
cfg.max_resident_per_layer = 32;
cfg.prewarm_top_k          = 16;
llama_moe_residency_enable(ctx, &cfg);

struct llama_moe_residency_stats rs;
llama_moe_residency_stats_get(ctx, &rs);
llama_moe_residency_disable(ctx);
```

## Documentation

- [Ecosystem and upstream strategy](docs/ecosystem-and-upstream-strategy.md)
- [Feature backlog](docs/backlog.md)
- [User isolation design](docs/development/user-isolation-design.md)
- [MoE expert residency](docs/moe-expert-residency.md)
- [Patch-set status](docs/patch-set-status.md)
- [Upstream llama.cpp](https://github.com/ggml-org/llama.cpp)

## Upstream relationship

UmaLLama merges upstream `llama.cpp` regularly and keeps fork-specific
subsystems in separate modules where possible. Features that land upstream are
dropped in favor of the upstream implementation. See
[AGENTS.md](AGENTS.md) and [docs/patch-set-status.md](docs/patch-set-status.md)
for carry status and development notes.

## License

UmaLLama is MIT licensed, matching upstream `llama.cpp` (see [LICENSE](LICENSE)).
The MoE expert residency and co-activation subsystems
(`src/llama-moe-residency.*`, `src/llama-moe-coact.*`) are
GPL-3.0-or-later, Copyright (c) 2026 fewtarius.

The [llama-ai parent project](https://github.com/fewtarius/llama-ai) is
GPL-3.0-or-later for source and CC-BY-NC-SA-4.0 for documentation. ROCm
components carry AMD's license (see `licenses/roc*` in the ROCm SDK bundle
downloaded by `scripts/rebuild.sh`).
