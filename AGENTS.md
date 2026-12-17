# AGENTS.md

**Version:** 3.0
**Date:** 2026-09-05
**Purpose:** Technical reference for UmaLLama development (methodology in `.clio/instructions.md`)

> [!NOTE]
> These apply to ggml-org/llama.cpp, ignore these if you are operating in a different repository or fork.

---

## Project Overview

**UmaLLama** is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) focused on performance optimization for AMD APU hardware. It tracks upstream master through periodic merges, then layers on its own divergent work.

- **Languages:** C11 (ggml core), C++17 (llama engine, common utilities), GLSL (Vulkan shaders), Python (conversion scripts, GGUF tooling)
- **Build system:** CMake 3.14+
- **Architecture:** Modular C library with multi-backend hardware acceleration (CPU, Vulkan, CUDA, Metal, HIP, etc.) plus UmaLLama-specific subsystems
- **License:** MIT (same as upstream `llama.cpp`, Copyright (c) 2023-2026 The ggml authors)
- **Upstream:** <https://github.com/ggml-org/llama.cpp>
- **Parent project:** [fewtarius/llama-ai](https://github.com/fewtarius/llama-ai) — runner scripts, GPU detection, benchmark harness

### UmaLLama-specific subsystems

| Subsystem | Location | Description |
|-----------|----------|-------------|
| Persistent SSD-backed KV cache | `common/kv-ssd-cache.cpp`, `common/kv-ssd-system-cache.cpp`, `tools/server/server-context-ssd-manager.cpp` | Three-tier (hot/warm/cold) on-disk KV cache with conversation hashing |
| MoE expert residency | `src/llama-moe-residency.cpp` | madvise-based expert paging for models larger than RAM |
| MoE expert co-activation tracking | `src/llama-moe-coact.cpp` | Persists expert co-activation matrix for prewarm ordering |
| MoE expert activation tracking | C API in `include/llama.h` | Real-time per-layer expert activation counts via `/expert-stats` |
| User isolation | `include/llama.h`, server integration | `user_id` parameter, per-user concurrency cap, slot affinity |
| System prompt cache | `common/kv-ssd-system-cache.cpp` | Cross-conversation system prompt reuse with recurrent state |
| Hybrid MoE checkpoint restore | `src/llama-kv-cache*.cpp`, `src/llama-memory-recurrent.cpp` | Attention-only KV clearing, recurrent state preservation |
| DFlash framework | `src/models/dflash.cpp` | Generic decoder contract for target-architecture-specific drafting |
| Laguna-S-2.1 | `src/models/laguna.cpp` | Sigmoid-routed MoE with shared expert and softplus attention gate |
| DSV4 KV cache | `src/llama-kv-cache-dsv4.cpp` | DeepSeek-V4 sparse attention KV cache variant |
| DSA KV cache | `src/llama-kv-cache-dsa.cpp` | DeepSeek sparse attention KV cache variant |
| Hybrid memory types | `src/llama-memory-hybrid*.cpp`, `src/llama-memory-recurrent.cpp` | Hybrid SSM/attention memory management |
| Host RAM utility | `common/host-ram.h`, `common/host-ram.cpp` | Cross-platform available-RAM query |
| Vulkan FA scratch gate | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Quantized-KV FA dequant-once with host-RAM safety check |

---

## Quick Setup

```bash
# Clone (with submodules for ggml)
git clone --recurse-submodules https://github.com/huaxel/UmaLLama.git
cd UmaLLama

# Build (Vulkan on Linux AMD, Metal on macOS, default CPU elsewhere)
cmake -B build -DGGML_VULKAN=ON
cmake --build build --config Release -j$(nproc)

# Run the server
./build/bin/llama-server -m /path/to/model.gguf

# Run CLI chat
./build/bin/llama-cli -m /path/to/model.gguf
```

> For end-to-end usage (runner scripts, GPU detection, benchmark harness, GTT configuration), use the [parent project](https://github.com/fewtarius/llama-ai) which builds UmaLLama with the right cmake flags automatically.

---

## Architecture

```
                    include/llama.h (Public C API)
                          |
                    src/llama.cpp (API implementation)
                          |
    +----------+----------+----------+----------+----------+
    |          |          |          |          |          |
   src/       src/       src/       src/       src/       src/models/
   llama-     llama-     llama-     llama-     llama-     (per-arch)
   model      context    sampler    kv-cache   memory
    |                        src/llama-moe-residency.cpp
   common/                   src/llama-moe-coact.cpp
   (utilities)               common/kv-ssd-*.cpp
   common/host-ram.{h,cpp}   tools/server/server-context-ssd-manager.cpp
   common/arg.cpp            common/kv-ssd-system-cache.cpp
   common/sampling.cpp       common/preset.cpp
                             common/reasoning-budget.cpp
    ggml/ (Tensor library, Git submodule)
    |
    +----+----+----+----+----+----+----+----+
    |    |    |    |    |    |    |    |    |
   CPU CUDA Metal Vulkan SYCL HIP OpenCL ...
```

### Key modules

| Module | Purpose |
|--------|---------|
| `include/llama.h` | Public C API (includes UmaLLama extensions: MoE tracking, residency, user isolation) |
| `src/llama.cpp` | Core API implementation |
| `src/llama-model.cpp` | Model loading, architecture dispatch |
| `src/llama-context.cpp` | Inference context, graph evaluation, expert activation tracking, residency touch hook |
| `src/llama-kv-cache*.cpp` | KV cache implementations (standard, ISWA, MSA, DSV4, DSA, recurrent) |
| `src/llama-memory*.cpp` | Memory types (hybrid, recurrent, hybrid-iswa) |
| `src/llama-moe-residency.cpp` | MoE expert residency management |
| `src/llama-moe-coact.cpp` | MoE expert co-activation tracking |
| `src/models/*.cpp` | Per-model architecture implementations (130+ models) |
| `common/kv-ssd-cache.cpp` | Persistent SSD-backed KV cache |
| `common/kv-ssd-system-cache.cpp` | Cross-conversation system prompt cache |
| `tools/server/server-context-ssd-manager.{h,cpp}` | Server integration of the SSD cache (tiering, caps, conversation/user routing) |
| `common/host-ram.{h,cpp}` | Cross-platform available-RAM query |
| `common/arg.cpp` | CLI argument parsing (includes UmaLLama flags) |
| `common/sampling.cpp` | Token sampling strategies |
| `common/speculative.cpp` | Speculative decoding (Eagle3, DSpark, DFlash, MTP) |
| `ggml/` | Tensor library with backends (submodule) |

### Directory structure

| Path | Purpose |
|------|---------|
| `include/` | Public C API headers (`llama.h`, `llama-cpp.h`) |
| `src/` | Core llama library (model loading, inference, sampling, KV cache) |
| `src/models/` | Per-model architecture implementations |
| `src/llama-moe-residency.cpp` | MoE expert residency |
| `src/llama-moe-coact.cpp` | MoE expert co-activation tracking |
| `common/` | Shared utilities (arg parsing, sampling, chat, Jinja, PEG parser) |
| `common/kv-ssd-cache.cpp` | SSD-backed KV cache |
| `common/kv-ssd-system-cache.cpp` | System prompt cache |
| `common/host-ram.{h,cpp}` | Host RAM query |
| `ggml/` | ggml tensor library (submodule: backends, quantization, graph execution) |
| `tools/` | Executable tools (server, CLI, bench, quantize, perplexity) |
| `tools/server/` | OpenAI-compatible HTTP server |
| `tests/` | CTest-based C++ unit tests |
| `gguf-py/` | Python GGUF reader/writer library |
| `vendor/` | Vendored dependencies (cpp-httplib, nlohmann/json, miniaudio, stb) |
| `docs/` | Documentation (build guides, architecture, development) |
| `cmake/` | CMake modules and helpers |
| `ci/` | CI run scripts |
| `app/` | Unified `llama` binary target (intentionally not built in the default UmaLLama configuration) |
| `reference/` | Gitignored. Vendored reference checkouts for diff/audit (upstream `llama.cpp`, `strix-halo-llamacpp`) |

---

## Code Style

UmaLLama follows upstream `llama.cpp` conventions — do not deviate.

- **C++17** standard, **C11** for ggml core
- **4 spaces** indentation, no tabs
- **LF line endings**, UTF-8 encoding
- **Vertical alignment** for readability
- Brackets on same line: `if (cond) {`
- Pointer/reference alignment: `void * ptr`, `int & a`
- `snake_case` for functions, variables, and types
- Naming optimizes for **longest common prefix** (e.g., `number_small`, `number_big`)
- Sized integer types in public API: `int32_t`, `uint32_t`
- Declare structs as `struct foo {}` not `typedef struct foo {} foo`
- In C++ omit `struct`/`enum` keyword when unnecessary
- Avoid templates, fancy STL constructs — use basic `for` loops
- Keep it simple, minimal dependencies

**Formatting:** Use `.clang-format` (clang-tools v15+) when in doubt.

**EditorConfig:** Root `.editorconfig` enforces: spaces, indent 4, LF, UTF-8, trailing whitespace trimmed.

### UmaLLama-specific conventions

- UmaLLama additions are marked with `SPDX-License-Identifier: GPL-3.0-or-later` and `Copyright (c) 2026 fewtarius` at the top of each file
- Vulkan shader dispatch code that is env-gated should use the `GGML_VK_DISABLE_*` / `GGML_VK_*` naming convention
- UmaLLama C API functions in `include/llama.h` should use the `llama_` prefix and be grouped with other UmaLLama extensions (after the upstream API section)
- MoE-related code should reference `docs/moe-expert-residency.md` for architecture context
- **Do not** write `Assisted-by:` in commit messages — this is a fork, commits go directly to the UmaLLama git history

---

## Module Naming Conventions

| Prefix | Purpose | Examples |
|--------|---------|----------|
| `llama-*` | Core llama modules | `llama-model`, `llama-context`, `llama-sampler` |
| `ggml-*` | ggml backend modules | `ggml-cpu`, `ggml-cuda`, `ggml-metal`, `ggml-vulkan` |
| `test-*` | Test files | `test-backend-ops`, `test-tokenizer-0`, `test-sampling` |
| `llama-moe-*` | UmaLLama MoE subsystems | `llama-moe-residency`, `llama-moe-coact` |

Source files follow the pattern: `src/llama-{module}.cpp` / `src/llama-{module}.h`

---

## Testing

### C++ unit tests (CTest)

```bash
cmake -B build -DLLAMA_BUILD_TESTS=ON
cmake --build build -j$(nproc)
cd build && ctest --output-on-failure
```

Run a specific test binary:

```bash
./build/bin/test-backend-ops
./build/bin/test-sampling
./build/bin/test-tokenizer-0
```

### UmaLLama-specific test coverage

| Test | What it covers |
|------|----------------|
| `test-backend-ops` | ggml operator consistency across backends — **must pass for Lightning Indexer, DSV4_HC, concat_transpose, and mul_mat_id changes** |
| `test-sampling` | Token sampling correctness |
| `test-tokenizer-0` | Tokenizer roundtrip tests |
| `test-chat-template` | Chat template rendering |
| `test-grammar-parser` | GBNF grammar parsing |
| `test-quantize-fns` | Quantization function correctness |

### Vulkan shader testing

The Lightning Indexer shader is validated by `test-backend-ops` on Strix Halo (gfx1151, RDNA3.5, Vulkan 1.4, RADV Mesa 26.2). Before changing `lightning_indexer.comp` or its dispatch in `ggml-vulkan.cpp`:

1. Run `test-backend-ops` and verify all cases pass (was 0/108 before the init-order fix — see [vulkan-init-order.md](docs/vulkan-init-order.md))
2. Test with DeepSeek-V4-Flash IQ3_XXS on a RADV APU to confirm no "Lightning Indexer is not supported" warning
3. Verify dispatch against the current upstream shader interface; older subgroup-size rules are historical

### Python tests

```bash
cd gguf-py && python -m pytest tests/
python tests/test-tokenizer-0.py
```

Chat template and parser:
- [PEG parser](docs/development/parsing.md) - alternative to regex that llama.cpp uses to parse model's output
- [Auto parser](docs/autoparser.md) - higher-level parser that uses PEG under the hood, automatically detect model-specific features
- [Jinja engine](common/jinja/README.md)

Testing:
- [Slice model](skills/slice-model/SKILL.md) - build a small slice (few layers/experts) of a big HF model without downloading the full weights, to test conversion and inference
---
### Benchmarking

Use `llama-bench` for parameter sweeps. For end-to-end cache performance benchmarks, use the parent project's `scripts/benchmark.sh` which drives `llama-server` via HTTP and measures cold/warm TTFT.

Prefill throughput improves with `-ub` (ubatch), though by less than the obvious model predicts. A
1024-token chunk touches every MoE expert, so a larger ubatch amortizes that DRAM traffic over more
tokens; the MoE matmuls were ~16% of a deep-context chunk, which would suggest ~8% from doubling the
ubatch, but only ~2.5% materializes, so other per-ubatch costs grow alongside the saving. Measured
on Qwen4-35B-A3B (Vulkan, gfx1151, pp4096, `-b 4096`, `-fa 1`, q8_0 KV, r=1 per cell, one arm at a
time on a quiet box):

| `-ub` | d=0    | d=16K  | d=32K  | d=64K  | d=98K  |
|------:|-------:|-------:|-------:|-------:|-------:|
|   512 | 1709   |        |        |        |        |
|  1024 | 1751   |  1287  |  1102  |  871   |  752   |
|  2048 | 1795   |  1336  |  1076  |  878   |  756   |
|  4096 | 1785   |  1325  |        |  880   |        |

The gain does **not** grow with depth: it is +2.5% at d=0 and +3.8% at 16K, is within noise or
slightly negative at 32K, and is worth ~1% or less from 64K onward, where attention rather than
expert re-reads dominates. `-ub 4096` adds nothing over 2048 at any depth measured. So the 1024
that the preset uses is the right default: raising it trades real memory for a shallow-prompt win
of a few percent.

Memory is the reason to be careful. Loading this model at a 131072-token context peaked at 24.9 GiB
of GTT with `-ub 1024` and 27.0 GiB with 4096, and at 98K depth the 2048 arm reached 49.4 GiB twice
and was OOM-killed on this 62 GiB box, while 1024 stayed at 26.5 GiB. A later identical 2048 run
completed at 756 t/s, so that configuration sits at the memory edge rather than failing
deterministically. Do not raise `-ub` for a long-context preset without measuring peak GTT at the
preset's own context size. `llama-bench` cannot apply speculative decoding, so any tg figure it
prints is the no-draft arm.

Measured facts and rejected tuning levers on this box (all Qwen4-35B-A3B, Vulkan, gfx1151, q8_0 KV):

- **KV type at depth.** f16 KV is not a long-context option here: at pp4096/d=64K it peaked at
  48.1 GiB and was OOM-killed where q8_0 ran at 25.6 GiB and 837 t/s. q8_0 is the right choice for
  long documents; f16 is only attractive when a shallow context leaves the memory free.
- **Submission granularity.** `GGML_VK_NODES_PER_SUBMIT` 128 and 256 are slower than the default 64
  (1301 and 1280 t/s against 1319 at d=16K), and `GGML_VK_MAX_MB_PER_SUBMIT=0` is within noise
  (1309). The shipped defaults are already at the best point.
- **Decode is weight-bound, not depth-bound.** An earlier sweep put tg128 at 52.4 t/s at d=0, 47.5 at
  d=16K and 46.9 at d=32K, so long context costs about 10% of decode and then flattens and deep
  prefill, not decode, is where context length hurts. The two absolutes for this model disagree,
  though: the only surviving artifact is 37.8 t/s (llama-bench tg48, Q4_K_M, build 86f9620e5), and
  that gap is not a second model hiding in the same note. Per-token volume derived from the GGUF is
  3.25 GB for UD-Q4_K_M and 3.16 GB for UD-Q4_K_XL, within 3% of each other, so the byte count
  cannot produce a 1.4x difference; record the config alongside each figure before comparing them.
- **Decode runs about 3 ms above the sum of its own matmul times, and the matmul path is at 92% of
  the device's streaming peak.** Measured the other way round now — every weight matrix a token
  touches, built at its real type and shape, all in ONE graph at n=1 (`stepmix` with the shape list
  from `qwen4-shapes.py`): 509 matvecs over 2.63 GB run in a best 13.10 ms, i.e. **201 GB/s**, against
  a 218 GB/s peak and against 13.00 ms summed from the per-shape rates. So there is no graph overhead
  and no small-shape penalty worth chasing: the whole penalty from shapes below peak is 0.92 ms, and
  the largest single row in it is `q8_0 m=8192 k=256` at 149 GB/s (+0.38 ms). The budget then closes
  at 19.3 ms with 13.0 ms of dense matvec, ~3.4 ms of expert gather, 0.8 ms of GDN, ~0.9 ms of
  attention and ~1.2 ms of conv, norms, gathers and sampling. This supersedes the 15.77 ms / 63.4 t/s
  figure, which counted `token_embd` as a matvec when it is a row gather, and it retires the claim
  that decode leaves "~20%" in its matvec path: at the 19.3 ms this file actually takes, the matvec
  path is within 8% of what the memory system can do. Per token: 2.63 GB of dense weights including
  the 0.54 GB output head (2.37 ms, 12% of a token on its own), 0.67 GB from 8/256 of the 20.44 GiB
  of experts. Derive these from the GGUF (expert_count, expert_used_count, tensor types) instead of
  estimating, and exclude both `token_embd` and `per_layer_token_embd` — they are row-gathered, and
  counting them as streamed overstates the total about 4x.
- **The expert gather is not a decode defect.** It reaches 175 GB/s over 8 experts and 211 GB/s at
  120 calls in one submit, against 218 GB/s on a 151 MB dense stream. A harness that submits once per
  measurement reports 62-71 GB/s because a 25-30 us submit sits on a 4.7 MB read.
- **A draft token re-reads the whole vocabulary projection.** Each proposed draft runs the entire MTP
  block, `build_lora_mm(model.output, ...)` included, and at the real shape the Q6_K head is 1.86 ms
  per pass (independently probed at 1.87 ms): 3.7 ms of the 44 ms step measured at `n_max 2` and
  5.6 ms at `n_max 3`, before the main pass reads it once more.
- **The row list removes exactly that, and the width is the whole trade.** `--spec-draft-shortlist-n`
  computes only those rows of the head: 132 us for 4096 against 1.87 ms for all 248320. Measured on
  UD-Q4_K_M, Vulkan0, `n_max 3`, 256 tokens at temperature 0, server timings (drafts/accepted, tg):
  whole head 310/151 65.0; 32768 rows 310/151 76.5; 16384 322/147 75.1; 8192 349/138 69.6; 1024
  394/122 61.5. So 13% of the vocabulary is +18% generation with the draft proposals *identical* to
  the whole head, while a narrow list loses more acceptance than the read saves and ends up slower
  than no list at all. Both graphs of a model must honour the list (`build_output_head`), because a
  graph that keeps the whole head while the sampler indexes list entries silently mismaps logits.
- **An MTP step costs about 85% of its bytes at the rate plain decode achieves, so there is no host
  pot to reclaim.** Measured on the same prompt and binary: no-draft decode is 19.53 ms/token over
  3.25 GB = 166 GB/s; a step at `n_max 2` is 36.7 ms over ~5.2 GB (2020+40 MB dense, ~1750 MB of
  3-column expert gather, 417 MB head, plus 2 draft passes of ~474 MB each) = 141 GB/s. The 4-5 ms
  residual per step is ~1.7 ms per emitted token, not the ~16 ms an earlier note extrapolated from
  subtracting a byte floor from a single unlabelled 44 ms measurement. Host-side graph building,
  submission and sampling are therefore worth at most ~9%, and the lever that is actually left is
  bytes per *emitted* token: confirm by the two config gains (depth 2 and the row list) moving
  throughput by 5-13% each while changing no kernel.
- **The optimum draft depth does not move with cheaper drafts, and the packed width is why.** With the
  32768-row list, `n_max` 2/3/4/6 gives 59.8 / 76.5 / 69.9 / 63.8 t/s at 153/151/153/162 accepted, so
  deeper drafting loses throughput even though each draft is now cheap: verify at `n_max 4` is five
  columns against the four the MoE vec path packs (`temp[NUM_COLS][NUM_ROWS]`), and `n_max 6` pays for
  two more passes to gain nine tokens.

  That depth result was prompt-specific, and three prompt types reverse the served value. Same file
  and binary, 200 tokens each at temperature 0 (code / prose / math, mean):

  | config | code | prose | math | mean |
  |---|---:|---:|---:|---:|
  | `n_max 2` | 75.6 | 57.7 | 75.8 | **69.7** |
  | `n_max 2` + 32768-row list | 84.7 | 65.3 | 85.8 | **78.6** |
  | `n_max 3` | 65.6 | 59.0 | 70.7 | 65.1 |
  | `n_max 3` + 32768-row list | 78.2 | 63.7 | 81.9 | 74.6 |

  `n_max 2` wins on every prompt except prose without the list (-1.3 t/s), by 5-7% on the mean.
  The reason is visible in acceptance: at `n_max 3` the third draft is proposed 47 more times and
  buys 3 accepted tokens, and a draft pass costs ~5 ms whether or not it lands. So the depth optimum
  follows the drafter's *marginal* acceptance, not its mean, and a low-acceptance workload (prose,
  54%) is where depth hurts most.

  That table is Qwen4 and it does not transfer to the model this box actually serves. Qwen3.6-35B-A3B-MTP
  UD-Q4_K_M, same binary and flags, two interleaved rounds of 256 tokens per workload at temperature 0
  (paired means):

  | config | code | prose | math | mean |
  |---|---:|---:|---:|---:|
  | `n_max 3` (served) | 101.97 | 87.51 | 113.27 | **100.92** |
  | `n_max 2` | 96.56 | 88.14 | 106.97 | 97.22 |

  `n_max 3` wins 5.6% on code and 5.9% on math and ties prose, because acceptance here is much higher
  (74.3 / 60.7 / 84.3% against Qwen4's ~54-65%). So the optimum follows marginal acceptance *for that
  model* and has to be measured per model: do not move a preset from 3 to 2 on the strength of the
  Qwen4 table, which would cost ~4% on this one.
- **Draft depth changes the generated text; the row list usually does not.** At fixed depth the
  32768-row list reproduced the whole-head continuation exactly on the pytest prompt and on a
  2618-token prompt, but diverged by 2 characters on the code prompt at `n_max 3` - it caps which
  tokens the sampler can select, so exactness holds only while the argmax stays inside the list.
  Depth differs by construction: verifying 3 columns instead of 4 changes the matmul shapes, so the
  same prompt gives 663 characters at `n_max 2` against 671 at `n_max 3`, both valid greedy
  continuations. Treat both as numerics-level changes, not behaviour-preserving ones.
- **The list holds at depth.** 2618-token prompt, 128 tokens out: whole head 75.5 t/s against 87.4
  with the 32768-row list, drafts 116/88 and generated text identical in both, prefill unchanged
  (1194.9 against 1211.3).
- **And it is worth more on the served model than on Qwen4.** Qwen3.6-35B-A3B-MTP UD-Q4_K_M, `n_max 3`,
  two interleaved rounds of 256 tokens per workload at temperature 0, so this is the actual deployment
  target rather than the research model:

  | rows | code | prose | math | mean |
  |---|---:|---:|---:|---:|
  | whole head | 101.85 | 87.69 | 113.59 | 101.04 |
  | 32768 | **120.61** | **97.47** | **128.39** | **115.49** |

  That is +18.4 / +11.2 / +13.0%, mean +14.3%, at acceptance 73.7 / 54.4 / 79.6% (down from 74.3 /
  60.7 / 84.3%) — i.e. it pays through the 540 MB head read it removes, not through better drafting.
  Text drifted on prose here (1184 characters against 1093) and held on math, so on this model the
  exactness claim is depth-independent but not prompt-independent.
- **Where that trade flips.** Serving umallama instead of the pinned halo-box release costs prefill
  (0.73x) and gains decode, by more than the 0.974 x 1.14 = 1.11x this bullet first carried. Measured
  properly, warmed, three prompts, two rounds, the MTP flags the preset actually runs, mean tok/s over
  code/prose/JSON: halo-box release 84.0 (35.6 ms/step), umallama master 93.0 (31.7), master + 32768
  rows **109.1** (26.3), slim 83.4 (34.0), slim + rows 102.1 (27.1). The same protocol on the quant the
  preset actually loads (UD-Q4_K_M, the catalog file, no slim arm): halo-box release 88.7 t/s at
  33.8 ms/step, umallama master 97.1 at 30.2, master + 32768 rows **118.2** at 25.6. So the served
  engine's own MTP path is 9.5% behind this tree before the list and 33.2% behind with it, and the list
  is worth +17.3% on the XL file and +21.7% on the production one (it was +14.3% when measured on cold
  requests). It raises tokens per step on that quant rather than spending them: code 2.941 to 3.125,
  JSON 2.985 to 3.125, prose 2.857 to 2.817. Total generation time is then `P/0.73 + D/1.33` against
  `P/1 + D/1`, so umallama wins while `P/D < 0.55`, a much wider band than
  the 0.27 the cold measurements implied, and with prompt caching the effective `P` is the uncached
  delta. That is arithmetic on two measured ratios, not a measurement of a workload, so treat 0.55 as
  the break-even to test against real traffic rather than a fixed rule.
- **Do not disable the codegen epilogues to recover MTP.** `GGML_VK_DISABLE_CODEGEN=1` reads +17% on a
  single cold request and exactly nothing on the second request of the same shape (86.0-86.7 with
  epilogues against 87.2-87.4 without, over 1000 tokens); the cost is shaderc compiles paid once per
  shape per process. The one thing worth doing with it is warming: a discarded first request, or a
  warm-up request from the router after a model load, moves that 1.4 s out of the first user turn.
- **The ranking file is worth ~3 points of the ~17, and 16k rows already carries nearly all of it.**
  Same pytest task: whole head 66.4 t/s; 32768 rows ranked on a Python repo (`strata`) 78.2; the same
  width ranked on C++ (`umallama`) 76.3; and 16384 rows of the Python list 78.2 as well. The reason is
  in `common/speculative-shortlist.h`: rows go to the markers, then to the tokens the sequence has
  *seen* (up to `n_keep()`, three quarters of the budget), and only the rest come from the file, where
  `add()` never gives up the first `n/4` entries. The file's head matters, its tail does not, so any
  sane frequency list captures most of the win and the exact corpus is a ~3 point refinement.
- **Deploy 32768 rows, not 16384, because the width trades acceptance and only 32768 restores it.**
  One binary, one `strata` (Python) ranking file, four workload types it was not built from, 220
  tokens at temperature 0: tg in tok/s with acceptance in brackets, base / 8192 / 16384 / 32768 —
  code 70.1 (60%) / 78.2 (51%) / 80.7 (54%) / **82.9 (58%)**; prose 57.4 (40%) / 64.5 (35%) /
  66.5 (38%) / **66.6 (40%)**; math 76.7 (68%) / 90.2 (66%) / 89.0 (66%) / **89.6 (68%)**; JSON
  69.9 (65%) / 81.7 (65%) / 80.6 (65%) / **82.4 (65%)**. All the way from +12% to +19%, generated
  text byte-identical to the unlisted arm on every workload and every width. 32768 is best or tied
  everywhere and puts acceptance back on the unlifted baseline, so it is the deployable setting:
  the extra head rows cost ~0.18 ms of a ~13 ms step and buy back the acceptance that 8192 and
  16384 lose. A single-workload reading said 16384 was enough; that was measuring one row of this
  table.
- **The shortlist is not a preset edit on the served engine.** `halo-box.service` runs a halo-box
  release, and none of the four under `/opt/halo-box/releases` has `--spec-draft-shortlist` at all
  (`--help | grep -c` is 0 on each), so the flag exists only in this tree. Turning it on in
  production means moving the served engine to umallama's Vulkan build, which buys the +12..+19%
  decode above and costs about 27% of prefill (1440-1655 against halo-box's 2152-2266 on the same
  file and flags). That is a trade to make deliberately, not a flag to add; the shortlist pays off
  once this build is the served one for other reasons.
- **65535 rows is the ceiling, and it used to be a crash.** The row product dispatches one workgroup
  per row on the y axis, so `--spec-draft-shortlist-n 65536` asked for (1, 65536, 1) workgroups on a
  device that allows (4294967295, 65535, 65535) and aborted while the server loaded; 65535 loads.
  `set_logits_rows()` now declines above 65535 with a warning and keeps the whole head. The abort also
  names the pipeline and both grids now, instead of a bare assert: that is what produced those numbers,
  and it needed `pipeline->name.c_str()` because the assert is printf-style.
- **N-gram drafting is the biggest decode win on this box, and it composes with the shortlist.**
  `--spec-type` takes a comma list, and the n-gram drafters cost no weight reads at all. Master's
  binary, Qwen3.6-35B-A3B UD-Q4_K_M, `-ub 1024 -fa 1`, q8_0 KV and draft KV, `n_max 3`, `p_min 0.3`,
  temperature 0, second pass of each prompt, two interleaved rounds, mean tok/s:

  | config | code | prose | json | math |
  |---|---:|---:|---:|---:|
  | `draft-mtp` + 32768 list | 122.7 | 109.9 | 121.2 | 135.0 |
  | `draft-mtp,ngram-mod` | 203.0 | 142.6 | 140.1 | 476.1 |
  | `ngram-mod` alone | 421.2 | 88.0 | 104.6 | 384.9 |
  | `draft-mtp,ngram-mod` + list | **214.8** | **161.1** | **153.9** | **483.1** |

  at 200 output tokens. Over 500 tokens the advantage persists but shrinks as the text becomes novel:
  `draft-mtp` + list 125.3 / 104.8 / 125.9 / 141.0 against `draft-mtp,ngram-mod` + list **141.0 /
  137.5 / 140.5 / 267.8**, i.e. +11 to +90%, mean +38%. The gain tracks repetition, so it is largest
  where the output restates structure (step-by-step maths, thinking scaffolds, code boilerplate) and
  smallest on fresh prose.
- **It is not degenerate copying, and on maths it is text-exact.** The 200-token maths arm produced the
  **same continuation as plain MTP** (`sha 035d289916` in all four configs) at 40 tokens per step
  against MTP's 3.39, which is also the strongest correctness evidence available: 195 drafts were
  accepted with no token divergence from the non-ngram baseline. Code at 200 tokens with the list
  reproduced master's MTP text exactly (`92d107af80`). Prose and JSON continuations differ from the
  MTP-only text; read at 500 tokens they are equally coherent (2.0-2.1 kB, same structure, no loops,
  no verbatim prompt reuse). Do not claim exactness for n-gram: it is a different, valid continuation
  on everything except the maths case.
- **Combining is not a pure fallback, which a source read got wrong.** `common_speculative_draft()`
  loops the impls in `--spec-type` order and stops at the first non-empty draft, so the n-gram drafter
  only drafts when MTP's `p_min 0.3` truncation returns nothing. In practice that is common and its
  drafts are far longer: at 500 tokens `draft-mtp,ngram-mod` proposes 532 drafts to MTP's 462 and
  reaches 3.8-4.3 tokens per step, and on maths it reaches 16.7. The order still matters, since
  `ngram-mod,draft-mtp` would let the n-gram take every step it can fill.
- **32768 rows is the width peak on the served model too, and wider is worse.** The width curve had
  only ever been measured on Qwen4. On the production quant (Qwen3.6-35B-A3B-MTP UD-Q4_K_M), master's
  binary, `n_max 3`, `p_min 0.3`, two interleaved rounds of 200 tokens over code/prose/JSON, second
  pass of each prompt reported: mean tok/s whole head **97.1**, 8192 101.1, 16384 109.5, **32768
  119.8**, 49152 118.0, 65535 114.3. Tokens per step say why: at 32768 the draft accepts 136 of 185 on
  code against the whole head's 132 of 186, and step time falls 29.7 to 25.3 ms. Past 32768 the step
  costs more (25.3 to 26.2 to 26.5 ms) and acceptance does not improve, so the head read is pure loss.
  Text is not preserved: code matched the halo-box continuation at 32768, prose and JSON did not.
- **The slim branch is 5% behind master on the served model, not the 10% the Qwen4 file suggested.**
  Three engines, same file and flags, four interleaved rounds, warm (the second pass of each prompt):
  master **97.6** tok/s, slim 92.5, the halo-box release serving traffic today **89.4**. So the
  17-commit branch is +3.5% over the served engine and only 2% behind master with the list (slim+32768
  117.0 against master+32768 119.8). The gap is not a missing Qwen4 carry: it is the codegen epilogue
  numerics plus about 1 ms a step. With `GGML_VK_DISABLE_CODEGEN=1` warm, slim's code prompt goes from
  91.5 to **101.7** (tokens per step 2.778 to 3.125, the same text halo-box produces) while prose and
  JSON give up 2-3%, netting 97.5, still short of master. So the epilogues change which token the
  drafter proposes on code, and neither setting dominates.
- **A fresh pipeline cache reads 35 tok/s on the new base.** The first run of slim's server on this
  model, ever, loaded in 57 s and generated at 35.2/35.7/37.2 tok/s with normal acceptance; the same
  binary one round later read 88-97. That is the shaderc compile set landing inside the requests, and
  it is why a measurement arm's first round must be discarded rather than averaged.
- **Per-step cost from server timings.** `ms/step = 1000 * (predicted_n / (predicted_n - accepted)) /
  predicted_per_second`. My harness first printed `total_ms / tokens_per_step`, which understates it by
  that factor; every ms/step figure quoted before this bullet was computed the second way.
- **Backend env knobs are already at their best setting.** Swept the feature toggles that could
  plausibly move this model (pp1024, one binary, `-r 2`): at d=16K, base 1311 t/s against
  `GGML_VK_MMID_PAIR_GLU=0` 1283, `GGML_VK_MMID_DOWN_STREAM=0` 1251, `GGML_VK_DISABLE_FA_FLIP` 1194,
  and `GGML_VK_DISABLE_STREAM_K` 1313 (i.e. no change). At d=32K, base 1089/1114 against
  `GGML_VK_FA_QTOK_FOLD_DISABLE` 1080 and `GGML_VK_FA_SPARSE_DISABLE` 974 ± 150. Every default is
  the fastest option, and the two toggles that sound free are not: the flip kernel is worth 8.9%
  and the sparse mask path 13%. Run-to-run noise at d=32K is ~2%, so treat anything under that as
  nothing. `GGML_VK_GET_ROWS_SHORT` is inert on this model (`get_rows_short_f32` is never
  dispatched under `GGML_VK_PIPELINE_STATS`), so ignore its apparent 2%.

### Measuring on this box

Interleave the arms and repeat them. Run-to-run drift reaches 30% when another project shares the
machine, and a sequential A/B has produced both signs on the same pair of binaries; a 512-token
prefill read 1584 t/s in one order and 1437 in the other. Alternate the arms on one binary, report a
paired ratio with its range, and treat anything under ~2% as nothing.

A timing instrument must agree with its own counters, or it is measuring nothing. A wall-clock timer
around the epilogue pipeline lookup read 2.3-3.2 ms per token, while the same patch's hit/compile
counters recorded only ~551 resolutions across 65,569 timed calls - so the cost was being attributed to
calls that early-return on a pointer compare. Likewise plan derivation, which the same patch timed
separately, is 0.6-4.5 us per call and is not the cost. Discard such an instrument rather than
interpreting the number.

Graph shape is not a usable selector for backend work. `ggml_cgraph` on this base has no `n_tokens`
field, and the output tensor's `ne[1]` reports 8192 for 14 graphs of a 150-token request, so rules keyed
on it skip the wrong graphs. A census has to come from the graph loop itself:
`GGML_VK_CODEGEN_TRACE`-style logging showed one MTP request running 11 graphs of ~5250 nodes with 4
tokens plus 37 small graphs with 10 tokens, against 42 graphs of ~4000 nodes with 1 token for plain AR.

The Vulkan perf logger cannot price an op. Its rows carry queue latency and can double-count
(`GGML_VK_PERF_LOGGER_CONCURRENT` has produced per-op sums above the wall time): it has inflated
`REPEAT` 178x, `RMS_NORM` 60x, the thin-M GEMM 2.1x and the HC up-mix 1.9x, and flipped the sign on
`GATED_DELTA_NET`. It also inflates
individual shapes: `q5_K m=512 k=2048` read 14.5 ms per call and `q5_K m=2048 k=4096` 5.9 ms, where
the same shapes isolated over best-of-30 cost 6.5 and 27 us per call, and its per-op rows summed past
the wall time of the very same run. Use it to find candidates, never to size them, and never per shape.

Flash attention is a large share of prefill at depth, and a KV-cache-type swap cannot tell you that.
`FLASH_ATTN_EXT` is 8.0%, 16.0% and 19.2% of a 1024-token chunk at kv 2048, 5120 and 8192 (Qwen4-35B-A3B,
`-ub 1024 -fa 1`, chunk totals 593/651/691 ms). An earlier note recorded it at 1% on the strength of a
`-ctk/-ctv f16` vs `q8_0` A/B that moved prefill by +0.5%; that test measures nothing, because
`use_dequant_kv` dequantises quantized KV into f16 scratch once and then runs FA as f16 either way
(`k_type_eff = GGML_TYPE_F16`), so both arms execute identical attention math. The row's printed
GFLOPS is also unusable — it reports above this device's peak. Vary the op, not the storage type.

Prefill attention scans the whole mask width, but the fully-masked block skip is enabled, so cost
tracks the visible blocks rather than the full range. Instrument the dispatch rather than reading the
shader: the shader's `end_j` comes from `split_kv` (`flash_attn_base.glsl:208`), which looks
unbounded, and the host guard at `ggml-vulkan.cpp:11093` looks unsatisfiable for GQA 8:1. Both readings
are wrong here, and one log line settles it:

    FA-PROBE: neq1=8 neq2=16 KV=12288 nem0=12288 nem1=8 gqa_ratio=8 gqa_tok=2 block_rows=16
              block_cols=64 rowsplit=4 path=1 N=16 Tr=1 split_k=1 split_kv=12288
              use_mask_opt=1 use_sparse=0 arch=4 HSK=256 HSV=256 wg=256

`use_mask_opt=1`, so `flash_attn_cm1.comp:249` does skip `MASK_OPT_ALL_NEG_INF` blocks. The guard's
`neq1 <= block_rows` holds because attention is invoked with **8 query tokens per call**, not the
1024-token chunk: the chunk is laid out as `neq3 = 128` token groups, so `neq1` is 8, the GQA fold
engages (`gqa_tok = block_rows / gqa_ratio = 2`) and `i = 0` in the GQA branch is correct. An earlier
note here claimed prefill "never skips a block" and sized a ~9% item on it; that was inference from
the guard's text without reading `neq1`, and it is withdrawn.

That layout looks like a lead and is not: one workgroup scans the visible KV for only 8 query tokens,
so K/V is re-read once per token group, but those re-reads hit cache. Sizing the cm1 fold for all folded
rows makes the tile double (`block_rows` 16 -> 32, `gqa_tok` 2 -> 4, workgroups halved), it engages, and
it matches the CPU reference at the model's own dispatch -- and it is 5.5% *slower* at kv 8192 and flat
at 32K/65K:

    kv=8192   tall 153.4 / 153.4 / 153.3 us   short 146.5 / 145.4 / 145.3 us
    kv=32768  tall 573.2 / 574.7 / 571.1      short 577.9 / 574.5 / 576.2
    kv=65536  tall 1148 / 1185 / 1176         short 1167 / 1143 / 1157

One dispatch touches 8.4 MB of K/V per KV head, so its 16.8 MB working set fits the 32 MB MALL and the
extra token groups read cache; halving the workgroups then only costs parallelism. The untried route is
the graph one -- raise the number of query tokens an attention call carries in `build_attn`, which
changes `neq1` itself rather than the tile -- and nothing measured so far says it pays.

A harness that submits once per measurement cannot price a small op: one submit costs 25-30 us here,
which sits on a 4.7 MB read. The same `MUL_MAT_ID` reports 62-71 GB/s alone and 175-211 GB/s with
40-120 copies in one graph. Put the op in a graph many times, divide, and rotate its inputs so the
working set exceeds the 32 MB MALL: a 4.7 MB dense read measures 118 GB/s and a 151 MB one 218, so a
small harness mostly measures its own cache.

An isolated kernel at parity does not make the graph at parity. Every kernel here has measured at or
above the fork's rate while end-to-end prefill was 1.4x slower; the difference is dispatch count, not
kernel speed. It was 2141 per 1024-token chunk before the cooperative-matrix family was restored and
2079 after (`-ub 1024 -fa 1`, Qwen4-35B-A3B UD-Q4_K_XL), against 1575 for halo-box: the recovery came
from the two MoE fusions deleting whole passes rather than from fewer launches, since it removed only
62 dispatches per chunk (2141 -> 2079) while adding 18% throughput.

Fusion *coverage* is not the gap either. This Vulkan backend has 23 fusion call sites against upstream
CUDA's 22 in the same tree, and the hyper-connection gate chain is fused identically in both (`SCALE,
UNARY, SCALE, DSV4_HC_POST` and the 3-node form, `fusion.cu:1192`/`1212` against
`ggml-vulkan.cpp:17146`/`17159`), so "port upstream's hc fusion" is a no-op. `ggml_can_fuse_subgraph_ext`
in `ggml.c:8059` is the upstream mechanism for a chain whose interior node has an outside reader: a node
listed in `outputs` is exempt from the use-count rule, which is exactly the wall the post+norm fold hit.
Vulkan uses it once; CUDA uses it nine times. The largest CUDA-only fusion, `ssm_conv` absorbing its
concat and its state store (10 nodes on the replay path, 6 without rollback, non-contiguous indices, two
outputs), is capped at `n_t <= 32` and so declines at prefill: it is a decode lever, not a prefill one.

bf16 weights have no cooperative-matrix path on gfx1151, and there is no runtime dtype override to
dodge it: `-ot` in this tree sets *buffer placement* only, so a float type there is rejected
("unrecognized buffer type 'f16'"). Qwen4 carries exactly 24 bf16 tensors — the ten
`blk.N.indexer.{q,k}_proj.weight` pairs, `blk.1.ple_key.weight` and `blk.1.ple_value.weight` — and they
are the four bf16 rows in the prefill budget, 16.03 ms of a 593 ms chunk at 3-5 TFLOPS where the q8_0
rows run 17-26. A bf16 tensor measures 2.1x its f16 twin at the same shape (recorded 2026-12-13), so
converting them offline buys ~1.4%, and because both types are 2 bytes per element the conversion is
in-place on the tensor data plus the type field, with no offset changes.

Confirm a feature engaged, separately from confirming its output. `test_qwen4_hc_site` compares
against the CPU reference and passes with the fusion disabled, so a green oracle says nothing about
whether the fused path ran; read the perf row or the fusion's own log. The same trap made an
"identical answers at 40 tokens" result vacuous, because at that size the fusion never engaged.

A merge can disable a feature without touching its code. The 222-commit upstream sync took
upstream's newer `ggml-vulkan/CMakeLists.txt` wholesale, which dropped the fork's
`test_shader_extension_support()` block, the define propagation in
`vulkan-shaders/CMakeLists.txt`, and `vulkan-shaders/feature-tests/`. Nothing defined
`GGML_VULKAN_*_GLSLC_SUPPORT` afterwards, so every block guarded on it compiled out — the whole
cooperative-matrix shader family, the RDNA3 fragment-layout probe, and the two MoE fusions that
depend on it. Nothing failed to build and no test went red: the guarded code simply vanished, and
prefill fell from 1631 to 1402 tok/s (-14%) on Qwen4-35B-A3B UD-Q4_K_XL at `-ub 1024 -fa 1`.
Compare the *symbol set* after a big merge, not just the tests: `grep -o 'mul_mm_id_glu_[a-z0-9_]*_len'
build/*/ggml/src/ggml-vulkan/ggml-vulkan-shaders.hpp` was empty and the pre-merge build had 24 of
them. Restoring the detection put prefill at 1655 tok/s, 1.5% above the pre-merge tree.

That check is now enforced rather than remembered: `ggml-vulkan/CMakeLists.txt` collects every
`GGML_VULKAN_*_GLSLC_SUPPORT` macro it probes and fails the configure if a source tests one that was
never probed, or if a `feature-tests/*.comp` probe source is missing (which used to be reported as
*supported*). Re-taking upstream's CMakeLists.txt wholesale therefore stops the build instead of
costing 14% of prefill with a green test suite.

A server request cannot change the speculation that its process was launched with. Sending
`{"speculative.type":"none"}` or a different `speculative.n_max` in a `/completion` body still ran
`--spec-type draft-mtp` from the command line: the "no draft" and "`n_max 3`" arms both reported 188
drafts and 119 accepted, to the token. Vary speculation with a flag and a fresh load, never per
request.

`gpu_busy_percent` reads 100 whenever the queue is non-empty, so it cannot measure idle time. Sampled
at 50 Hz across both a no-draft generation and an MTP generation on an otherwise idle box it returned
100.0 for every sample, in both arms. It answers "was the GPU ever busy", not "how busy", and the
step decomposition has to come from wall clock and bytes instead.

Pin the sampler before using text as an oracle. `llama-cli` samples by default, so two runs of one
binary differ; with `--temp 0` the same binary is bit-identical across runs.

The perf logger does not time the matmuls, so its totals are a fragment of the wall clock. It writes a
`Vulkan Timings:` table to stderr per submission (`name: N x mean us = total us`), and on a decode
request those tables sum to ~3.3 ms/token where the wall clock is ~18 ms/token, with no `MUL_MAT` row
at all. So a per-op table describes only the non-matmul work, and "this op is 16% of the chunk" cannot
come from it. Two practical traps: the tables are written on the submission and the process must exit
cleanly, so a `SIGTERM` loses everything buffered (wrap the binary in `stdbuf -oL -eL`), and the
logger's own header must be matched, not a guessed row regex.

Separate "GPU busy" from "waiting between submissions" by differencing, not by a
busy counter: `wall/token - logged GPU/token` over `submissions/token` gives the idle per submission.
Treat the result with suspicion until the same measurement is repeated on a warmed process: the 1.2 ms
gap this first reported between two builds was the shader compiles below, which land inside the first
request and look exactly like host wait.

Discard a warm-up request before timing MTP decode. On this box the first request in a process pays a
cold page-fault pass and, on any tree that carries upstream's codegen epilogues, ~1.4 s of shader
compiles. One binary, Qwen3.6-35B-A3B UD-Q4_K_XL, `-ub 1024 -fa 1`, q8_0 KV, MTP `n_max 3 p_min 0.3`,
three requests in one process: 69-71 t/s on the first, 93-95 on the second and third. `llama-bench`
pp/tg numbers are immune because it warms up internally; hand-rolled MTP A/Bs are not. Every MTP
comparison in this file before 2026-12-17 was one cold request per arm, so they read up to 20% low,
which is why the same pair of builds was reported as 15-18% apart, then reversed, then level.

Upstream's generated epilogue planner (`ggml-vulkan-codegen.cpp`, `#33412`) costs a *startup*, not a
step. Same file and flags, requests 1 and 2 of identical shape in one process: 69.0/70.7 t/s with
epilogues against 80.7/81.8 with `GGML_VK_DISABLE_CODEGEN=1` on request 1, then 82.6/85.3 against
84.1/82.8 on request 2, and 86.0/86.7 against 87.2/87.4 over a 1000-token request 3. So the env var
buys one first request and nothing after it, and it is not a serving fix: the earlier "+17% of MTP
decode" reading was that startup cost measured on the only request the process ran. The cost is
shaderc: `GGML_VK_CODEGEN_VERBOSE=1` reports 61 generated pipelines and 1451 ms of compilation
(1407 ms shaderc, 4-71 ms each) for one MTP request, because the pipeline signature embeds each
epilogue tensor's `ne` and `nb`, so every new shape is a new compile. `find_or_compile_pipeline`
dedupes in-process by (anchor, generated GLSL) and by (anchor, signature), so each is paid once per
shape per process; a new prompt length can legitimately add a few, which is why the first request at a
new length reads 38.0 ms/step against 33.3 for the repeat at the same length.

---

## Commit Format

UmaLLama uses its own git history as the canonical source of truth (no PR workflow — this is a fork). Commits are squash-merged into the main branch with descriptive messages.

```
<module>: <commit title>
```

Examples:

```
vulkan: fix Lightning Indexer init order (108/108 on Strix Halo)
```

```
common: extract host_available_ram() from kv-ssd-cache.cpp
```

```
models: add Laguna-S-2.1 support (decoder_arch = "laguna")
```

**Pre-commit checklist:**

- `ctest` passes for affected tests
- Format check: `git diff --name-only | grep -E '\.(c|cpp|h|hpp)$' | xargs clang-format --dry-run -Werror`
- No `TODO`/`FIXME` comments left
- No `ai-assisted/` handoff files staged (`git status` then `git reset HEAD ai-assisted/` if needed)
- Commit message describes what and why; no `Assisted-by:`

---

## Development Tools

```bash
# Always use: cd ~/llama-ai && ./scripts/rebuild.sh --clean
# (the script sets up and uses ccache correctly and builds quickly;
#  the plain `cmake -B build && cmake --build build` path misses ccache
#  on minimal distros. Tests can be enabled afterwards via a second
#  `cmake -DLLAMA_BUILD_TESTS=ON` invocation in the build dir.)

# Server
./build/bin/llama-server -m model.gguf

# Build every binary you intend to RUN in the same invocation. Rebuilding one target
# refreshes the shared libraries but does not relink the others, and a stale executable
# against a new libllama/libllama-common dies at startup: `llama-cli --help` segfaults,
# or CTest reports `symbol lookup error: undefined symbol ...` / SEGFAULT from its test
# binaries. Check `ls -l --time-style=+%H:%M build*/bin/*` against `build*/bin/lib*.so*`
# before reading either symptom as a code defect, and list real target names first:
# a single unknown target aborts the whole ninja invocation, leaving everything stale.

# Extra tools (completion, perplexity, fit-params) needed by CI and
# quality workflows; not part of the lean default build
# cmake -B build -DLLAMA_BUILD_EXTRA_TOOLS=ON

# If the configure step runs inside a shell that exports SOURCE_DATE_EPOCH
# (nix develop/mkShell, distro packaging), ggml/CMakeLists.txt sets
# GGML_NATIVE_DEFAULT=OFF and every x86 SIMD flag stays OFF: ggml-cpu is then
# baseline x86-64 (SSE2 only), and the cached values persist in that build dir
# even after the variable is unset. Measured on gfx1151 with Qwen3.5-2B Q6_K,
# 8 threads, op-offload off: pp512 18 t/s baseline vs 850 t/s with
# -march=native; tg64 11 vs 39. Reconfigure with -DGGML_NATIVE=ON (or the
# explicit -DGGML_AVX512=ON etc.) before trusting any CPU-side measurement.
# stdenv also exports NIX_ENFORCE_NO_NATIVE=1, which makes the nix cc wrapper
# silently drop -march=native ("Skipping impure flag"), so GGML_NATIVE=ON alone
# still yields a baseline build. The flake dev shells unset both variables;
# build dirs configured before that need `cmake -DGGML_NATIVE=ON` and a rebuild
# of ggml-cpu from inside the current shell. Check with
# `gcc -march=native -dM -E -x c /dev/null | grep __AVX512F__` in the shell.
# After the fix (Qwen3.5-2B Q8_0, -dev none -nopo 1 -t 8): pp512 91 -> 429 t/s,
# tg64 27 -> 31 t/s; GPU inference unchanged.

# On gfx1151, ROCm `--load-mode auto` resolves to `none` because ggml-cuda
# reports the APU as an IGPU (upstream #26081), so the 10.99 GiB
# per_layer_token_embd table is copied into process RSS and all tensors are
# staged through small buffers. On Qwen4-35B-A3B (ROCm, warm page cache),
# explicit `--load-mode mmap --lazy-mode on` cut startup from 6.5-10.9 s to
# 2.8-4.9 s, dropped resident RSS from 11.8 GB to 0.8 GB, and kept greedy
# output and decode speed (about 38 t/s) identical. Keep it opt-in: the
# upstream default avoids mmap on iGPUs for a reason.

# CLI
./build/bin/llama-cli -m model.gguf

# Quantize
./build/bin/llama-quantize input.gguf output.gguf Q4_K_M

# Convert
python convert_hf_to_gguf.py /path/to/hf-model

# CI locally
./ci/run.sh

# Search code
grep -rn "pattern" src/ common/ include/
```

---

## Common Patterns

### Environment variables

| Prefix | Purpose |
|--------|---------|
| `GGML_VK_*` | Vulkan backend tuning (shaders, scratch, nodes_per_submit) |
| `GGML_VK_DISABLE_*` | Opt-out flags for individual Vulkan features |
| `LLAMA_ARG_*` | CLI flag equivalents for MoE residency offload |
| `LLAMA_SSD_*` | SSD cache configuration (defaults, not overrides) |
| `GGML_CUDA_SCHED` | ROCm host wait scheduling: `auto`, `blocking` (default), `yield`, `spin` |
| `GGML_VK_NO_FA_SCRATCH_TRANSPOSE` | Opt out of the quantized-KV FA dequant-once scratch; the fallback gathers K/V per query group, which costs 12.6% prefill at depth 8K, 31% at 32K and 39% at 98K (Qwen4-35B-A3B, `-ub 1024`, q8_0 KV). Never set it to save memory: the measured peak GTT is equal to the fast path |

User overrides (that win over the solver in `llama-run.sh` in the parent project) use `*_OVERRIDE` suffix or are passed via CLI flags.

### Memory and storage guarantees

UmaLLama makes different kinds of claims about its optimizations, and they have different levels of support. Use this three-way distinction when documenting or troubleshooting.

**Things UmaLLama actually guarantees:**

- An expert in the R+F cache was selected by the R+F algorithm as a good candidate to keep resident.
- A checkpoint on disk has the on-disk format we wrote (atomic write succeeded).
- An explicit `user_id` never matches another `user_id`'s checkpoints (namespace hash is per-user).

**Things requested from the OS but not guaranteed:**

- That `MADV_WILLNEED` actually caused pages to be paged in. The kernel may already have them resident (so the call is a no-op), or may ignore the hint.
- That `MADV_COLD` actually caused the kernel to evict the page. The kernel decides under memory pressure.
- That the working set fits in physical RAM. We *try* to keep it there, but a competing workload can evict our pages regardless.

**Things observed on a particular machine:**

- The `policy_hit_rate` reported in the per-decode log — the LRU+R+F prediction accuracy. The number is correct but the implication ("the kernel kept our pages") is not.
- The aggregate residency ratio from `--moe-residency-debug` — the actual physical residency, measured via `mincore()`. This is the ground truth, but it is specific to the workload, hardware, and competing memory pressure at the time of measurement.

### Verifying residency is doing what it claims

Run the model with `--moe-residency-debug` (Linux only). The per-decode log line shows `policy_hit_rate` and the per-debug-interval line shows the `aggregate ... ratio` (real physical residency). The two should track each other within a few percent on hardware without competing memory pressure. If `policy_hit_rate` is high but `aggregate ratio` is low, the kernel is evicting pages we asked it to keep and the policy is not doing anything. If `advice_einval` in the per-decode summary is non-zero, the kernel is rejecting the `madvise()` advice outright and the policy is definitely not doing anything.

### Verifying SSD cache is doing what it claims

Check that the effective `--cache-ssd` path contains a `model-<identity>` directory, with the expected anonymous conversation hash or SHA-256-derived `u/` key beneath it. Never expect a raw `user_id` in a path. In router mode, a router-level path is first namespaced as `<path>/<model name>`; a model preset may specify its own base path. `test-ssd-cache-identity` exercises a same-identity restart and rejects a different user, changed context, and replaced GGUF shard. Check atomic writes only in a disposable cache root.

On a recurrent (hybrid) model, a restore is used only when the checkpoint covers the whole stored sequence. A request that diverges inside a checkpoint gets `cold-start: rejecting SSD checkpoint for hybrid model (lcp=... ssd_n_tokens=... overlap=... partial=...)` and re-prefills from scratch, because the restored R/S tensors summarise the checkpoint's sequence and cannot be rewound to the common prefix. The decision lives in `kv_ssd_decide_restore()` (`common/kv-ssd-cache.h`) and is pinned by `test-ssd-restore-decision`, which needs no model. The rejection is the correct outcome, not a cache failure: it costs one full prefill on an edited conversation, while accepting it silently changes the answer. A diverging request after an earlier turn boundary still restores, because `kv_ssd_find_match()` prefers a full hash match over a higher-LCP partial one, so the last exact-prefix boundary checkpoint is chosen.

### Independently disabling optimizations

Each UmaLLama-specific optimization can be disabled in isolation so a regression can be bisected to a single cause. The flags:

- `--no-moe-expert-residency` — disables the MoE expert madvise layer. Tracking remains on; the R+F cache and the touch path are skipped.
- `--cache-ssd PATH` — enables the SSD checkpoint cache at `PATH`. It is opt-in: the default is empty (disabled), and there is no "auto" mode and no `--no-cache-ssd` flag; omit the flag to disable it. A server started without it re-prefills every prompt, which is why a `llama-bench` or vanilla `llama-server` prefill time is not comparable with a cache-enabled turn.
- `--no-mmap` — implicit: requires `--no-moe-expert-residency` because the madvise layer operates on the mmap'd model file.
- `LLAMA_ARG_NO_FSYNC=1` — skips the fsync on checkpoint writes for lower write latency at the cost of losing the last checkpoint on crash. Use only for benchmarking, not production.
- `GGML_VK_NODES_PER_SUBMIT=N` limits Vulkan submission size (default 64 nodes); `GGML_VK_MAX_MB_PER_SUBMIT=N` caps estimated traffic (default 8192 MiB; 0 disables the cap).

If a workload regresses, the developer should be able to disable exactly one optimization and see the regression go away. If two optimizations share a flag, file a bug — the dependency should be broken.

---

## Maintenance Routines

These are recurring tasks performed periodically to keep UmaLLama's divergence from upstream manageable. When starting a session, check if any are due.

### Upstream PR Alignment Strategy

UmaLLama's core philosophy is to **stay as close to upstream `llama.cpp` as possible**. Every optimization, bugfix, or carry should be structured so that it is candidate-PR ready:

- **Tier 1 (Direct PR Candidates):** Vulkan shader bugfixes (e.g., Lightning Indexer init-order), coopmat1 P-fragment hoisting, 32-wide subgroup pinning, and APU `nodes_per_submit` tuning are maintained in upstream-PR-ready form.
- **Tier 2 (Modular Extensions):** Out-of-tree agentic features (persistent SSD KV cache in `common/`, MoE kernel paging in `src/llama-moe-residency.cpp`) must remain cleanly decoupled from core tensor execution graphs to ensure upstream merges stay conflict-free.
- **Ecosystem Survey:** See [docs/ecosystem-and-upstream-strategy.md](docs/ecosystem-and-upstream-strategy.md) for a detailed architectural comparison of UmaLLama against `strix-llama`, Gufo, Strata, and Halogen.
- **Candidate Feature Backlog:** See [docs/backlog.md](docs/backlog.md) for prioritized PR-ready work items (native BF16 KV, atomic slot rollback, dynamic KV quantization, MoE async overlap).

### Upstream merge

UmaLLama merges upstream `llama.cpp` master periodically via `git merge upstream/master`. Before merging:

1. Push to a backup branch: `git branch backup-before-rebase`
2. After the merge, re-check all UmaLLama carries for conflicts — especially `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (which accumulates shader dispatch additions) and `src/llama-arch.cpp` / `src/llama-model.cpp` (which gain per-model architecture entries)
3. The `patches/` directory in the parent project is deprecated — UmaLLama maintains its changes directly in git history

### Patch-set status re-validation

Each upstream merge can change which carries are still needed. Re-check [docs/patch-set-status.md](docs/patch-set-status.md) and:

- For "Merged upstream" rows: drop the local copy on the next merge, rebase local additions onto the upstream version.
- For "Not upstreamed" rows: keep carrying; verify the upstream status hasn't changed.
- For "Upstream added" rows: rebase UmaLLama tuning/gating onto the upstream version when the differences are small enough.

**Watch upstream #24127** (CUDA MMQ refactor) — it added `static_assert((I_) % 32 == 0)` to the CASE macro, so any new `rdna3_5` config must keep `I` as a multiple of 32.

### Adding a new model

1. Add architecture entries in `src/llama-arch.cpp` and `src/llama-arch.h`
2. Implement `src/models/{model}.cpp` following the pattern in [docs/development/HOWTO-add-model.md](docs/development/HOWTO-add-model.md)
3. Add GGUF metadata keys in `src/llama-model.cpp` if the model has custom hparams
4. Update `convert_hf_to_gguf.py` if the model needs conversion support
5. Run `test-backend-ops` to verify operator consistency

### Adding a new Vulkan shader

1. Add the `.comp` file in `ggml/src/ggml-vulkan/vulkan-shaders/`
2. Register it in `ggml/src/ggml-vulkan/vulkan-shaders/CMakeLists.txt`
3. Add dispatch logic in `ggml/src/ggml-vulkan/ggml-vulkan.cpp`
4. Gate behind an env var (`GGML_VK_DISABLE_*` or `GGML_VK_*`)
5. Run `test-backend-ops` to verify correctness

### UmaLLama-specific API additions

New public C API functions go in `include/llama.h` (after the upstream API section) and `src/llama.cpp`. Follow the existing `LLAMA_API` visibility convention. Document with inline comments that describe what, not why — git history handles why.

---

## Historical Vulkan init-order bug: Lightning Indexer and DSV4_HC

The Vulkan backend at upstream `94c8dd337` no longer uses the four capability flags described below. Keep this note as historical context, not a dispatch recipe.

On devices that enable `VK_EXT_subgroup_size_control` (Strix Halo, RDNA3
Phoenix, modern Mesa), the four Vulkan feature flags — `lightning_indexer`,
`dsv4_hc_comb`, `dsv4_hc_pre`, `dsv4_hc_post` — were previously assigned
**before** `subgroup_require_full_support` was finalized. The flag was set
from `subgroup_size_control_features.computeFullSubgroups` several lines
later, so all four evaluated to `false` at init time and the corresponding
pipelines were never built. `supports_op` then returned `false` at runtime,
causing fused operations to silently fall back to CPU with the warning:

```
layer N is assigned to device Vulkan0 but Lightning Indexer is assigned to
device CPU (usually due to missing support)
```

**Fix:** The four flag assignments were moved to **after** the
`subgroup_size_control_features.computeFullSubgroups` probe. Verified on
Nimo (Strix Halo, gfx1151, Vulkan 1.4, RADV Mesa 26.2) with DeepSeek-V4-Flash
IQ3_XXS — the warning is gone and the 15k-token prefill runs at 135-150 t/s.

## Linked backend duplication guard

The router executable links the Vulkan backend from the build tree, while
`ggml_backend_load_all()` also scans the executable directory for dynamic
backends. If deployment leaves a second `libggml-vulkan.so` there, the loader
can load two copies of the backend. Their process-global Vulkan state is not
shared; the duplicate can leave the linked copy with an invalid `VkInstance`
and produce:

```
[Vulkan Loader] ERROR: vkEnumeratePhysicalDevices: Invalid instance
```

`ggml_backend_load_best()` must return an already-registered backend during the
default scan. Explicit `ggml_backend_load_all_from_path()` calls remain
allowed to load an override. Keep this guard when changing backend discovery
or deployment layout.

---

## Patch-set status

See [docs/patch-set-status.md](docs/patch-set-status.md) for the `94c8dd337` carry decisions and older sync history. The upstream Vulkan and CUDA kernels in that sync replace some previously active fork paths; do not assume past benchmark results still apply.

## Canonical upstream migration

The deleted `fewtarius/CachyLLama` remote is preserved as `legacy-upstream`. The active `upstream` remote is now `ggml-org/llama.cpp`; `origin` remains `huaxel/UmaLLama` (formerly `CachyLLama`).

`master` has been promoted to the verified canonical port and the promotion was pushed to `origin/master` on 2026-10-13. The `canonical-port` branch remains as the migration checkpoint and is kept as a recovery reference. Future canonical updates should use the normal `master` workflow. As of 2026-10-13, `master` and `origin/master` are in sync at `4018ed541`, 0 behind `upstream/master`.

### Historical fork delta

| Commit | What | Why fork-local (not PR'd yet) | Live on prod? |
|--------|------|-------------------------------|---------------|
| `c32dc4dc4` | Multimodal SSD guard: `get_tokens()` → `get_text_tokens()`, `!has_mtmd` on SSD restore paths | Text-keyed cache cannot validate media embeddings; upstream doesn't have SSD cache multimodal guards. | ✅ Model is `image-text-to-text`; `get_tokens()` would assert on every request. |
| `66f8f76fb` | Remove dead `kv_page_manager`, consolidate SSD cache, add MoE tests, TTL host-RAM | Dead code removal, new tests, TTL feature — upstream hasn't reviewed. | ✅ Smaller codebase, MoE regression coverage. |
| `116660728` | Rename `ssd_page_manager` → `ssd_cache_manager`, fix AGENTS.md Strix Halo status | Cosmetic rename matching class rename; upstream hasn't reviewed. | ✅ Baked into binary. |
| `2cac39964` | SSD hardening: exact-match-only restore, `seq_pos_max` guard, v4 format, multimodal/safety guards, atomic deploy | Hardening built on fork-only SSD code. Includes `host-ram` bugfix, `kv-ssd-posix` mutex, new `test-ssd-system-cache`. | ✅ 97+ SSD checkpoints active; exact-match-only prevents corrupt state restores. |
| `b6b882749` | `deploy`/`restart`/`clean` Makefile hardening | UmaLLama-specific deployment; atomic swap + rollback. | ✅ Staging/swap/rollback and the systemd stop/restart path were exercised successfully by `make deploy` on 2026-09-17. The recipe stages `$(BUILD_DIR)/bin/.` and verifies the deployed executable before restart. |
| `d56cb4583` | `make sync` routine | Minor Makefile refactor; not submitted upstream. | ✅ Used for rebase workflow. |
| `9c7698b22` | Drop duplicate `common_get_model_or_exit` / `SRV_TRC` left by rebase auto-merge | Rebase artifact cleanup; not submitted upstream. | ✅ Built and tested. |

### Production deployment

The fork is deployed to `/opt/cachy-llama/bin/` via systemd drop-in (`/etc/systemd/system/llama.cpp.service.d/20-cachy-llama.conf`):

```
ExecStart=/opt/cachy-llama/bin/llama-server $LLAMA_ARGS
```

Running configuration (as of 2026-07-28):
- **Model:** Qwen3.6-35B-A3B-MTP (MoE, `image-text-to-text` modality)
- **SSD cache:** `/mnt/ai_models/cachy-kv-cache/qwen3_6-35b-a3b-mtp` with 97+ checkpoints
- **GPU:** Vulkan0, `--n-gpu-layers all`
- **Context:** 131072 tokens, `--ubatch-size 1024`
- **Speculative decoding:** MTP draft, `--draft-p-min 0.3`
- **Hybrid SWA:** `--swa-full --swa-checkpoints 64`
- **Host RAM:** 62 GiB total (`--cache-ssd-hot-ram 16384 --cache-ssd-warm-ram 32768`)
- **Threads:** `--threads 14 --threads-batch 28`

### Migration verification

The canonical port has been verified with a full Release build, CPU-only and UI-disabled configurations, the full CTest suite, and `test-backend-ops`. The promotion was pushed to `origin/master` on 2026-10-13.

Post-promotion sync: the 2026-10-13 upstream merge (`8bb3cf0d2` → `77c4540ce`, 29 commits + 1 follow-up) brought `master` through the test suite again. As of `4018ed541`:

- `ctest` (CPU, 73 tests): **73/73 passed (100%)**
- `test-backend-ops -b Vulkan0` (full Vulkan suite): **22,930/22,930 passed (100%)**
- `master` ahead of `origin/master`: **0**
- `master` behind `upstream/master`: **0**

Upstream PR #30473 is open against `ggml-org/llama.cpp` (the `case_rollback` deepseek4 skip surfaced during the 2026-10-13 merge).

---

## Anti-patterns

| Anti-pattern | Why it's wrong | What to do |
|--------------|----------------|------------|
| Adding third-party dependencies | Project minimizes deps intentionally | Use vendored libs in `vendor/` or implement inline |
| Using `typedef struct foo {} foo` | Project convention is `struct foo {}` | Declare as `struct foo {}` |
| Fancy template metaprogramming | Codebase avoids complex STL constructs | Use basic loops and simple patterns |
| Mixing unrelated changes in one commit | History should be scannable | One logical change per commit |
| Ignoring clang-format | Project has strict formatting rules | Run `clang-format`, respect `.editorconfig` |
| Committing handoff files | Session notes are internal | Keep `ai-assisted/` out of git |
| Writing `Assisted-by:` in commits | Fork history is our own | Use descriptive commit messages |
| Hardcoding line numbers in docs | Code shifts, docs go stale | Reference function/struct names, not line numbers |

---

## Key Documentation

| File | Purpose |
|------|---------|
| `README.md` | Project overview, CLI flags, benchmarks |
| `docs/build.md` | Build instructions for all platforms/backends (upstream) |
| `docs/development/HOWTO-add-model.md` | Adding new model support |
| `docs/development/parsing.md` | PEG parser for model output |
| `docs/development/user-isolation-design.md` | User isolation architecture (`user_id` / `u/` namespace / `--max-concurrent-per-user`) |
| `docs/moe-expert-residency.md` | MoE expert residency mechanism, hit rates, C API |
| `docs/autoparser.md` | Auto-detecting model features (upstream) |
| `docs/ops.md` | ggml operator reference (upstream) |
| `docs/ops/Vulkan.csv` | Vulkan op support matrix (upstream) |
| `docs/vulkan-init-order.md` | Vulkan feature-flag init-order constraint (Lightning Indexer, DSV4_HC) |
| `docs/context-checkpoints.md` | Server context checkpoint ring buffer (LCP / f_keep) |
| `docs/patch-set-status.md` | Third-party carries and upstream status |
| `.clio/instructions.md` | Project methodology (Unbroken Method) |

---

*For project methodology and workflow, see `.clio/instructions.md`*
*For universal agent behavior, see system prompt*
