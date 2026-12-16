# Patch-set status

UmaLLama diverges from `upstream/master` by carrying third-party work. Re-evaluate this table when upstream merges or upstream PRs close — row status changes weekly.

## HaloBox Vulkan workgroup experiments

Compared [HaloBox `972903edb`](https://github.com/halo-box/strix-llama.cpp/tree/972903edb) with our canonical llama.cpp base `759d43c1e`. Two changes reuse existing shaders without changing GGUF, the model graph, the server, or the public API:

- **Short F32 gathers** ([HaloBox idea](https://github.com/halo-box/strix-llama.cpp/commit/6a9f19f614695b8944fcb0a69cb7982abaa4a77c)): a position-bias lookup with 24 columns leaves 488 lanes idle in the stock 512-wide workgroup. Rather than import the donor's flattened index path, specialize the existing X/Y loops to 32 columns by 4 rows. Only F32-to-F32 gathers of at most 32 columns with at least 4 indices per batch are eligible; quantized tables keep upstream dispatch.
- **Wide F32 argmax** ([HaloBox idea](https://github.com/halo-box/strix-llama.cpp/commit/67a762b7bb164fc44a75030ab30a28371d44d153)): use more than one subgroup to scan each vocabulary row. The existing reduction runs with up to 1,024 lanes, rounded down to a power of two within device limits. This targets 1–4 rows of at least 32,768 logits. It does nothing for CPU sampling. As allowed by `ggml_argmax`, the winning index on a tie can differ.

Both are off by default. The runtime changes and both focused tests also applied, built and passed unchanged on a clean [ggml-org/llama.cpp `3a4d30417`](https://github.com/ggml-org/llama.cpp/commit/3a4d30417d94d6856b60ea3fcf9d4817dd512c58) checkout. Adaptive drafting and hidden router presets already exist here; neither needs a second implementation. HaloBox-specific weight formats and approximate prompt prefill are not part of this carry.

**Operator timings, not serving throughput.** Radeon 8060S (RADV, Mesa 26.3.1), Release build, automatic clocks. Medians in microseconds per operation from three interleaved runs per setting:

| F32 shape | Stock dispatch | Opt-in |
| --- | ---: | ---: |
| Get 4,096 rows of 24 columns | 12.57 | 2.40 |
| Get 65,536 rows of 24 columns | 184.65 | 18.02 |
| Argmax over 201,024 logits, 1 row | 506.28 | 34.36 |
| Argmax over 201,024 logits, 3 rows | 505.96 | 34.81 |

**Where the work appears in inference.** On the same GPU, two warmed prompts per model produced the following Vulkan timestamp profiles. Each comparison used the same GGUF, one server slot and one switch. A diagnostic build labeled the stock timestamps by tensor type and shape after the GPU wait; it changed no dispatch or shaders. The share is eligible node time divided by total timed GPU node time in that phase, pooled across both prompts.

| Model and phase | Eligible nodes per setting | Mean time per eligible node, stock → opt-in | Share of timed GPU work, stock → opt-in |
| --- | ---: | ---: | ---: |
| Qwen3.5-2B Q6_K, GPU greedy decode, 32 steps per prompt | 64 argmax, 248,320 logits each | 695 → 50 µs | 6.19% → 0.46% |
| Inkling-2-Mini UD-Q4_K_XL, 1,024-token prefill, flash attention off | 288 gathers, 24 columns each | 1,300 → 238 µs | 6.82% → 1.36% |

Qwen with CPU sampling had **zero** eligible GPU argmax nodes. Inkling with flash attention on had **zero** eligible gathers: the fused attention path consumes the indexed bias directly. Do not disable flash attention just to use this switch. The unprofiled stock and opt-in servers returned identical token IDs per prompt (192 generated for Qwen, eight for Inkling) with each attention/sampling setting held fixed.

**No demonstrated serving speedup.** Both inactive controls appeared about 17% faster in one-pass trials with mismatched GPU clocks. None of the four repeated comparisons met the predeclared host-load limit (one-minute load at most 0.50 per logical CPU). The GPU logger inserts synchronization between nodes, so its timing shares are not tokens/second or a prediction of server gain. Keep both switches opt-in.

Reproduce the operator checks on a Vulkan build with tests enabled. Run each perf command again with its variable **unset** for the control.

```sh
ctest --test-dir build -R '^test-vulkan-(get-rows-short|argmax-wide)$' --output-on-failure
env GGML_VK_GET_ROWS_SHORT=1 ./build/bin/test-backend-ops perf -b Vulkan0 -o GET_ROWS -p 'n=24,m=32,'
env GGML_VK_ARGMAX_WIDE=1 ./build/bin/test-backend-ops perf -b Vulkan0 -o ARGMAX -p '201024'
```

To check a server workload on a driver with pipeline statistics, enable only the switch under test. Use `GGML_VK_PIPELINE_STATS=argmax` with greedy `--backend-sampling --samplers temperature --temp 0`, or `GGML_VK_PIPELINE_STATS=get_rows` with an indexed-bias model. Look for `argmax_wide_f32` or `get_rows_short_f32` during a request. To compare throughput, use fresh processes, warm the same graph, disable prompt reuse and speculation, and compare the same input and output token IDs. Do not enable `GGML_VK_PERF_LOGGER` for throughput runs.

Retire either specialization independently when upstream provides equivalent dispatch. Before enabling one by default, verify that a real workload improves at matched clocks without changing output beyond the documented tie policy.

## HaloBox allocator and batched-copy fixes

Both come from [HaloBox](https://github.com/halo-box/strix-llama.cpp) and are absent upstream. Neither changes dispatch or arithmetic.

- **Growable chunk list** ([HaloBox commit](https://github.com/halo-box/strix-llama.cpp/commit/c2b2af497)): the compute buffer is split into chunks of at most the backend's maximum size (1 GiB on Vulkan), but both chunk lists were fixed arrays of 16 and the 16th chunk was unbounded, so a buffer past ~16 chunks packed everything left into one chunk that the device then refused. Flash-Next at `-c 262144` on a 128 GB Strix Halo needed a 19.5 GB compute buffer and failed on a 4.4 GiB chunk, past RADV's 4 GiB limit. The lists now grow (16, then doubling) and every chunk stays at the maximum unless one tensor alone is larger; graphs that fit in 16 chunks lay out exactly as before. Upstream shares the compute buffers of a draft context with its target (`d316259b1`), so `ggml_vbuffer_alloc` takes the length of its `min_sizes` list and the pool keeps its previous chunk sizes in a heap array instead of a fixed 16-entry one.
- **Staging buffer sized to the largest region** ([HaloBox commit](https://github.com/halo-box/strix-llama.cpp/commit/1ab579ab6)): the batched tensor copy path (upstream `#31418`) sized its device staging buffer to `min(total bytes, suballocation block)`, up to 1 GiB, and kept it for the device lifetime. It now takes the size of the largest region, as the single-tensor path does; the copy loop still packs as many regions per submit as fit.

Measured here on Qwen3.5-2B Q6_K, gfx1151, depth 32,000, a 414 MB context state: GPU memory growth across `llama_state_seq_get_data` and `llama_state_seq_set_data` fell from 398 MiB to 35 MiB, the save from 20.9 to 18.6 ms, and the restore stayed within noise (18.4 → 18.8 ms). A restore through the smaller buffer reproduced the pre-clear probe-token logits bit-exactly. `test_not_enough_chunks` now also asserts that no chunk exceeds `max_size` (it aborts on the old layout), and `test_sched_share_buffers_many_chunks` covers a shared pool grown past 16 chunks.

Evaluated and not carried: the 1-token warmup decode (four alternated server runs on Vulkan, first-request decode 27.4–28.6 ms with and without it; its gain was HIP code-object load latency), the compute-queue wait before host-side buffer writes (`caf13b7eb`; its reproducer, `test-llama-context` rollback on `deepseek4-moe`, passes 6/6 on this master, so nothing justifies it), and the NaN-safe masked flash attention (`37488cd07`; the QSA poison tests it fixes do not exist in this tree and the full backend suite is green, so the shader rewrite needs its own A/B).

## Vulkan storage buffer alignment on gfx1151

`minStorageBufferOffsetAlignment` is 4 on gfx1151 (RADV), not 16. `ggml-alloc` can therefore place a tensor at an offset that is 4-byte but not 16-byte aligned (the HC norm buffer landed at offset 10164244, `% 16 == 4`), and any `vec4[]` indexing into such a buffer reads 4 bytes into a 16-byte slot. That is out of spec; it only appeared to work because the compiler cannot prove the alignment and emits unaligned-safe loads. `963d54e5f` switched those reads and stores to scalars, costing 20 µs per call (0.25% of a chunk) on top of the real win from the r-inner locality change (`4611b9163`).

Two traps for anyone repeating this:

- A 16-byte alignment guard on the fusion is wrong here. With alignment 4 the guard never passes and silently disables the fusion.
- `test_qwen4_hc_site` still reports 10/10 with the fusion disabled, because it compares against the CPU and the unfused path satisfies it too. Confirm engagement from the perf row (78 calls) or `GGML_VK_HC_UP_MIX_LOG`, never from the oracle alone.

## Fused hc_pre weights on the CUDA/HIP float4 path

`e80a04cbb` (in the 2026-12-15 sync) taught `dsv4_hc_pre` to compute the HC weights itself when the `MUL -> ADD -> SIGMOID -> SCALE` chain is fused into it, but did not exempt that affine form from the `aligned_v4` dispatch that `adb152c3b` had added earlier. `dsv4_hc_pre_f32_v4` has no affine variant, so with 16-byte aligned buffers it read the raw weights and ignored `scale_in`, `base`, `scale_out` and `bias_out`.

The failure mode is worth remembering: the output depended on which buffer the allocator happened to hand out, so a context restored from a state file could take a different path than the context that saved it, while the same configuration reproduced the same numbers every time. On ROCm it surfaced as `test-llama-context` failures on the DSV4 dummy models, and the failing model set moved whenever unrelated code changed the allocation plan.

`35a8488c0` requires `!affine` for the float4 path, so the fused chain always uses the scalar kernel that implements it. Drop the local guard if upstream fixes the dispatch; the oracles `DSV4_HC_PRE` and `QWEN4_HC_SITE` cover the fused form and are the check for that.

## 2026-12-09 sync candidate (`ggml-org/llama.cpp` `94c8dd337`)

- **Upstream paths adopted:** Vulkan tiled concat (`ae4893a09`), GQA query-token folding (`2f94007cc`), K/V rows and scratch packing (`c17655bce`), FP32 scaling before FP16 narrowing, indexed Lightning Indexer K types, and current grouped-matmul pipelines. Qwen4Exp MTP conversion and loading use native upstream support.
- **Fork paths retained:** Vulkan initialization/loader guards, stale-device handling, timeline-profiling flush, submission traffic limits, and the UMA Flash Attention scratch gate. The gate checks host RAM when the scratch buffer needs to grow. SSD checkpointing, atomic cancellation rollback, MoE residency, adaptive drafting, and Laguna DFlash were adapted to the new APIs.
- **Not ported to the rewritten kernels:** Coopmat1 P-fragment hoist, query-major P storage and wave32 tuning; experimental tiled MMID scale epilogue, row-list and SiLU×MUL paths; optional coopmat Lightning Indexer variants and the old Q4/Q5 and F16 scratch kernels; CUDA/HIP native BF16 tile and HIP concat tuning. Their history is retained. CUDA/HIP still uses canonical upstream Flash Attention; independent fork RDNA3.5 MMQ/MMVQ tuning remains but was not hardware-tested here. Do not compare this candidate to prior performance numbers without a workload benchmark.
- **Server reuse:** Checkpoints are immutable when shared with the host prompt cache. A deep prefix truncation clears the slot before launch. The old warm-slot fallback that could use a non-exact system-prompt prefix is not carried; cold SSD/system-prompt lookup remains.
- **Checkpoint compatibility:** Upstream recurrent, KV and slot-file formats changed. Use a separate test SSD root before considering deployment. Reuse of existing production checkpoints has not been validated.

The entries below describe older revisions and do not document the current controls.

> **2026-10-13 audit pass:** a code-level audit of the table rows revealed drift in
> several "Dormant / not wired" entries. The q4/q5 transpose pipelines ARE registered
> (the upstream q8_0-only claim was wrong); `concat_transpose.comp` IS wired default-ON
> (the carry is now indistinguishable from upstream's); the f16 contiguize shader IS
> registered and reachable via `GGML_VK_FA_KV_CONTIG=1`; the `lightning_indexer_cm*`
> shaders ARE registered, just not dispatched. Rows 2, 3, 8, 9, 17 below were
> corrected. The scratch-transpose env vars previously listed in row 1
> (`GGML_VK_NO_FA_SCRATCH_TRANSPOSE`, `GGML_VK_FA_SCRATCH_SAFETY_MB`,
> `GGML_VK_FA_SCRATCH_FORCE`) are not in the canonical build.

## 2026-10-13 sync (`upstream/master` 77c4540ce)

29 commits merged; the only fork-specific files that needed conflict resolution were
`tests/CMakeLists.txt` (replaced the 3 deleted test files with the new
`tests/llama-context/` + `test-llama-context.cpp` consolidation; kept our
`test-seq-rm-attn-only.cpp` for the issue #8 regression, dropped the two
`test-recurrent-state-rollback` invocations against `deepseek4-moe` and
`kimi-k3-moe` as they are subsumed by the new `test-llama-context --models ...`).

- **`b9f3599fb` llama: do not map foreign ranges** (#30405) — orthogonal to the MoE
  residency subsystem. The fork's `src/llama-moe-residency.cpp` operates on the model's
  `mmap` ranges, not on the backend buffer layer. The new per-context, per-range buffer
  split is complementary: it stops the GPU buffer from pinning the full file
  (27 GiB on Qwen3.8-Flash-Next IQ4_NL cold cache, 475 → 788 t/s on pp4096), while
  our residency layer decides which pages to keep resident via `madvise`. Both layers
  apply; verify on the production Qwen3.6-35B-A3B-MTP before claiming a combined
  speedup.
- **`f441d2d9d` model: load YaRN beta metadata for laguna** (#30331) — touches our
  `src/models/laguna.cpp` (a 3-line addition at the top of `load_arch_hparams`).
  Trivial rebase.
- **`a17e94d22` tests: consolidate context state tests** (#30023) — collapses
  `test-save-load-state`, `test-recurrent-state-rollback`, and
  `test-state-restore-fragmented` into a single `test-llama-context` matrix. Pre-existing
  test bug surfaced: `case_rollback` asserts `nmse == 0` on architectures that do not
  satisfy the in-file TODO precondition (rollback is only bit-exact after a ubatch
  with more than `n_rs_seq` tokens). The `deepseek4` dummy fixture hits this and fails
  with `nmse 0.0` (an exact token mismatch, not numerical noise). Fix-forward: added
  `arch_rollback_is_inexact()` per-arch skip helper, mirroring the existing
  `arch_reserves_single_seq()` pattern. Upstream PR #30473 opened (auto-assigned to
  ggerganov).
- **`cb55ffe6e` graph: skip the LM head for pooled embeddings** (#30445),
  **`988015788` graph: avoid reallocations in the "no cache" path** (#30439),
  **`ed019cd8b` llama: skip logits buffer allocation** (#30255),
  **`ace20f679` graph: pad the KQ bias** (#30446) — graph-side refactor. Auto-merged
  into `src/llama-context.{cpp,h}`, `src/llama-graph.{cpp,h}`, `include/llama.h`. The
  fork's expert-activation tracking hook in `llama-context.cpp` survives unchanged.

Carry rows unchanged. `Vulkan APU nodes_per_submit auto-lower` row's "Defaults to 8 on
UMA" claim was re-verified by inspection — the canonical build still hardcodes 100 in
`ggml-vulkan.cpp` and the APU-default-8 logic is not present. Mark for retirement on
the next sync if the table is not refreshed.

## 2026-10-12 sync (`upstream/master` 8bb3cf0d2)

- Vulkan `mul_mat_id` tiled prepass (#29998): upstream extended hoisting and tiling into
  `count_experts.comp`, emitting `data_row_map` directly on GPU. The legacy row-list/hoisting
  prepass (`pipeline_mmid_row_lists`) was dropped as superseded. UmaLLama's `fused_scale`
  binding (binding 5), `fusion_flags`, and `GGML_VK_MMID_PROBE` were rebased onto the new tile mapping.
- Slot context checkpoints appendix: upstream natively saves and restores slot context
  checkpoints within the slot file appendix. UmaLLama's sidecar `.ckpt` fallback was
  dropped as superseded (2026-10-25 sync); the native appendix is now the only path.
- Speculative decoding position & embeddings: adapted to upstream's `batch.set_embd_state()`.
- Chat PEG parser & streaming: preserved UmaLLama's malformed DSML sanitization and salvage
  fallback across upstream's PEG parser refactoring.

## 2026-10-08 sync (`upstream/master` 9c2e0e491)

Dropped as superseded (no table rows — none existed for them):

- qwen4exp MTP loader/graph carry (bool-ctor base, hand-rolled `block_count`/`ratios`/
  converter MTP hack): upstream now ships MTP support end to end (`no_build` base,
  `_MTP_EXTRA` converter mapping, `load_block` trunk/mtp flags). Fork keeps only its
  MTP-only-file fallback (`trunk_flags = TENSOR_NOT_REQUIRED` when the trunk is absent).
- QSA decode-gather carry (`build_attn_qsa_gather`, `qsa_inps`): dead declarations
  referencing the removed `llm_graph_input_qsa` type; upstream's k-pool indexer covers
  the path. Removed.
- Recurrent snapshot shift-register (`build_rs` caller): uncompilable against upstream's
  redesigned snapshot inputs (`s_copy_tail` + callee-side extra-state copy). Dropped;
  single-sequence rollback re-validated bit-exact post-merge (Qwen3.5-0.8B warm append).
  Note: `test-recurrent-state-rollback` multi-seq split-replay subtest fails on pristine
  upstream 9c2e0e491 too (earlier, at full-logits position 6) — upstream breakage, not a
  fork regression.
- Doc drift found during the sync: `GGML_VK_NO_FA_SCRATCH_TRANSPOSE`,
  `GGML_VK_FA_SCRATCH_SAFETY_MB`, `GGML_VK_FA_SCRATCH_FORCE` are named below but no
  code reads them; concat-transpose dispatch is wired default-ON (commit 5d5b67444),
  not unwired as tabled. Rows need a refresh pass.

**Convention:**
- "Merged upstream" — drop our copy on the next upstream merge.
- "Not upstreamed" — keep carrying; re-check upstream status each merge.
- "Upstream added" — upstream has the same feature; ours differs in tuning/gating. Keep both until the differences can be rebased onto the upstream version.

| Carry | Source | Upstream status | UmaLLama-specific additions |
|-------|--------|-----------------|------------------------------|
| Quantized-KV FA prefill dequant (Vulkan) | [Nathanw1014/llama.cpp#25494](https://github.com/ggml-org/llama.cpp/pull/25494) | **Merged upstream** as `dc72703fc` | Retains the UmaLLama host-RAM gate via `common::host_available_ram()` and printf-style warning. The scratch env vars (`GGML_VK_NO_FA_SCRATCH_TRANSPOSE`, `GGML_VK_FA_SCRATCH_SAFETY_MB`, `GGML_VK_FA_SCRATCH_FORCE`) listed in earlier versions of this row are not in the canonical build. The f16 contiguize and concat-transpose variants below are live |
| FA dequant-once to q4_0/q4_1/q5_0/q5_1 KV | Nathanw1014 carry | **Merged upstream** as `dc72703fc` | All five `dequant_*_transpose` pipelines (q4_0/q4_1/q5_0/q5_1/q8_0) are registered and reachable via the quant-KV FA path. The f16 variant is wired as well (see next row) |
| FA contiguize strided f16 KV | Nathanw1014 carry | **Merged upstream** as `dc72703fc` | `dequant_f16_transpose.comp` is registered and reachable when `GGML_VK_FA_KV_CONTIG=1` and the K/V rows are strided (prefill only, `neq1 >= 64`). Default off: source-indexing bug fixed 2026-09-29 but perf measurement shows a net regression (+12..+41% on Strix Halo) since the upstream FA dispatch refactor removed the strided-read penalty it was built to dodge. See `RDNA3_NOTES.md` |
| Coopmat1 FA P-fragment hoist | Nathanw1014 carry | Not upstreamed | Hoists the P-fragment load out of the `hsv_tile` loop. Measured +5% on Qwen3.6-35B-A3B prefill, Strix Halo |
| Coopmat1 FA Psh query-major | Nathanw1014 carry | Not upstreamed | Stores `Psh` query-major so the GEMM2 A load vectorizes |
| 32-wide subgroup pinning (coopmat1 FA) | Nathanw1014 carry | Not upstreamed | Pins `required_subgroup_size=32` where narrowing is free on RDNA3 wave64 |
| Bound command buffers by memory traffic | Nathanw1014 carry | **Dormant / not wired** | The canonical build still uses a fixed 100-node default; no memory-traffic bound is active |
| Concat transpose shader | Nathanw1014 carry | **Merged upstream** as `dc72703fc` | `concat_transpose.comp` is generated, registered (`pipeline_concat_transpose_i32`), dispatched, and **default ON** (gated by `GGML_VK_CONCAT_TRANSPOSE`; `=0` disables). Carried since `404732f8c`; rewired default-ON in `5d5b67444` |
| MMID row-list prepass | Nathanw1014 carry | **Dormant / partial** | `mmid_row_lists.comp` is in the tree and in the shader gen, but no `pipeline_mmid_row_lists` is created and no runtime dispatch site is registered. The per-pipeline `supports_row_lists` capability gate is wired (see `ggml_vk_create_pipeline(... bool supports_row_lists ...)`) and threads through to the per-row mmid shader readers. The legacy prepass remains as a future toggle: a fully-wired re-introduction would need the dispatch + a per-row-list shape gate |
| MMID f16-B probe | Nathanw1014 carry | **Dormant / not wired** | No `GGML_VK_MMID_F16B` control or active probe remains in the canonical build |
| MMID wave32 probe | Nathanw1014 carry | **Dormant / not wired** | No `GGML_VK_MMID_WAVE32` control or active probe remains in the canonical build. (`GGML_VK_FA_WAVE32` exists but is for FA, not MMID) |
| MMID scale cache (q5_K, q4_K, superblock-amortized) | Nathanw1014 carry | **Dormant / not wired** | No active shared-memory scale-cache implementation remains in the canonical MMID path |
| FA MMQ dot product fp32 scaling | Nathanw1014 carry | Not upstreamed | Scales the MMQ dot product in fp32 before narrowing for numerical stability |
| FA split-K reduce shader | Nathanw1014 carry | **Upstream added** | `flash_attn_split_k_reduce.comp` is present upstream; no remaining UmaLLama-only shader delta |
| FA top-K selection shader | Nathanw1014 carry | **Dormant / not wired** | `flash_attn_top_k.comp` remains in the tree, but the active sparse path uses upstream compacting and has no top-K pipeline registration |
| GATED_LINEAR_ATTN | Nathanw1014 carry | **Upstream added** as `f26efa02a` | Vulkan `GGML_OP_GATED_LINEAR_ATTN` support is now upstream in `gla.comp`; no remaining UmaLLama-only shader delta |
| DeepSeek-V4 hyper-connection fused ops | [ggml-org/llama.cpp#26578](https://github.com/ggml-org/llama.cpp/pull/26578) | **Merged upstream** | Three shaders: `dsv4_hc_{pre,comb,post}.comp`. HC hardcoded to 4. Tunable with `GGML_VK_DISABLE_DSV4_HC[_COMB\|_PRE\|_POST]=1`. Measured: prefill +16.4%, decode +41.1% on DSV4-Flash IQ3_XXS, Nimo |
| DeepSeek-V4 Lightning Indexer | UmaLLama original plus upstream #27453 | **Upstream added** as `cb300598d`; local CM extensions are registered but not dispatched | Upstream provides the active base `lightning_indexer.comp`; `lightning_indexer_cm.comp` and `lightning_indexer_decode_cm.comp` are generated and registered (`pipeline_lightning_indexer_cm_f16`, `pipeline_lightning_indexer_decode_cm_f16`) but have no dispatch site in the canonical build. See [vulkan-init-order.md](vulkan-init-order.md) |
| DSV4 sparse FA gather-to-compact | UmaLLama original plus upstream #28105 | **Upstream added** generic sparse FA as `fc82583e6`; local top-K variant is dormant | The active sparse path uses upstream compaction; `flash_attn_top_k.comp` remains unregistered |
| FA flash-attn mask optimization | Nathanw1014 carry | **Upstream added** | `flash_attn_mask_opt.comp` is present upstream; no remaining UmaLLama-only shader delta |
| FA MMQ funcs shader | Nathanw1014 carry | **Upstream added** | `flash_attn_mmq_funcs.glsl` is present upstream; no remaining UmaLLama-only shader delta |
| Keep DeepSeek lightning-indexer K cache f16 | Nathanw1014 carry | Not upstreamed | Forces f16 key cache under quantized `-ctk` for Lightning Indexer correctness |
| Vulkan APU `nodes_per_submit` auto-lower | UmaLLama original | Not upstreamed (`ggml-vulkan.cpp` still hardcodes 100) | Default unified to 64 on both UMA and discrete (`ggml-vulkan.cpp:4437`); the prior 8/100 split was a "removes the UMA/discrete special case" simplification (radv/amdgpu `ErrorDeviceLost` workaround on Strix Halo / Phoenix, see `RDNA3_NOTES.md`). `GGML_VK_NODES_PER_SUBMIT=N` override, with `GGML_VK_MAX_NODES_PER_SUBMIT` as a fallback alias. A separate `GGML_VK_MAX_MB_PER_SUBMIT` caps command-buffer memory traffic at a default of 8 GiB |
| Strix Halo RDNA3.5 tuning (ROCm/HIP) | gaetan-puleo carry | Upstream added `mmq-config-rdna3-5.cuh`; UmaLLama's has Strix Halo-specific tuning | `I = 64` in all MMQ CASE entries for upstream `#24127` `static_assert((I_) % 32 == 0)` |
| `common::host_available_ram()` | UmaLLama original | None | Extracted from duplicate implementations in `kv-ssd-cache.cpp` and `kv_page_manager.cpp` |
| DFlash framework | UmaLLama original | Not upstreamed | `src/models/dflash.cpp`. Generic decoder contract via `dflash.decoder_arch` metadata. Currently supports `"laguna"` |
| Laguna-S-2.1 | UmaLLama original | Not upstreamed | `src/models/laguna.cpp`. Sigmoid-routed MoE, shared expert, softplus attention gate, QK-norm, per-layer-type RoPE |

**UmaLLama focus downstream:** If a third-party carry lands upstream cleanly, the UmaLLama copy can be dropped on the next `merge upstream/master` and the local additions (memory gate, env overrides, follow-up fixes) rebased onto the upstream version. When a carry does not get upstreamed, UmaLLama carries it indefinitely — re-check upstream status each merge.

**Watch upstream #24127** (CUDA MMQ refactor): it added `static_assert((I_) % 32 == 0)` to the CASE macro, so any new `rdna3_5` config must keep `I` as a multiple of 32.
