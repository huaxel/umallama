# Ontology audit: code that works around the engine's underlying model of a model

Date: 2026-12-23. Scope: the fork-owned code in `umallama-slim` `main` (against upstream
`llama.cpp` base `63cce872a`), with adjacent operational artifacts called out separately.
Sibling fork `halo-box` shares most of these idioms (many were ported from it); `vein` is
owned by another agent and was not audited here.

## The underlying ontological issue

The core engine (inherited from `ggml` + `llama.cpp`) models inference as:

- a **model** is one architecture string plus one ordered set of tensors, each with one element type;
- an **execution** is an acyclic, pure DAG of tensor-valued operations over typed, non-aliasing buffers;
- a **batch** is a set of independent tokens;
- **memory** is one KV cache on one device address space.

The objects this fork must actually run do not fit that ontology:

1. **Persistent mutable state outside the DAG** (recurrent/conv state, pending windows, prompt
   checkpoints, draft KV/catch-up state, disk cache).
2. **Storage aliasing and side effects**: tensors are views into shared buffers, and an op may read
   or write memory that is not in its `src`/`dst` edges (state stores, saved head columns, in-place
   outputs, generated epilogues).
3. **Type and format pluralism**: per-tensor mixed precision, block quantisation, backend-private
   packed layouts (`q8_1` MMQ layouts), f16/f32/bf16 activation streams.
4. **Multiple roles/identities per token or per file**: tokens belong to sequences, are draft vs
   verify rows, share KV prefixes, use a vocabulary shortlist; model files carry MTP blocks and
   external shortlist/artifact contracts.
5. **Heterogeneous device memory**: on Strix Halo the "same" allocation can sit in a 512 MiB
   VRAM carveout or in GTT with 30-65% different kernel throughput.

Every item below is a compensation for one of those gaps. Categories are the root gap; sites are
the code places in this repo.

---

## A. State lives outside the graph (no first-class mutable state)

- **A1. Side-effect destinations smuggled as op sources.**
  `GGML_MAX_SRC` raised from 10 to 14 (`ggml/include/ggml.h:51`); new op
  `ggml_gated_delta_net_ext_store` (`ggml/include/ggml.h:2518-2545`) carries four cache-destination
  pointers in `src[10..13]` (`ggml/src/ggml.c:6655-6688`), because `GGML_OP_GATED_DELTA_NET` must
  update the pending K/V/GB and recurrent-state cache rows as a side effect while still being a
  pure-function DAG node.
- **A2. State fetched/written by dedicated graph-input and store nodes.**
  `llm_graph_context::build_rs` / `build_rs_inp` (`src/llama-graph.cpp:4496-4619, 4622-4651`),
  `build_conv_state_store` (`src/llama-graph.cpp:4654`), `build_conv_state_replay`
  (`src/models/delta-net-base.cpp:137-190`), `llm_build_delta_net_base::build_recurrent_attn_replay`
  (`src/models/delta-net-base.cpp:254-317`). The cache rows are inputs/outputs of the graph only
  by convention.
- **A3. Replay/pending-window model.**
  `rs_replay`, `keep`, pending k/v/gb slices, and the split between committed window and pending
  tokens in `delta-net-base.cpp:137-317` and `src/llama-memory-recurrent.cpp:724,1565` exist because
  the cache has an internal temporal boundary the model has no word for.
- **A4. Fused state store limited to one backend and one shape.**
  `LLAMA_GDN_STORE_FUSED` (`src/models/delta-net-base.cpp:260`) allows the Vulkan scalar replay path
  to write the cache destinations in the shader; every condition in `gdn_store_ok` is a workaround
  around the fact that only one backend/shape can perform the side effect atomically.
- **A5. Hybrid memory forced behind one interface.**
  `llama_memory_hybrid_idx` combines attention KV, recurrent cells and the indexer cache
  (`src/llama-memory-hybrid-idx.cpp:126-140`), and its restore path is non-transactional:
  "a half-restored context is the one state the indexer cannot fix by itself ... drop what was being
  restored from all of them" (`src/llama-memory-hybrid-idx.cpp:295-315`), plus
  `mem_idx_stale_set` when a restore rewrites cells "behind the pool layout's back".
- **A6. Ordering workaround for sequential cell semantics.**
  `moved_rs` detection and single-sequence split retry (`src/llama-memory-recurrent.cpp:538-590`,
  `src/llama-memory-hybrid-idx.cpp:126-137`, `llama_batch_allocr::split_equal(..., single_seq)`
  `src/llama-batch.cpp:766-805`) exist because a ubatch is treated as parallel tokens although a
  later ubatch can move a recurrent cell an earlier one already decoded.
- **A7. Two schedulers for the two MTP graph identities.**
  `LLAMA_MTP_GRAPH_SLOT` / `graph_alt_state` (`src/llama-context.cpp:3579-3622`,
  `src/llama-context.h:310-323`) keeps the catch-up graph (`n_outputs == 0`) on its own scheduler
  and graph result so it stops evicting the one-token draft graph; the scheduler's ontology assumes
  one graph-result slot per context.
- **A8. Checkpoint cache mutates on restore.**
  `ckpt_resumed` and the "keeping the restored context checkpoint" / eviction guards
  (`tools/server/server-context.cpp:326, 2989-3040, 4623`) patch around the checkpoint cache saving a
  duplicate over the checkpoint a task was resumed from; ownership of a restored checkpoint is not
  represented.
- **A9. Graph-reuse input lifetime.**
  `LLAMA_GRAPH_REUSE_DISABLE` escape hatch (`src/llama-context.cpp:509-510`) and the known
  reused-graph input-write hazard (`res->set_inputs` without a wait) are symptoms of the graph
  result not owning its input lifetime across replays.
- **A10. MTP store-only graph cut in the model source.**
  `q35moe_mtpstore` (`src/models/qwen35moe.cpp:597-617, 686`): when `n_outputs == 0` the MTP graph
  builds only K/V storage, skipping attention/FFN, because "later graphs only need their K and V".
  A special graph shape for a cache warming role the graph ontology does not have.

## B. Aliasing, hidden reads, and graph ranking (a tensor is a pointer range)

- **B1. Fusion prepasses that scan pointers and skip nodes.**
  `ggml_vk_gdn_qk_norm_prepass` (`ggml/src/ggml-vulkan/ggml-vulkan.cpp:19880-19958`) and
  `ggml_vk_gdn_conv_fold_prepass` (`20008-20063`) match graph structure, populate parallel maps
  (`gdn_qk`, `gdn_cf`, `ggml-vulkan-types.h:1694-1703`), derive channel offsets from `view_offs`,
  and put skipped nodes in `gdn_qk_skip` (`20063`).
- **B2. Hidden reads declared in a static side array.**
  `fused_extra_srcs` (`ggml-vulkan-types.h:1693`, set at `ggml-vulkan.cpp:21467-21474`, consumed at
  `17793-17796, 17839-17845`) exists purely for barrier tracking: the fused GDN shader reads `x`,
  `concat` (saved head state) and kernel taps, none of which are node `src`s.
- **B3. Node skipping must be re-checked by every later pass.**
  `ggml_vk_gdn_qk_skip.count` at node dispatch (`ggml-vulkan.cpp:17708, 21104`), plus an assertion
  in the fusion planner that a fusion may not swallow a skipped node (`21458-21460`). This is the
  class of invariant that later produced the conv-fold CPY ordering bug: the fold must read old
  conv state from the concat's head columns because a store `CPY` runs before the GDN and overwrites
  the cache row (`ggml_vulkan.cpp:15637, 17921`; `ssm_conv.comp:87-88`; conv-fold fix
  `ggml-vulkan.cpp:20008-20063`).
- **B4. Alias/alignment checks duplicated per op.**
  `ggml_vk_tensors_overlap` definition `ggml-vulkan.cpp:20488`, checks at `10357,10365,11826,
  19308-19312`, codegen at `ggml-vulkan-codegen.cpp:1488-1505`; `get_misalign_bytes` at ~30 sites
  (`ggml-vulkan.cpp:336, 8669, 9898, 10307, 10968, 11229, 11520, 11734-11901, 13139`). Every op
  re-derives storage overlap and typed alignment because neither is in the type system.
- **B5. Skipping a materialising transpose by handing a strided view to conv.**
  `build_conv_state_replay` `strided` path (`src/models/delta-net-base.cpp:181-190`) and the CPU
  kernel (`ggml/src/ggml-cpu/ops.cpp:10084-10125`) read the channels-first window through a
  transposed view; shape assertions are replaced by stride-ratio assertions. This is a correctness-
  preserving shortcut born from a shape/stride ontology that assumes contiguous tensors.
- **B6. Scheduler cannot assign a leaf reached only through views.**
  `ggml/src/ggml-backend.cpp:1758-1780`: explicit propagation of backend id from a view node to its
  `view_src` ("4.cur"/"4.vnode") to stop the allocator seeing an unassigned leaf. Views are not
  first-class edges in the backend splitter.
- **B7. Allocator's fixed 16-chunk assumption.**
  `ggml/src/ggml-alloc.c:94,119-176,405-465`: dynamic chunk array because a >16 GiB compute buffer
  packed the remainder into one oversized chunk past RADV's 4 GiB buffer limit. A memory-allocation
  model that assumed bounded virtual-buffer chunks.
- **B8. Vulkan staging buffer size accounting.**
  `ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp:833-846` changed from total/min to max only —
  workaround for the UMA/device-memory assumption that pinned host-visible memory behaves like
  discrete VRAM staging.

## C. Type/format pluralism (one tensor type per tensor, quant blocks as element types)

- **C1. Hard-coded type/shape/backend whitelist for vocabulary row subset.**
  `logits_rows_form` (`src/llama-context.cpp:2083-2094`) lists exactly the types for which
  `test-backend-ops` has a `MUL_MAT_ID(m=1,k=2048)` case (`q8_0, q6_K, q4_K, q5_K, f16, f32, bf16`),
  with an explicit comment that the list follows tested shapes; the CPU cap is a byte heuristic.
  The same gate also limits backends, MTP context, one device, no LoRA/scales (`src/llama-context.cpp:2100-2165`).
- **C2. Vocabulary shortlist implemented as 1-row experts.**
  `llm_graph_context::build_output_head` (`src/llama-graph.cpp:1981-2036`) reshapes `head_w` into
  `[n_embd,1,n_vocab]` and calls `ggml_mul_mat_id` once per output so a shortlist row list picks
  rows; the only representation of "subset of logits" is MoE expert routing. Guards for
  `n_rows <= 65535`, `n_out <= 8`, `n_out*rows <= vocab`, no LoRA/scales/d2t, all sampled outputs,
  etc. are encoded in `rows_off` and `log_logits_rows_off` (`src/llama-graph.cpp:1967-1985`).
- **C3. External shortlist artifact and runtime fallbacks.**
  `common/speculative.cpp:2034-2147` builds per-sequence row lists from markers, seen tokens and
  file order; `scripts/spec-draft-shortlist.py` generates the file; warnings/fallback reset the list
  when a sequence has seen more tokens than rows or the draft context refuses it. A vocabulary
  contract lives in a side file because the model format has no field for it.
- **C4. Backend-specific packed quant scratch layouts.**
  ROCm/CUDA fills `block_q8_1_mmq` column-chunk-major with `D4`/`DS4` variants directly from
  `RMS_NORM` (`ggml/src/ggml-cuda/norm.cu:124-130,296-330`), and `fusion.cu`/`mmq.cu` route around
  `quantize_mmq_q8_1_cuda` via graph-optimizer detection/convert scratch (`ggml-cuda/fusion.cu`).
  The layout is a backend implementation detail that leaks into fusion planning.
- **C5. In-kernel activation quantization and negative-id sentinel in MMVQ.**
  `mul_mat_vec_q_kq_wide` (`ggml/src/ggml-cuda/mmvq.cu:1496-1680`) embeds per-block `y` quantization
  because a separate quantize launch dominates small decode; expert skip is encoded as `id < 0`
  with a zero-output early return (`mmvq.cu:889-891, 1239-1241, 1644-1646`). Sentinel values carry
  control-flow meaning inside a tensor.
- **C6. Architecture-specific kernel selection gates.**
  gfx1151 `Q5_K K=2048 n<=4` forced off few-row WMMA in favour of MMVQ
  (`ggml/src/ggml-cuda/mmq-few.cu:1729-1736`), RDNA3 `q6_K n>1` MMVQ enabled in Vulkan
  (`ggml-vulkan.cpp:9245-9256`), RDNA3.5 `kq_wide` row-count gate to avoid shortlist-head collapse
  (`mmvq.cu:2349-2360`), `ggml_cuda_should_use_mmvq` (`mmvq.cu:352`). All are device-generation
  matches standing in for a model-level cost model.
- **C7. Row-id bounds guards in quantized MoE shaders.**
  `mul_mmq_cm1_funcs.glsl` / `mul_mmq.comp` / `mul_mm_funcs.glsl` guards for `_ne1` vs padded `BN`
  and `B_ROW_VALID` exist because `row_ids` is a padded list whose uninitialised tail was used to
  compute global addresses. The tensor shape says `BN` rows exist; the semantic array only has `_ne1`.
- **C8. Mixed-dtype op definitions.**
  `ggml_dsv4_hc_pre_impl` accepts F16 `x` with F32 weights/dst (`ggml/src/ggml.c:6775-6844`), CPU
  template `ggml_compute_forward_dsv4_hc_pre_t<TX,TW,TD>` (`ggml-cpu/ops.cpp:11728-11768`), and
  `ggml-cuda` `supports_op` exception (`ggml-cuda.cu:4167-4171`) exist because the f16 HC stream
  requires an op whose inputs and output have different dtypes.
- **C9. Loader-time dtype divergence.**
  `LLAMA_BF16_TO_F16` (`src/llama-model-loader.cpp:23-65, 1497-1505`) plans/converts bf16 matmul
  weights to f16 only if every value is exactly representable; tensor's in-memory type no longer
  matches the GGUF header type, and buffer type must accept both.
- **C10. Backend capability by shape gate and runtime escape hatches.**
  `ggml_vk_dense_pf_route` / `GGML_VK_MM_PREFETCH=0` (`ggml-vulkan.cpp:8202-8221, 8835-8860`),
  `GGML_VK_DISABLE_CODEGEN` (`ggml-vulkan-codegen.cpp:15`), `GGML_VK_DISABLE_RMS_NORM_SMALL`
  (`ggml-vulkan.cpp:4600`), `GGML_VK_DISABLE_GDN_CHUNKED`, `GGML_VK_FORCE_FA_FLIP`,
  `GGML_VK_PREFER_HOST_MEMORY`, `GGML_CUDA_SCHED`, `GGML_CUDA_GRAPH_OPT`, etc. Every kernel variant is
  gated by an environment switch so the engine can be repaired in the field without changing the
  ontology.
- **C11. Hand-shaped graph patterns for fusion matchers.**
  `qwen4exp.cpp` / `qwen35moe.cpp` emit `gate = ggml_cont_2d(...)` and drop reshape pairs to match
  `ggml_vk_match_fa_out_gate` (`ggml-vulkan.cpp:19171-19233`); `RMS_NORM_MUL_SIGMUL_CPY`,
  `HC_POST_SIGMOID_GATE_NORM(_CPY)`, `HC_UP_MIX`, `MUL_MAT_ID` pair/down fusions
  (`19233-19344, 20631-20714`) require exact node shapes. Model graph code is written to satisfy the
  matcher pattern, not to express the model.

## D. Batch / speculation / token identity (tokens are not interchangeable independent items)

- **D1. Graph-level tolerance for verify vs decode numerics.**
  `tests/test-llama-archs.cpp:2404-2470` (`--verify-invariance`) exists because a batched MTP verify
  row and a single-token decode row produce slightly different logits on Vulkan (NMSE ~1e-7,
  2e-4), so the test enforces argmax agreement rather than bit equality. The "verify row" is a
  different object from a "decode token" that the batch type conflates.
- **D2. Competing drafters plus greedy n-gram extension.**
  `common/speculative.cpp` `ngram_simple` extension path guarded by `config.size_ngram >= 8`
  (`common/speculative.cpp:2712`), greedy-only (`result_q == nullptr`), capped by `n_outputs_max`;
  `result_q` dual meaning (rejection sampling vs extension) is overloaded. This exists because the
  speculative framework has one slot for "the drafter", not a chain.
- **D3. Shared-prefix/shortlist rows tied to sequence ids.**
  `set_logits_rows` synchronises in-flight graphs, enforces `seq_id < n_seq_max` and one list per
  sequence; partial rows are a per-sequence structure the token batch does not represent natively.
- **D4. Split retry on moved recurrent cells** (see A6) and checkpoint `id_task == -1` slot-file
  exception in `server-context.cpp:2995-2998` (`ckpt_resumed` only protected for task checkpoints,
  not slot-file checkpoints).
- **D5. CPU backend nodes in an all-offloaded graph.**
  `LLAMA_CPU_LIGHT` / `cpu_light` (`src/llama-context.cpp:2420-2437`; `ggml-cpu.c:3649-3660`)
  collapses CPU worker threads to one when the CPU only hosts `GET_ROWS`/views: the scheduler emits
  embedding lookups as CPU ops in a GPU graph, and worker polling steals iGPU power. A graph-level
  "backend placement" workaround at the CPU/GPU boundary.
- **D6. Server slot/resume workarounds.** `ckpt_resumed` (A8); `cache_reuse` disabled for hybrid
  contexts (`tools/server/server-context.cpp:1560-1562` — "cache_reuse is not supported by this
  context") because recurrent state cannot partially rewind like KV cells. A prompt-prefix reuse
  feature operating on the KV-only ontology fails for recurrent models and is turned off.

## E. Model & architecture heterogeneity (a model is not one architecture/dtype)

- **E1. Per-model backend-name allowlists in graph builders.**
  `qwen4exp.cpp:426-460` (`LLAMA_HC_NORM_F16`, `LLAMA_HC_XN_PAD`) and `qwen4exp.cpp:833-870`
  (`LLAMA_GDN_NORM_F16`, `LLAMA_GDN_NORM_PAD`) branch on `ggml_backend_reg_name(dev)` string
  comparison (`"Vulkan"`, `"ROCm"`, `"CUDA"`); `gdn_norm_f16` is Vulkan-only. `qwen4exp.cpp:1003-1010`
  (`LLAMA_QSA_GROUP` env override); `qwen35moe.cpp:597-617`.
- **E2. Hardware cache-set / DRAM-channel stride padding.**
  Comments in `qwen4exp.cpp:451-460` ("breaks the power-of-two 16 KB row stride ... that aliases
  cache sets") and `qwen4exp.cpp:855-860` ("breaks power-of-two row strides that alias DRAM channels
  in ssm_out GEMM"). A representation-level workaround for physical cache/bank topology; the tensor
  shape contains padding whose only purpose is hardware address mapping.
- **E3. Qwen4-specific graph topology invented for device streams.**
  `qwen4exp.cpp:400-470` builds `hc_xn_pad_buf`, explicit `ggml_build_forward_expand` to force view
  order, and fuses `HC_POST_SIGMOID_GATE_NORM_CPY` by construction; `qwen4exp.cpp:342-381` model
  graph for MTP is a separate `graph_mtp` class, `qwen4exp.cpp:696-720` asserts one nextn block.
- **E4. `llama_model_qwen4exp` and `qwen35moe` are hand-specialised architectures.**
  New fields in `src/models/models.h` (`hc_xn_pad_buf`, `gdn_norm_pad_buf`, `t_logits_rows`) and
  per-arch code treat Qwen4/Qwen3.6 as first-class hard-coded families; `set_logits_rows` only
  admits `QWEN35MOE` and `QWEN4EXP` MTP contexts (`src/llama-context.cpp:2120-2126`), so generic
  "MTP" support is actually two model-specific exemptions.

## F. Device memory heterogeneity (one GPU address space, UMA reality)

- **F1. Memory-kind switches and fallback policy.**
  `GGML_VK_PREFER_HOST_MEMORY`, `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM`,
  `GGML_VK_ALLOW_SYSMEM_FALLBACK` (`ggml-vulkan.cpp:5790-5799`), `device->uma` checks throughout
  `ggml-vulkan.cpp`; the dense k-quant prefetch GEMM port (`ggml-vulkan.cpp:3558-3560, 8202-8221`,
  `ggml-vulkan-codegen.cpp` epilogue planner) has throughput sensitive to whether buffers sit in the
  512 MiB carveout or GTT (measured 441 -> 350 t/s regression when forced to host memory). The
  kernels were tuned for a discrete-VRAM ontology that UMA does not satisfy.
- **F2. Backend/cmd-buffer state is per process/device.**
  Persistent SPIR-V disk cache (`ggml-vulkan-shaderc.cpp`, cache key includes shader-source hash) and
  command-buffer replay are caches of compiled dispatch, not ontology fixes; they are optimisations
  whose cache-key correctness is a small workaround library. (Mentioned for completeness; not a
  semantic mismatch.)
- **F3. HIP runtime scheduling workaround.**
  `GGML_CUDA_SCHED` / `hipSetDeviceFlags` blocking sync (`ggml/src/ggml-cuda/ggml-cuda.cu:288-345`)
  overrides the default busy-wait runtime to stop host CPU burning; it is a process/runtime policy
  workaround for the HIP runtime model.

## G. Operational artifact workarounds around the code (outside the C++ tree)

These are not C++ workarounds but complete the same picture; they live in config/ops:

- **G1. Hand-maintained router preset vs Home-Manager-generated preset:** `/etc/halo-box/models.ini`
  is hand-edited while a second `~/.config/llama.cpp/models.ini` exists as a generated artifact;
  presets carry explicit `model =` overrides, so the model identity is inside a text file rather
  than the engine.
- **G2. Hardlinked/custom GGUF artifacts in catalog directories:** `/catalog/.../Qwen4-35B-A3B-hybrid-vC-mtp.gguf`
  has 2 links (`96469028`) and explicit `model =` line, because the router's catalog convention maps
  a directory of `.gguf` files to a model; `Qwen3.6-vE.gguf` lives in `/models/qwen36-35b-ve/` for
  the same reason.
- **G3. External shortlist files:** `spec-draft-shortlist.txt` (32768 rows for both Qwen4 and
  Qwen3.6) plus the `spec-draft-shortlist` / `spec-draft-shortlist-n` preset keys; generated by
  `scripts/spec-draft-shortlist.py`.
- **G4. Grafted MTP head / requantized trunk and head model files:** the production Qwen4 file
  embeds `blk.40` tensors from Unsloth's updated MTP GGUF and mixed-precision dense trunk/head from
  our requant experiments; the model is not a stock upstream artifact and its tensor types are
  non-uniform. This is a data-level workaround for the engine's one-quant-per-model assumptions and
  for the gap between our draft head and the checkpoint's built-in one.

---

## Cross-cutting invariant failures (why this matters)

The workarounds are not cosmetic: they move correctness invariants into places the type system or
backend does not check. Recent failures in this codebase are direct instances:

- the conv-fold `m.state` vs `m.concat` ordering bug (B3) — a hidden side-effect read through an alias
  produced PPL 76.59 vs 23.39 until the state was read from the saved concat head;
- `row_ids` garbage reads into global memory on partial expert tiles (C7);
- `_ne1` tail guards and padded `BN` mismatch (C7);
- graph optimizer keeping `gdn_qk_skip` nodes or a fusion swallowing a skipped norm (B3);
- `mul_mat_vec_q_kq_wide` allocating 16 warps for a 1-row shortlist head, 16-20x slower, because the
  shape gate was derived from an "n rows" ontology (C5/C6);
- HC push-constant shifts after upstream added scale slots (`ca455d7b9`) — an out-of-band struct
  protocol between host and shader;
- half-restored hybrid context (A5) and checkpoint eviction (A8).

## What a root fix would require (candidate directions, not a plan)

1. **Give graph nodes a first-class effect/aliasing schema**: declare reads/writes side-effect ranges
   on the tensor (`node->effects` / memory tokens) so barriers, allocator deps and skip checks are
   derived, not maintained by hand (`fused_extra_srcs`, `gdn_qk_skip`, `tensors_overlap` checks).
2. **Make device state a first-class graph object** (cache tensors already are, but give them
   temporal roles: method/pending/committed) and a transaction boundary for restore/checkpoint
   ownership. Eliminates `moved_rs` retries, `ckpt_resumed`, half-restored handling, replay `keep`.
3. **One native "subset logits" op** with a rank/row-index contract, instead of 1-row mixed-expert
   `MUL_MAT_ID` and `logits_rows_form` whitelist + external shortlist artifact.
4. **Tensor dtype as a negotiated capability**: backend/op checks return a cost/layout plan,
   avoiding hard-coded type lists (`logits_rows_form`, `supports_op` dtype hacks) and model-source
   graph reshapes for matcher patterns.
5. **Explicit memory-kind allocation** (carveout vs GTT, host-visible vs device-local) so kernel
   routing and buffer placement are chosen by declared constraint, not by env-var fallback after a
   21% regression (F1).

Until then, every new model family or backend feature will add another entry to this list rather
than changing the structure that produces it.
