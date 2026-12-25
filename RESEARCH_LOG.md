# ROCm optimization research log

## 2026-12-22 - halo-box, Crucible, Strata, and Gufo survey

Question: what can be borrowed from the other Strix Halo (`gfx1151`) engines to improve ROCm in `umallama-slim`, while keeping the upstream llama.cpp base?

### Landed

- `74e60fc5f` (ROCm GDN prefill): changed `gdn_cols_per_warp` from 4 to 8 in `ggml/src/ggml-cuda/gated_delta_net.cu`.
  - `test-backend-ops perf` back-to-back old/new ROCm0: 16x128x2048/v2 `6348 -> 3302 us` (1.92x); 16x128x4096/v2 `22245 -> 9536 us` (2.33x); 32x128x1024/v1 `3271 -> 1780 us` (1.84x).
  - Model pp4096: Qwen3.6 stock `2140.8/2107.8 -> 2197.1/2192.8 t/s` (+2.6/+4.0%); Qwen4 stock average `+1.7%` (3 of 4 warm pairs ahead).
  - Correctness: `GATED_DELTA_NET` ROCm op tests `100/100`, `test-llama-archs -b ROCm0` `175/175`.
  - `cols_per_warp=16` compiled but was slower (3648 vs 2378 us on 2048/v2), reverted.
- `12ae1bb8c` (ROCm MoE epilogue): fused the F32 residual `ADD` after the MoE weighted reduction into the reduction kernel, adapted from halo-box `1be388445`. Removes one ADD launch and its intermediate read+write per MoE layer; arithmetic is the same sum after the expert weighted sum. Verified: ROCm `qwen4exp` and `qwen35moe` arch tests pass (~2e-7 NMSE), residual ADD op cases pass, and the fusion engaged 151 times in the Qwen4 arch harness. Model-level speed not measured yet because live router traffic was active.
- `84c0d944d` records this survey in `LOCAL.md`.

### halo-box/strix-llama.cpp

Upstream is a llama.cpp fork with GPU branches beyond ggml-org upstream.

- `rocm/mmq-q8-j128-rdna35`: RDNA3.5 Q8_0 J128 I64 split-wave tile (`645ec0c41`), Q8_1 preparation reuse across MMQ pairs (`81728ae54`), Q8_0 KV flash-attention tile (`0501a2170`).
  - Ported the tile change to our tree and tested it: Q8_0 `m=2048 k=4096` `15.98 -> 18.67 TFLOPS`; stock Qwen3.6 pp4096 `+5%`; stock Qwen4 pp4096 `-2.5%` (different Q8_0 trunk shapes).
  - Production Qwen4 vC and Qwen3.6 vE have no Q8_0 dense weights. Reverted the port rather than regress stock Qwen4; a shape-gated variant would need a second J128 config.
- `hb/gfx1151-coder-prefill-2` / `hb/gfx1151-coder-decode-2`: RDNA3.5 K-quant decode matvec with in-kernel activation quantization, one-launch decode MoE router/top-k, FFN/attention norm fused into matvec, GQA8 head-dim-128 WMMA flash attention, f16 split partials. Strongest remaining ROCm decode/prefill candidates.
- `hb/hip-gdn-fusion-revive`: `gdn_decode_fused_cuda` decode fusion with in-place state read; not present in our tree.
- `rocm/longctx-stability`: DeepSeek HC pre/post on GPU, QSA uint32 block ids and 1M depth bounds.
- Other halo-main PR commits include QSA prefill/decode with Q8_0 KV, GDN decode fusion, Q/K norm+RoPE fusion, and small decode weight prefetch.

### Crucible

Separate C++/HIP engine using EXL3/FP8 formats. Not directly patchable into GGUF llama.cpp, but portable ideas:

- prefetch next weights into the 32 MB MALL on a side stream (reported 1.15-1.21x on small chains),
- 16K-row prompt launches,
- strict batch-row-invariance gates.

### Strata

Separate `.strata`/GGUF HIP engine. Its Strix Halo notes independently validate the GDN direction:

- four lanes per column, two columns per lane, conv/norms fused,
- GDN split over four blocks per head,
- shared expert on a second stream,
- top-k register threshold 4096,
- gfx1151 hipBLASLt tuning table.

### Gufo context

Gufo's dedicated Qwen4 ROCm kernels (`GdnPrefillKernel`, fused SSM projection + conv, one-launch HC mixer, cooperative `SmallGemm`) motivated the GDN tiling change and remain the blueprint for the next ROCm sessions.

## Upstream CUDA/HIP MMVQ grouping (`e251ff1fd`, merged as `0e1076663`) on ROCm decode (2026-12-22)

Same build, only `libggml-hip` swapped (pre-merge vs merged), `llama-bench -p 0 -n 128 -r 3 -fa 1`, arms
interleaved nogroup/group/nogroup/group on an idle box. Qwen4 vC-mtp: 47.94/49.75 -> 50.59/50.25 t/s (~+3%,
group arms also tighter, sd 0.6 vs 2-4.6). Qwen3.6-vE: 61.85/63.84 -> 63.10/63.10 t/s (neutral). Kept.
Merge fix: the new grouping check now passes the weight shape to our 5-argument `ggml_cuda_should_use_mmvq`.

## Verify-batch invariance (Crucible's batch-row-invariance gate, halo-box `97a3ce0d5`) (2026-12-22)

New `test-llama-archs --verify-invariance [-a arch] [-b dev]`: decode a 24-token prefix, then the next 4 tokens
(production verify width, n-max 3 + 1) as one batch vs one token at a time, compare target logits.
CPU: bit-identical 4/4 rows on qwen35moe and qwen4exp. Vulkan0 (4 seeds): 0/4 rows bit-identical, argmax 4/4,
NMSE 1.2-2.0e-7, max abs 2e-4 (qwen35moe) / 4-6e-5 (qwen4exp). So under MTP the accepted tokens equal greedy
one-token decode except on near-ties inside that noise; this explains the late greedy-text divergence seen when
toggling speculation. Making them bit-identical means running verify rows through the n=1 kernels
(`NUM_COLS=1` matvec, no q6_K MMVQ), which is what makes batched verify cheap; not adopted. The test fails only
on an argmax flip or NMSE > 1e-4, so it guards against a real verify-path bug, not this noise.

## Larger prompt launches (Crucible's 16K-row launches): already refuted for Qwen4 on Vulkan

Existing measurements, not re-run: `~/bench36/ub-sweep.log` (2026-12-21, Qwen4 vC, pp4096) b2048/ub2048
2004.4, b4096/ub2048 1991.8, b4096/ub4096 1896.1 (-5%); `~/bench36/ubdepth.raw` (2026-12-20, two rotated
rounds) ub 2048/3072/4096 level within +-1% at pp16384 and ub4096 1-4% slower at pp32768. ub 2048 stays.

## RDNA3.5 decode matvec + fused MoE router/top-k (halo-box `d6bb84b43`, `8ca42550e`, `3003e0714`, `73ca6605c`) — 2026-12-22

Ported two gfx1151 ROCm decode optimizations into the HIP backend:

1. **`mul_mat_vec_q_kq_wide`** (`ggml/src/ggml-cuda/mmvq.cu`): RDNA3.5 single-column K-quant (`Q4_K`/`Q5_K`/`Q6_K`)
   `MUL_MAT` and `MUL_MAT_ID` with in-kernel activation quantization into shared memory (`V=4` adjacent lanes per
   thread, 16 warps/block = 64 rows/block, exact `warp_reduce_sum<32>` butterfly). Skips the separate
   `quantize_q8_1` launch. Long rows (`K > 2048`, except dense `nrows <= 2048` up to `K <= 4096`) and
   LM-head-sized matrices (`ne01 >= 65536`, where per-64-row-block re-quantization made Q5_K 1668 vs 1496 µs)
   keep the existing path. Negative expert ids (`ids[channel_dst] < 0`) zero output rows and return early.
2. **`topk_moe_router_cuda`** (`topk-moe.cu`, `fusion.cu`, `common-context.cuh`, `ggml-cuda.cu`): fuses the F32
   router `MUL_MAT` (one token) + `topk_moe` selection into one launch via an arrival counter (`topk_counter`),
   plus optional fused `RMS_NORM -> MUL` input. Uses `hipStreamIsCapturing` guard so the counter is allocated
   before graph capture.

Also prototyped and removed `mul_mat_vec_q_kq_group_wide` (0 hits on Qwen4/Qwen3.6 without halo's `graph_optimize`
Q/K/V reorder) and `gdn_decode_fused_cuda` (0 hits: `umallama-slim` already uses in-kernel GDN prologue + state
store fusion).

### Verified on ROCm0 (gfx1151)
- `test-backend-ops test -b ROCm0 -o MUL_MAT -p "type_a=(q4_K|q5_K|q6_K),type_b=f32"`: 344/344 passed
- `test-backend-ops test -b ROCm0 -o MUL_MAT_ID -p "type_a=(q4_K|q5_K|q6_K),type_b=f32"`: 225/225 passed
- `test-backend-ops test -b ROCm0 -o TOPK_MOE`: 694/694 passed
- `test-llama-archs -b ROCm0`: **175/175 passed** (`qwen4exp` NMSE ~2.0e-7, `qwen35moe` ~2.2e-7)

### Measured (`llama-bench -p 0 -n 128 -r 3 -fa 1 -ngl 99`, interleaved `libggml-hip.so` swap)
- **Qwen4-35B-A3B-hybrid-vC-mtp.gguf**:
  - `rocprofv3` (`tg64`, idle): dispatches/tok **1914 → 1511** (`quantize_q8_1` 453 → 90; `topk_moe_router_cuda`
    40/40 layers), token wall median **20.97 → 19.07 ms** (min 20.81 → 18.84 ms).
  - `llama-bench`: **50.78 ± 0.31 → 51.99 ± 1.53 t/s** (interleaved pair, earlier pair 49.75 → 52.23 t/s), ~+2.4–5%.
- **Qwen3.6-vE.gguf**:
  - `rocprofv3` (`tg16`): `quantize_q8_1` 0 calls (all K-quant matvecs in-kernel), `topk_moe_router_cuda`
    40/40 layers.
  - `llama-bench`: **57.88 / 56.35 → 59.87 / 58.48 t/s** (+3.4% / +3.8%).

Caveat: some `llama-bench` rounds had ambient CPU load (`node-MainThread` ~1300%) inflating variance; cpu/profiler
min-time and dispatch reductions are deterministic. Production remains on Vulkan release `4a0c35707`.

## Production Qwen4 MTP verify-pass trace on ROCm and the row-list `kq_wide` regression (2026-12-22)

Tracing the actual production path (`rocprofv3` on `llama-cli` with `--spec-type draft-mtp --spec-draft-n-max 3
--spec-draft-p-min 0.15` and the shortlist; `-b 4096 -ub 2048`) showed that the verify pass is n=4 (1 + 3 drafts),
so the single-column `kq_wide` / `topk_moe_router` optimizations from `124590c71` do not engage there (they help
no-spec decode and n=1 draft steps only). The steady ROCm cycle was: verify pass 23.4 ms busy, catch-up 0.4 ms,
three draft steps 0.9-1.0 ms each (after fix). Verify-pass top kernels: `mul_mat_vec_q_moe` ~9.0 ms (at DRAM roof),
`mul_mat_vec_q<q6_K,4>` ~5.2 ms, `mul_mat_q_few_wmma<q5_K>` ~4.3 ms, `gated_delta_net` 1.05 ms, router/top-k
~1.2 ms, flash-attn 0.47 ms.

**Critical regression found and fixed:** `mul_mat_vec_q_kq_wide` intercepted the draft shortlist output head
(`MUL_MAT_ID`, `ne01 == 1`, `nchannels == 32768`, `ncols_dst == 1`): its 64-rows-per-block layout launched 16 warps
per block for a single row. The head took **3493-4020 us** instead of **205 us** on stock `mul_mat_vec_q`
(16-20x slower), raising the ROCm MTP cycle busy median from 27.0 ms (pre-`kq_wide` base) to **40.3 ms**.
Fixed by requiring `ne01 >= MMVQ_KQW_V*MMVQ_KQW_NWARPS` (64) in `kq_wide`'s shape gate (`mmvq.cu`). With the gate:
shortlist head 205 us, cycle busy median 26.3 ms (vs 27.0 ms pre-`kq_wide`), verify 23.4 ms.

**Q5_K `n=3..4` at `K=2048`: MMVQ beats few-row WMMA on gfx1151.** Disabling `few_wmma` for dense Q5_K `K=2048`
`n<=4` (`mmq-few.cu`) sends the MTP verify projections to `mul_mat_vec_q<q5_K, n>`:
- Qwen4: `attn_qkv_gate` 86.7 -> 80.7 us (30 calls), output head 1589 -> 1542 us; cycle busy
  26.31 -> 26.10 ms; n=3 trace Q5_K total 25.96 -> 22.09 ms.
- Qwen3.6-vE: 60 Q5_K verify calls 3.00 -> 2.70 ms; verify busy 22.19 -> 21.80 ms (-1.8%).
Query note: Q6_K `few_wmma` from n=4 was also tried and reverted (verify busy 23.41 -> 23.9 ms; slower).
Verified after both changes: ROCm `MUL_MAT` Q5_K OK, `qwen4exp` (1.91e-07), `qwen35moe` (2.28e-07),
full ROCm arch suite 175/175.

## Shared MMVQ q8_1 scratch across matmul readers (2026-12-22)

`ggml_cuda_convert_add_scratch` now also registers a lazy MMVQ q8_1 scratch for any producer whose
output is read by multiple `MUL_MAT`/`MUL_MAT_ID` nodes in the same graph split (F32/BF16, contiguous,
k multiple of 32, rows <= `MMVQ_MAX_BATCH_SIZE`, shape-compatible views unwrapped). The first reader
quantizes the producer output into the graph-owned scratch and marks it via `convert_scratch_set`; the
remaining readers reuse it; the scratch is invalidated at graph_compute end as before. Producer-written
RMSNorm->MUL q8_1 conversion is unchanged.

On the Qwen4 MTP verify graph (n=4, production preset) this removes duplicate quantize launches for
shared activations such as `DSV4_HC_PRE -> attn_qkv_gate + ssm_beta_alpha + MoE gate_up` and the shared
expert pair:

- `quantize_q8_1` launches per verify pass: **492.4 -> 366.3** (-126)
- quantize kernel busy: **0.899 -> 0.542 ms** per verify pass
- Served Qwen4 MTP A/B (14 prompts, warmup discarded): ratios after warmup **1.007-1.017** (median
  **+1.2%**), all generated-text hashes identical between arms. First two post-load requests were noisy
  (page-in/startup); the steady prompts are consistent.
- Verification: `test-llama-archs -b ROCm0` **175/175**; Qwen4 greedy outputs identical on 14 prompts.

## Qwen4 ROCm prefill trace and Q6_K MMQ threshold experiment (2026-12-22)

Prefill kernel trace (`llama-bench -p 2048 -b 2048 -ub 2048 -fa 1`, Qwen4 hybrid-vC-mtp) shows ~30% of
kernel busy time in rocBLAS f16 GEMMs (`Cijk_Alik_Bljk_HB_MT128x128x32_MI16`) plus ~8% in f16 conversion
kernels and q6_K weight dequantization: on RDNA3.5 `ggml_cuda_should_use_mmq` routes Q6_K batches >256 to
`ggml_cuda_mul_mat_cublas` (dequant q6_K->f16 + rocBLAS), while Q5_K goes through `mul_mat_q` MMQ.
GDN prefill is ~117 ms per 2048-token pass (still ~2x Vulkan even after `cols_per_warp=8`); HC pre+post
~121 ms; norms ~54 ms; MoE weighted reduction ~34 ms.

Tested changing the RDNA3.5 Q6_K threshold to use MMQ for all prefill batch sizes (`pp4096 -r 2`):
Qwen4 1456 -> 1474 t/s (+1.2%) but Qwen3.6-vE 2060 -> 2030 t/s (-1.5%). Not a clear win; reverted and
kept the upstream threshold. Next prefill lead is the Q6_K dense path (rocBLAS vs MMQ tile tuning) rather
than simply flipping the threshold.

## ROCm prefill: `ROCBLAS_USE_HIPBLASLT=1` on gfx1151 (2026-12-22)

The Q6_K dense prefill path goes through `ggml_cuda_mul_mat_cublas` (dequant Q6_K -> f16 + f16 GEMM), resolved
by rocBLAS. Setting `ROCBLAS_USE_HIPBLASLT=1` dispatches those GEMMs to hipBLASLt. `llama-bench -p 4096
-b 4096 -ub 2048 -fa 1 -r 2`, arms interleaved off/on/on/off:

- Qwen4 hybrid-vC-mtp: off 1460.2 / 1465.8 -> on **1488.1 / 1492.8 t/s** (+2.0-2.2%, tight sd)
- Qwen3.6-vE: off 2024.4 / 2079.1 -> on 2039.6 / 2044.6 t/s (neutral/mixed; within spread)
- Quality check (Qwen4, 1 chunk 2048): PPL off 1.6557 +/- 0.08298, on 1.6547 +/- 0.08297 (inside spread).
- Kernel trace confirms hipBLASLt kernels (`Cijk_Alik_Bljk_HHS_BH_...UserArgs...`) replace rocBLAS HB GEMMs.

Not made a default in code; it is an environment switch (`ROCBLAS_USE_HIPBLASLT=1`) with a small Qwen3.6
tradeoff on this ROCm 7.2.4 / hipBLASLt 1.2.2 stack. Strata ships gfx1151 tuning tables only for hipBLASLt
1.4.0/1.4.1/1.5.0 (100400/100401/100500), not this 1.2.2 (100202), so no tuning table was applied.

## ROCm: enabled the f16 HC stream on Qwen4 prefill (2026-12-22)

`build_hc_mix` already had an f16 HC stream (norm output `xn` stored F16, padded row stride) but allowed it
only on Vulkan; CUDA/ROCm kept F32 because `dsv4_hc_pre` assumed x and dst had the same type and
`MUL_MAT` support rejected quantized weights with an F16 activation. Implemented the missing ROCm/CUDA
pieces:

- `dsv4_hc_pre_f32_v4` now accepts F16 or F32 `x` (F32 gate/weights/dst); scalar fallback instantiates
  `T_x=half` too. `supports_op` accepts `DSV4_HC_PRE` with F16 x / F32 dst, and `MUL_MAT` with quantized A
  and F16 B (goes straight to the existing cublas dequant-A + F16 GEMM path).
- `qwen4exp.cpp` enables `hc_norm_f16` on ROCm/CUDA as well as Vulkan (`LLAMA_HC_NORM_F16=0` overrides).

Measured on gfx1151, `Qwen4-hybrid-vC-mtp`, `llama-bench -p 4096 -b 4096 -ub 2048 -fa 1 -r 2`,
four interleaved runs off/on/on/off under load ~3:
- off: 1477.5 / 1485.9 t/s
- on: 1539.7 / 1527.0 t/s -> **+3.5-4.2% Qwen4 prefill**

Quality/correctness:
- Qwen4 1-chunk PPL 1.6557 (off) vs 1.6556 (on), same spread.
- `test-llama-archs -b ROCm0`: **175/175 passed** (qwen4exp NMSE 1.98e-07).
- `test-backend-ops -b ROCm0 -o DSV4_HC_PRE -o DSV4_HC_POST`: passed.


## Qwen4 ROCm Q5_K MMQ J-tile sweep (2026-12-22, negative)

Fresh `rocprofv3` on one pp2048 Qwen4 chunk showed `mul_mat_q<Q5_K,128>` (attn_qkv_gate) and
`mul_mat_q<Q5_K,64>` as 12% + 8% of GPU kernel time. Tested capping RDNA3.5 Q5_K dense J at
112/96/80/64 vs default 128 at the exact production shape (`MUL_MAT type_a=q5_K m=12288 n=2048 k=2048`):
J128 5049/5002 us, J96 5058/5039, J112 5262/5348, J80 5499/5462, J64 5980/5970. Default J128 stays;
added the production-shape Q5_K case to `tests/test-backend-ops/gemm.cpp` as regression/perf cover.

## ROCm Qwen4 decode small-weight prefetch experiment (2026-12-23, negative)

Ported halo-box `e59e505d2` + `28caec648` (side-stream prefetch of <4 MB decode weights into L2
between large reads, enabled for Qwen4) with our newer concurrent-stream API. Verified the kernel
launches on `qwen4exp` (rocprofv3), correctness `qwen4exp`/`qwen35moe` arch tests passed, and
benchmarked the production hybrid Qwen4 on ROCm0 (`llama-bench -p 0 -n 128 -r 3 -fa 1 -ngl 99`,
same binary, `LLAMA_CUDA_WEIGHT_PREFETCH=0` off vs on, four arms each):

- 4 MB threshold: off 52.91 / 50.51 t/s vs on 43.84 / 44.29 t/s — clearly slower.
- 1 MB threshold: off 49.96 / 52.69 t/s vs on 49.56 / 49.38 t/s — neutral/slightly slower.
- Reverted; tree restored to `e49de81ed`. Prefetch does not pay on the requantized Qwen4 (likely
  extra read traffic outweighs latency hiding in this weight mix); do not re-port without a
  per-model threshold/shape study.

## 2026-12-23 current gap vs halo-box (same Qwen4 hybrid model, Vulkan)

Head-to-head `llama-bench -p 4096 -n 128 -b 4096 -ub 2048 -fa 1 -ngl 99 -r 2` on the production
`Qwen4-35B-A3B-hybrid-vC-mtp.gguf`:
- umallama `cc020796e`: pp4096 1997 / 2040 t/s, tg128 67.65 / 65.72 t/s
- halo-box `290950038` (Dec 17 build): pp4096 2308 / 2315 t/s, tg128 64.74 / 64.75 t/s

So Qwen4 prefill still trails halo-box by ~14-15%; raw decode is ~3% faster on umallama. On Qwen3.6-vE
the first clean pair was pp4096 2786 vs 3000 t/s (halo +7.7%) and tg128 78.8 vs 76.6 (umallama +2.8);
round 2 was host-load noisy for both.

`profile.py` per-pass profile of the same Qwen4 pp4096 run: umallama 1050.5 ms vs halo 929.9 ms.
The main umallama charges:
- QSA selection attention: `FLASH_ATTN_EXT ... m(4352,2,1,1024)` 10 calls / 113.1 ms vs halo's
  `FLASH_ATTN_EXT` 9 calls / 60.6 ms + `FA_SEL_KV_DEQUANT` 5.0 ms -> ~47 ms, the largest single item.
  Requires halo's `flash_attn_sel_cm` head-in-columns kernel + maskless QSA graph plumbing.
- Dense quant GEMMs: our mmq path trails halo's register-prefetch/XL/wave32 dense coopmat stack
  (e.g. `q6_K m=2048 n=2048 k=4096`: 70.5 vs 48.7 ms; `q5_K m=12288`: 129.0 vs ~111 ms). Halo's
  dense prefetch stack (`mul_mm_pf_funcs.glsl` + XL 256x256 + wave32) is absent here.
- MoE gate/up pair SwiGLU: our `MUL_MAT_ID_PAIR_SWIGLU_F32` q4_K 74.4 ms vs halo f16-output
  `MUL_MAT_ID_PAIR_SWIGLU` 56.7 ms; halo's f16 MoE graph chain (`fused_moe_f16`) is not ported.
- Smaller: HC/MoE epilogue fusions (`HC_MOE_EPI_SE`, HC defer), bf16->f16 weights, GDN conv folding.

Closing the gap is not a flag change; highest-value next step is the QSA selected-key kernel port
(or the dense prefetch stack if prioritizing Qwen3.6/Qwen4 GEMMs). Profile logs in /tmp only; no
production or source change this pass.

## 2026-12-23 halo-box dense prefetch GEMM port: tried, not shipped

Ported halo `ac0e4bef1` (register-prefetch f16-B KHR coopmat tile, `mul_mm_pf_funcs.glsl`) plus the `c9c5d812a` wave32
retile for dense q4_K/q5_K/q6_K/iq4_xs GEMMs (k >= 1024, n >= 32), routed off int8 MMQ. Correctness: 413/413 MUL_MAT
k-quant cases plus new routed-shape cases, qwen4exp/qwen35moe/qwen35 arch OK. WIP saved as
`~/bench36/vk-dense-prefetch-port-WIP.patch`; tree reverted.

Op level (n=2048, quiet box, 3 rounds): q5_K 12288x2048 0.90x, q5_K 8192x2048 0.91x, q4_K/q6_K m=512 0.89-0.93x of int8
time, but q6_K m=2048 k=4096 1.26x, q6_K m=256 k=8192 1.13x (q6_K then gated to m<=1024, k<=2048). Halo's own build matches
these numbers (q5_K 12288: halo 3.87 ms vs ours-pf 4.05 vs int8 4.43), so the halo dense GEMM lead is this tile.

Model level is placement-sensitive and NOT a safe default:
- Qwen4 pp4096 +0.8..2.5%, Qwen3.6-vE +1.4..1.6%.
- Qwen3.8-27B (q5_K/iq4_xs dense): pp2048 +6.5%, pp4096 with q4_0 KV +5.8%, but pp4096 with q8_0 or f16 KV **-21%**
  (441 -> 350 t/s, 3 rounds either order). Same pipelines, same scratch sizes, no clock/thermal change (2.87-2.90 GHz).
- `GGML_VK_PREFER_HOST_MEMORY=1` makes the pf arm slow in every configuration (345-354 t/s) while int8 stays at 445;
  op level q5_K 17408x5120 goes 14.5 ms -> 20.8 ms with host memory. So the pf tile is fast only when its buffers land
  in the 512 MiB VRAM carveout and ~35% slower from GTT (4K-page / TLB sensitive access pattern; int8 MMQ is not).
  Carveout residency is allocation-order luck near its cap, so the win is not reproducible across KV/ctx settings.

Shipping it requires fixing the GTT sensitivity (e.g. halo's XL 256x256 tier which halves staged elements, or a
B-tile access order that is TLB-friendly), then re-measuring with PREFER_HOST_MEMORY as the worst case.

## 2026-12-23 dense prefetch GEMM shipped with XL tier and RADV LDS pad

The earlier pf port was reverted because its L pf tile lost 21% on Qwen3.8 pp4096 q8_0 KV. Root cause found in
halo-box's later commits: the XL 256x256 tier (`xl_warptile {512,256,256,32,64,64,2,16,16,16,32}`, 16 wave32
subgroups, pinned to 32) halves the B re-reads per WMMA, its prefetch loop keeps only row 0's tile addressing in
registers (XL_IDX_BASE, all types except q4_K) and re-reads B fragments per accumulator row
(`subgroupMemoryBarrierShared`), staying at 192 VGPRs with 0 spills. Also ported halo's RADV LDS stride pad
(SHMEM_STRIDE_PAD 2 instead of 4 for RADV >= 25.3, bk >= 32) and its shmem-size mirror.

Routing: q4_K/q5_K/q6_K/iq4_xs dense GEMMs with m >= 128, k >= 1024, n >= 32 (m=64 ssm_beta_alpha stays int8:
64 us vs 205 us); XL when 2*waves_xl <= waves_l. `GGML_VK_MM_PREFETCH=0` keeps everything on int8.

Results (quiet box, interleaved, llama-bench pp4096 ub2048 fa1 q8_0 KV, -r 2):
- Qwen4 hybrid-vC-mtp: 1967/1975 -> 2038/2048 t/s (+3.6%); in-model pass 1042 -> 988 ms; q5_K m=12288 130 -> 104 ms
  (29.8 TF, beats halo's split 111 ms), q6_K m=260 k=8192 62 -> 47 ms, q6_K m=2048 k=4096 71 -> 69 ms.
- Qwen3.6-vE: 2692/2806 -> 2731/2865 t/s (+1.5-2.1%).
- Qwen3.8-27B: 445/440 -> 509/529 t/s (+14-20%); the old -21% regression is gone.
- Worst-case placement (GGML_VK_PREFER_HOST_MEMORY=1): Qwen4 1958 -> 2031, Qwen3.8 442 -> 527 t/s (no regression).
- Decode tg128 unchanged within noise (pf needs n >= 32).
Correctness: MUL_MAT all types Vulkan 2/2 backends passed, qwen4exp/qwen35moe/qwen35 arch OK.

## 2026-12-23 short-row subgroup RMS norm + fused f16 GDN output norm (halo-box port)

Ported halo's `rms_norm_small.comp` (one subgroup per row, ne00 <= 256) with RMS_NORM(+MUL), RMS_NORM_SCALE (GDN q/k l2),
RMS_NORM_MUL_MUL and RMS_NORM_MUL_SIGMUL_CPY: the Qwen4 GDN output norm writes ssm_out's f16 B directly, rows padded by
LLAMA_GDN_NORM_PAD (default 128 f16). Adapted for our fused wqkv_z: z is a strided view, read in place (token stride via
pc.ne). The small kernel never replaces a codegen epilogue dispatch (that hijack broke qwen4exp arch NMSE 3e2 until guarded),
and SCALE / MUL_MUL only take it at >= 256 rows (decode n=1: epilogue 1.51 us vs small 1.90 us).
Switches: LLAMA_GDN_NORM_F16 (auto on Vulkan), GGML_VK_DISABLE_RMS_NORM_SMALL.

Qwen4 hybrid-vC-mtp pp4096 (interleaved): 2056/2051 -> 2122/2122 t/s (+3.3%); host-memory placement 2039 -> 2145 (+5.2%).
Per pass: norm + sigmoid-mul + ssm_out 95.3 ms -> 65.1 ms. Decode unchanged (16.30 ms/token). Qwen3.6-vE neutral (2683 vs 2686).
PPL c512x2: Qwen4 11.609 -> 11.571, Qwen3.6 19.659 -> 19.725 (both inside +/-1.4 / +/-2.7).
Checks: full Vulkan op suite 28083/28083, qwen4exp/qwen35moe/qwen35 arch OK.

## 2026-12-23 halo chunked GDN prefill (stage 1: non-replay path)

Ported halo's gdn_chunk_prep/scan.comp (RDNA3 RADV wave32 hand-built WMMA fragments, CL=32). Our RDNA3 GDN at a 2048
ubatch was the sequential scan (cm_min_tokens 4096 keeps the upstream chunked cm kernel off). Taken for GDN ops without
replay sources, S_v 128, scalar gate, K == 1, >= 64 tokens. GGML_VK_DISABLE_GDN_CHUNK2=1 keeps the scan.
- GDN per 2K chunk on Qwen4: 50.0 -> 35.1 ms (halo's bare kernel 39.6 ms on its tree).
- pp4096 (interleaved): Qwen4 2128/2117 -> 2160/2235 t/s, Qwen3.6-vE 2747 -> 2879 (+4.8%).
- Accuracy: f16 WMMA operands, NMSE 1.6-1.9e-7 flat 64..4097 tokens (2.4e-6 on correlated q/k); test bound 5e-7
  (5e-6 correlated) on Vulkan for these shapes, as halo. Qwen4 PPL c2048x4 6.631 -> 6.641 (+/-0.26).
- NOT active in production: served MTP builds the replay/pending-store GDN variant for every ubatch (rs_replay), which
  this kernel does not handle. Halo avoids it by building a plain K=1 GDN for wide ubatches. Stage 2 = replay support.
- Folds still to port: q/k l2 norm (RMS_NORM_SCALE, ~10 ms) and conv + SiLU (~21 ms) into the chunk loads.

### 2026-12-23 stage 2: replay support (served MTP prefill)

Served MTP builds the replay GDN variant for every ubatch, so stage 1 never engaged in production. Chunk path now also
takes replay ops with keep=0 and no fused pending stores: the scalar replay kernel is dispatched first with n_tokens=0
and keep set, which writes exactly the post-replay state into split-k scratch, then the chunked op reads it instead of the
state input. No extra buffer or copy; the prep does not read the state so it still overlaps.
- Replay op 2048 tokens, v_repeat 3, n_pend 4: 3655 -> 1281 us (2.9x); 1673: 1485 -> 1110 us.
- Served MTP prefill (Qwen4, 5769 prompt): GDN 55.8/54.9 -> 38.4 ms per 2K pass; pp 1472 -> 1683 t/s in the profiled pass.
- Correctness: 98/98 GDN ops (incl. every replay/pending case) vs CPU; qwen4exp/qwen35moe/qwen35/qwen3next 3/3 each;
  Qwen3.6 PPL 10.2575 -> 10.2547; 3-turn served MTP chat on both arms answered the needle questions identically (873).
  GDN_PROLOGUE 65-token case moves to the chunked path: bound raised to 5e-7 on Vulkan for these shapes only.
- Installed 90a79dbe2723-slim-20261223-105711 (op suite 28083/28083 green; live 11,335-token prompt at ~1402 t/s, correct
  needle, draft acceptance 1.00, zero journal errors). Banner still prints 158d7fa38: cmake caches the commit at configure
  time and build-vulkan was configured after the stage-1 commit; release name and source.tar.gz carry 90a79dbe2.

## 2026-12-23 Qwen4 pp4096 composition with the current build (`0408379bc`)

Roadmap step 1, two `GGML_VK_PERF_LOGGER` passes of `llama-bench -p 4096 -b 2048 -ub 2048 -fa 1 q8_0 KV`, idle box,
production model unloaded. Pass totals 1767.6 ms then 1384.1 ms, so only the shares are usable.

| share | item | ops |
|---:|---|---|
| ~25% | dense k-quant GEMMs | q5_K m=12288 21.6 TF, q6_K m=2048 k=4096 23.2 TF, q6_K m=260 k=8192 10.5 TF, q6_K m=8192 k=256 10.8 TF, q6_K m=512 11.0 TF |
| ~24% | MoE experts | MUL_MAT_ID_DOWN_MUL q5_K 8.2%, PAIR_SWIGLU q4_K 7.6%, q5_K 3.1%, iq4_xs 3.1%, q6_K 2.4% |
| ~15% | HC chain | HC_POST_SIGMOID_GATE_NORM_F16 6.4% (77 calls), DSV4_HC_PRE 5.3% (80), 8-way ADD 3.4% (38) |
| **10.1%** | QSA attention | FLASH_ATTN_EXT 10 calls, 13.97 ms/call |
| 3.0% | GDN | chunked path, 30 calls at 1.38 ms |
| 2.1% | conv | CONCAT_SSM_CONV_SILU, 30 calls at 0.97 ms |
| ~1% | q/k l2 norm | dropped out of the top 20 once warm |

Absolute per-op times swing with process warm-up, not clock state: the 2048-token GDN shape measured 3570 us on a
cold process, then 2160 us warm in the same process, and the profile's own GDN share moved 5.9% -> 3.0% between the
two passes. Consequence: on this box, per-op numbers from separate processes are not comparable, and a profile's
absolute ms are not either; use interleaved A/B or shares of one pass.

The measurement changes the roadmap order: the HC chain (~15%) is the largest ported-fusion target, ahead of QSA
attention (10.1%) and well ahead of conv + q/k norm (~5% together).

## 2026-12-23 GDN q/k-norm and conv-fold prepasses (halo-box port)

Ported halo-box's `ggml_vk_gdn_qk_norm_prepass` + `ggml_vk_gdn_conv_fold_prepass` (plus the `conv_fold`/`qk_norm`
fields of the chunked GDN dispatch, the node-loop skip, the `fused_extra_srcs` barrier tracking, the graph_optimize
alloc deps, and the `test_gdn_conv_prefill` whole-graph cases). The prep/scan shaders already carried the fold code; the
host wiring was missing.

- The q/k l2-norm fold engages on Vulkan prefill: q and k reach the prep raw and are normalized inside it
  (`RMS_NORM_SCALE` nodes skipped).
- The conv + SiLU fold now also engages on real model graphs. Under graph_optimize the conv-state store CPY is scheduled
  before the GDN (it depends only on the concat), and the conv-state tensor is a view into the recurrent cache, so a
  fold reading `m.state` at the GDN was reading the already-updated cache row (Qwen3.5-9B c128x4 PPL 76.59 vs 23.39).
  Fix: the shaders read the saved old conv state from the concat buffer's head columns `[0, 3)` that `concat_tail`
  writes before the store CPY (the same place the unfolded direct conv reads it), with the concat axis passed in
  `conv_fold` bits 2-3 (`m.concat` instead of `m.state` in the dispatch, overlap guard and alloc deps).
- Verified: Qwen3.5-9B PPL identical with conv fold on and off (`23.3864`); SSM_CONV disappears from the perf log and
  GATED_DELTA_NET absorbs the conv (`1250 us/call` vs `3649 us + 158 us conv` on the cold pass); `test-llama-archs`
  458/458; GDN op tests OK; 12/12 `GDN_CONV_PREFILL` synthetic whole-graph cases; Qwen3.6-vE FOLDTRY reaches all layers.
- Timing note: a single 9B pp512 pass read 1495 vs 1328 t/s (+12.5%) with fold on, but the box was at load ~32 from
  another session and an interleaved A/B could not settle it; a clean A/B is still to be measured.
- qwen4exp graph path verified directly: with the fold head gate temporarily lowered to 1 (the arch fixture has 2
  value heads), `test-llama-archs -a qwen4exp` stays at NMSE 1.11e-07 (same as unfolded; before the concat-head fix the
  same test read 1.2e-5). The real Qwen4 file reports `qwen4exp.ssm.time_step_rank = 32`, so the production gate (32)
  admits it; gate restored and all targets rebuilt.
- Qwen4 production model verified (production stopped, caches dropped, then restored): `llama-perplexity` on
  Qwen4-35B-A3B-hybrid-vC-mtp, `/tmp/ppltext.txt`, c/b/ub 512, 2 chunks, gives **1.8239** with the fold on and
  **1.8239** with `GGML_VK_GDN_CONV_FOLD=0`; with the fold on the perf log shows CONCAT_TAIL + GATED_DELTA_NET only
  (no `CONCAT_SSM_CONV_SILU`), confirming the fold engages on Qwen4 as well.

## 2026-12-23 — Qwen4 deep-context composition (roadmap step 2, 32K data point)

With conv fold on (`b8b9fed11` code, binaries at `042a6cea7`/`468f24641`), perf logger on the last 2048-token ubatch of a
32768-token prompt (`llama-bench -p 32768 -n 0 -b 2048 -ub 2048 -fa 1 -ctk/-ctv q8_0`; host load ~54 from other sessions,
so treat absolute values as inflated and shares within a pass as meaningful):

| bucket | pp4096 last ubatch (1159.4 ms) | pp32768 last ubatch (1500.9 ms) |
|---|---:|---:|
| `FLASH_ATTN_EXT` (QSA selection attention) | 128.6 ms (11.1%) | **271.0 ms (18.1%)** |
| dense q5_K/q6_K GEMMs | 386.9 ms (33.4%) | 437.5 ms (29.1%) |
| MoE pair/down + router | 265.8 ms (22.9%) | 299.6 ms (20.0%) |
| HC chain (`HC_POST...`, `DSV4_HC_PRE`, 8-way ADD) | 173.9 ms (15.0%) | 179.3 ms (11.9%) |
| GDN core + conv fold (`GATED_DELTA_NET`) | 58.8 ms (5.1%) | 65.0 ms (4.3%) |
| `LIGHTNING_INDEXER` | — | 44.4 ms (3.0%) |

Attention share rises 11.1% -> 18.1% with depth and the call grows 12.86 -> 27.10 ms while the selected row count stays
fixed (m 4352): halo's selected-key kernel is maskless and stayed ~14 ms/call at 4K in the earlier comparison. That makes
the QSA selected-key kernel the largest single long-context lever; a 131K point is still to be measured once the box is
quiet.

64K point on the same probe (65536 tokens, 64 ubatches; host load ~50; absolute inflation, shares meaningful):
last-ubatch pass **1539.7 ms**, `FLASH_ATTN_EXT` **294.4 ms (19.1%, 29.44 ms/call)**, `LIGHTNING_INDEXER`
**85.4 ms (5.5%, 8.54 ms/call)**, `GATED_DELTA_NET 66.9 ms (4.3%)`. Attention's share rises 11.1% (4K) -> 18.1%
(32K) -> 19.1% (64K), and the fixed-row QSA call goes 12.86 -> 27.10 -> 29.44 ms: the selected-key kernel with
maskless compact rows is therefore worth roughly half of that bucket (~150 ms, ~10% of a 64K pass), larger at 131K.
This confirms roadmap step 2's gate in favour of eventually doing halo 3 (QSA selected-key kernel); a 131K point and
clean-box timing remain for the quiet window.

## 2026-12-23 13:53 — release db289b267e76-slim-20261223-135128 installed

GDN q/k-norm + conv-fold prepasses (with concat-head state read) shipped to production after Qwen4 PPL parity (1.8239
fold on/off) and 2B sandbox smoke; live Qwen3.6 request fingerprint b13898-db289b267, shortlist engaged, zero errors.
The clean fold-on/off speed A/B remains queued in `~/bench36/q4-fold-ab-wait.sh` for a quiet box; rollback 90a79dbe2.

## 2026-12-23 — why Qwen4's QSA call slows with depth (fixed 4352 rows)

Op-level sweep at the model's exact call shape (`hs=256 nh=2 gqa=8 kv=4352 nb=2 n_slices=1024 q8_0`, new perf cases at
`n_cells` 4352 / 34816 / 65536), two rounds, host load 30-40 from other sessions:

| path | 4K cells | 34K cells | 64K cells |
|---|---:|---:|---:|
| `dequant_cache` (current default for this call) | 16.1 / 19.9 ms | 28.7 / 32.2 | 33.2 / 37.0 |
| direct q8_0 row gather (probe `GGML_VK_PROBE_NO_DQC`, reverted) | 18.0 / 23.1 | 23.7 / 27.1 | 30.7 / 31.2 |

In-model Qwen4 pp32768 last ubatch: `dequant_cache` 20.8 / 28.7 ms per call vs gather 20.7 / 25.2 ms (pp 1470/1325 vs
1474/1577 t/s) - inside this box's load noise. Conclusion: the whole-cache dequant (which `neq3*min(KV,nek1) >=
4*nek1*nek3` selects for this call at every realistic depth, since neq1 = 2 rules out rows_compact) is not what grows;
the depth slowdown survives without it (18 -> 31 ms). The growing cost is the scattered row gather itself: at 64K cells
the q8_0 K+V cache is ~71 MB (34K: ~38 MB; 4K: ~4.7 MB), past the 32 MB MALL, so selected rows stop being cache hits. A selected-key kernel only
wins if it improves locality (pool-ordered compact reads), not just by dropping the mask. Default unchanged; the clean
gather-vs-dequant A/B belongs in the quiet-window queue.

## 2026-12-23 — QSA depth slowdown, corrected (no GPU used)

Correction to the previous entry: the row lists are **already** in cell order. `top_k_rows.comp` ranks picks by pick
index `p` (pool order, `indexer_kpool_by_order`), not by score, so "reorder the reads by pool" is not available.
The `kv_rows` perf cases use independent shuffled lists per slice, so they are a pessimistic proxy.

Per-call traffic at the served shape (1024 lists x 4352 cells x K,V):

| depth | q8_0 cache | f16 scratch | time | via f16 scratch (default) | via q8_0 gather |
|---:|---:|---:|---:|---:|---:|
| 4K  | 4.5 MB  | 8.4 MB   | 12.9 ms | 9.1 GB -> 710 GB/s | 4.9 GB -> 377 GB/s |
| 32K | 35.7 MB | 67.1 MB  | 27.1 ms | 337 GB/s | 179 GB/s |
| 64K | 71.3 MB | 134.2 MB | 29.4 ms | 310 GB/s | 165 GB/s |

At 4K both copies live in the 32 MB MALL; past it the gather re-reads from DRAM once per 2-token group. Wider groups
(union lists) were already measured to lose (group 8 vs 2: 2x the FA time at 16-32K, see `prompt_group_for`).
So the lever is bytes per re-read: past the MALL, the default whole-cache f16 dequant doubles them.
Added opt-in `GGML_VK_FA_DEQUANT_CACHE_MAX_MB=<MB>` (UMA only; 32 = MALL): skips the f16 copy when it exceeds the cap.
Default unchanged until a clean model-level A/B at 4K/32K/64K plus `FLASH_ATTN_EXT` correctness on Vulkan.

### 2026-12-23: `GGML_VK_FA_DEQUANT_CACHE_MAX_MB` — the branch engages where intended (verified)

Entry for the QSA decision, read from the cap's own predicate (temporary `GGML_VK_CAP_DEBUG` log, reverted).
The f16 copy the default makes before a gathered-row attention call, in the model's call shape
(`hsk=hsv=256`, 2 K/V heads, q8_0 cache, 4352-cell lists):

| cache cells (= context) | f16 copy | cap 32 MB → copy made? |
|---:|---:|---|
| 4,352 (4K) | 8 MB | **yes** (unchanged path) |
| 34,816 (32K) | 68 MB | no |
| 65,536 (64K) | 128 MB | no |

So `GGML_VK_FA_DEQUANT_CACHE_MAX_MB=32` changes nothing at short context and removes a 68 MB write plus a
68 MB read at 32K, and 128 MB of each at 64K, from every one of the 10 attention calls in a Qwen4 pass
(~1 GB of traffic per 32K pass). Correctness with the cap forced on (`=1`, so every non-trivial case skips
the copy): FLASH_ATTN_EXT 6,361/6,361, two backends. Default stays uncapped until the queued depth A/B
reads at 4K/32K/64K; the earlier "6,361 passed" claim on its own did not prove the branch ran, which is
what this entry adds.

### 2026-12-23: the dequant cap is worth 1.38-1.6x on the attention call at depth (op level)

Same binary, arms interleaved 0/32/32/0 with `GGML_VK_FA_DEQUANT_CACHE_MAX_MB`, model call shape
(`hsk=hsv=256`, nh=2, gqa=8, q8_0 cache, 4352-cell lists, 1024 slices), `us/run` from
`test-backend-ops perf -o FLASH_ATTN_EXT -p n_cells=<cells>,`. Box carried 12-15 load from other
sessions throughout, which is why the arms were interleaved and the ranges are quoted, not just medians.

| cache cells (context) | copy size | cap unset | cap 32 MB | verdict |
|---:|---:|---|---|---|
| 4,352 (4K) | 8 MB | 16.3-18.9 ms | 16.3-17.7 ms | indistinguishable (copy fits, cap inert) |
| 34,816 (32K) | 68 MB | 32.2-34.8 ms | 22.3-24.9 ms | **1.38x faster** |
| 65,536 (64K) | 128 MB | 33.5-43.8 ms | 24.4-30.4 ms | **1.6x faster** |

Every capped arm beat every uncapped arm at 32K and at 64K (max capped < min uncapped), so the
direction does not rest on the medians. At 64K this is 10 calls x ~16 ms = ~160 ms per pass, against
the recorded 294 ms of attention in a 64K pass (19%), i.e. ~10% of a deep pass.

This revises the earlier inference: the f16-vs-q8_0 K/V test (1.88x bytes for 1.10x time) said the
gather is not bandwidth-bound, and it still is not - what costs is the *staging copy* (one dense
write plus one dense read per call), which the cap removes entirely. Default stays uncapped in the
tree until the model-level arm in `q4-ab2-wait.sh` reads; the op tests pass with the cap on
(FLASH_ATTN_EXT 6,361/6,361). Qwen3.6 is unaffected: the cap only applies to the rows path.

### 2026-12-23: the model-level cap arm is blocked, and by what

Two attempts to confirm the dequant cap at model level (Qwen4, `pp2048 @ d32768`, interleaved arms)
never reached an arm. Both were stopped by their own memory guard rather than by a bad measurement:

- unloading Qwen3.6 freed only 5 GB of *available* memory (27 -> 32 GB) because the model's pages stay
  in page cache; `drop_caches` after the unload took it to 41 GB, still short of the ~39 GB a 34.5 GB
  model plus 32K KV needs with headroom.
- `mem_info_gtt_used` showed 35 GB held by another session's `blood-host decode-gen` on the Gufo Qwen4
  weights. That is the real occupant, and the campaign rule is not to interrupt work we did not start.
  My own restore put Qwen3.6 back on top of it (45.7 GB of a 44 GiB TTM cap, 6 GB RAM free), which is
  the documented lockup path; I unloaded it again and the card returned to 23.8 GB with that job intact.

The queued waiter was disarmed (SIGKILL, so its restart trap could not fire) because its quiet-window
test would have stopped `halo-box` in the middle of that job's run. Op-level evidence for the cap stands
(1.38x at 32K, 1.6x at 64K); what is missing is the whole-model number and the Qwen4 4K control.

### 2026-12-23: the cap's op-level win does not reach the model (null at pp2048 @ d32768)

Six interleaved arms, same binary, Qwen4-hybrid-vC-mtp, `pp2048 @ d32768`, q8_0 KV, `-r 2`,
card free of other models (52 GB available, load 10-13):

| arm | t/s |
|---|---|
| cap unset | 1746.65 ± 3.28, 1677.80 ± 5.81, 1742.26 ± 3.34 |
| cap 32 MB | 1732.61 ± 27.60, 1746.57 ± 25.18, 1763.90 ± 1.55 |

Medians 1742.26 vs 1746.57: **+0.25%**, and the within-pair order is inconsistent (one pair
negative). No model-level effect, against 1.38x at op level on the same shapes.

**Why both numbers are right.** The op case is query-starved: 16 query rows per slice serve the whole
4352-cell list, so the staging copy (68 MB at 32K) is a kernel of its own whose latency dominates the
call - 32 ms of a 23 ms-uncapped call is almost all copy. A 2048-token prefill hands each list many
query tiles instead, so the same copy is amortised: 10 calls x 68 MB write plus 68 MB read is 1.36 GB
of a pass that moves tens of GB in ~1.17 s, i.e. under 1% - which is what was measured. This is the
same trap as the prefetch GEMM (op win that was a placement artefact) and the f16 K/V twin: op-level
shares here are only trustworthy when the query count matches the model's.

Consequence for the roadmap: the cap is **not** the deep-context lever it was promoted to. It stays
available and off by default; the honest open question is narrow prompts at depth (a re-read of a long
context with few new tokens), which is unmeasured because that needs the card alone for ~10 minutes
and another session's benchmark keeps taking it.

### 2026-12-23: the shipped GDN conv fold is neutral at model level (it was credited ~5%)

`b8b9fed11` (conv + SiLU folded into the chunked GDN prep, with the q/k-norm fold) is **installed in
production** `db289b267e76`, but its speed was never measured at model level. Four interleaved arms,
same binary, `GGML_VK_GDN_CONV_FOLD` 0/1/1/0 on Qwen4, `pp4096 ub2048 q8_0 KV`:

| arm | t/s |
|---|---|
| fold off | 2105.28 ± 10.61, 2112.30 ± 10.81 |
| fold on | 2091.06 ± 70.74, 2093.15 ± 54.89 |

Medians 2108.8 vs 2092.1: **-0.8%**, with 5-7x the variance. No benefit; if anything a small cost.

The arithmetic said so in advance and should have been done before the port: the recorded pass profile
puts conv at 2.1% of a pass (0.97 ms/layer), so a perfect fold can save at most 2.1% - and at pp4096 a
pass is ~1.9 s, i.e. ~40 ms absolute, below this box's resolution. The "~20 ms/pass, ~5%" figure that
justified the port conflated a 2K-token pass with a 4K one and was never re-derived.

Consequence: keep it (correct - PPL identical, op and arch tests green, and the state-ordering bug it
exposed is fixed), but stop crediting a gain, and do not look for the remaining prefill gap in conv.
Rule for the rest of the campaign: before porting a fusion, divide its profiled share by the pass it
was measured in and compare that with the box's noise floor.

### 2026-12-23: the remaining pp4096 gap is MoE gate/up and attention, not the HC chain

Decomposed the two stored same-state profiles (`/tmp/s1-{um,halo}-full.txt`, one session, Qwen4,
`pp4096 ub2048 q8_0`) by op family. Totals 1054.6 vs 1006.2 ms:

| family | ours | halo | gap |
|---|---:|---:|---:|
| attention | 117.8 | 69.4 | **+48.4** |
| MoE gate/up pair | 137.2 | 86.5 | **+50.7** |
| GDN / conv / norm | 88.8 | 74.5 | +14.3 |
| HC chain | 132.7 | 151.9 | -19.2 |
| MoE down / reduce | 96.4 | 106.0 | -9.6 |
| dense GEMM | 371.0 | 393.6 | -22.6 |
| add / cpy / rows | 47.9 | 51.6 | -3.7 |

This retires roadmap item 1 (HC + MoE epilogue, "~15% of a pass, largest single target"): the HC chain
is 12.6% of our pass but **19.2 ms faster than halo's**, so it is not a gap at all. The gap is attention
(48.4) plus the MoE gate/up pair (50.7), offset by our GEMM and HC wins.

The pair difference is a kernel difference, not a shape difference - identical `MUL_MAT_ID q4_K m=512 n=8
k=2048 n_expert=256 batch=2048` on 24 calls:

| op | us/call | TFLOPS |
|---|---:|---:|
| ours `MUL_MAT_ID_PAIR_SWIGLU_F32` | 3170.9 | 10.83 |
| halo `MUL_MAT_ID_PAIR_SWIGLU` | 2486.6 | 13.81 |

27% at the same shape (q5_K: 4468.9 vs 3831.2, 17%). Our down projection is faster than theirs
(2395.6 vs 2682.6), so this is specific to the gate/up + SwiGLU step, and it is the largest closeable
item left: ~27 ms on q4_K alone, against a dense-kernel ceiling of ~8.6 TF at this shape, i.e. the op
is already above dense and halo shows 13.8 is reachable.

#### The pair gap: we run the f32 chain, halo runs the f16 one

At the identical shape the difference is not the shader (`mul_mm_id_glu.comp` is the same file modulo our
IQ4_XS support) and not the pipeline parameters (`{128,1,1}`, 32 subgroups, in both). It is which of the
four variants each engine picks, and that is decided by the activation dtype: `B_F32=1` for the f32
activations variant, `OUT_F32=1` for an f32 store.

Our own tree carries both fusions, 40 lines apart in `ggml_vulkan.cpp`:

- `MUL_MAT_ID_PAIR_SWIGLU_F32` - 3 nodes (two `MUL_MAT_ID` plus the SwiGLU on f32 projections),
  `num_additional_fused_ops = 2`, sets `fused_mmid_pair_glu_f32`; **this is what Qwen4 takes**
  (the profile line says `_F32`).
- `MUL_MAT_ID_PAIR_SWIGLU` - 5 nodes, `num_additional_fused_ops = 4`, the chain with the f16
  projection store between the two matmuls; **this is what halo takes** (their profile has no suffix).

So the 27% is the f16-activation chain beating the f32 one at the same arithmetic, consistent with the
f16-intermediates design that halo applies throughout (its `_mm_cpy16`, `HC_POST_GATE_NORM_CPY`). Our
HC chain already moved to f16 (`hc_norm_f16`); the MoE input has not.

Next step, scoped: make the Qwen4 MoE path emit the f16 projections so the 5-node fusion matches, then
measure the pair op at `q4_K m=512 n=8 k=2048 batch=2048` (`10.83 -> 13.81 TF` is the ceiling halo
demonstrates) and the model at `pp4096`. Expected ceiling ~27 ms/pass on q4_K plus 4-5 on q5_K, i.e.
~3% of a pass - above this box's noise floor, unlike the two items closed above.

#### The f16-chain hypothesis is refuted, and the +50.7 ms pair gap is suspect

Added the model's exact MoE gate/up shape to the perf set (`q4_K`/`q5_K`, `n_embd=2048`, `n_ff=512`,
`n_expert=256`, `n_used=8`, `n_tokens=2048`, both `chain32` variants) and ran it:

| weights | chain | us/run | TFLOPS |
|---|---|---:|---:|
| q4_K | f32 (ours in-model) | 2267.8 | 30.30 |
| q4_K | f16 projection chain (halo's) | 2159.0 | 31.83 |
| q5_K | f32 | 2711.6 | 25.34 |
| q5_K | f16 | 2810.1 | 24.45 |

So the f16 chain is +5% on q4_K and -3.5% on q5_K: a wash, not the 27% halo shows. **Do not port the
f16 MoE chain** - the planned graph change would have bought nothing.

Worse for the previous entry: this op runs at **30.3 TF** in isolation where the in-model ledger reported
**10.83 TF** for the same nominal shape, and halo's in-model number (13.81) is likewise far below any op
rate. Either the in-model call differs in a way the label hides, or the in-model figure is inflated by
the cold-process/warm-up effect already recorded for GDN (3,570 vs 2,160 us for the same op in one
process). Per-op times from two separate engine processes are exactly the comparison this campaign
established as unreliable, so the +50.7 ms pair gap (and the +48.4 ms attention gap that shares its
provenance) must be re-taken *interleaved* - um, halo, halo, um - before any port is justified.

What still stands: the same-state totals (1054.6 vs 1006.2 ms) and the per-family shares, which are
within-process; and the corrected ceilings (conv 2.1%, cap null, HC a win not a gap).

### 2026-12-23: the two-engine gap needs interleaved profiles; harness armed

The +48.4 ms attention and +50.7 ms pair gaps came from profiling each engine in a *separate process*,
which this log already records as unreliable (same GDN op: 3,570 us cold vs 2,160 us warm in one
process). Until they are re-taken interleaved they are unconfirmed, and the f16-chain port they
motivated is refuted at op level (30.30 vs 31.83 TFLOPS on q4_K, 25.34 vs 24.45 on q5_K).

Harness for the re-take, ready to run unattended:
- `~/bench36/profile-families.py UM.log HALO.log` - buckets a perf-logger dump into the eight families
  and prints the gaps. Reproduces the recorded 1054.6 vs 1006.2 decomposition exactly.
- `~/bench36/q4-profile-ab.sh` - waits for the card alone (GPU < 20%, load < 4, no router POSTs in
  10 min, no `blood-host`), stops `halo-box`, drops caches, profiles um, halo, halo, um at
  `pp4096 ub2048`, prints both pair comparisons, and restarts the router on any exit.

Side find: `halo-box/build-vulkan/bin/llama-bench` no longer starts - `libssl.so.3` and
`libcrypto.so.3` are missing from its runtime search path because its closure entry was collected,
while openssl 3.5.9 is still in the store. The waiter prepends that lib dir, which is enough (build
13755 runs again). Same class of breakage as the ROCm runtime earlier: check `ldd` before blaming a
binary.

### 2026-12-23: production preset audit after a day of installs and deletions

Checked the live `/etc/halo-box/models.ini` against the recorded optima and against the filesystem, since
371 GB of experiment weights were deleted today and the router was restarted several times:

- Knobs match the measured bests: Qwen4 `ubatch 2048`, `c 131072`, `spec-draft-n-max 3`, `p-min 0.15`,
  32,768-row shortlist, q8_0 draft K/V; Qwen3.6 the same minus the shortlist width (`b 2048`).
- Every `model` and `spec-draft-shortlist` path resolves and has the expected size (Qwen4 33 GB, Qwen3.6
  21 GB, shortlists 76 KB / 120 KB).
- The three `/cache-*` misses are sandbox paths, not host ones: `bwrap` binds them to
  `/mnt/ai_models/cachy-kv-cache/halo-box-*-cdisk`, all present (disk caches 32 GB + 17 GB).
- Persistent shader cache: 2,150 files, 62 MB, 932 written in the last day - the f16 GDN norm, chunked
  GDN and prefetch-GEMM variants are all cached, so a restart no longer pays shaderc.

No drift found. Worth repeating after any release install, because all three failure modes are silent:
a missing shortlist refuses the row list with one warning among hundreds of lines, a missing model falls
back to the next catalog entry, and an empty cache just makes the first request slow.

### 2026-12-23: the interleaved profiles confirm the gaps - and show why the attribution cannot be trusted

Ran the four-arm interleaved comparison (`~/bench36/q4-profile-ab.sh`: um, halo, halo, um, same session,
`pp4096 ub2048`, load 9-13, card otherwise free). The decomposition is stable to ~1 ms across pairs:

| family | pair 1 (ours/halo) | pair 2 | gap |
|---|---|---:|---:|
| attention | 112.8 / 67.3 | 113.2 / 67.6 | **+45.5 / +45.6** |
| MoE gate/up pair | 133.9 / 77.6 | 132.8 / 77.1 | **+56.3 / +55.7** |
| GDN/conv/norm | 81.6 / 70.5 | 81.2 / 70.5 | +11.1 / +10.7 |
| HC chain | 125.2 / 143.6 | 125.6 / 143.1 | -18.4 / -17.5 |
| MoE down | 94.8 / 103.8 | 94.5 / 103.9 | -9.0 / -9.4 |
| dense GEMM | 356.8 / 378.3 | 362.3 / 378.3 | -21.5 / -16.0 |
| TOTAL | 1001.5 / 951.7 | 1007.3 / 950.7 | +49.8 / +56.6 |

So the gaps are reproducible, and the +50 ms total matches the llama-bench A/B (2-5%). What is *not*
reproducible is what any single op costs:

- In one in-model pass the **same label** `PAIR_SWIGLU_F32 iq4_xs m=512 n=8 k=2048 batch=2048` appears at
  **7,937 us and 3,943 us** - a factor of two - while the q4_K label sits at 3,397 us.
- The same q4_K call runs **2,267 us** in `test-backend-ops` at the model's exact shape (30.3 TFLOPS).
- The dense GEMM, by contrast, agrees between the two instruments: 3,686 us in-model vs 3,450 op-level.

So the instrument behaves for long, bandwidth-bound nodes and misattributes for the short, dispatch-heavy
ones - which is precisely the set (MoE pair, attention, elementwise) that four successive targets were
chosen from. Each of those looked like a 1.5-3% prize in the decomposition and measured null when
implemented: the conv fold (-0.8%), the dequant cap (+0.25%), the f16 MoE chain (a wash), and the
selected-key attention port (1.8x slower with half the work).

Rule for the rest of the campaign: **use the per-op decomposition to find where time is spent, never to
size a prize.** Size a prize with a wall-clock A/B of the candidate change, and treat any claimed gain
below ~5% of the total as unproven until such an A/B exists.

### 2026-12-23: the engine gap grows with depth (provisional)

Wall-clock only, per the sizing rule: Qwen4 hybrid-vC-mtp, `llama-bench -p 2048 -d N -b/-ub 2048 -fa 1
-ctk/-ctv q8_0 -r 2`, interleaved um/hb/hb/um per depth (`/tmp/gap-depth.sh`, one complete round):

| depth | ours | halo-box | halo ahead |
|---:|---|---|---:|
| 4K | 2013, 1790 | 2159, 2004 | ~9% |
| 32K | 1787, 1802 | 2039, 1993 | ~12% |
| 64K | 1594, 1669 | 1854, 1849 | ~13.5% |

A second run (`/tmp/gap2.sh`) agreed at 64K on its one clean pair (1528 vs 1699, +11%); its other halo arms
had +-330 and +-1093 spread from a host-load spike to 25 and are discarded. Both runs had load 9-25.

Reading: a gap that widens with context is the signature of attention, so the interleaved family split
(attention +45 ms at 4K) points the same way. The 4K figure is larger than the 2-5% from `pp4096` runs;
treat the absolute numbers as provisional until a lower-load repeat, but the *direction* - growing with
depth - is consistent across both rounds and every clean pair.

Consequence: the remaining gap is not a fixed per-pass overhead, and nothing on the roadmap other than the
deep-context attention path scales with depth. The selected-key port remains refuted on its own measured
evidence (docs/QSA_SEL_ATTENTION.md); what halo does differently at depth still needs to be identified.

### 2026-12-24: selected-key attention ported, the depth gap to halo-box closes

Maskless per-token cell lists plus halo-box's WMMA kernel for Qwen4 prompt ubatches. Against halo-box the lead goes from
5% to 3% at pp4096, from 18% to 8% at 32K and to level at 64K (1867 vs 1855 t/s). Numbers, contract and the
corrected account of the 2026-12-19 attempt: docs/QSA_SEL_ATTENTION.md. Harness: `~/bench36/qsa-sel-ab.sh` (32K sel and
old arms drifted 7% and 4% between their two runs), `~/bench36/qsa-sel-serve.py`.
Checks: Vulkan ops 28115/28115, arch 458/458. The one-line CUDA/HIP decline in fattn.cu is not compiled yet.

### 2026-12-24: merged upstream llama.cpp d3b8b1d7a (47 commits)

Conflicts: ggml-vulkan.cpp (4, all additive), llama-context.cpp, llama-cparams.h. Not flagged by git: upstream's new
`FA_FLAG_FP8` took bit 4096, already our `FA_FLAG_MULTI_ROW`; ours moved to 131072. Check the FA_FLAG_* bits on every sync.
Vulkan ops 28749/28749, arch 458/458, ROCm arch 175/175, MoE/GDN ops 2639/2639. Qwen4 PPL unchanged (5.8348).
Served, release 5a1a3a501 vs merge (`~/bench36/sync-ab.py`, old/new/new/old, load < 2, 8 prompts x 150 tokens):

| model | prefill old | prefill new | decode old | decode new | accepted old / new |
|---|---|---|---|---|---|
| Qwen4 | 2012 / 1992 | 1995 / 1995 | 100.97 / 101.69 | 107.97 / 109.15 | 698/1455, 724/1379 |
| Qwen3.6 | 2226 / 2219 | 2213 / 2217 | 142.04 / 140.90 | 140.59 / 143.69 | 792/1184, 793/1178 |

Qwen4's +7% decode is mostly fewer model passes on these 8 greedy texts (1200 tokens - accepted drafts: 502 -> 476, -5%),
which depends on the texts; about 2% is left for faster passes.

### 2026-12-24: lightning indexer scoring as one GEMM (halo-box's QSA_SCORE idea)

Per-op profiles put QSA scoring at 41 ms of a 32K pass (LIGHTNING_INDEXER 35 + TOP_K 6) against halo-box's ~19 ms,
and after the maskless attention port that is the largest concrete excess left. GGML_OP_LIGHTNING_INDEXER now has a
GEMM form: with 4 heads, f32 keys and 16 or more tokens the keys are multiplied against all (token, head) queries in
one cooperative-matrix GEMM, and the ReLU, weighted head sum and mask run in the shader epilogue (LI_EPI in mul_mm.comp),
so per-head scores are never written. Other shapes keep the tiled kernels. `GGML_VK_LI_GEMM=0` restores the old path.

Op level (test-backend-ops perf, arms alternating, min of three): ~3x at the Qwen4 shapes, e.g. kv 11328 x 2048 tokens
4127 -> 1425 us and kv 32832 x 2048 tokens 13504 -> 4217 us; kv 1088 x 1024 179 -> 73 us. 389/389 op tests
(92 new cases: kv 9..1000 x 16..512 tokens, 1/3 streams, shared and own masks, padded lists); Qwen4 perplexity
5.8348 -> 5.8314 (c 8192, 4 chunks), unchanged.

Model level, Qwen4 `llama-bench -n 0 -b/-ub 2048 -fa 1 -ctk/-ctv q8_0`, blocks of three arms each (old / new / halo,
reversed in the next block), median of 4 reps per arm, router stopped for the run (`~/bench36/ligemm-blocks.py`,
`~/bench36/ligemm-blocks.log`). Load at each arm's start in brackets:

| depth | block | old | new | halo | new/old | halo/new |
|---|---|---|---|---|---|---|
| 4K | 0 | 2183.8 [7] | 2192.8 [6] | 2266.3 [6] | +0.4% | +3.4% |
| 4K | 1 | 1909.6 [4] | 2219.0 [3] | 2278.9 [3] | (old dipped, discarded) | |
| 32K | 0 | 2000.0 [7] | 2043.6 [5] | 2073.7 [4] | +2.2% | +1.5% |
| 32K | 1 | 2000.2 [5] | 1596.1 [16] | 2050.5 [5] | (new ran at load 16, discarded) | |
| 64K | 0 | 1868.5 [7] | 1940.6 [8] | 1840.6 [5] | +3.9% | -5.2% |
| 64K | 1 | 1856.6 [26] | 1783.1 [25] | 1651.1 [3] | (load 25-26, discarded) | |

The clean blocks scale with depth as the op result predicts, and at 64K we are ahead of halo-box. Two blocks were hit
by CPU load 16-26 mid-block and are not used; three further blocks (32K x2, 64K x1) were still queued when the box
filled up with other sessions' GPU work. Full suites on the branch before merging: Vulkan ops 28841/28841, arch 458/458. Merged to main as 4731ac826 and pushed.

Rep-by-rep pairing (`~/bench36/ligemm-pairs.py`) turned out to be the wrong instrument here: with `-r 1` in separate
processes the second arm ran 3-4% slower in every pair, and with `-r 4` blocks the arms are exposed to slow drift
instead. ABBA-averaging the pairs cancels that position bias and gives 32K new/old +2.1%, against +2.2% from the clean
`-r 4` block - two different instruments, same answer, and it is what the 41 -> 19 ms op change predicts for a ~1000 ms
pass. Depth scaling (0.4% at 4K, 2.2% at 32K, 3.9% at 64K) follows the op ratios.

### 2026-12-24: the 4K prefill gap is 1.2% of a pass, and the family table was measuring its own parser

Two interleaved `profile.py` runs of both engines at pp4096 ub2048 (um, halo, halo, um; card free of other models).
Reported per-pass totals: **ours 949.2 and 940.4 ms, halo-box 937.8 and 936.2 ms**, i.e. +1.2%. The same box in the same
hour gave llama-bench 2183/2192 (ours) against 2266/2279 t/s (halo), a 3.4% gap, so at 4K the profile and the benchmark
disagree by more than the effect: 4K is at the edge of what this box resolves.

The family decomposition I read on 2026-12-23 said the MoE gate/up pair was the largest single item (+53.7 ms). That was a
bucketing bug: halo's CPY16 twins (`MUL_MAT_ID_CPY16_SWIGLU`, `MUL_MAT_ID_MUL_CPY16`) contain the bare `CPY` that the
add/cpy family matched first, so 34.8 ms of halo's expert GEMMs were counted as copies. Bucketing by the longest matching
keyword instead (in `~/bench36/profile-families.py`, which now also prints coverage) gives:

| family | ours | halo | gap |
|---|---:|---:|---:|
| dense GEMM | 349.7 | 368.5 | -18.8 |
| HC chain | 121.8 | 139.2 | -17.4 |
| MoE pair | 136.5 | 117.6 | **+18.9** |
| MoE down | 91.8 | 103.6 | -11.8 |
| GDN/conv/norm | 74.6 | 69.2 | +5.4 |
| attention | 73.2 | 66.1 | +7.1 |
| add/cpy/rows | 44.6 | 8.8 | **+35.8** |

Coverage is 95.6% and 93.9% of the reported pass, and the family gaps sum to +19.2 against a pass delta of +11.4, so the
per-row attribution still cannot be closed to the total: treat any single row as a lead, never as a prize.

What the corrected table does say, with the arithmetic checked:
- our routed-MoE total is 228.3 ms against halo's 221.2, a 0.75% pass difference, not a 5% one;
- the largest single row is our own `ADD+ADD+ADD+ADD+ADD+ADD+ADD+ADD` expert combine, 35.2 ms for 38 calls (927 us) moving
  8 x 2048 x 2048 f32 in and one out, 151 MB at **163 GB/s**. halo folds that reduction into its MoE post kernel
  (`HC_MOE_EPI_SE`), which can only remove the separate launch and one write + read of the [n_embd, T] result, about
  8-10 ms of the 35.2;
- everything else that differs is in our favour (HC -17.4, dense GEMM -18.8, MoE down -11.8).

Under the roadmap's admission rule (wall-clock A/B, >noise) no 4K item qualifies: the best identified one is worth about
1% on a measurement whose own spread is 2-3%. The f16 MoE activation chain (halo's `LLM_FUSED_OP_MOE_F16`) was the port I
had queued on the +53.7 number; it is not started, because the pair kernel it speeds up is at most 18.9 ms and part of that
is the CPY16 naming difference above. Recorded so the next session does not retry it on the old arithmetic.

### 2026-12-24 (evening): clean-box numbers; the indexer GEMM is confirmed, the 4K gap is 4.8% and unattributed

The box went idle (load 1.0-3.7, no other model on the card), which is the first window today that allows a real A/B.

Lightning indexer GEMM (`GGML_VK_LI_GEMM` 0/1, same binary, two rounds, arms reversed in the second, `-r 4`, medians):

| depth | off | on | gain |
|---|---|---|---:|
| 4K | 2221.4 / 2207.1 | 2212.2 / 2209.3 | -0.2% (neutral) |
| 32K | 1951.6 / 2002.0 | **2040.1 / 2039.4** | **+3.2%** |
| 64K | 1857.4 / 1852.1 | **1938.1 / 1940.0** | **+4.5%** |

The on-arms agree to 0.03% at 32K and 0.1% at 64K, which is what an idle box looks like. This supersedes the
load-contaminated blocks from the morning (+2.2% / +3.9%) in the same direction and larger.

Against halo-box at 4K on the same idle box: ours 2178.7 t/s, halo **2283.0 and 2284.7** (a second `um` arm ran at load 19
and is discarded) -> **halo leads 4.8%**, not the 1.2% the perf-logger totals suggested (949.2 vs 937.8 ms) nor the 3.4% the
loaded llama-bench runs suggested.

That disagreement is the finding, not a nuisance. A 4.8% wall difference at 4096 tokens is ~92 ms, while the family rows
that differ cancel to +19.2 ms and coverage is 95.6%/93.9%. So the 4K difference is **not in the kernels this profiler
attributes**: it is host-side or in what the logger omits, and the two engines' node sums (949 vs 938 per ubatch) cannot
account for their wall times (1881 vs 1794 ms for two ubatches). Every 4K target this file has named - the MoE pair, the
f16 activation chain, the expert combine, the HC epilogue - is therefore unproven as the cause, and the f16 MoE chain port
stays not started.

Next 4K step is an instrument, not a kernel: submits per pass, host time per submit, and the gap between the node sum and
the wall on both engines at the same ubatch count.

### 2026-12-24 (evening): the profiler cannot attribute the 4K gap, and here is why

Chasing the 4.8% at 4K, two instrument defects came out, both of the kind that produce confident wrong answers:

1. **A logger block is one submission, not one pass.** `profile.py` calls the last block a "per-pass total", but both
   engines submit 4 times for a `-p 4096 -b 2048` bench run, so a block holds an arbitrary slice of the graph and two
   engines' blocks need not hold the same work. The per-op tables this file quotes (949.2 vs 937.8 ms, and every family
   split built on them) compare unequal amounts of work, which is why our node sum can be lower while our wall is higher.
2. **Row lines carry no leading whitespace** (`ADD: 38 x 1313.1 us = 49897.9 us`), so a regex anchored on indentation
   matches nothing and a "0.0 ms" family table looks like a clean result. Two of my scripts did exactly that.

`~/bench36/node-sum.py` replaces both: it parses the real format, prints submissions / rows / node sum, fails loudly when
blocks exist but no row parsed, and reports node time against one sample's wall as a note rather than a gap, because the
logger accumulates every graph the process ran while `samples_ts` is one rep.

The usable cross-engine signal is therefore a ratio comparison: same invocation on both engines, node-sum ratio against
wall ratio. One contaminated run (98% GPU busy, so wall is not quotable) already shows the shape to test: node sum
7446.9 ms (ours) against 8674.0 (halo), a **0.86 node ratio in our favour**, while the wall went the other way. If that
holds on an idle box, the 4K gap is host-side or in the submit gaps, and no kernel port - f16 MoE chain, expert combine,
HC epilogue - can close it. That single ratio measurement is the next step, and it needs the card to itself.

### 2026-12-24 (evening): the node-sum ratio harness is ready; the card is not

`~/bench36/node-sum-ab.sh` (with `node-sum.py` and `node-sum-ratio.py`) runs both engines with identical
arguments, arms reversed in the second round, and prints the verdict that matters:

    node ratio ours/halo < wall ratio ours/halo  ->  we are slower outside the nodes (host, submit gaps)
    node ratio ours/halo > wall ratio ours/halo  ->  our kernels are slower

Dry run on Qwen3.5-2B-abliterated Q6_K, pp2048 ub512, while another session's two `llama-server` processes held
the card at 98%: ours node 1978.9 / wall 1949.3 ms, halo node 1798.7 / wall 2194.2 ms, node ratio 1.100 against wall
ratio 0.888. The plumbing is exercised end to end (parse, medians, verdict) and the numbers are explicitly not quotable -
a busy card deschedules the wall, which is exactly what the ratio form is designed to survive, not to hide.

Two engine facts worth keeping from the same pass, since they rule out a simple explanation: both engines make **4
submissions** for a `-p 4096 -b 2048` run, so the 4K difference is not submit *count*; whatever it is sits inside the
submissions (bindings, barriers, overlap), which needs the idle card to attribute.

The measurement is one command when the box frees up:

    ~/bench36/node-sum-ab.sh /mnt/ai_models/catalogs/halo-box/Qwen4-35B-A3B/Qwen4-35B-A3B-hybrid-vC-mtp.gguf 4096 2048

One code-level hypothesis is now ruled out without the card: the submission policy is effectively the same in both
engines (100-node cap, `flops_per_submit = graph_flops / 40` clamped by `flops_cap`; halo caches the count per graph
shape, we count each graph once), and both make the same 4 submissions for a pp4096 run. So the 4K difference is inside
the submissions, not in how they are cut.

### 2026-12-24 (night): correcting the block semantics again; the 4K gap is not yet localised

Two of today's own claims were wrong and both came from not checking what a logger block is:

- **A logger block is one ubatch, not one submission.** Every block holds 30 calls of the per-layer attention
  QKV/gate GEMM, i.e. one 2048-token pass over all 30 layers of Qwen4. A `-p 4096 -b 2048` sample is two ubatches, and
  the process logs each ubatch twice (warmup + measured) = 4 blocks. The earlier note ("blocks are submissions, both
  engines submit 4 times") was wrong: the block count is 2 ubatches x 2 passes, not submissions.
- **The two ubatches are different graphs.** Block 1/3 (ubatch 1, prompt tokens 0..2047) runs dense causal attention:
  ours `FLASH_ATTN_EXT dst(256,16,2048,1)` 10 calls, 1717 dispatches. Block 2/4 (ubatch 2, tokens 2048..4095) runs the
  QSA/indexer path: ours `LIGHTNING_INDEXER` 10 (the GEMM) + `TOP_K` 10 + maskless list attention
  `FLASH_ATTN_EXT dst(256,16,1,2048)` 10 + `MUL_MAT bf16 m=512` 10, 1607 dispatches; halo runs 37 `QSA_SCORE`
  (m = 1024/896/768/640) + 37 TOP_K + 37 QSA_EXPAND/STEP/SUB/LOG + FA_SEL_KV_DEQUANT and a 2048-token maskless FA,
  2216 dispatches. `profile.py` keeps only the LAST block, so every idle per-op comparison today was ubatch 2 only
  (949.2 vs 937.8 ms) and **ubatch 1's node total was never measured on an idle box** - which is a candidate home for
  the 86 ms wall gap (4.8%) that ubatch 2's 11 ms cannot explain.

Also fixed: `node-sum.py` read `samples_ts` as milliseconds; in llama-bench json it is tokens/second and `samples_ns`
is the nanosecond sample. Node time per ubatch is now compared with wall per ubatch (`avg_ns / ubatches`).

`~/bench36/ubatch-profile.py` is the tool this needs: all blocks, every row (no top-28 truncation, which was 95.6% /
93.9% coverage), grouped by ubatch signature (dispatch count) and reported against the wall per ubatch from the same run.
Its parser is exercised offline against the stored logs (two ubatch signatures per engine: 1717/1607 dispatches for ours, 1722/2216 for halo, each logged twice); it has not been run on a model yet and needs the idle card, which another session's two `llama-server` processes have held
at 91-98% for the last two hours.

### 2026-12-24 (evening): f16 mixed HC stream + f16 MoE outputs, +4.7% Qwen4 prefill at 4K

Two f32 intermediates that every reader consumes as a matmul B operand are now f16 at prefill (Vulkan):
`ggml_dsv4_hc_pre_gated_ext(..., F16)` stores the mixed HC stream as f16 (`LLAMA_HC_MIX_F16`), and `build_moe_ffn` casts
the gate/up outputs to f16 (`LLAMA_MOE_F16`). Idle box, `llama-bench -p 4096 -ub 2048`, 4 rotated rounds x 4 reps:

| arm | t/s (round means) | mean | vs base |
|---|---|---:|---:|
| base | 2183.9 / 2178.2 / 2193.4 / 2181.8 | 2184.3 | |
| mix only | 2261.8 / 2276.3 / 2265.1 / 2272.8 | 2269.0 | +3.9% |
| moe only | 2218.6 / 2211.3 / 2216.1 / 2214.3 | 2215.1 | +1.4% |
| both | 2289.8 / 2284.4 / 2287.4 / 2282.7 | 2286.1 | +4.7% |

Second run, 2 rounds x 3 reps: 4K both 2287.8 vs halo-box 2236.5 (+2.3%); 32K base 1988.3, both 2052.2 (+3.2%), halo
2041.8 (base drifted 2.4% between rounds, so 32K vs halo is a tie). Halo read 2283-2285 at 4K on an earlier idle run
the same day, so the 4K lead is between 0 and 2%. 64K, decode and served MTP were not measured.

Perplexity, 26 paired 4096-token chunks, delta NLL vs base: mix +0.00017 +- 0.00102, moe +0.00149 +- 0.00100, both
-0.00012 +- 0.00103. No detectable change.

This overturns two earlier notes: the f16 MoE chain was called "a wash" from an op-level test, and the 4K gap was said to
be "not in the kernels".

Guards: a matmul reader must sit on a Vulkan device and not be bf16 (`llm_vk_takes_f16_b`); no LoRA; the CPU has no
MUL_MAT_ID with an f16 src1, so CPU-placed experts keep f32 (run with `-ot exps=CPU`, `-ngl 0`, `-ngl 1`). Qwen3.5/3.6 MoE
stays opt-in (`LLAMA_MOE_F16=1`) until its A/B runs. Checks: Vulkan ops 28,843/28,843, arch 458/458. The timings above
used the env-switched build. Re-run with the final default-on build (3 rotated rounds, `-n 64`): Qwen4 4K default
2282.0 / 2281.9 vs off 2178.2 / 2178.3 / 2160.7 (+4.8%), decode unchanged (64.4-65.4 both). Qwen3.6 with
`LLAMA_MOE_F16=1` is neutral (2857.0 / 2848.7 vs 2852.0 / 2844.2 / 2845.0, decode 76 both), so only Qwen4 defaults on.
ROCm was not rebuilt.


### 2026-12-24 (late): default-on confirmation, corrected from the raw logs

Replaces an earlier version of this entry that omitted a slow round, misquoted some baselines and gave a wrong cause
for the 64K failure. Per-arm means, `~/bench36/hcmix/ab*.log`:

- Qwen4 4K, shipped build, all three rounds: default 2281.8 / 2282.2 / **2045.2**, off 2178.1 / 2160.0 / 2159.3 t/s;
  decode default 64.8 / 65.3 / **56.0**, off 64.5 / 64.4 / 64.3. Round 3's default arm fell during the run
  (2188 -> 2003 -> 1944) and its decode fell too. Contention is suspected (load was 9.9 at the next gate check) but not
  shown. The size of the gain rests on the earlier four-round run (`ab.log`), where every round agrees: **+4.7%**.
- Qwen4 4K vs halo-box, two rounds: 2287.8 vs 2236.5 (+2.3%). Halo measured 2283.0 / 2284.7 in an earlier session the same
  day, so across sessions this is "level to 2% ahead", not a settled lead.
- Qwen4 32K, two rounds: off 2012.3 / 1964.3, on 2053.6 / 2050.9, halo 2038.0 / 2045.5. Level with halo. The last off arm
  ran with 7.4 GB of another job's GTT resident, so the gain over off is roughly 2-4%.
- Qwen3.6 4K: `LLAMA_MOE_F16=1` 2854.6 / 2855.0 / 2882.2, off 2858.7 / 2843.3 / 2845.0. Neutral; stays opt-in.
- ROCm rebuilt: qwen4exp / qwen35moe arch pass; `DSV4_HC_PRE` with f16 output is declined.

**64K: no result.** The off arm completed (1985.8 t/s, 53 GB free at start), so the host can run this. The default arm slowed
(977 / 1299 / 524) and the next arm was OOM-killed at 20:15:56. The kernel dump shows 43.3 GiB in TTM pages and another
session's `blood-host` alive beside our `llama-bench`. The gate only checked before each arm, so nothing stopped the overlap;
that overlap is the likely cause. Not evidence for or against the f16 change at 64K. A rerun needs the card exclusively and a
watchdog during the arm.

**64K result (2026-12-24 22:40-23:10, idle host, router stopped, watchdog during each arm; no OOM or GPU reset).** Qwen4
hybrid-vC-mtp, `-ub 2048 -fa 1`, q8_0 K/V. off = `LLAMA_HC_MIX_F16=0 LLAMA_MOE_F16=0`. The first row uses `hcmix/bin3`, a
build 20 min older than the one packaged; the others load the installed 57ac27658ebc release's own libraries.

| test | off t/s (mean per arm) | on | halo | on vs off |
|---|---|---|---|---|
| pp2048 @ d65536, 3 reps, bin3 | 1906 / 1934 / 1951 | 1971 / 1963 / 1971 | 1840 / 1831 / 1833 | +2.0% |
| pp4096 | 2199 / 2193 | 2312 / 2315 | - | +5.3% |
| pp2048 @ d65536, 3 reps | 1922 / 1916 / 1910 | 1965 / 1963 / 1949 | - | +2.3% |
| **pp65536 from empty**, 2 reps | 2030 / 1989 / 2034 | 2120 / 2131 / 2140 | - | **+5.5%** |

- Use the continuous 64K prompt for this change: it is the served case, and all 6 on reps beat all 6 off reps.
- The single-ubatch depth test is unstable with f16 on: in all 6 three-rep arms the reps climbed (about 1.90k, 1.95k, 2.03k)
  while off stayed flat. Ten reps did not settle: one on arm ranged 1803-2032, the other 1648-2000 (load up to 11), off
  1909-1954. Cause unknown. So the +2% depth figures depend on the rep count.
- 4K off here (2196) matches this afternoon's 2178, so speeds after tonight's GPU resets look normal without a reboot.
- Scripts and logs: `~/bench36/hcmix/llama-bench-{64k,rel,full}.py`, `f16-{64k,rel,full}.log`.

**Head-to-head against halo-box, whole prompts from empty (2026-12-24 23:11-23:27).** Installed 57ac27658ebc libraries vs
halo-box `290950038`, both Vulkan, same Qwen4 file and flags, one session, alternating order, load 0.6-3.2. Mean per arm:

| prompt | umallama-slim | halo-box | lead |
|---|---|---|---|
| 4K (5 reps) | 2290 / 2318 / 2310 | 2278 / 2281 / 2256 | +1.5% |
| 32K (2 reps) | 2239 / 2230 / 2220 | 2164 / 2172 / 2149 | +3.1% |
| 64K (2 reps) | 2148 / 2167 | 2066 / 2060 | +4.6% |

Every umallama arm mean beats every halo arm mean at all three lengths. This replaces the cross-session "level to 2% ahead" (4K) and
"level" (32K); the 32K figure there was one ubatch at depth, this is the whole prompt. Script: `~/bench36/hcmix/llama-bench-vs-halo.py`.

## External branch review: itsdestin/llama.cpp `strix-halo-vulkan` (2026-12-25)

Branch tip `b8d25ff50` ("readme"), 19 commits over upstream `7eac9b583` (2026-12-21). Its README reports Qwen4-35B-A3B
`llama-bench -fa 1 -ngl 99 -ub 512 -p 2048` at a locked 1600 MHz: 820 -> 1016 t/s (+23% at tip? README says 1016 -> 1387
+37% with tip; the kernel commit itself says ub512 820 -> 1007), +42-48% reading through llama-server; perplexity unchanged,
full Vulkan test-backend-ops passes. Baseline is upstream `7eac9b583`, not our fork.

Comparison with `umallama-slim` main `795d932b0`:

Already present or equivalent in our tree:
- 5157878 GATED_DELTA_NET writes state straight into the recurrent cache: our `gated_delta_net.comp` carries `state_dst_off` /
  pendant stores (`ggml_gated_delta_net_ext_store`) and replay fusion.
- 7d69088 + b5a55df CONCAT + state CPY + SSM_CONV fusion: our Vulkan tree has the halo-box conv fusion (`CONCAT_SSM_CONV_SILU`,
  `ssm_conv_direct`, `ggml_vk_concat_tail`).
- ab02abf coopmat int8 output vec4 stores: our `mul_mmq_cm1.comp` already has the packed vec4 store (`3664cfe1a`).
- a182751 BF16 matmul CI fix #35244: in our history (`d6b5810cc`).
- 46a8b6f two prompt tokens per K/V row list: our `prompt_group_for` already returns `16/gqa` (= 2 for Qwen4's gqa 8);
  we measured group 2 vs 8 as +16%/+25% prefill at 16K/32K and kept it. Our maskless per-token QSA lists and row-list
  flash kernel are newer than this branch's flash path.
- 3b91d84 row-list tile fold was reverted by c682b06 in the branch and is not in the tip.
- Test-only commits (26bf74c, 1bce5bd, 9217943, ef38e2a) not needed as-is; 756d29b's own test hunks are useful if ported.

Genuinely new candidates:
1. **756d29b row-per-lane MUL_MAT_ID kernel** (q4_K/q5_K/q6_K, AMD RDNA3 UMA only). One weight row per lane, no SMEM/barriers,
   q8_1 activations from workgroup-uniform loads. Default gates: avg rows/expert <= 128 (q4_K), 64 (q5_K), 32 (q6_K);
   `GGML_VK_FORCE_MMID_ROWS=1` / `DISABLE_MMID_ROWS=1`. Claimed kernel time 0.5-0.6x tiled; Qwen4 pp2048 ub512 +23%,
   ub2048 +7%. Needs adaptation: our production MoE uses fused `MUL_MAT_ID_PAIR_SWIGLU` (f16 chain) and `mmid_down_stream`,
   and `dst` must be F32/q8_1 input, so not a drop-in. Highest potential, must be measured against our fused kernels.
2. **775e216 mul_multi_add** (MUL by routing weights + VIEWs + left-fold ADD chain in one pass, prompt >8 tokens;
   decode-size MOE_DOWN_SUM <=8 tokens already exists here). Bit-exact by design. Our earlier prefill profiles showed the
   8-way expert ADD around 3.4% (~35 ms); port looks moderate and low-risk.
3. **24aa8c7 qwen4exp MTP cache-only catch-up**: for `n_outputs == 0` draft ubatches only expand K/V/indexer-key cache
   writes (skip query, attention, FFN, head; keep whole graph when cb_eval). Our qwen4exp has no `cache_only`; potentially
   reduces served prompt/ TTFT cost with MTP on (production uses MTP).
4. **6b1155d bit-exact generated epilogues**: `precise` x, SCALE fma only with bias, rope theta_scale as push constant
   (not literal) + `test_fusion_bit_exact`. Our `ggml-vulkan-codegen.cpp` still has the old `float theta = ... pow(literal)`
   and no precise x. Their measurement: fused vs separate Qwen4 chain KLD 0.017, same-top 94% (quality, not speed).
5. **e41842a ggml-alloc unused-leaf realloc fix** (+ test): our `ggml_gallocr_needs_realloc` lacks the leaf loop. Small
   correctness fix.
6. **6a28024** guard gaps in conv/GDN fusion (output-flag / extra-reader checks) and q6_K whole-dword binding for the row
   kernel. The q6_K binding is required only if #1 is ported; check whether our fusion guards already cover the former.

Not yet tested against our engine. The served-decode A/B (`serve-ab`) was stopped while the 16 GB `aan-ci` QEMU VM held
memory below its gate; the router was left active.

## Cache-only MTP catch-up, bit-exact epilogues, and served Qwen4 vs halo-box (2026-12-25)

Branch review (see previous section): the itsdestin commits that are genuinely new are the row-per-lane MUL_MAT_ID
kernel, the prompt-size MoE weighted sum, the Qwen4 MTP cache-only catch-up, the bit-exact generated epilogues and
the ggml-alloc unread-leaf fix. The MoE weighted sum is redundant on our production models: Qwen4's down experts
are q5_K/q6_K (33/8) and Qwen3.6-vE's are q5_K/q6_K (38/3), all handled by our existing `mmid_down_stream` fused
down+MUL (plus `MULTI_ADD` for the chain). The row-per-lane kernel is also not a drop-in because our gate/up
projections use the fused f16 `MUL_MAT_ID_PAIR_SWIGLU`; it remains a candidate only after an op-level comparison.

Landed:
- `54375e23a` qwen4exp cache-only MTP catch-up + ggml-alloc leaf realloc check.
  - `graph_mtp`: when `n_outputs == 0`, `crop_before_nextn`, no `cb_eval`, QSA layer, stop after cache writes;
    `build_qsa_sel(store_only)` skips selection/topk, `build_attn_qsa(store_only)` expands only v/k and cpy_k/v.
    `LLAMA_MTP_CACHE_ONLY=0` restores the full block.
  - Verified on Qwen4 server: `graph_mtp` receives `n_outputs=0` catch-up graphs; on/off outputs have the same
    hash `988840e4181d` on a 6,258-token prompt and the same 47/47 accepted drafts; short prompt hash
    `8eee9f3a40b0`, 2/2 accepted. `qwen4exp` arch NMSE 1.38e-07; `--mtp-rows` passes; `test-alloc` passes including
    the new unused-leaf test.
- Bit-exact generated epilogues (`ggml-vulkan-codegen.cpp`): `precise` x, SCALE without bias is a plain multiply,
  rope theta_scale travels as a push constant instead of a compile-time literal; dispatch appends it and cache/push
  size counts it. Added `FUSION_EXACT_NORM_SCALE` and `FUSION_EXACT_NORM_MUL_ROPE` cases (6/6 pass on Vulkan0).
  The test uses head_dim 512 for RMS_NORM+SCALE: this fork's `rms_norm_small` serves unfused narrow rows and would
  otherwise compare two different base kernels rather than the fused epilogue against the same ops separately.
  Qwen4 PPL (2 chunks, c 512, LOCAL.md): generated epilogues on 9.3543, codegen off 9.3974 (inside +/- 1.06).

Gates: Vulkan op suite 28,849/28,849; Vulkan arch suite 176/176; qwen4exp arch 1.38e-07; test-alloc passes.

Served A/B vs halo-box 290950038 on Qwen4 (8 prompts x 128 tokens + 6,258-token prompt, production preset,
shortlist on umallama only, production router stopped):
- umallama: pp 1998.3 / 1995.5 t/s, tg 103.92 / 104.36 t/s, accepted 609/1201.
- halo-box: pp 1895.4 / 1925.5 t/s, tg 75.53 / 75.48 t/s, accepted 625/1159.
umallama is +4.4% on prompt and +38.4% on served decode. Qwen3.6 arms were cancelled when another session's
28-core model-ref job held the box; its single completed um arm was contaminated (pp 2097.5, tg 99.28).

## Served Qwen3.6 prompts lost the conv fusion whenever drafting was on (2026-12-25)

- Same-session served A/B on Qwen3.6-vE (10.7K-token prompt, production preset): installed 57ac27658ebc read 2159/2142 t/s,
  halo-box 290950038 2441/2455 t/s (+14%). Generation: ours 143.3/140.4, halo 103.9/103.1 t/s (+37%).
  Without drafting the gap was 3% (4162 vs 4026 ms), so drafting itself cost us ~735 ms per prompt, halo ~260 ms.
- Cause: not the draft model (3.5 ms per 2K batch, store-only). Drafting sets n_rs_seq > 0, which puts the TARGET on the
  rs_replay graph, and `build_conv_state` materialised the conv window there (CONT of a transpose), so neither the direct conv
  nor the GDN conv fold matched: per 2K batch CONT +76 ms, SSM_CONV +42, CONCAT +20, against GDN -13. llama-bench never builds
  that graph, so no unserved benchmark shows it. Qwen4 has its own builder, which already passed the transposed view.
- Fix: `build_conv_state` passes `cparams.conv_strided` to the replay builder. LLAMA_CONV_STRIDED=0 restores the copy.
  Applies to qwen35, qwen35moe, qwen3next, clover-moe, zonos3, nemochonk.
- Result, same binary, 3 rounds each: Qwen3.6 2438/2412/2398 vs 2189/2172/2172 t/s (+11%), generation 143.4 vs 145.4 (text
  differs slightly: 676/1006 vs 679/999 drafts). Qwen3.5-9B 1393 vs 1321 (+5.5%, one server run per arm).
  Remaining halo lead on Qwen3.6 served prompts: ~3%.
- Accuracy: next-token log-probs after 30 served prompts against all fusions off: new 0.1225, old 0.1231 mean |d| on Qwen3.6
  (9B: 0.0386 vs 0.0410); top-1 29/30 and 30/30 (9B 29/30 both). Same distance, so it is rounding. Arch suite 458/458.
- Qwen4, cache-only MTP catch-up re-verified on the final code with a 43,016-token prompt: identical output and replies on/off;
  2050/2032/2045 vs 1987/1975 t/s off (+3.3%; a third off arm ran at load 22 and is excluded), installed release 1976/1966/1962.
  Generation 98.8 vs 102.0 t/s for the release: ms per draft round is equal (24.33 vs 24.20 median), the bit-exact epilogues
  change the text and 598 instead of 609 drafts are accepted on these 8 prompts.
- Handing the target rows to the draft through host memory (halo's choice on Vulkan) was neutral on Qwen3.6 and 2-3% slower on
  Qwen4 prompts: not taken.
- Lesson: profile the served configuration. `llama-bench` and the model-level A/Bs so far ran without n_rs_seq.


### 2026-12-25: merged upstream llama.cpp 5090ef288 (30 commits)

- Merge commit `b3c69e40f`; conflicts in `ggml-vulkan.cpp`, `mul_mmq_cm1.comp` and `mul_mmq_cm1_funcs.glsl`
  resolved keeping our fork plus upstream's Intel Xe2 int8 coopmat (`cm1_int_xe2`) support. Our `cm1_create_pf`
  and `GGML_VK_REUSE_F16_B` code untouched; our lightning-indexer GEMM call sites updated to the new
  `ggml_vk_guess_matmul_pipeline_*_map` signature that now takes `type_b` (F32).
- Upstream relevant changes: Xe2 int8 coopmat, `e4b54f391` softmax sweep fusion, `2227b5a97` FA flip/q_in_regs
  for AMD proprietary driver 26.12.1+ (RADV unaffected), `38eff1303` skip startup mmap prefetch for host-resident
  MoE experts, server embedding-pool span API, GLM-5.4 text. No RADV serving path changes.
- Verification on merged tree: Vulkan ops 28,857/28,857; Vulkan arch 177/177; CPU arch 167/167; ROCm build and
  arch 176/176; Qwen4 PPL (2 chunks, c=512, `/tmp/ppl_final.txt`) 9.3543, identical to baseline; fork env
  inventory regenerated against new merge base 5090ef288 (59 variables).
- Installed release `c404786e6327-slim-20261225-135315`: staged checksums/source.tar.gz commit verified, 2B sandbox smoke passed; live Qwen3.6 19K needles 3/3 (pp 1652, tg 61.4, acc 36/42); Qwen4 19K 3/3 (pp 1560, tg 59.5, acc 36/45); Qwen4 69K 3/3 (pp 1768, tg 101.1, acc 36/45); zero journal errors. Rollback `c960f7419943-slim-20261225-125952`.

### 2026-12-25: HC_UP_MIX extended to q6_K and the f16 mixed stream (+3.7-4.4% Qwen4 prefill)

- The production Qwen4 file has q6_K hc up projections, and `57ac27658` made the mixed stream f16; HC_UP_MIX only matched q8_0 with
  an f32 output, so it had not fired there: q6_K m=8192 k=256 (41 ms) + DSV4_HC_PRE (54 ms) per 2K ubatch. Fused: 55 ms.
  Now q8_0 and q6_K, f32 or f16 output. `create_mm_pipelines` overwrote `key.type_d`, which hid the f16 variants at first.
- `llama-bench`, arms 0/1/1/0, r 3: pp4096 2301 -> 2402 t/s (+4.4%), pp2048 @ d32768 2051 -> 2135 (+4.1%), tg32 level.
- Served with MTP (`~/bench36/hcmix/llama-bench-q4-hcmix-ab.py`, new/old/old/new): prompts 2197.5/2170.2 vs 2107.9/2102.7 t/s (+3.7%),
  generation level; replies, drafts (608/1200) and top-20 log-probs identical. PPL identical (11.7370), fusion confirmed engaged.
- Tests: QWEN4_HC_SITE had no q6_K or f16 case, and its gates sat near 0 where the sigmoid hides a misplaced gate. Added 24 cases with
  gates spread over the sigmoid; swapping two gates in the shader now fails 18 of 34. Vulkan ops 28881/28881, arch 460/460.
- Off switch: GGML_VK_HC_UP_MIX=0.

### 2026-12-25: audit of type-gated Vulkan fusions on the served files; f16 GDN output norm for Qwen3.6 (+4.7%)

- Method: both production files behind llama-server with MTP and the perf logger (`~/bench36/hcmix/fuse-audit.py`), prefill and decode ops
  against the matchers' type gates.
- Found: RMS_NORM_MUL_SIGMUL_CPY existed only for qwen4exp's sigmoid gate. qwen35/qwen35moe (SILU gate) ran a separate SILU and an f32
  norm output, so the ssm_out q6_K GEMM (m=2048 k=4096) took 1.74 ms instead of 1.25. The kernel and graph code now cover both gates.
- First version matched but never fused: graph_optimize took the SILU as an epilogue candidate of the wqkv_gate GEMM and moved it out of the
  chain (Qwen4's gate comes from the shared wqkv_z GEMM). Chain nodes are now protected. The f16 input alone was worth +1.5%.
- Qwen3.6 llama-bench pp4096, arms 0/1/1/0: 2844/2853 -> 2983/2978 t/s (+4.6%). Served with MTP, old/new/new/old on an idle box:
  2494.5/2460.8 -> 2617.5/2575.5 (+4.8%), generation level (141). Replies, drafts and top-20 log-probs identical. An earlier six-arm run was
  disturbed by another job (new 2527/2584, old 2505/2500); its halo-box arms read 2496/2452.
- PPL (c 2048, 12 chunks) off/on: Qwen3.6 9.9095/9.9095, Qwen3.5-9B 11.0623/11.0780, Qwen4 6.1710/6.1687. CPU-placed ssm_out falls back to f32.
- Tests: 18 GDN_NORM_F16 cases; the first draft passed without ever fusing (a view between the nodes), found by swapping the activation in the
  shader. With the views expanded first the swap fails all SILU cases. Vulkan ops 28899/28899, arch 460/460.
- llm_vk_takes_f16_b aborted on the meta device (null registry), now reachable from qwen35; fixed.
- One op-suite run failed POOL_2D masked_view with NaN in both backends: that upstream test leaves its sentinel tensors uninitialised. 0/40 on rerun.
- Checked, no change: bf16 PLE/indexer weights in Qwen4 (~2.7% of served prefill) stay as they are, see the 2026-12-20 entry in LOCAL.md
  (LLAMA_BF16_TO_F16: 0.8% for 0.75% perplexity). Unexplained in Qwen4 prefill: CONT 1.4%, MUL 1.0%, CUSTOM 0.7%.
- Off switch: LLAMA_GDN_NORM_F16=0.
- ROCm rebuilt with this change: arch 176/176, GDN_NORM_F16 18/18, QWEN4_HC_SITE 26/26 (f16 output declined).
