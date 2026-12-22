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
