# QSA selected-key attention

Status: **ported and on by default** (2026-12-24). Qwen4 prompt ubatches give each token its own cell list and run
halo-box's WMMA kernel (`flash_attn_sel_cm.comp`, with the `flash_attn_sel_prep.comp` pre-pass) without a mask.

## Contract

`ggml_flash_attn_ext_rows` accepts a NULL mask: every query of a slice attends to all rows `kv_rows[i, slice] >= 0`,
each listed once. The CPU backend is the reference. Vulkan takes the op only when `ggml_vk_flash_attn_sel_pipeline`
has a kernel (RDNA3 + RADV, head size 256, GQA 4/8/12, one query per slice, no sinks or bias); CUDA/HIP and Metal decline
it. `resolve_fused_ops` probes it at context creation, and a device that declines keeps the masked lists shared by
`16/gqa` tokens. Decode and drafts keep one masked list per token.

`LLAMA_QSA_MASKLESS=0` keeps the masked lists; `GGML_VK_DISABLE_FA_SEL=1` removes the kernel.

## Measured (2026-12-24, Qwen4 hybrid-vC-mtp, q8_0 K/V, load 1.4-6.3, interleaved old/sel/halo/halo/sel/old)

| `llama-bench`, ub 2048 | old | maskless | halo-box | gain |
|---|---:|---:|---:|---:|
| pp4096 | 2182 / 2184 | 2233 / 2238 | 2287 / 2309 | +2.4% |
| pp2048 @ 32K | 1803 / 1723 | 2005 / 1869 | 2088 / 2086 | +9.9% |
| pp2048 @ 64K | 1670 / 1690 | 1871 / 1863 | 1863 / 1848 | +11.1% |

Perplexity (4 chunks, c=8192): 5.8319 -> 5.8348 +/- 0.106. Served with MTP: 19.4K tokens 1607 -> 1670 t/s, 68.9K 1344 ->
1431 t/s (one run per arm), 3/3 needles in every run.

Op level, buffers in system memory, 2048 queries: 17.0 -> 9.5 ms at 4K cells, 29.2 -> 11.5 ms at 34K, 34.1 -> 17.1 ms at 64K.

## The 2026-12-19 attempt

It was 1.8x slower than the path it replaced with PPL 7.62 against 1.72, and was read for a while as proof that the kernel
does not suit this model. It was a faulty port. It passed `nbk3`/`nbv3` of the shared cache as the stream stride, so
every slice after the first would index past the cache, which fits its too-small outputs; that cause is read from the
patch (`~/bench36/qsa-sel-cm-port-WIP.patch`), not confirmed by a run. Lessons kept:

1. Judge a kernel against the CPU reference at the model's shape before timing it (`FLASH_ATTN_ROWS_MASKLESS`).
2. A `vk_subbuffer`'s size is the descriptor range.
3. halo's push constants carry f16 element strides, `nb` here is bytes, and slices of `kv_rows` share K/V: stride 0.
4. A host readback right after a dispatch returns the previous contents; `ggml_vk_sync_buffers` does not wait.
