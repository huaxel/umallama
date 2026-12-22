{
  "id": "9ebae8d4",
  "title": "Vulkan prefill: close the ~500-dispatch gap to halo-box (6 missing Qwen4 matchers)",
  "tags": [
    "prefill",
    "vulkan"
  ],
  "status": "closed",
  "created_at": "2026-12-16T20:51:52.054Z",
  "updated_at": "2026-12-22T01:18:38.114Z"
}

Post-recovery umallama runs 2079 dispatches / 593 ms GPU per 1024-token chunk vs halo-box 1575 dispatches / ~433-452 ms (1655 vs 2266 tok/s at pp4096). Pair with TODO-623e2119 (f16 HC stream). Missing Qwen4 matchers: _hc_up_mix, _hc_post_norm, _hc_post_norm_inj, _hc_moe_epi, _mm_cpy16, _gdn_norm_f16. Evaluate implementing via upstream ggml_can_fuse_subgraph_ext (declared multi-output / non-contiguous subgraphs) vs deferred-dispatch framework, plus smaller gaps (router MUL_MAT f32 ~3.7 ms, TOP_K 13.1 ms, MUL_MAT bf16 7.0 ms).

SUPERSEDED IN PART: on the slim branch (upstream e14727229) the codegen epilogue planner already covers rms_norm+gamma, matvec+elementwise, ssm_conv+concat+store, rope and unary+scale chains by default. Do not port the hand-written equivalents there. What remains genuinely unported on the slim base is the hc_post family (post+norm, post+norm_inj), which the planner cannot express and explicitly defers to the hand-written matchers.

SUPERSEDED on the slim base by the codegen epilogue planner plus the ported MoE streaming fusions, which now engage (see TODO-8dc3a180). Keep this open only for the umallama master line.

Same-file, same-flag comparison on Qwen4 UD-Q4_K_M (pp4096 -fa 1 q8_0 KV), halo-box built from its own HEAD 290950038, interleaved: slim 1767.5/1731.5 against halo 2236.3/2261.1 t/s, i.e. 0.77-0.79 prefill (the old 0.73 was on UD-Q4_K_XL). Decode is at parity: slim 53.42/53.67 against halo 53.46/53.70 tg64. Two corrections to earlier notes: ubatch 2048 is a wash for slim on Qwen4 (interleaved 1736/1751 vs 1768/1736 - the single-run +3.9% was an ordering artifact) while halo gains 10-11% from it, so at each engine's own best ubatch the ratio is ~0.70. And the deep-context GTT cliff did not reproduce: ub 1024 and 2048 both peak 24.6-26.7 GiB at 64K and 98K prompts (1193-1230 t/s), so TODO-1a4a2deb stays unexplained but untriggered.

Landed on slim/upstream-20261216 2026-12-18 (2 commits, unpushed): f37c51a3c adds iq4_xs to MUL_MAT_ID_PAIR_SWIGLU (Qwen4 Q4_K_M has 8 iq4_xs MoE layers that were unfused and spilled 2x32 MB f32 buffers at ub 2048); 4bcdc7811 makes the GDN conv read x and the saved 3-column state directly, with CONCAT_TAIL writing only the 6 columns the conv-state copies read. Measured pp4096: Qwen4 1851->1898 (ub1024) and 1894->1947 (ub2048), Qwen3.6 2762->2884 (+4.4%). Per pass at ub 2048 on Qwen4: CONCAT 129.9->3.4 ms, SSM_CONV+SILU 174.6->86.6 ms, GATED_DELTA_NET 213.2->168.8 ms. Greedy text identical on both models with GGML_VK_SSM_CONV_DIRECT=0|1; SSM_CONV 90/90, CONCAT 269/269, full suite 27341 OK exit 0. Matched-best ratio vs halo-box moved 0.70 -> 0.783 on Qwen4. Remaining measured gaps per pass at ub 2048: FLASH_ATTN_EXT+TOP_K ~166 ms (slim runs block-sparse QSA even when n_kv <= top_k; dense bypass is ~15 lines in qwen4exp.cpp), HC_UP_MIX ~75 ms (needs f16 hc stream, TODO-623e2119), MoE epilogue/RMS_NORM/ADD ~148 ms.

Served-model standing measured 2026-12-18 after the two ports (same file /catalog Qwen3.6-35B-A3B-UD-Q4_K_M, -p 4096 -n 64 -fa 1 q8_0 KV, interleaved rounds, halo-box at its HEAD 290950038): ub 1024 slim 2660/2674 vs halo 2688/2690 t/s (0.99, parity); ub 2048 slim 2880/2877 vs halo 3066/3063 (0.94); ub 4096 slim 2951 vs halo 3141 (0.94). Decode slim 66.7-67.3 vs halo 65.3-65.7 tg64, i.e. slim ~2% ahead. So on the model that is actually served the prefill gap is now ~6%, not the 0.78 seen on Qwen4, and halo still gains more from a larger ubatch than slim does (halo +14% 1024->2048, slim +8%) - that remains the one unattributed difference. QSA dense bypass ruled out: indexer.top_k = 2048, so at pp4096 the sparse path is required, the bypass would only fire under ~2K context, and skipping indexer writes would leave the indexer cache stale for any turn that later exceeds top_k.

2026-12-22: slim side resolved by codegen planner and ported fusions; old master line deleted. Closing.
