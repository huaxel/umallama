{
  "id": "9ebae8d4",
  "title": "Vulkan prefill: close the ~500-dispatch gap to halo-box (6 missing Qwen4 matchers)",
  "tags": [
    "prefill",
    "vulkan"
  ],
  "status": "open",
  "created_at": "2026-12-16T20:51:52.054Z",
  "updated_at": "2026-12-16T22:04:39.716Z"
}

Post-recovery umallama runs 2079 dispatches / 593 ms GPU per 1024-token chunk vs halo-box 1575 dispatches / ~433-452 ms (1655 vs 2266 tok/s at pp4096). Pair with TODO-623e2119 (f16 HC stream). Missing Qwen4 matchers: _hc_up_mix, _hc_post_norm, _hc_post_norm_inj, _hc_moe_epi, _mm_cpy16, _gdn_norm_f16. Evaluate implementing via upstream ggml_can_fuse_subgraph_ext (declared multi-output / non-contiguous subgraphs) vs deferred-dispatch framework, plus smaller gaps (router MUL_MAT f32 ~3.7 ms, TOP_K 13.1 ms, MUL_MAT bf16 7.0 ms).

SUPERSEDED IN PART: on the slim branch (upstream e14727229) the codegen epilogue planner already covers rms_norm+gamma, matvec+elementwise, ssm_conv+concat+store, rope and unary+scale chains by default. Do not port the hand-written equivalents there. What remains genuinely unported on the slim base is the hc_post family (post+norm, post+norm_inj), which the planner cannot express and explicitly defers to the hand-written matchers.

SUPERSEDED on the slim base by the codegen epilogue planner plus the ported MoE streaming fusions, which now engage (see TODO-8dc3a180). Keep this open only for the umallama master line.
