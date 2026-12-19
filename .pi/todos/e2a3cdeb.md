{
  "id": "e2a3cdeb",
  "title": "MoE cache: two sequences in one ubatch diverge from the CPU",
  "tags": [
    "umallama",
    "rocm",
    "moe-cache",
    "correctness"
  ],
  "status": "closed",
  "created_at": "2026-12-19T15:07:44.202Z",
  "updated_at": "2026-12-19T15:43:03.645Z"
}

Found 2026-12-19 while adding the --kv-unified two-sequence check. With a MoE cache the ubatch is capped at 2 tokens (src/llama-context.cpp get_model_and_ctx sets n_ubatch=2 when moe_cache_size>0), so a two-sequence batch is one token per sequence. deepseek2 on ROCm disagrees with the CPU there: NMSE ~1.5 for every MoE-cache variant (default, no eviction, non-host, CPU share), while the same arch without the cache matches (~2e-07). It is NOT the K/V row lists: LLAMA_KV_ROWS_DISABLE=1 gives the same ~1.49. Repro: ./build-rocm/bin/test-llama-archs -a deepseek2 -b ROCm0 --kv-unified (the check now skips n_ubatch<4, so lower that guard to reproduce, or decode two sequences of one token each through llama_process). Decide whether the CPU or the device is wrong, then whether the cache needs to support this shape or reject it.

Resolved 2026-12-19: false alarm, test bug. get_logits_two_seqs computed n_half from each context's own n_ubatch; the CPU reference keeps 64 (n_half 32) while the MoE cache forces 2 (n_half 1), so the two arms decoded different token ranges. Fixed in tests/test-llama-archs.cpp to share one n_half from min(n_ubatch_dev, n_ubatch_cpu); the skip guard is gone. deepseek2 -b ROCm0 --kv-unified: all 6 configs pass, the four MoE-cache ones at 7.20e-08 NMSE. CPU 163/163, ROCm 172/172, Vulkan 173/173.
