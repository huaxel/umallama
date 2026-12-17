{
  "id": "f00c2efc",
  "title": "Decide the Vulkan codegen epilogue default for MTP serving",
  "tags": [],
  "status": "open",
  "created_at": "2026-12-17T07:50:20.936Z",
  "updated_at": "2026-12-17T07:52:00.000Z"
}

Upstream's generated epilogue planner (`ggml-vulkan-codegen.cpp`, merged as #33412) is in
`slim/upstream-20261216` and costs ~17% of MTP decode on this box. Measured interleaved on one binary,
300 greedy tokens, `-ub 1024 -fa 1`, q8_0 KV, `--spec-type draft-mtp --spec-draft-n-max 3
--spec-draft-p-min 0.3`:

| model | epilogues on | `GGML_VK_DISABLE_CODEGEN=1` |
|---|---:|---:|
| Qwen3.6-35B-A3B UD-Q4_K_XL (the served preset) | 69.4 t/s | 81.6 t/s (+17.6%) |
| Qwen4-35B-A3B UD-Q4_K_XL | 61.6 | 71.8 (+15.9%) |

The same switch is a small loss for the other two phases, so it is a trade: AR decode 55.59 vs 53.87
(+3.2% with epilogues) and prefill 1722.2 vs 1710.7 (+0.7%), interleaved medians of three rounds.

What is known about the mechanism: refusing one anchor class at a time recovers at most ~2% (mat-vec
anchors +1.7%, norm/unary/bin/rope/ssm/mmid each within noise), so the cost is diffuse rather than a
single bad fused pattern. The plan is re-derived far more often in an MTP step: 1683 replans per token
across 76 distinct graph uids, against 256 per token across 4 uids for AR decode. `vk_epilogue_cache`
already keys by uid with an LRU, so the churn comes from uid turnover (variable verify widths and the
draft graphs), not from a missing cache. Keying the cache on `n_nodes` instead was tested and breaks
correctness (the plan is reused across graphs with equal node counts but different tensors), so the fix
has to key on something structural.

Options, in order of preference:
1. Find the real cost of the churn (time `ggml_vk_find_epilogue` per call) and, if it dominates, key the
   plan on a structural signature of the graph rather than its uid. That would keep AR's +3.2% and
   prefill's +0.7% while recovering MTP.
2. Refuse epilogues for multi-column decode graphs (dst spanning more than one token). Untested: the
   single-class skips do not support it, because the anchors that matter there are not distinguishable
   by class.
3. Ship `GGML_VK_DISABLE_CODEGEN=1` in the environment of whichever service serves MTP. Cheapest and
   measured, but it throws away the mechanism wholesale and diverges from upstream defaults.

Nothing here is applied: the slim branch keeps upstream's default. Deciding between 1 and 3 needs the
user, because 3 changes a shared service and 1 is a backend change of a few hours.
