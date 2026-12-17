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

## Options 1 and 2 tested (2026-12-17): neither recovers it

**Option 1, priced.** Instrumented the CPU side of the path with env-gated counters
(`GGML_VK_CODEGEN_TIME`, since reverted). Plan derivation is cheap and is not the cost: 0.6-4.5 us per
call (`ggml_vk_find_epilogue`). The timer around `ggml_vk_codegen_epilogue_pipeline` read 2.3-3.2 ms per
token, but its counters contradict it - only ~551 resolutions (signature hits + text hits + compiles)
across 65,569 timed calls, i.e. the timer is attributing cost to calls that early-return on
`ep.anchor_pipeline`. An instrument that disagrees with its own counters cannot size the churn, so the
"re-derive the plan per uid" hypothesis stays **unproven**, not confirmed.

**Option 2, tested and it does not work.** Added shape-gated skips (`GGML_VK_CODEGEN_SKIP_VERIFY=n`
skips planning when the graph's output token dim is 2..n; `SKIP_NODES=n` for small graphs), applied to
both the executor and the allocator planner (`vk_epilogue_planner`), then swept. Served model, 200
greedy tokens, two interleaved rounds each:

| arm | tg |
|---|---:|
| epilogues on | 70.5 / 73.4 |
| skip tokens 2..8 | 75.0 |
| skip tokens 2..16, planner gated too | 75.4 / 75.8 |
| skipping small graphs (<600 nodes) | 72.3 |
| `GGML_VK_DISABLE_CODEGEN=1` | 81.4 / 83.6 |

So the best shape rule recovers about a third of the loss and no threshold reaches the rest - the cost is
in graphs that are still fused, not in the ones a shape test can exclude. This also kills the earlier
suspicion that the allocator's planner was the residue: gating it with the same predicate changed
nothing.

**Graph census that motivated the rules** (`GGML_VK_CODEGEN_TRACE`, per request): MTP runs 11 graphs of
~5250 nodes with 4 tokens plus 37 small graphs with 10 tokens; plain AR runs 42 graphs of ~4000 nodes
with 1 token. Note `ggml_cgraph` has no `n_tokens` field on this base, and the output's `ne[1]` is a poor
token proxy - 14 graphs of a 150-token request report 8192 - so any shape rule built on it is fragile.

## The trade on the served model, measured

Same binary, interleaved, two rounds, `-ub 1024 -fa 1 -ctk/-ctv q8_0`:

| phase | epilogues on | off |
|---|---:|---:|
| pp4096 | 2500.1 / 2568.8 | 2534.6 / 2584.6 |
| tg64 (no speculation) | 64.85 / 65.66 | 63.84 / 63.78 |
| MTP, n_max 3, p_min 0.3 | 70.5 / 73.4 | 81.4 / 83.6 |

Note the prefill sign is **the opposite** of the Qwen4 measurement this item was opened with (+0.7% there,
-1% here), so the trade is model-specific: epilogues cost ~1% prefill and ~2% AR decode but gain 13-18%
of MTP decode on `Qwen3.6-35B-A3B`.

**Recommendation:** for a preset that serves MTP (the served one runs `spec-type = draft-mtp`,
`spec-draft-n-max = 3`), set `GGML_VK_DISABLE_CODEGEN=1` in that service's environment. Recovering the
loss while keeping the mechanism needs a fix inside the planner, not a graph-shape test, and that is
unproven ground.
