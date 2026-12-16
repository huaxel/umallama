{
  "id": "dbf1de36",
  "title": "Vulkan: hc post+gate+norm pair is 9.1% of a chunk, but the fused kernel is capped at 2.2% (1.25% measured)",
  "tags": [
    "vulkan"
  ],
  "status": "closed",
  "created_at": "2026-12-15T18:21:56.667Z",
  "updated_at": "2026-12-16T10:43:18.568Z"
}

Measured at the operating point, per 1024-token chunk: ours HC_POST_SIGMOID_GATE 28.7 ms (n=79) + RMS_NORM_MUL(2048,4,1024) 28.1 ms (n=82) = 56.8 ms; halo-box HC_POST_GATE_NORM_CPY 16.2 ms (n=39) + HC_POST_GATE 0.4 + RMS_NORM_MUL 1.1 = 17.7 ms. Delta 39.1 ms = 6.7% of a 584.8 ms chunk, 39 sites, ~705 us per site for us against ~415 for them.

This supersedes the 1.8% figure derived from traffic arithmetic earlier: the arithmetic was right that both our kernels sit near the roofline, but wrong about the baseline, because theirs is one pass and ours is two.

Prerequisites already in the tree: the side-effect tensor + barrier mechanism added for HC_UP_MIX (59fe98e7b), and halo-box's dsv4_hc_post_norm.comp as a 1582-line reference (one workgroup per (h,t) row, n_embd <= 4096 and %4 == 0, three format flags). Their design reads x once per (stream, token), which is why copying it verbatim was previously costed at zero gain for us; matching their 415 us instead needs the whole post+gate+norm chain in one workgroup with the four streams staged in LDS (32 KB at n_embd 2048).

Build the fused-vs-unfused numeric oracle first (extend test_qwen4_hc_site), then the kernel, then measure: 39 ms is above this box's 2% resolution.

ATTEMPT (2026-12-15): kernel written and verified, but the fusion cannot be placed safely in the graph yet. Facts established at the operating point (-ub 1024, pp1024): the pair costs HC_POST_SIGMOID_GATE 80 x 358.9 us = 28.7 ms + RMS_NORM_MUL(2048,4,1024) 82 x 344.4 us = 28.2 ms = 56.9 ms per chunk. The chain IS contiguous at dispatch time (node dump: UNARY(sigmoid) -> SCALE -> DSV4_HC_POST -> RMS_NORM -> MUL), and a combined kernel reaches 610 us/site against the pair's 726 us, so the ceiling is ~2.4-3% (109 MB vs 142 MB per site), NOT the 6.7% in this item: that number compared our graph against halo-box's, and their kernel does ~4x the work per dispatch. BLOCKER (structural, three parts): (1) ggml_can_fuse_subgraph rejects the range because the combine result is an interior node with an external use (the next site's residual); (2) the need_disable guard assumes the range's last node writes its own output, so a second-output range is rejected; (3) the honest hazard behind (2) is real: the norm output's buffer is recycled from tensors still live at the gate's slot (observed overlaps with hc_init, the block ADD, and the previous combine), and writing it there races our own residual reads. Dispatching at the trailing MUL is the allocator-correct slot for the write but then x/residual may already be recycled; registering alloc deps on the final optimizer order cut the oracle error from ~1.0 to ~0.02 NMSE but not to zero. NEXT STEP: one of (a) a matcher+dispatch that writes only cur at the gate slot and stores xn at the MUL slot (two dispatches, no saving - reject), (b) an allocator-declared private output for xn, or (c) teaching the framework a 'no-write, skipped-last-node' range. Everything is preserved as /mnt/ai_models/build/engine-bench-20261212/umallama-port/vk-hc-post-norm-tracked.patch + dsv4_hc_post_norm.comp; a version that passes QWEN4_HC_SITE 10/10 exists (dispatch at the gate node with a second write-mask bit) and is only declined in the real graph by the overlap guard.

RE-MEASURED 2026-12-15, one chunk (-ub 1024, q8_0 KV, d=0, chunk 626.0 ms): HC_POST_SIGMOID_GATE 78 x 368.0 us = 28.71 ms + RMS_NORM_MUL(2048,4,1020) 82 x 342.5 us = 28.09 ms = 56.80 ms = 9.07% of the chunk.

Bandwidth (this is the whole story): the gate moves 75.2 MB (res 33.4 read + x 8.4 read + cur 33.4 write) at 204 GB/s; the norm moves 66.8 MB (cur 33.4 read + xn 33.4 write) at 195 GB/s. Both are AT this APU's mixed-traffic ceiling, so there is no kernel-quality win available. The only lever is bytes.

BOUND ON THE PRESERVED SINGLE-PASS KERNEL (dsv4_hc_post_norm.comp, one WG per (h,t) row, cur held in registers): it must still move 108.6 MB/site (res + x reads, cur + xn writes). At the measured 195-204 GB/s that is 532-557 us/site, so 78 sites fall from 710.5 us to at best 532 us = 13.9 ms/chunk = 2.2% ABSOLUTE CEILING. The earlier attempt's measured 610 us gives 100 us/site = 7.8 ms = 1.25%. So the 6.7% headline in this item is not reachable by this design, and 1.25% sits inside the box's ~2% resolution.

WHY HALO-BOX READS 375 us/call: ggml_vk_dsv4_hc_post_norm_impl fuses SCALE -> SIGMOID -> SCALE -> DSV4_HC_POST -> RMS_NORM -> MUL -> CPY(f16), and optionally the inject MUL_MAT, with a _nostore variant (combine not stored) and a deferred-store mode (dm = 1 / 2). Source: /mnt/ai_models/build/halobox-inkling-dc55218/ggml/src/ggml-vulkan/ggml-vulkan.cpp (ggml_vk_dsv4_hc_post_norm_impl, and the pipeline set at ~4798). One call covers about 4x our work, so per-call microseconds were never comparable between the two graphs.

BOUND IF WE ADOPT THEIR WHOLE CHAIN: with cur stored and xn written f16, 91.9 MB/site -> 450-471 us -> 3.0-3.2% of the chunk. With the combine store deferred, 58.5 MB/site -> 287-300 us -> 5.1-5.3%. Both need the same prerequisite the earlier attempt hit twice: allocator support for a fused range whose interior node (the combine result) has an external use, plus an f16 norm output that changes the downstream GEMM operand type. That allocator work is the item; the kernel is not.

RECOMMENDATION: do not build the single-pass kernel for 1.25%. Either take the framework prerequisite first (ggml-alloc / graph-optimize awareness of a skipped interior node with extended reads, which is what halo-box has), or close this item.

CLOSED 2026-12-16 after reading how the reference actually solves it. halo-box does not solve the allocation problem with a check -- it DEFERS the dispatch: `ggml_vk_dsv4_hc_post_norm_impl` is registered twice, once in the normal op switch and once from a late pass (halo-box/.../ggml-vulkan.cpp:21155) that scans forward for the node reading the gate (`d.a`), clears and rebuilds `unsynced_nodes_written/read`, calls `ggml_vk_sync_buffers`, dispatches with `dm = 2`, and then re-pushes the write dependency by hand. It is backed by a pipeline family we do not have: dsv4_hc_post_norm_{f32,f16}, _inj at 8 bindings, and _inj_dm[0]=nostore / _inj_dm[1]=resonly variants, all served by one ~1.5k-line shader, plus `fused_hc_post_norm_inj` state threaded through their graph loop.

So the prerequisite is a deferred-dispatch framework layer with manual dependency bookkeeping, not an allocator tweak and not a matcher. Against that, our reachable value without it is the measured 1.25% (single-pass, cur held in registers), and the 5.1% form additionally needs an f16 norm output (a model-graph dtype change) -- the same change that would halve HC_UP_MIX's x read (TODO-2402bf8d, ~1%).

Recommendation: do not port. Every remaining item on this backend is now either sub-1% or requires that framework layer, and the measured standing is unaffected (pp4096 ~0.75, tg64 ~0.97 against halo-box).

Closed 2026-12-16. The measured reachable value is 1.25%, not 6.7%: the 6.7% compared our two-pass graph with halo-box's single-pass one, and their kernel does roughly four times the work per dispatch. Both our kernels already run at 195-208 GB/s, so only the pass between them can go, 142.4 MB becomes 109 MB. The 5.1% form additionally needs an f16 norm output (a model-graph dtype change) plus deferred dispatch with hand-built barriers, which is the framework layer halo-box has and we do not.
