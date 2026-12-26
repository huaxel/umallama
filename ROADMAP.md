# Port roadmap: what is left to take from the other Strix Halo engines

Dated 2026-12-23, updated 2026-12-24, against `main` = `4884dc7ff` and production
release `ea2deefdc1a9-slim-20261224-013914` (the indexer GEMM `4731ac826` is on
main and verified, not installed yet). Experiment history lives in
[RESEARCH_LOG.md](RESEARCH_LOG.md); this file is the plan, not the record.

**Status 2026-12-24, night.** Installed `57ac27658` (release `57ac27658ebc-slim-20261224-192856`): the f16 mixed HC
stream and f16 MoE activations at Qwen4 prefill give **+4.7% at 4K** (four rounds, all agreeing) and roughly 2-4% at 32K,
with perplexity unchanged. On a
continuous 64K prompt it gives +5.5%. Same-session head-to-head on whole Qwen4 prompts: we lead halo-box by 1.5% at 4K, 3.1%
at 32K and 4.6% at 64K, so there is no prefill gap left to close on Qwen4. So the f16 chain is not the wash the op-level case suggested, and the 4K gap was at least largely in these
intermediates. Why the op-level case missed it is not established. See the 2026-12-24 entries in RESEARCH_LOG.md.

**Status 2026-12-24, earlier (halo-box figures superseded above).** Three items from this roadmap landed and were measured:
QSA maskless selected-key attention (+2.4% 4K, +9.9% 32K, +11.1% 64K), the
upstream `d3b8b1d7a` sync (Qwen4 served decode +7% on the 8 test texts, ~2% of
it faster passes), and the lightning indexer GEMM (op ~3x; model +0.4% 4K,
+2.2% 32K, +3.9% 64K, perplexity unchanged). Against halo-box the prefill gap
is now about 3.4% at 4K, 1.5% at 32K, and we are 5% ahead at 64K (clean blocks
in RESEARCH_LOG.md). Remaining larger items are ROCm-only (S2, S1) and the
4K gap; nothing else in the Vulkan path is above the noise floor.

## How to read this

Every item carries an evidence grade, because the engines publish numbers that
are not measured the way ours are:

- **[landed]** already in this tree, with our own measurement.
- **[measured here]** our own number for the ceiling or the gap. Trustworthy on
  this box, but re-measure if the surrounding code changed.
- **[their claim]** the other engine's number, not reproduced here. Treat as a
  lead, never as headroom.
- **[closed]** tried here and rejected, with the reason. Listed so it is not
  retried.

The rule for admitting an item: it needs our own measurement showing headroom
above this box's noise (about 1% on `llama-bench`, about 3% on served traffic),
or it needs to unblock a measured gap. An item enters the roadmap only with a
kill criterion.

## Where the cost actually is today

Vulkan is what serves; ROCm is the fallback at about 0.71x. The composition
below comes from two `GGML_VK_PERF_LOGGER` passes of Qwen4 pp4096 on the current
build (2026-12-23, recorded in RESEARCH_LOG.md). Pass totals moved 1768 ->
1384 ms between the two runs, so only the shares are usable: on this box a
per-op time from another process is not comparable, because warm-up moves it by
up to 1.6x. Use interleaved A/B or shares of one pass.

| share | item | note |
|---:|---|---|
| ~25% | dense k-quant GEMMs | already ahead of halo-box after the prefetch tile (q5_K m=12288 at 21.6 TF) |
| ~24% | MoE experts | DOWN_MUL q5_K 8.2%, PAIR_SWIGLU q4_K 7.6% |
| ~15% | HC chain | HC_POST_SIGMOID_GATE_NORM_F16 6.4%, DSV4_HC_PRE 5.3%, 8-way ADD 3.4% |
| 10.1% | QSA attention | 10 calls at 14.0 ms, still ~42 ms behind halo-box |
| 3.0% | GDN | chunked path, 1.38 ms per 2K layer |
| 2.1% | conv | CONCAT_SSM_CONV_SILU, 0.97 ms per layer |
| ~1% | q/k l2 norm | separate pass |

## halo-box / strix-llama.cpp

A llama.cpp fork, so items here are patches, not ports.

1. **HC + MoE epilogue fusions** (`HC_MOE_EPI_SE`, `HC_POST_GATE_NORM_CPY`,
   defer). [measured here] ~15% of a pass: 6.4% HC post, 5.3% HC pre, 3.4% in
   the 8-way MoE reduction that halo folds into its epilogue. Cost: medium,
   three fusions with their own matchers. Kill if the chain does not fall by a
   third.
2. **Fold conv + SiLU and the q/k l2 norm into the chunked GDN prep.** Its
   `gdn_chunk_prep.comp` loads through the conv taps and normalises inside the
   kernel. Ours runs `ssm_conv_state` (~21 ms) and `RMS_NORM+MUL` (~10 ms) as
   separate passes. [measured here] Expected ~31 ms per pass, 3% of prefill.
   Cost: extend the prep kernel's bindings and dispatch; the GDN op tests
   already cover the shapes. Kill if the measured pass time drops under 1%.
2. **HC + MoE epilogue fusions** (`HC_MOE_EPI_SE`, `HC_POST_GATE_NORM_CPY`,
   defer). [measured here] ~14 ms per pass between our 102 ms and halo's 88 ms.
   Cost: medium, three fusions with their own matchers. Kill if the epilogue
   share does not fall by a third.
3. ~~QSA selected-key attention~~ **done 2026-12-24** (`flash_attn_sel_cm` plus a maskless QSA graph), see
   [docs/QSA_SEL_ATTENTION.md](docs/QSA_SEL_ATTENTION.md). Kept below: the measurements of the old path.
   Long-context answer (2026-12-23, RESEARCH_LOG): the call grows 12.9 -> 27.1 ->
   29.4 ms at 4K / 32K / 64K with its row count fixed, because every 2-token
   group re-reads its cells from DRAM once the K/V working set passes the 32 MB
   MALL (~165-180 GB/s effective at 32K+). The lists are already in cell order and
   wider union groups already lost 2x, which suggested a mask-free kernel
   would not help at depth; the finished kernel gained 10-11% there, so that inference was wrong. Cheaper first step, already in the tree as an
   opt-in: `GGML_VK_FA_DEQUANT_CACHE_MAX_MB=32` stops doubling the re-read bytes
   with a whole-cache f16 copy past the MALL. **Measured op level (2026-12-23):**
   `GGML_VK_FA_DEQUANT_CACHE_MAX_MB=32` leaves 4K unchanged (16-19 ms), makes the
   32K call 1.38x faster (32-35 -> 22-25 ms) and the 64K call 1.6x faster
   (34-44 -> 24-30 ms), every arm ordered. That is ~160 ms of a 64K pass (~10%),
   so the staging copy, not the gather, is what depth costs. **Model level: null.**
   Six interleaved arms at `pp2048 @ d32768` give 1742.26 vs 1746.57 t/s (+0.25%).
   The op case is query-starved (16 queries per list), so there the copy is the
   whole call; a 2048-token prefill amortises it to under 1% of the pass. Not a
   deep-context lever - keep it off, and treat op-level FA shares as valid only at
   the model's query count. Narrow prompts at depth remain unmeasured.

## Gufo

A separate Rust + HIP engine with its own Qwen4 kernel set
(`src/families/qwen/qwen4exp_engine/rocm/`, about 13k lines across nine kernel
files). Only kernel ideas transfer; its weight format (C12, a 12.25-bit repack
of bf16 pairs) does not.

Already taken: the GDN prefill direction (fewer CTAs sharing q/k, more state
rows per lane), which landed as `gdn_cols_per_warp` 4 -> 8 on ROCm
(1.8-2.3x per op, +2.6-4.0% Qwen3.6 ROCm prefill). DFlash2 drafting was
measured here and did not win.

| # | item | what it is | our ceiling | cost | next action |
|---|---|---|---:|---|---|
| G1 | Small-GEMM for unquantised projections (`SmallGemm`, `SmallGemmGroups`, `SmallGemmWholeRows`) | one kernel family for router, GDN alpha/beta, PLE, indexer q/k, shared-expert down, instead of one launch per small matmul | **[measured here] 6% of ROCm decode**, from the decode trace where those projections are 6% and MMVQ 76% | medium | sweep our Vulkan and ROCm small-matmul shapes at op level first; if the total is under 2% of a pass, kill |
| G2 | `GdnPrepKernel` (conv output + q/k L2 norm in one launch, GDN reads `conv_out`) | same target as halo item 1, one kernel earlier in the chain | [measured here] ~31 ms per Vulkan pass; ROCm GDN prefill is 1.8-2.3x behind Vulkan | medium | share the work with halo item 1; take whichever design measures better at op level |
| G3 | Batched-decode series (WMMA head, their +7.6% / +7.8% / +10.4% at 1 / 4 / 8 users) | their own decode kernels under concurrency | **[their claim]**, and our server already does continuous batching | low | measure our served decode at 1, 4 and 8 concurrent sessions first; if we show no concurrency gap, kill |
| G4 | Expert streaming (`fix(expert-stream): rescan an exhausted victim list`) | keeps experts on the CPU side and streams them when the model does not fit | none: our served models (24-35B, 128 GiB box) fit | high | do not start. Revisit only if a model above ~64 GiB is to be served |
| G5 | C12 weight encoding, re-encode at upload | 12.25-bit repack of bf16 pairs, halves the MTP/HC-style small matrices | our HC tensors are already Q6_K (6.56 bpw) | high | do not start: it needs a loader and breaks the "GGUF that stock llama.cpp can open" property |
| G6 | Prefill headline (pp 3,402 tok/s at 4,096 depth) | — | **[their claim]**, measured as pp2048 on a cached prefix, not a cold pp4096 | — | measure like-for-like before treating as headroom; our cold pp4096 is 2,160 t/s |

## Strata

A GGUF/HIP engine with an unusually explicit switch list. Its docs give both
the switch and the measurement, which makes triage cheap. Tables in
`docs/STRIX_HALO.md` sections 4-6 and `docs/AMD_HIP.md`.

Already taken or validated: four lanes per column with two columns per lane and
conv/norms fused (now superseded by halo's chunked prep, which we measured at
1.4x), GDN split over four blocks per head (matches our ROCm split), the
existence of a gfx1151 tuning table.

| # | item | what it is | our ceiling | cost | next action |
|---|---|---|---:|---|---|
| S1 | Shared expert on a second stream (`STRATA_SH_STREAM`) | routed and shared experts overlap on two queues; +1.8% IQ4_XS, +6.7% Q4_K_XL at 8K on Linux gfx1151, negative on Windows | **[measured here] -5.3% (`d=0`) / -7.2% (`d=8192`)** on Qwen4-35B-A3B ROCm `tg128` (ABBA, 39/39 layers concurrent, MMVQ grouping preserved) | medium | **[closed, NO-GO 2026-12-26]**: decode is memory-bandwidth bound on UMA gfx1151; 2nd-stream sync overhead and L2 contention regress throughput (`52.08 -> 49.31` at d=0, `47.17 -> 43.77` at d=8192). Prototype reverted. |
| S2 | hipBLASLt tuning override for production prefill shapes | a per-shape solution table replaces the library's heuristic; 3.1-14.1x per GEMM (median 6.2x) on their shapes | **[measured here] +0.56% vs stock rocBLAS** (+4.37% vs default hipBLASLt) on Qwen4-35B-A3B ROCm `pp4096` (ABBA, 11/11 shapes overridden) | medium | **[closed, NO-GO 2026-12-26]**: micro-tuner found -117 ms/pass over default hipBLASLt 1.2.2 (`1451.1 -> 1514.5 t/s`), but stock rocBLAS/Tensile already runs `1506.2 t/s` (+0.56%, below +3% kill gate). Prototype reverted. |
| S3 | Decode layouts: packed Q8_0 and Q6_K weights, 4-row BF16 GEMV, one-cell-per-thread attention scores (`STRATA_Q8_PACKED`, `STRATA_Q6_PACKED`, `STRATA_MMVF_ROWS`, `STRATA_ATTN_LANECELL`) | decode kernels that read packed weights without a per-launch unpack | [measured here] our ROCm decode already took the K-quant path (`kq_wide`, 1511 dispatches/token, +4.6%); the Q6_K LM head is the remaining big read | medium | profile the ROCm decode head and KV append again; port only the shape that shows above 2% |
| S4 | Long-prompt QSA machinery: wide top-k above ~90k cells, exact thread scorer (+8.7% at 131k, +16.4% at 230k on their cards) | block selection and exact scoring for sparse attention | **[their claim]**; our preset serves 131k context, so production prompts can reach it | low-medium | measure our own Qwen4 prefill at 16k / 32k / 64k / 131k with the perf logger. This decides both S4 and halo item 3: if top-k and scoring are small at 32k, the QSA kernel buys less than the 42 ms measured at 4k |
| S5 | Chunked GDN with the output norm fused inside (16-token chunks, FP16 WMMA) | same family as halo's, smaller chunk | [measured here] halo's CL=32 chunk took GDN 50.0 -> 35.1 ms; strata report only 1.5-2% over their own default | low | op-level A/B of CL=16 vs CL=32 before porting anything |
| S6 | 8-bit hyper-connection weights (`STRATA_HC_Q8`, +8.4-9% decode) | read HC weights as Q8_0 instead of bf16, halving 13.3 MB per read | **not applicable**: our Qwen4 HC tensors are already Q6_K, 6.56 bpw, below their Q8_0 8.5 bpw | — | [closed] |
| S7 | Exact HC WMMA parity (`STRATA_HCD_EXACT`, reproduces hipBLASLt solution 1176/1177 order) | bit-exact replacement for a blas GEMM | [measured here] our ROCm HC path is already f16 with an f32 gate | low | only if we replace that GEMM; keep as a note, not a task |

Their published session comparison (Strata HIP against stock llama.cpp Vulkan,
+23-36% on Flash-Next Q2_0) attributes a large part of the lead to draft
acceptance, 67.7% against 49.7%. Our served acceptance is 90-100%, so that
comparison is not headroom for us; it is a reminder that both engines' headline
numbers come partly from decoding configuration, not kernels.

## Crucible

The kernel-portable ideas are all closed here:

- EXL3 / low-bit formats: rejected on quality. At matched fidelity (its 5.05
  pack, KL 0.0431) its speed matches plain GGUF; the fast pack that beats it is
  the lossier one (KL 0.0707).
- Prefetch into the 32 MiB cache on a side stream: ported, measured, lost
  outside the VRAM carveout (Qwen3.8 441 -> 350 t/s). [closed]
- 16k-row prompt launches: measured on Dec 20-21; ub 2048 stays. [closed]
- Batch-row invariance gate: landed as `test-llama-archs --verify-invariance`.
- Prefill/decode disaggregation and the paged-KV lookup cache: server-level
  features for multi-machine serving; not applicable to one box.

## How to size a prize (read before picking an item)

The per-op decomposition is trustworthy for *where* time goes and not for *how much* is recoverable.
Interleaved profiles (2026-12-23) show the same labelled MoE call twice in one pass at 7,937 and 3,943 us,
and 2,267 us in isolation; the dense GEMM, by contrast, agrees across instruments (3,686 vs 3,450 us).
Three targets picked from the decomposition all measured null when built: conv fold (-0.8%), dequant cap
(+0.25%), f16 MoE chain (a wash). The selected-key attention port also lost at first, but that port was faulty;
the correct one gained 2-11% (2026-12-24).

Size a candidate with a wall-clock A/B of the change itself, and treat any expected gain under ~5% of a
pass as unproven until that A/B exists. No Qwen4 prefill gap to halo-box
remains (2026-12-24 head-to-head: +1.5% / +3.1% / +4.6% at 4K / 32K / 64K).

## Order of work

1. ~~MoE gate/up pair: switch Qwen4 to the f16 activation chain~~ **landed 2026-12-24** (`57ac27658`): the earlier op-level
   "wash" (q4_K +5%, q5_K -3.5% on a synthetic shape) did not hold at model level: mixed f16 HC stream + f16 MoE
   activations = +4.7% Qwen4 pp4096, perplexity unchanged. Guards: Vulkan readers only, not bf16,
   no LoRA, f32 for CPU-placed experts; Qwen3.6 MoE opt-in (`LLAMA_MOE_F16=1`, neutral). 64K whole prompt: +5.5%.
2. S4 measurement (long-context composition at 32k-131k): done in the 2026-12-24 profiles; the QSA scoring excess was the
   lightning indexer (41 ms at 32K), now a GEMM. Remaining gap at 32K is 1.5%.
3. ~~halo 2 (conv + norm fold, ~5%)~~ **done and neutral**: landed in `b8b9fed11`
   and now measured at model level (-0.8%, `pp4096`); conv is only 2.1% of a
   pass, so 2.1% was the ceiling all along. G2 is the same kernel work; do not
   expect more from it.
4. ~~S2 (hipBLASLt override) on ROCm, then S1 (shared-expert stream)~~ **closed 2026-12-26 (both NO-GO)**:
   S2 beat default hipBLASLt (+4.37%, `1451.1 -> 1514.5 t/s`) on all 11 Qwen4 `pp4096` shapes, but only +0.56%
   over stock rocBLAS (`1506.2 t/s`, kill gate +3%); S1 scheduled 39/39 concurrent MoE/shared-expert regions
   (parity NMSE 2.18e-07) but regressed decode -5.3% at d=0 (`52.08 -> 49.31 t/s`) and -7.2% at d=8192
   (`47.17 -> 43.77 t/s`, kill gate +2%). Both prototypes reverted.
5. ~~halo 3 (QSA selected-key kernel)~~ **done 2026-12-24**: +2.4% at pp4096, +9.9% at 32K, +11.1% at 64K, perplexity
   unchanged. See [docs/QSA_SEL_ATTENTION.md](docs/QSA_SEL_ATTENTION.md).

## Status at close of 2026-12-24

The ubatch instrumentation note below predates the evening release: its open measurement was superseded by the
model-level A/B that found the 4K gap in the f16 intermediates, which now landed. The profiler caveats (a block is
one ubatch, per-process op times unreliable) still stand.

A logger block is one **ubatch** (30 layers, 2048 tokens), not a submission. A `-p 4096 -b 2048` run alternates
ubatch 1 (dense causal attention) with ubatch 2 (indexer + maskless attention). `profile.py` keeps only the last
block, so the 949.2 vs 937.8 ms comparison is **ubatch 2 only**; ubatch 1 was never measured on an idle box, and the
~86 ms wall gap at 4K (4.8%) cannot sit in ubatch 2's 11 ms. Measured and settled today: the lightning indexer GEMM
(-0.2% 4K, +3.2% 32K, +4.5% 64K) and the upstream merges. Open: `~/bench36/ubatch-profile.py` (all blocks, all rows,
grouped by ubatch) on an idle card, then the same for the two-ubatch wall; no kernel port is justified before that.

## Left-field research tracks (2026-12-25 to 2026-12-26)

Six tracks were investigated and closed; one landed in production and five failed their kill criteria:

1. **Expert-overlap pruning of MTP verify batches** (`r1`, Vulkan GPU, Qwen4-35B-A3B): **[closed, NO-GO]**.
   Real routing already overlaps strongly (`U(4) = 20.21` vs 32 unbatched, saving 36.8% of expert reads at prod
   `n-max 3`; `U(9) = 33.56`, saving 53.4%). Verify depth is capped by draft acceptance collapse (0.72 -> 0.41),
   not expert union size.
2. **Workload-calibrated static MoE packing / mixed quant** (`r2`, Vulkan GPU, Qwen4-35B-A3B): **[closed, NO-GO]**.
   Single-corpus routing is skewed (Gini 0.74-0.80 across prose, code, sql_json; 2,091 decode tokens), but hot
   expert sets are domain-specific: combined top-32 share drops to 51.9% (< 55% stop gate), cross-corpus top-32
   Jaccard is 0.053-0.255, and 3-way top-8 Jaccard is 0.000 across all 40 layers.
3. **Adaptive K in Qwen4 QSA selected-key attention** (`r3`, CPU proxy + 8K full-model PPL): **[closed, NO-GO]**.
   Threshold/entropy gating loses 25-45% attention accuracy at matched cells; cumulative mass 0.9 cuts ~11% of
   selected cells (~1% wall ceiling) and degrades 8K PPL more than fixed K=1808 (+0.92% vs +0.49%).
4. **CPU drafter on idle Zen 5 cores beside iGPU verifier** (`r4`, CPU benchmark): **[closed, NO-GO]**.
   Lookup drafters take 0.1-55 us p50 in a ~25 ms decode step (~0.2% ceiling) and already avoid DRAM; usable
   single-CCD L3 budget is ~16 MiB (24 MiB spills 42% to DRAM), with no tiny checkpoint competitive against
   0.65-accept MTP.
5. **CoW / bounded-rollback GDN+QSA slot forking** (`r5`): **[landed 2026-12-25]** (`30ac2cfec..728e66b54`,
   installed as `728e66b54758-slim-20261225-233923`, plus graceful router shutdown save `c8f00838` in dotfiles).
6. **Fork-entropy guided 4B -> 35B dual-model cascade** (`r6`, Vulkan GPU, Qwen3.5-4B Q8_0 vs Qwen4-35B-A3B,
   1,195 teacher-forced positions): **[closed, NO-GO]**. Failed pre-registered gates (`enrichment@10% = 2.49 < 3.0`,
   `captured_regret@10% = 0.235 < 0.50`, base disagreement 29.5%, AUC 0.828). Ablation: `fork` alone is weak
   (AUC 0.640) and simple `1 - p1` beats `fork + entropy` (AUC 0.840 vs 0.828). Combined with stale-KV /
   windowed-oracle prefill cost, closed.
