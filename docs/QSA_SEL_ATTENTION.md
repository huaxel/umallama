# QSA selected-key attention: what a port has to beat, and what already failed

Status: **the kernel is the real remaining prefill lever; the 2026-12-19 port was a faulty port, not a
refutation.** Corrected later on 2026-12-23 - see "Correction" below. The port did less work than the path
it replaced and was still ~1.8x slower, with broken numerics; a retry must start from its four traps and
from a correctness oracle, not from its code.

## Correction (2026-12-23, late)

The section "The premise that does not hold" argued that halo's gain needs deep pruning that Qwen4's call
does not have. halo-box's own engine contradicts that on the **same model file and depth**:

- interleaved profiles at `pp4096`: attention 112.8 / 113.2 ms ours vs 67.3 / 67.6 ms halo (10 calls), i.e.
  ~11.3 vs ~6.7 ms per call - and attention calls are long, bandwidth-shaped nodes where the profiler
  agrees with op-level timing;
- wall clock: halo's lead grows with context (~9% at 4K, ~12% at 32K, ~13.5% at 64K, provisional), which is
  what an attention-side difference does and nothing else on the roadmap does;
- not a staging difference: halo also dequantizes the whole quantized cache once per prefill call
  (`dequant && !gather`, gather only when the compact rows are fewer than the cells), as we do.

So halo's maskless per-query kernel *is* faster on Qwen4's call. The port lost because it was wrong - its
output magnitudes were 2-3.5x off - and a kernel that computes the wrong thing has no meaningful speed.
What would reopen it is now simply a retry that passes a CPU-reference op test at the model's exact shape
before any timing, built against the traps below.

## The premise argued at the time (refuted above)

halo-box's `flash_attn_sel_cm.comp` (maskless selected-key attention, RDNA3 cooperative-matrix) posts its
gain **against the scalar sparse path at 32K context**, where selection prunes deeply - a handful of keys
per query. Qwen4's real call is different:

- our graph passes `ggml_flash_attn_ext_rows` with `sel_rows` plus a boolean f16 `sel` mask and an 8-token
  (after the `16 / gqa` grouping, 2-token) **union** list;
- that list is a padded union of 4352 entries, of which only ~2049/2050 per token are live, and the rows
  kernel already skips the sentinel entries (`fa_kv_index` returns false for `FA_KV_ROW_INVALID`).

So the pruning ratio that makes their 2.2x is absent: there is roughly a factor of two of work on the
table, not a factor of ten. A port additionally needs per-query lists, which this tree does not have:
`ggml_flash_attn_ext` here carries no `top_k` (src[6]) attachment, so the prep/gather passes and the
per-query plumbing are a few hundred lines, not a tuning knob.

## What the attempt measured (2026-12-19, Qwen4 `dst(256,16,2,1024)`, list 4352 with 2049 live)

| path | per call | PPL (1 chunk, c=4096) |
|---|---:|---:|
| existing rows path (4352 keys) | **10.5 ms** | 1.7197 |
| selected-key kernel (2049 keys) | 18.9 ms | 7.62 |

Half the keys, **3.7x the cost per key**. An earlier run of the same attempt gave 20.3 vs 10.5 ms, against
~5.25 ms if the efficiency had matched. The numerics were wrong as well: a `dst` checksum showed
magnitudes 2-3.5x too small with the second token hit harder than the first, i.e. the online-softmax split
or its normalisation, and it survived correct cell counts - which is why it read like a numerics bug rather
than a plumbing one.

## Four traps it cost, worth not paying twice

1. **A `vk_subbuffer`'s size is the descriptor range.** Binding the row list with `size = list_bytes` made
   every count readback return 0: the kernel scanned nothing and never wrote `dst`, producing a *stable*
   wrong PPL that looks like broken maths.
2. **Push constants carry different units.** halo's carry f16 *element* strides; this tree's `nbk1`/`nbv1`
   are in *bytes*. Passing bytes doubles every stride.
3. **A writeonly SSBO cannot be read back in the same shader.** The pad loop did; `glslangValidator`
   catches it before the build, so validate shaders offline (see `LOCAL.md`).
4. **A host readback right after a dispatch returns the previous call's contents.** `ggml_vk_sync_buffers`
   does not wait. This made the counts look zero twice.

## Disposition

Reverted to `95ae0f14a`; the work-in-progress patch is `~/bench36/qsa-sel-cm-port-WIP.patch` (602 lines,
debug scaffolding included, **not in git history**); the findings were committed as `f89f0ca8d` in
`LOCAL.md`. A cheaper precursor was also tried and reverted: per-token lists via `n_group = 1` in
`qwen4exp.cpp` halved the list (4608 -> 2304) and made attention slower (13.5 -> 19.0 ms, pp4096 2265.7 vs
2332.2 t/s), attributed to losing K/V sharing across the N=1 tile.

The successful change in this area was much smaller: the group size `16 / gqa` (= 2 for Qwen4), committed
as `281e515f0`, took 16K prefill 1685 -> 2011 t/s and 32K 1545 -> 1915 t/s with unchanged perplexity.

## What would reopen it

- The interleaved `um, halo, halo, um` prefill profile (`~/bench36/q4-profile-ab.sh`) showing the attention
  gap is real and large. The 48.4 ms currently on record comes from separate processes, which this
  campaign has shown to be unreliable.
- A selection that prunes far deeper than 2x per token on this model, which would need a different
  block-selection algorithm, not a kernel port.
- Evidence that the union list can be replaced by per-query lists without losing the K/V sharing that the
  `n_group = 1` experiment lost.

Absent one of those, the cost is bytes per gathered cell and the honest target is the gather itself, not
the mask.
