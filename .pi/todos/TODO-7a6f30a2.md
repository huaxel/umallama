# prefill FA: make the mask block-skip work under GQA, which restores the causal triangle

**Measured.** `FLASH_ATTN_EXT` is 8.0%, 16.0% and 19.2% of a 1024-token chunk at kv 2048, 5120 and
8192 (Qwen4-35B-A3B UD-Q4_K_XL, Vulkan0, `-ub 1024 -fa 1`; chunk GPU 593/651/691 ms). The share grows
with depth because the op is quadratic in KV, which is the kernel's design rather than the model's.

**Defect.** The KV loop is not causal-bounded:

- `vulkan-shaders/flash_attn_base.glsl:208` — `start_j`/`end_j` come from `split_kv`, so with
  `split_k == 1` every workgroup scans `CEIL_DIV(KV, Bc)` blocks whatever its own row position is.
  The triangle is then recovered by multiplying with the mask at full cost.
- The skip that removes those blocks exists: `vulkan-shaders/flash_attn_cm1.comp:249` reads a
  2-bit-per-block descriptor and `continue`s on `MASK_OPT_ALL_NEG_INF` (and on `ALL_ZERO` when no bias
  is staged), so a skipped block costs no K/V load and no math.
- The host disables it for this shape: `ggml-vulkan.cpp:11093` requires
  `(gqa_ratio == 1 || neq1 <= tuning_params.block_rows)`. The comment above it states the reason:
  "With GQA every tile reads the mask opt bits of row block 0, so that block has to hold all query
  rows" — `flash_attn_base.glsl:196-203` sets `i = 0` in the `gqa_ratio > 1` branch, so
  `mo_offset = mo_stride * i` (line 207) never advances. Qwen4 is GQA 8:1 (16 q heads, 2 KV heads),
  so prefill never skips a block.

**Fix sketch.** Derive the descriptor tile from the workgroup's own first query row instead of fixing
`i = 0`: with `GQA_TOK > 1` the token of a row is `row_tok(...)` (see the `fold_m_offset` block at
`flash_attn_cm1.comp:218-224`), so the tile index is that token divided by `Br`. Then relax the guard
to allow `gqa_ratio > 1` with `neq1 > block_rows` and confirm `mask_opt_num_dwords` /
`CEIL_DIV(nem1, Br)` sizing at `ggml-vulkan.cpp:11269` still matches.

**Oracle.** `test-backend-ops -o FLASH_ATTN_EXT` has GQA cases with masks at many shapes, so a wrong
`mo_offset` shows up as a numeric failure rather than as wrong text. Build it with a filter to keep
the run bounded, and only then measure the model.

**Expected.** At kv 8192 with 1024 query rows roughly half the (q-block, kv-block) pairs are fully
masked, so FA's work halves at that depth: ~9% of the chunk, and more at 32K. This is now the largest
identified prefill item; it is also the one that would make deep-context prefill competitive, where a
1024-token chunk at 8K costs 691 ms against 593 ms at 2K.

**Note.** Do not size this with a `-ctk/-ctv f16` ABI: `use_dequant_kv` dequantises to f16 scratch
first, so both arms run identical FA math and a KV-type swap measures nothing.
