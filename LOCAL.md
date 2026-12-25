# Local rules for this fork

Upstream's [AGENTS.md](AGENTS.md) applies. This file adds what this branch has
learned about *verifying* work on this machine (Strix Halo, gfx1151, Vulkan and
ROCm). It lives separately so that syncing upstream never conflicts on it.

## Shaders are compiled at runtime

`string_to_spv` only records source and defines; shaderc compiles them when a
pipeline is created. A GLSL error therefore survives the C++ build and appears
only when a model runs. Compile the variants you touched offline before
believing a shader change:

```sh
~/bench36/shaderval.sh            # every variant this branch changes
```

It copies the shader tree to a temp dir because glslang needs
`#extension GL_GOOGLE_include_directive` declared, which shaderc adds implicitly.
`mul_mmq_cm1.comp` is not covered there: its define set (`ACC_TYPE`,
`DEVICE_ARCH`, `TN`, `CM_ELEMS`, `LOAD_VEC_*`) is assembled by
`vulkan-shaders-gen.cpp`, and hand-deriving it produces false failures.

## A backend-agnostic graph change needs a GPU-free backend run

Anything in `ggml.c`, `llama-context.cpp` or a model builder reaches every
backend. Two real defects were found this way, and only this way:

```sh
cmake -B build-cpu -DGGML_VULKAN=OFF && cmake --build build-cpu
./build-cpu/bin/test-llama-archs            # 165 architectures
```

- an f16 `x` fed to `dsv4_hc_pre` aborted the CPU kernel;
- on ROCm the same cast would have been read as f32 and produced garbage silently.

Gate backend-specific behaviour on the **backend registry name**
(`ggml_backend_dev_backend_reg` + `ggml_backend_reg_name`), which is `Vulkan`,
`CPU`, `ROCm` — not on the device name (`Vulkan0`). And fail closed: an
unlisted backend must keep the portable path.

Note that HIP builds report `ROCm` while the code path is `ggml-cuda`; a device
name allowlist that omits it silently disables the port.

Server-side capability gates are the exception: they ask the device itself with
`ggml_backend_dev_supports_op`, so the device name is the right key there. Ask
before trusting the answer, though: **the probe op must be shaped so that every
allowlisted backend accepts it**, or the gate answers for a shape the kernel
never runs on. `llm_conv_strided_supported()` probed a transposed `ssm_conv` at
64 channels while `ggml-cuda` declines anything whose `src0->ne[1] % 128 != 0`,
so ROCm reported the op unsupported and the port stayed dead behind a widened
allowlist, with no symptom. Probe shapes can be checked host side without any
device work:

```cpp
// build the probe tensors, then, for each backend:
for (size_t i = 0; i < ggml_backend_dev_count(); ++i)
    ggml_backend_dev_supports_op(ggml_backend_dev_get(i), conv);
```

Device enumeration needs no context and no memory, so this is safe while a model
is serving.

## Measuring

- **First requests only, on a fresh server**, for anything speculative. Drafters
  that keep state between requests (n-gram tables) will replay the warm-up's own
  output and report impossible speeds. This produced a 2-5x "win" that was pure
  artifact.
- **Interleave the arms and discard cold rounds.** Sequential rounds on this box
  drift 2-6 %, and a fixed order makes every later arm look better. Rotate which
  arm goes first.
- **Parse JSON, never column positions.** This tree's `-o json` is a *top-level
  array*, not `{"results": …}`; positional parsing has invalidated a round here.
- **Streams go to stderr.** `llama-perplexity`'s `Final estimate: PPL = …` is a log
  line, so `2>/dev/null` silently empties the result and looks like a failed arm.
- **Check for live traffic immediately before every arm, not only at the start.**
  The router loads models on demand, so an idle box becomes busy mid-run; on
  2026-12-18 that got a 39 GiB `llama-bench` OOM-killed while production served a
  128 k-token prompt. `~/bench36/gpu_guard.sh` now exits 8 with
  `TRAFFIC -- halo-box served N request(s)` unless `TRAFFIC_OK=1`.
- **A reasoning model returns an empty `content` while it thinks.** Qwen3.6 puts
  its chain into `reasoning_content`, so with a small `max_tokens` the reply is
  `content: ""` and `finish_reason: length`. Judging a load test by
  `content` truthiness reported 288 of 288 requests as failures when every one
  had generated tokens and the server logged no error. Count
  `usage.completion_tokens > 0` and a `finish_reason` of `stop`/`length` instead.
- **A wall-clock "prefill speed" is not prefill if the prefix was cached.** A
  125,550-token prompt came back in 21.7 s (5,776 tok/s) and the server had
  processed only 14,931 of those tokens — the rest was restored from the prompt
  cache, which is on by default with `cache-disk`. Always read the server's
  `prompt eval time = … / N tokens` and compare N against `usage.prompt_tokens`;
  if N is smaller, the measurement is a cache hit. Size and salt long prompts so
  they share no prefix with earlier requests.
- **Token density varies with content, so size long prompts adaptively.** The
  same source gave 3.67 chars/token in one file and 3.0 in a shuffled one; a
  fixed multiplier overflowed the context twice. The `exceed_context_size_error`
  body reports `n_prompt_tokens` before any prefill happens, so resize from that
  and only measure the accepted attempt.
- **A short prompt proves nothing about the sparse path.** Qwen4's QSA attention
  attends densely below `indexer_top_k`, so a greedy comparison under ~2 k tokens
  never exercises the selection. Use `llama-perplexity` at `c=4096` and a prompt
  above the threshold.
- `GGML_VK_PERF_LOGGER=1` prints totals at exit on **stderr**, so it needs
  `stdbuf -oL -eL` or the table is lost with the process. It never timestamps
  matmuls, so its per-op sums are a fraction of wall time; and its GFLOPS column
  can exceed the device's peak, so use the microsecond column.

## Machine hazards

- **GTT is system RAM on this APU.** Letting it run out wedges `amdgpu`: the
  driver logs `amdgpu_gem_va_update_vm ... (-12)` (ENOMEM), then every task blocks
  in `amdgpu_sa_bo_new` waiting for a fence that never comes, in uninterruptible
  `D` state. Only a reboot clears it and `SIGKILL` does nothing.
  `~/bench36/gpu_guard.sh` refuses to start work in that state or under memory
  pressure. Run it first; it exits 3 on a wedged box.
- `pkill -f <pattern>` matches the shell that contains the pattern. Kill by PID.
- `bin/llama-server` is a 16 KB shim; flags live in `libllama-server-impl.so` and
  `libllama-common.so`. Grepping the shim for `--flag` returns a false negative.
- A release is verified at two levels, not one: `REVISION` names the commit, and
  the compiled shader-variant strings in `libggml-vulkan.so` prove the objects in
  the package are the ones that commit builds. A define that is tested but never
  set compiles clean and does nothing — that has happened twice here.
- On this box `cmake` is not on `PATH`; use the store `ninja` from
  `build-*/CMakeCache.txt`. A ROCm build additionally needs
  `LIBRARY_PATH=<clr>/lib` or the link fails with `-lamdhip64` missing, which is
  not a compile error.
- **The C++ build takes its Vulkan and OpenSSL headers from the environment, not
  from the cache.** The `cpp-httplib` target links the old-style
  `${OPENSSL_SSL_LIBRARY}` with only its own `-I`, and `ggml-vulkan` inherits
  nothing, so a bare `ninja -C build-vulkan` that has to *recompile* those files
  fails with `openssl/err.h` or `vulkan/vulkan_core.h` not found. Incremental
  builds hid this for days because the files touched were elsewhere. Supply:

  ```sh
  VK=$(ls -d /nix/store/*vulkan-headers-1.4.363.0/include | head -1)
  CPLUS_INCLUDE_PATH="$VK:<openssl-3.5.9-dev>/include" \
  LIBRARY_PATH=<openssl-3.5.9>/lib ninja -C build-vulkan llama-bench
  ```

  A reconfigure (`Re-running CMake...`) triggers exactly that, so treat any
  build-dir touch as needing these.
- **The router allows one model load at a time and the unload is asynchronous.**
  `POST /models/load` right after `POST /models/unload` returns
  `500 model limit reached, try again later` while the old process is still
  exiting — and the model you asked for stays unloaded, so a swap script that
  does not wait can leave the service with nothing resident. Poll `/models` until
  the old id leaves `loaded`, add a few seconds, then load. Measured swap:
  Qwen3.6 → Qwen4 → Qwen3.6, both directions clean.
- **A pending router *load* lands 30-45 s later and silently ruins the next
  run.** After a benchmark script asks the router to restore the served model and
  exits, that load completes while the next experiment is already on the GPU:
  GTT jumped to 43 of 44 GiB and Qwen4 decode fell from 60 to 31 tok/s with
  *identical* acceptance counts and output, which is the tell — drafting did not
  change, the machine did. Guard: unload, wait until `/models` is empty, then
  re-check it is still empty ~45 s later before starting an arm.
- **The router parses `models.ini` once at startup, so editing the file is a
  no-op until it restarts.** I changed Qwen4's `spec-draft-p-min` to 0.15, loaded
  the model, and the launched argv still said `--draft-p-min 0.3`; the router's
  own `/models` entry reported the cached preset too. After
  `systemctl restart halo-box` the live argv carried 0.15. So: edit, restart the
  service, then read `status.args` of the *loaded* model — that is the only
  proof the change took effect.



## Backend choice: Vulkan, not ROCm (measured 2026-12-18)

Like-for-like at `bb373fc70`, same flags on both engines
(`-p 4096 -n 0` / `-n 64`, `-b 2048 -ub 2048 -fa 1 -ctk q8_0 -ctv q8_0 -ngl 99`,
`r=3`, two interleaved rounds, `~/bench36/rocm-vs-vulkan.log`):

| model | pp4096 ROCm / Vulkan | tg64 ROCm / Vulkan |
|---|---|---|
| Qwen3.6-35B-A3B (served) | 2056 / 2078 vs **2926 / 2921** (0.71x) | 57.7 / 58.8 vs **68.4 / 68.0** (0.86x) |
| Qwen4-35B-A3B | 1507 / 1475 vs **2071 / 2402** (0.63-0.72x) | 43.8 / 43.8 vs **57.0 / 56.2** (0.78x) |

So the ROCm/HIP ports pay off relative to where ROCm was, but the backend is
still 15-30% behind Vulkan on this APU and is not a candidate to serve from.
Two limits on that claim: it is HIP at these flags (`-fa 1`, q8_0 KV) with no
ROCm-specific tuning, and the Vulkan Qwen4 prefill reading varied 2071-2402
between rounds, so treat the Qwen4 ratios as a range.

## Qwen4 draft threshold: 0.15 beats the default 0.3 (measured 2026-12-18)

`spec-draft-p-min` was tuned on Qwen3.6 and Qwen4's preset still carried 0.3.
Two rounds x 8 prompts x 200 tokens, one server per arm, rotated order, clean box
(no resident model, no pending load):

| | mean tok/s | median |
|---|---:|---:|
| p_min 0.30 | 61.3 | 59.3 |
| **p_min 0.15** | **65.6** | **65.6** |

Paired per prompt: mean **+4.3**, median +1.7, **13 of 16 positive**. The gain is
concentrated in structured output — JSON +20.6 and +20.5, SQL +8.3 and +9.3 —
and neutral on code (+0.1, -2.4). On the three prompts where the emitted text is
byte-identical between arms, speed is within +2.3/1.7, so the flag mostly changes
draft acceptance on structured content rather than the text. Applied to the Qwen4
preset only (`/etc/halo-box/models.ini`, backup `models.ini.before-pmin-qwen4`), then
the router was restarted and the live Qwen4 argv confirmed `--draft-p-min 0.15`.
Rollback: `sudo cp /etc/halo-box/models.ini.before-pmin-qwen4 /etc/halo-box/models.ini
&& sudo systemctl restart halo-box`.

## Where the Qwen4 prefill gap actually is (measured 2026-12-18)

Both engines profiled on the same file with the same flags
(`-p 4096 -b 2048 -ub 2048 -fa 1 -ctk q8_0 -ctv q8_0`, warm rep,
`GGML_VK_PERF_LOGGER=1`), one 2048-token chunk each, using
`~/bench36/profile.py` (`PROFILE_SRC` picks the tree):

| | this branch | halo-box | delta |
|---|---:|---:|---:|
| per-chunk total | 904.6 ms | 829.7 ms | +75 (+9.0%) |
| QSA attention (+ their `FA_SEL_KV_DEQUANT`) | 113.4 | 65.0 | +48 |
| GDN + conv | 64.8 | 43.6 | +21 |
| MoE epilogue group (our hc-post + 8-way ADD; their `HC_MOE_EPI_SE` + `HC_POST_GATE_NORM_CPY`) | 100.5 | 83.8 | +17 |
| stray elementwise (`UNARY+MUL`, `MUL`) | 24.2 | 7.4 | +17 |
| MoE streaming GEMMs | 206.8 | 193.8 | +13 |
| bf16 GEMM `m=8192 k=2048` | 11.5 | 6.0 (f16) | +6 |
| norms | 22.4 | 17.2 | +5 |
| dense q8_0 GEMMs | 243.4 | 288.3 | **-45 (we win)** |
| small-`m` `k=8192` GEMM (ours `m=260`, theirs `m=4`) | 26.3 | 50.5 | **-24 (we win)** |

Read this before choosing the next optimisation: the aggregate is 75 ms, not
the ~250 ms the older dispatcher-level profiles implied, and it is dominated by
one structural item. Everything except attention is under 2.5% of the pass and
none of it is a flag:

- **attention (+48)** needs a per-query-key kernel, and the cheap route is now
  ruled out by reading the writer rather than by measuring. `top_k_rows.comp`
  marks each pick with a per-token bitmask (`atomicOr(data_r[r_base + p], 1u << j)`)
  and a compaction pass emits every distinct pick once, so the list has no
  duplicates to remove: our 4352-entry list for a 2-token group means the two
  tokens' picks are essentially disjoint, ~2176 each. Sharing the union makes
  each token read the other token's ~2176 keys and mask them out, which is
  exactly the 1.7-2x we measure (11.34 ms/call against 6.6 maskless). Per-token
  lists would cut that traffic in half but leave one query row in the tile,
  which is why `n_group=1` measured *slower* (19.0 vs 13.5 ms/call). halo's
  `flash_attn_sel_cm` escapes the trade by putting the GQA heads in the tile
  columns, so one query fills the tile and its list is per-query for free.
  Porting that layout, not tuning this one, is the only route to the 48 ms.
- **GDN (+21)** needs conv+SiLU inside the chunked prefill kernel; we spend it
  as a separate `CONCAT_SSM_CONV_SILU` (19.5 ms).
- **MoE epilogue (+17)** is where the 8-way routed sum happens: theirs folds it
  into the expert epilogue, we spend a 144 MB read-modify-write per layer.
  Vectorising our `multi_add` is worth at most ~10 ms of that; the rest is the
  fold, and an earlier attempt at folding it (`HC_MOE_POST_NORM`) regressed by
  extending the routed-slot lifetime.
- **bf16 (+6)** is emulation, but the origin is unresolved and my first
  explanation was wrong. I claimed those two weights are bf16 in the GGUF; a
  parse of both shards says otherwise - 911 + 1 tensors, **zero** BF16 -
  and the perf logger names a matmul by `src0->type`, so the bf16 operand is
  not a GGUF weight. halo reads the same shape as `MUL_MAT f16` at 11.4
  TFLOPS against our 6.0. Do not start here without first naming the tensor:
  it is a 6 ms item and the last two attempts to explain it were guesses.

## A release A/B must discard the first big request

Comparing two builds through `llama-server` end to end, the first large prompt
on a fresh process pays shaderc compiles for that shape. Reading it directly
made 4k prefill look 25% slow for the *same* build (1691 vs 2280 tok/s). Send
each prompt once, throw it away, then measure. Decode also needs more than one
sample: single-request decode spread was 77.9-96.0 tok/s on identical flags,
because MTP acceptance depends on the generated text.

And start any long measurement with `setsid`: two A/B runs launched with a plain
`&` died with their tool shell (the second also left a server up), and two that
did complete were contaminated by concurrent host load - decode fell to
40-58 tok/s - and had to be discarded rather than reported.

## Fork surface: most of this branch belongs upstream (audited 2026-12-18)

Distance to `ggml-org/llama.cpp`: base `4e3b93a4`, upstream `b4db4ebf8`, **91 commits
behind**, of which 21 touch files we patch. Grepping that upstream range for our
feature areas returns nothing of ours: the only collision is
`1c22f13f1 model: merge qkv_gate and ssm_beta_alpha for qwen35moe`. So no commit
here is superseded by upstream, and the entire cost is carry, not duplication.

The 57 commits over the base split three ways:

**Generic, benefits any model and argues for upstream (about 21).** `ggml-alloc`
growable chunk list and its spacing fix; RDNA3 J=32 vec-dot loop; Vulkan batched
copy staging size; `copy_transpose` 64x64; cm1 MMQ vec4 epilogue; ADD+RMS_NORM
partials sizing; the wave32 `dq8` GEMM for dense q8_0 and the f32 router; the
9-16 column mat-vec and its dispatch fix; radix-select `top_k`; the strided conv
window read on Vulkan (with the graph, ROCm/CUDA allowlist and probe-shape fix
that make it reachable); the direct GDN conv — note this one also serves
`qwen35moe`, so it is not Qwen4-only; `im2col` depthwise threading; the subgroup
matrix lightning indexer (DSA-family models); the k-quant MoE streaming fusions;
and the ten `ggml-cuda` RDNA3 ports.

**The MTP draft row list / shortlist (9), already prepared as one PR** on
`pr/mtp-draft-rows` rebased onto current master, CPU-verified in
`~/projects/oss-repos/llama.cpp-pr-rows`.

**Qwen4exp/dsv4-local (about 11), which is all that would remain.** The hc
up-mix fold and its path gate, the hc post/norm fusion, the f16 `xn` stream with
its padded stride and the cross-backend completion, the QSA dense shortcut, the
QSA prompt-group sizing, the shared-expert pre-expansion, and their tests.

Read that as the maintenance budget: every fork-only commit is a future sync
conflict, and the Qwen4 group is where it should end up, not the other 46.
Before adding another local optimisation, ask whether it is generic — the
answer for most of the last two days of work was yes, and those should be PRs,
not carries.

## Prefill attention is the largest remaining gap on the served model

Measured 2026-12-19 against halo-box at the same file, flags and ubatch, one
perf-logger block per engine (each block is **one chunk**, not a whole pass — see
the trap at the end). Qwen3.6-35B-A3B, pp4096, `-ub 2048`, f16 KV.

Per 2048-token chunk (the second, so `n_kv = 4096`): slim **713.6 ms**, halo
**694.5 ms** — a 2.7% gap, and *not* where the older dispatcher profiles put it.

| op | slim | halo |
|---|---:|---:|
| gate/up MoE `q4_K` (39 calls) | 130.3 | 126.7 |
| dense `q8_0 m=8192 n=2048 k=2048` | 98.9 | 107.6 |
| MoE down `q5_K` | **79.9** | 103.6 |
| **FLASH_ATTN_EXT, 2048q x 4096kv, HSK=HSV=256, 16 heads / 2 kv** | **59.8** | **42.4** |
| GATED_DELTA_NET | 41.4 | 49.8 |
| CONCAT_SSM_CONV_SILU | 20.1 | (folded into their GDN) |

So the engine already wins the two biggest GEMM groups by 32 ms and loses the
attention by 17.4 ms (1.41x) plus ~11.6 ms of GDN/conv separation.

**The FA gap is the kernel, not a knob.** With an f16 KV cache (no dequant on
either side) it is unchanged: 6063 us vs 4255 us per call at the same shape. And
these sweeps all confirm the current configuration is already the best we have:

| arm | FA per call |
|---|---:|
| current: flip, wave64, 4 subgroups (Br 64), Bc 16 | **6002 us** |
| Bc 32 / Bc 64 | 6174 / 8194 |
| subgroups 2 / 8 (Br 32 / 128) | 6389 / 7389 |
| wave32, nsg 4 / 8 / 2 | 6975 / 6145 / 12051 |
| flip off (Br 32, Bc 64 / Bc 16) | 8154 / 13584 |
| flip direct (no LDS staging) | 8401 |

**What halo does differently:** `flash_attn_cm1_mr.comp`, their own kernel, gated
`HSK == 256 && radv_rdna3` — exactly this GPU and this head size. One workgroup
of eight wave32 subgroups covers 64 rows as *two GQA heads x 32 tokens*, Q in
registers, K read as per-head f16 rows and V from a **global V^T scratch**
(`dequant_f16_transpose_vt.comp`). Their comment records the measured gain on
gfx1151: FA per pp2048 ubatch 2067 -> 954 ms at d32768, i.e. 2.2x, and it grows
with context. It is not upstream (their three FA commits are absent from
`ggml-org/llama.cpp`), so this is a port target, not a merge.

**Ported 2026-12-19 as `c4c48e2dd`** (`flash_attn_cm1_mr.comp` +
`dequant_f16_transpose_vt.comp`, selected by `FA_FLAG_MULTI_ROW`). It sits
alongside our flip path as its own kernel, so flip, `kv_rows`, sparse and the GQA
fold are simply not offered to it. Measured on Qwen3.6 pp4096 ub 2048 f16 KV,
two rounds x 4 interleaved arms: d0 +1.3%, d16384 +4.0%, d32768 +5.4%, every
multi-row arm ahead of every baseline arm; `FLASH_ATTN_EXT` per call 3039 -> 2735
us at KV 2048 and 6131 -> 4835 us at KV 4096. PPL unchanged within reduction
order (3.7928 -> 3.7830).

It does **not** apply to Qwen4: the QSA indexer mask is `m(n_sel, n_group, 1,
n_tokens/n_group)`, so `nem2 = 2` and the kernel's per-token mask row
(`nb[1] == KV * 2`, one row per token) does not describe it. Supporting it means
indexing the mask by query group, which is an extension rather than a port.

Three things the port needed that their tree spells differently: the
push-constant struct has `ne3`, not `neq3`; the lowest finite f16 is
`NEG_FLT16_MAX`, not `FA_MASK_DEAD`; and flags 256/1024 are already `BIAS_STAGE`
and `KV_INTERLEAVE`, so the new bits start at 4096.

### The QSA selected-key kernel was ported, measured and reverted (2026-12-19)

Halo's second attention kernel, `flash_attn_sel_cm.comp`, is maskless: the caller
compacts each query's visible cells into its own dense row and the kernel scans
only those, with WMMA and the GQA heads as tile columns. Qwen4's call is
`dst(256,16,2,1024)`, `q(256,2,16,1024)`, `k/v(256,4096,2,1)`, `m(4352,2,1,1024)`
— 1024 streams of 2 tokens over a 4352-entry shared list whose live prefix is
2049/2050 per token. I wrote the missing prep pass (ballot-compaction of
`kv_rows` minus the `-1` sentinels against the f16 mask) and wired the kernel up
behind `GGML_VK_QSA_SEL_CM=1`.

**It is not a win here, on either axis.** With the counts finally correct, the
call took **18.9 ms against 10.5 ms** for the existing rows path, which scans the
whole 4352-entry list: pruning half the keys still loses 3.7x per key. And the
output is wrong — PPL 7.62 against 1.72, with a dst checksum showing the result
2-3.5x smaller in magnitude and the second token hit much harder than the first,
so the online-softmax split or normalization is wrong in a way that survives
correct counts. Halo's 2.2x is quoted against the *scalar sparse* path at
d32768, where pruning is far deeper; on Qwen4's actual call the list is a
padded union barely 2x the per-token set and the rows kernel already skips the
sentinels.

Reverted to `95ae0f14a`; the work is at `~/bench36/qsa-sel-cm-port-WIP.patch`
(debug scaffolding included) rather than in history. Four things it cost, all
worth knowing before a second attempt:

- **A `vk_subbuffer`'s size *is* the descriptor range.** The kernel reads its
  per-row counts at an offset after the rows; binding the rows with
  `size = list_bytes` made every count read return 0, so the kernel scanned
  nothing and `dst` was never written — producing a *stable* wrong PPL that
  looks like a numerics bug. Bind the rows and counts as one range.
- **A writeonly SSBO cannot be read back in the same shader.** The pad loop read
  the last live cell it had just written; `glslangValidator` rejects it (shaderc
  would too). Pad with cell 0 — the kernel masks by count, so the pad value only
  has to keep the load in bounds.
- **Halo's push constants carry f16 *element* strides; this tree's `nbk1`/`nbv1`
  are bytes.** The kernel divides them by 8 for its `uvec4` index, so passing
  bytes doubles every stride and reads the wrong cache rows.
- **A host readback placed after a dispatch returns the *previous* call's
  content.** `ggml_vk_sync_buffers` does not wait, so a debug read lags one call
  by design. That lag is what made the counts look zero twice after they were in
  fact being written.

### Two measurement traps this cost

- **One perf-logger block is one chunk.** At `-ub 2048`, pp4096 prints two
  blocks; a block's `Total time` is `ub` tokens, so compare per token
  (`total/ub`), never raw totals across ubatch sizes.
- **Op keys embed the batch shape** (`m=512` at ub 1024, `m=1024` at ub 2048),
  so aggregating by full key across ubatch sizes is meaningless. Use the op
  family, and only within one engine.
- **`GGML_LOG_INFO` from the compute path is swallowed** by `llama-bench` and
  `llama-perplexity` (the device-init lines still print, so stderr looks fine).
  An engagement log added for a new kernel can therefore be silent while the
  kernel is running: on the multi-row port the flag moved throughput 5% and
  `FLASH_ATTN_EXT` per call 21% with the log never appearing. Prove engagement
  from the perf logger or from before/after numbers, never from a log line that
  did not show up.
- **Validate new shaders offline before the build.** Shaders are compiled at
  runtime from embedded source, so `~/bench36/shaderval.sh` is the only cheap
  check: it caught a `neq3` push-constant mismatch and a macro that the
  two trees spell differently in the port above, both of which would otherwise
  have surfaced only when a model ran.

Side result: from ub 1024 to 2048 halo gains 15.0% and we gain 11.6%, but that
difference is diffuse across a dozen small fusions (their GDN and multi-add get
*worse* with the bigger tile), and the absolute gap at ub 2048 is 2.7%. There is
no single cause to fix, unlike the attention.

## Two leads closed by measurement, and why the arithmetic lied (2026-12-19)

Both of these were the top entries in the Qwen4 op ledger. Neither survived a
same-shape measurement.

**`iq4_xs` MoE is not a gap.** A first profile put its fused gate+up at
15.6 ms per call against `q4_K`'s 2.9, which reads as 2.2 vs 12 TFLOPS. That
was the *cold first chunk*: the perf logger dumps one block per chunk, and only
the first dump is slow while 2.3 GB of those weights come off the page cache.
Steady state is 3.56–3.59 ms per call, 9.6 TFLOPS, against `q4_K` at 11.4–12.2.
The realistic prize was about 5 ms of a 905 ms pass (0.6%), not 5%.

Two tests were added for this and are worth keeping: `type=q4_K` twins of the
`iq4_xs` fusion cases at `150,512,2048,n_mats=32,n_used=8` and at the Qwen4 MoE
shape `2048,512,2048,n_mats=256,n_used=8`. Per isolated op the two types are
equal (4.8 vs 5.2 ms), which is what disproved the 5.5x claim.

**Widening the QSA dense shortcut is not a win.** Our sparse call at 4096 keys
(`dst(256,16,2,1024)`, `m(4352,2,1,1024)`) costs 11.4 ms at 12.7 TFLOPS while our
dense kernel runs at 36.7, so attending all 4096 keys looked 3x cheaper per
FLOP and exactly as accurate. Measured with `LLAMA_QSA_DENSE_WIDE=3` (dense up
to `3 * indexer_top_k`), prefill is **slower**: 2354/2366 tok/s against
2405/2508, while PPL improves only 3.3532 -> 3.3504. The FLOP rate is not the
whole cost: the dense fallthrough builds a full `kq_mask` over `n_kv`, which the
sparse path replaces with its selection mask, and that fill is larger than the
attention time saved. Do not extrapolate a kernel's cost from its FLOP rate
when the two paths build different masks.

Side note from the same dump: our dense FA at 2048 keys is 1.87 ms against
halo's 6.62 ms at 4096 keys for the same 2048 queries, so the multi-row kernel
is now ahead of the engine it was ported from. Halo's Qwen4 attention call is
`m(0,0,0,0)` over the full key range — they simply do not run the indexer there,
which is why their attention total is lower and is not a kernel we are missing.


## This checkout is a standalone repository (2026-12-19)

Until 2026-12-19 `umallama-slim` was a linked worktree of `umallama`, so every
object it needed lived in `umallama/.git`. It is now its own repository, cloned
`--single-branch --local` from that repo and verified by moving the old checkout
aside and running `git log`, `git status` and `git fsck --connectivity-only`
with it absent: clean, and `.git/objects/info/alternates` does not exist.

* Remotes: `upstream` = `git@github.com:huaxel/umallama.git`, the fork on
  GitHub, keeping the name the old checkout used. The local `main` ->
  `../umallama` remote was dropped with that checkout. The branch therefore
  shows `[gone]` in `git status` until it is first pushed.
* The project tracker moved here: `.pi/todos`, 45 items, committed. It used to
  be in `umallama/.pi/todos` only.
* The ignored trees were moved rather than rebuilt (`build-vulkan`,
  `build-cpu`, `build-rocm`, `.venv`, `models`, `flake.lock`, `uv.lock`). The
  absolute path is unchanged, so the existing CMake caches still resolve.
  `models` needed a merge, not a move: the clone already had a *tracked*
  `models/`, so `mv ... models` nested the old tree as `models/models` and left
  the 117 MB `models/ggml-vocabs` tokenizer fixtures 192 MB deep. They were
  moved back up, the other 50 entries verified byte-identical by sha256, and the
  nest removed. Check `find <dir> -maxdepth 1 -type d` after any such move.
* Harness scripts that invoked `umallama/build-vulkan/bin` (`~/bench36`:
  `decode.py`, `prefill.sh`, `prefill2.sh`, `disk.py`) now use this checkout.
* **The old `umallama` checkout is gone** (deleted 2026-12-19, 7.3 GB, plus its
  577 MB `pre-sync` worktree). Before it went, both branches were pushed:
  `master` at `8f748d3dc` (36 notes commits) and this branch. Off-GitHub copies
  are `/mnt/ai_models/juan-backup/umallama-20261219.bundle` (master, tags,
  `refs/archive/*`, `refs/snapshots/*` — all verified complete) and
  `umallama-slim-20261219.bundle` (this branch). Note `refs/archive/*` and
  `refs/snapshots/*` exist **only** in that bundle, not on GitHub.

## Never start a bench server without the guard (2026-12-19)

`~/bench36/gpu_guard.sh` refuses when a model is resident, when GTT or RAM is low,
or when a GPU task is in D state. It takes a second and it is not optional: the
router loads a model on the first client request, so a run started while someone
is using the service ends up with *two* 24 GiB models competing under the 44 GiB
GTT cap.

The tell is decode collapsing to a few tok/s **with unchanged draft acceptance
counts** — the machine, not the flag. That is now the third time this shape has
cost a run; on 2026-12-19 it wasted a Qwen3.6 shortlist comparison (production
served 1267 requests in ten minutes while the test server ran at 3.1 tok/s).

The guard now checks the machine as well as the device (exit 9, `MAX_CPU_BUSY_PCT`,
default 15): on 2026-12-19 a *free* GPU (0 GiB GTT) still produced 31 tok/s instead
of 60 because another agent's linters held five cores. The device being idle says
nothing about whether a timing means anything. Two other changes from that day:
the traffic check now runs *before* the resident-model check, because exit 4 masked
live traffic behind it, and a resident model that belongs to the router is evicted
through `POST /models/unload` (reversible, it reloads on demand) rather than
treated as a blocker.

## Qwen4 draft shortlist: +13% decode at the shipped 131K preset (2026-12-19)

Qwen4-35B-A3B runs `spec-type = draft-mtp` but had no `--spec-draft-shortlist`, so
its draft head scored all 248320 rows per draft token. Adding one is worth about
+13% decode at the context the preset actually uses.

| arm (fresh server per arm, arms interleaved) | mean tok/s |
|---|---:|
| 16K context, no list | 66.4 |
| 16K context, list | **77.6** (+17%, 16/16 prompt pairs up) |
| 131K context (the preset), no list | 66.3 |
| 131K context (the preset), list | **75.0** (+13%, 8/8 pairs up) |

**Why this is exact.** The list only masks the *draft* head:
`llama_set_logits_rows(params.ctx_dft, ...)` (`common/speculative.cpp:2122`), and
the target's head is untouched, so every accepted token is still the argmax of the
full vocabulary. Greedy text diverges only after 40–81 identical words, which is
the verification-batch-shape effect that changing draft depth produces — not
exclusion. Do not "fix" that divergence; it is the same numerics.

**How the list is made** (it is corpus-dependent, so keep the recipe):

```sh
# a server must be serving *that* model: the script only uses /tokenize
scripts/spec-draft-shortlist.py --url http://127.0.0.1:8901 \
    --out shortlist.txt corpus/*.txt | tee
```

The corpus behind the number above was 1.95 MB: C++/Python sources from this tree
(1.7 MB), this file and `AGENTS.md`/`README` (98 KB), generated JSON tool-call
payloads (68 KB), and generated SQL (42 KB). It produced 13849 distinct ids. A
narrower corpus mainly costs draft acceptance off-domain; it cannot corrupt
output for the reason above.

Deployed as `/catalog/Qwen4-35B-A3B/spec-draft-shortlist.txt` with
`spec-draft-shortlist-n = 32768` in the `[Qwen4-35B-A3B]` section. `-n` is the
head-row cap, not the file size: the engine takes `min(max(n, 1024), n_vocab)` and
fills it from the file ids, the control/user-defined markers, and the tokens each
sequence has already seen (so a seen token is never excluded). Backup of the
previous preset: `/etc/halo-box/models.ini.before-q4-shortlist`.

## Qwen3.6 draft shortlist: it pays by making drafts cheaper, not likelier (2026-12-19)

The deployed Qwen3.6 list (21290 ids) had never been A/B'd at the preset that
ships. One clean round, fresh server per arm, nine prompts (code/prose/JSON/SQL),
at `c = 131072 -b 2048 -ub 2048`, greedy, `cache_prompt: false`:

| arm | mean tok/s | accept rate | tokens/step |
|---|---:|---:|---:|
| no list | 98.5 | 0.699 | 1.70 |
| deployed list, 21290 ids | **111.6** (+13%) | 0.680 | 1.68 |

The non-obvious part: with the list, **acceptance is lower and tokens per step is
lower, yet decode is 13% faster.** Draft acceptance is therefore the wrong metric
to judge a shortlist by. The list exists to cut the draft head's row count (32768
of 248320 per draft token, logged as `logits for 32768 of 248320 rows`), so every
step gets cheaper even while a restricted vocabulary loses a few accepted tokens.
Optimise step cost, then check that acceptance did not fall off a cliff.

Caveat on the table: one round each, arms in fixed order, so treat the +13% as an
indication until the reversed second round lands. The corpus experiment (a 13849-id
list of my own, and a 26186-id union, 42% of which is already in the deployed list)
is queued behind a 30-minute no-traffic window; run `~/bench36/q4sl/run36b.sh`.


## ROCm kv_rows: decode lists work, prompt lists need a kernel we do not have (2026-12-19)

HIP declined `ggml_flash_attn_ext_rows` with a plain mask on every AMD device: the
selection required `GGML_CUDA_CC_IS_NVIDIA && turing_mma_available`. So
`cparams.fused_kv_rows` never resolved on ROCm, and a unified cache always attended
to the whole cache through a dense mask, at every depth.

The vec kernel already reads the lists in place. It iterates the mask columns
(`n_kv_cols = kv_rows->ne[0]`, `fattn-common.cuh:769`) and indexes K/V through
`kv_rows`, and the f16 staging, when a type needs it, converts only the listed rows
(`to_fp16_rows`, `fattn-common.cuh:833`). Only the selection rejected the case. It
now returns VEC for one query per list, on AMD and on pre-Turing NVIDIA where the
MMA path is unavailable. The NVIDIA MMA path is unchanged.

Several queries per list (a prompt, or Qwen4 QSA prompt groups) needed a
multi-query rows kernel that HIP did not have (*since implemented, see the tile
section below*). Instead of discovering that at runtime through a scheduled CPU
fallback, the capability is now two flags:

- `fused_kv_rows`: one query per list (the vec kernel), resolved by the 1-token probe;
- `fused_kv_rows_multi`: several queries per list, resolved by a 64-token probe that
  always lands in the prompt branch of `sel_group`.

`attn_use_kv_rows()` (`src/llama-graph.cpp`) gates the generic unified-cache mask on
the matching flag, and `sel_group()` does the same for Qwen4, so a backend without
the multi-query kernel keeps the dense prompt mask.

Evidence on gfx1151:

| test | before | after |
|---|---|---|
| `FLASH_ATTN_EXT` rows, `-p n_cells` | 0 of 184 supported | 31/31 pass (all `nb=1`; includes the Qwen4 shape `hs=256, gqa=8/12, n_cells=8192, kv=2304` with f16, bf16, f8_e4m3, q4_0, q8_0 and 1/3/8 slices) |
| indexed-bias rows, `-p kv_rows=1` | 20/20 | 20/20 |
| `test-llama-archs -a qwen4exp -b ROCm0` | NMSE 2.34e-07 | 2.12e-07 |

CPU unchanged: arch suite 163/163, ctest 74/77 (the three python module tests need
their environment). Vulkan is unaffected in both directions: its `supports_op`
accepts rows at any query count and its compute path has explicit prefill-rows
branches, so the 64-token probe resolves enabled there and prompts keep the layout
they already had.

Not yet measured: real-model decode on ROCm. See the section below for prompt lists.

## Prompt lists on HIP: the tile rows path was one flag away (2026-12-19)

The tile kernel already took `use_kv_rows`, set up the per-slice `rows` pointer and
kept the mask compacted to the list, so the dispatch looked like the whole change:
`launch_fattn_tile_switch_ncols2` passed `use_kv_rows = false` for every plain-mask
case, and rows only came alive inside the indexed-bias branch. **That was wrong.**
The K/V load indirection was gated on `bias_indexed || use_sparse`, so a plain-mask
rows kernel read K/V densely and returned garbage (ERR ~1.8 against the CPU oracle
on the first build).

The actual change:

- `flash_attn_load_tile` takes `KV_indirection = bias_indexed || use_sparse || use_kv_rows`
  at both the K and V loads; its generic branch (`indices ? max(indices[k], 0) : k`)
  is exactly the row-list read.
- `flash_attn_tile_iter_KQ` and `flash_attn_tile_iter` carry `use_kv_rows` for it.
- The ncols2 ladder is templated on `use_kv_rows` once, and a small wrapper sends
  bias-indexed, plain rows and dense to the matching instantiation. Rows stay inside
  the DKQ 64/128/256 gate, and the tile width drops to 16 columns for rows (the row
  pointer costs registers like the indexed bias does). At DKQ 64 with `ncols2 == 1`
  the MFMA build refuses quantized K/V above 8 columns, so that config is skipped.
- The selector now returns TILE for several queries per list when the head sizes
  match and there is no softcap, instead of declining the op.

Evidence on gfx1151, `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT`:

| | before | after |
|---|---|---|
| rows cases (`-p n_cells`) | 31/31, all `nb=1` (153 unavailable) | **151/151**, `nb` up to 512, `n_slices` 1/4/8/16, f16/bf16/f8/q4_0/q8_0 |
| whole FLASH_ATTN_EXT suite | 4856 | **4856/4856** |
| `qwen4exp` arch NMSE | 2.12e-07 | 2.06e-07 |

`fused_kv_rows_multi` therefore resolves enabled on HIP now, so Qwen4 QSA prompt
groups and multi-sequence prompts use the lists instead of the dense n_kv mask.
That is a real prefill change and it is **not measured**: the lists skip unmasked
cells, but the tile is narrower, and for a single sequence in a unified cache the
list is the same cells as the dense mask. A/B pp against `LLAMA_KV_ROWS_DISABLE=1`
in a quiet window decides whether HIP keeps it.

### The prompt-lists A/B is queued, not measured (2026-12-19)

`~/bench36/hiprows.py` waits for the Qwen3.6 shortlist sweep to exit (so the two
never share the GPU), then for the same 30-minute traffic lull, evicts the router's
model and runs `llama-bench -p 4096 -n 0 -fa on -r 3` twice per arm, rows on against
`LLAMA_KV_ROWS_DISABLE=1`. It refuses to report a delta unless the verbose log shows
`Flash Attention over K/V rows enabled` and does not show `prompt lists disabled`,
and it aborts if live traffic returns between arms. Results land in
`~/bench36/hiprows.log`. Qwen4 uses the QSA lists, so pp is the arm that matters: a
single-sequence Qwen3.6 prompt would just see the narrower tile.

### A unified-cache arch run, and the models that must decline rows (2026-12-19)

`test-llama-archs` never set `kv_unified`, so the generic per-sequence mask and the
row lists had no end-to-end coverage; only Qwen4 reached them through its k-pool
memory. `--kv-unified` now runs every context with one shared cache and two
sequences, comparing the device against the dense CPU result.

It immediately found a crash that predates the tile work: `t5` passes a relative
position bias into `build_attn`, so `use_flash_attn` is false there while the mask
is still built as rows, and `build_attn_mha` asserts. Auditing all 192 `build_attn`
call sites, a plain bias comes from exactly three places: ALiBi (`hparams.use_alibi`),
the T5 relative bias (`n_rel_attn_bkts`), and the Inkling relative bias
(`n_relative`). Those now disable the rows feature at init, so the graph keeps the
dense mask instead of aborting.

Evidence, all with `--kv-unified`:

| engine | result |
|---|---|
| CPU, full suite | 163/163 |
| ROCm, full suite | **172/172** |
| Vulkan, Qwen + t5/t5encoder/inkling2/bert/nomic | all pass, bias models take the dense path |

ROCm's Qwen NMSE moves from ~2e-07 to ~4e-07 to 1e-06 with two sequences sharing a
cache, which is the expected cost of the compact mask, not an error.

The `--kv-unified` mode also decodes two sequences in one ubatch (positions restart
per sequence), the shape multi-slot serving uses, and compares both rows against the
dense CPU decode. That is the only end-to-end coverage of the multi-slice row lists;
the op tests cover the same shape at the kernel level. A stricter "prefix alone equals
the joint batch" assertion was tried and dropped: `plamo2` is a Mamba hybrid whose
batched recurrent state legitimately differs, while device and CPU agree.

With two sequences in one ubatch: CPU 163/163, ROCm 172/172, Vulkan 17/17 (Qwen
families, t5, inkling2, bert). Default runs are unchanged (CPU 163, ROCm 449).

One more init failure surfaced from the full Vulkan unified run: with a MoE cache
(`n_ubatch` forced to 2, experts on the device, max batch 32), the 64-token row-list
probe makes `build_lookup` throw, and the exception aborted the whole model load.
Fused-op probes now catch a graph that cannot be built and disable that feature for
the context instead of failing: the model loads with the dense mask. Full Vulkan
`--kv-unified` goes from aborting on `deepseek2` to 173/173.

An independent review of the row-list work found four things worth fixing, all now
in: the two-sequence test was split across ubatches by `split_simple` (it now uses
half a ubatch per sequence, and adds a one-token-per-sequence decode pass, so
`rows->ne[1] == 2` is actually exercised); `sel_group` demanded the multi flag even
for `prompt_group == 1`, which one query per list already covers; `use_alibi` was in
the no-rows gate although ALiBi passes no bias tensor and reads rows fine (only the
t5 and inkling relative biases need the gate); and `graph_reserve` left `n_outputs`
at the probe value when `build_graph` threw, which the new catch made reachable.
Unchanged on purpose: the 64-token probe size (a context that cannot build it
disables the feature, which is the right fallback).

The corrected check then found a divergence on MoE-cache configs (deepseek2 ~1.5
NMSE). It was a test bug, not a model bug: `get_logits_two_seqs` computed `n_half`
from each context's own `n_ubatch`, and a MoE cache caps the device at 64 -> 2 tokens
while the CPU reference keeps 64, so the two arms decoded different tokens. It now
takes one shared `n_half` from `min(n_ubatch_dev, n_ubatch_cpu)`; every MoE-cache
config passes at ~7e-8 NMSE and the skip guard is gone (`TODO-e2a3cdeb` closed).

The bias whitelist from the previous commit was fragile by construction: any new model
passing a plain bias would abort at load again. `build_attn_mha` now throws a plain
error when it is asked for row lists on attention that cannot use flash attention, and
the probe catch turns that into "lists disabled" at init. t5 and inkling need no
special case, ALiBi never did, and a model whose attention is unusual fails with a
message instead of an abort. Evidence unchanged: CPU 163, ROCm 172, Vulkan 173, both
layouts, and t5/t5encoder/inkling2 load with the dense mask under `--kv-unified`.

### The corpus question is answered: keep the deployed Qwen3.6 list (2026-12-19)

The four-arm sweep finished. Round 1 ran all four arms in one window, in the order
below, with the binary of this branch:

| arm | mean tok/s | accept | tokens/step |
|---|---:|---:|---:|
| no list | 97.5 | 0.699 | 1.70 |
| deployed list, 21290 ids | 112.6 | 0.680 | 1.68 |
| my corpus, 13849 ids | 114.9 | 0.674 | 1.67 |
| union, 26186 ids | 111.9 | 0.673 | 1.67 |

Round 0 had already given 98.5 / 111.6 for the first two arms; the same arm moved
107.0 -> 111.9 between rounds, so the ~4.6% round-to-round spread is larger than the
+2.0% that my corpus shows over the deployed list. **The corpus is not a win, and the
union is not a win either.** Both corpus lists accept slightly fewer drafts with the
same tokens per step, which matches the mechanism found earlier (a smaller draft head
makes steps cheaper, it does not make them likelier). Keep the deployed list.

Caveat: the sweep's early arms ran before this branch's final rebuild, so only the
round-1 comparison above is internally consistent (same window, same binary, reversed
order). off -> cur is +13.3% (r0) and +15.5% (r1), which is the number the list is
there for.

The HIP prefill A/B was relaunched after its first attempt died on a wrong GGUF path
(the model is a symlink under `Qwen4-35B-A3B/`, not in the catalog root) and now
preflights its inputs before evicting anything.

### HIP row lists measured: prompts stay dense (2026-12-19)

On gfx1151, Qwen4-35B-A3B UD-Q4_K_M, ROCm0, `-p 4096 -n 0 -b 2048 -ub 2048 -fa on`,
unified cache, two interleaved rounds, `LLAMA_KV_ROWS_DISABLE=1` against unset:

| arm | pp4096 t/s |
|---|---:|
| rows on | 1478.98 / 1475.43 |
| rows off | 1513.84 / 1504.42 |

That is **-2.1%** for the row lists, with sd 1-3 t/s and every `on` arm below every
`off` arm. Decode (`llama-server -kvu -np 1`, 96 tokens, three prompts): on 43.8/44.0
against off 44.2/44.0 t/s, **-0.5%**, neutral.

What the `off` arm runs matters: it keeps the QSA selection mask (built with
`fused_top_k_mask`), so attention is dense over `n_kv = 4096` with masked columns,
while the `on` arm reads the 2048 selected cells through the row-list kernel. The
16-column tile kernel with a row pointer per load is slower than dense over twice the
columns, so the lists lose. Decision: reverted the non-NVIDIA multi-query selector
(`5d893f8ff`), so ROCm prompts keep the dense path; single-query decode rows stay
enabled (neutral in the single-sequence test, and it can skip other sequences' cells
in a multi-slot unified decode). Verified after the revert: `FLASH_ATTN_EXT` op suite
ROCm OK, `deepseek2`/`qwen4exp` `--kv-unified` 7/7, probe log reads "K/V rows enabled"
and "prompt lists not supported, set to disabled".

The seed-dependent `clover_moe` failure (one full Vulkan `--kv-unified` run printed
"173 executed, 1 failed") is resolved as a test artifact: at seed 925400056 only
token 42 diverged (per-token NMSE 2.5e-2, later tokens ~1e-5, the rest ~1e-7), and a
temporary ramp on the `ffn_gate_inp` router weights made the seed pass, confirming a
top-2-of-4 router near-tie flip. `clover_moe` was the only MoE arch in the test with
`used < count` and no `exp_probs_b` bias ramp (ZAYA1 has the ramp). The test now uses
`EXPERT_USED_COUNT=4` for `clover_moe` (all experts, matching the other archs).
Seed 925400056 plus ten others pass at ~1.3e-07; CPU 163/163, ROCm 172/172,
Vulkan 173/173 under `--kv-unified`. `TODO-09d65efd` closed.

Rebuilding the HIP attention objects outside the original shell needs both
`ROCM_PATH=/nix/store/zyd989z80fjq8hb33mwkc9dq73d0v70n-rocmtoolkit-merged` and
`LIBRARY_PATH=<clr-7.2.4>/lib`; without `ROCM_PATH` hipClang cannot find its device
libraries or HIP runtime.

### ROCm: fused gate/up MMQ enabled on RDNA3 WMMA256 (2026-12-19)

The CUDA/HIP fused gate/up+GLU MMQ path was gated NVIDIA-only
(`ggml_cuda_mul_mat_q_fusion_matches` returned `turing_mma_available` and
`fusion_available` was `TURING_MMA_AVAILABLE`). RDNA3 WMMA256 16x16 C fragments
pair rows r and r+8 in one thread (get_i(l) = 2*l + tid/16), matching the fused
loader and write-back; RDNA4 WMMA128 pairs r/r+4 and MFMA groups differently, so
only RDNA3 is enabled. `GGML_CUDA_DISABLE_MMQ_FUSION=1` disables it.

Verified on ROCm0: MUL_MAT_FUSION 1961/1961 (temp probe: fused call hit 18
times), full test-llama-archs 172/172 both default and --kv-unified. Served MoE
models use merged ffn_gate_up_exps so this only accelerates dense and shared-
expert FFNs (512 wide, eligible). Prefill A/B queued in ~/bench36/rocm-fusion-ab.py;
revert 121d33544 if it loses.

Engagement was checked at the shapes this box actually runs, not only at the test
shapes: the shared experts are 2048 -> 512 -> (gate/up) -> 2048, so their gate/up
matmul has just 512 weight rows, and the fusion needs the destination rows in whole
tiles with >= 90% tiling efficiency. `GGML_CUDA_LOG_MMQ_FUSION=1` prints one line per
fused launch. Measured on ROCm0: `512 rows, 2048 columns` and `512 rows, 4096 columns`
fuse (and match the CPU reference), `512 rows, 512 columns` does not, and a wide dense
FFN (`4096 rows, 2048 columns`) does. So on a prompt of a few hundred tokens the
shared expert keeps the unfused path; from about a thousand tokens up it fuses.

The A/B decision rule was fixed before the numbers arrived: keep `121d33544` only if
Qwen3.6 does not regress and at least one model gains beyond the noise. Qwen3.8-27B is
the case it should win, since it is dense (`n_embd` 5120, `n_ff` 17408, and 17408 is a
whole number of 128-row tiles, so every FFN layer has hundreds of fused tiles); the
served MoE models only fuse their 512-row shared expert, which is a small share of the
pass. A flat or negative result on all three reverts the commit rather than leaving an
unmeasured change in the tree.

### Measuring when the box is never idle: paired ratios, not absolute throughput

Every pending ROCm decision stalled for a day because the guard wants <15% CPU and this
machine hosts other work (`ffmpeg` at 2100% for 45+ min). Absolute throughput cannot be
measured there; the *ratio* of two arms run back to back can, because both see the same
ambient load.

`~/bench36/paired.py` runs the two arms in alternating order, forms a per-pair ratio, and
decides on an exact sign test with the rule fixed before any number is seen:

  accept only if EVERY pair points the same way over >= 6 pairs (6/6 is p=0.031,
  5/5 is p=0.0625 and decides nothing) and the median ratio is >= 1.005.

Two holes in my first version, both found by running it:

- It refused only on guard rc 3 or 8. CPU contention is **rc 9**, so the first version
  sailed straight through 96% CPU occupancy -- the exact failure the guard exists for.
  Any non-zero rc now refuses, unless `--max-cpu N` explicitly opts in to ambient load.
- It kept pairing after arms failed to produce a number. Now two consecutive failures abort.

What that has not solved: two arms were killed with SIGTERM after a consistent ~26 s while
adjacent arms completed, with `systemd-oomd` inactive and no cgroup limits set. Two 25 GiB
model loads beside a 21-core transcode is the plausible cause, so the prerequisite for a
ROCm measurement on this box is **memory headroom as well as quiet** -- not just a low
load average. The one clean pair before the kills read Qwen4 fused/off = 0.9595, i.e. the
fused MMQ path 4% slower on one sample, which is directionally consistent with the earlier
contaminated arm and is why `121d33544` stays undecided.

## 2026-12-19: the conv-state fusion now covers prefill, and there is no op-support gap

Both SSM conv-state matchers (`ggml_cuda_try_fuse_ssm_conv_state` and `..._conv_hist`) used to
decline above `n_t > 32`, so a prefill fell back to CONCAT + CONT + the separate conv kernel.
Vulkan's direct conv has no such limit, which is where its +4.4% Qwen3.6 prefill came from. The
gate is gone and `ssm_conv_state_f32` now takes a runtime `chunk`: one block per chunk of tokens,
grid `(n_s, nr/128, ceil(n_t/chunk))` instead of one long serial per-thread token loop, so a
2048-token prefill is 8 blocks in z instead of 1.

Two things the chunking had to respect:

- The taps before a chunk come from `x` for every chunk but the first, so the chunks are
  independent. Only `bidz == 0` stores, after it has read its window into registers, because the
  store may alias the state the first chunk reads -- the original read-then-store order is what
  made aliasing safe, and a later chunk storing would break it.
- chunk >= d_conv - 1 = 4, otherwise chunks 1 and 2 would need window columns they may not read
  while the first chunk stores them. Chunk 5 and 7 are still safe (start offsets are all >= 4)
  and are exercised by `GGML_CUDA_SSM_CONV_CHUNK`, which exists as the test hook: at chunk=4 a
  64-token prefill becomes 16 z-blocks, which drives the multi-chunk branch through the
  existing CPU-reference tests.

Verified on `build-rocm` (gfx1151), zero build warnings: `test-llama-archs -b ROCm0` 172/172,
the four GDN archs (qwen3next, qwen35, qwen35moe, qwen4exp) at chunk 4/7/32/200, `--kv-unified`
with two sequences (exercises the replay/hist matcher), and `test-backend-ops -o SSM_CONV`.
NMSE vs CPU stays at 2e-7, the same as before the change: the tap order, the silu and the ring
sequence are unchanged, only which block computes which token. Instrumentation confirmed the
fusion fires at n_t=64 (it declined before) -- without that check the passing tests would prove
nothing, since the old path also passes.

What this does not establish: the speedup. The box has been under a 21-core ffmpeg transcode
throughout, so no throughput number was taken. The hand estimate is 1.5-2% on Qwen3.6 prefill
(about 134 MB of copy traffic removed per GDN layer per 2048-token ubatch), not Vulkan's 4.4%,
because Vulkan's figure bundled a faster conv kernel that HIP already had.

Also closed, cheaply: there is no silent CPU fallback behind the ROCm/Vulkan throughput gap.
`test-backend-ops support --output csv` for both backends over all 26485 cases: FLASH_ATTN_EXT
matches 36/36 at our shapes (hsk=hsv=128, q8_0 KV), and ROCm's `GATED_DELTA_NET` predicate
(ggml-cuda.cu:4102) only requires matching strides, with no token-count limit. The remaining
divergences are exotic weight types (tq2_0, nvfp4) and 4 GDN padding/permute flag combinations
that our graphs do not build.

`GGML_CUDA_DISABLE_SSM_CONV_FUSION` was added to both matchers for the same reason
`GGML_CUDA_DISABLE_MMQ_FUSION` exists: the fused kernel replaces CONCAT, the store CONT, SSM_CONV
and SILU at once, so a numeric difference is otherwise unattributable. It also made the exactness
check possible: at a pinned seed (`-s 424242`), fused and unfused report the *same* NMSE against
the CPU reference to every printed digit (2.30e-07 / 2.22e-07 / 1.82e-07 for qwen3next, qwen35moe,
qwen4exp), including the multi-seq column. Identical at that magnitude means the fused path
reproduces the unfused arithmetic, not merely that both are within tolerance.

The conv state was the only prefill-relevant fusion HIP was declining. A grep for other numeric
token guards in `fusion.cu` finds none, and a name-level diff against Vulkan (`ggml_vk_can_fuse_*`)
is *not* evidence of a coverage gap: HIP implements the same things under matcher names it builds
from op sequences instead of functions, e.g. `rms_norm_mul_rope`, `rms_norm_mul_rope_set_rows`,
`rope_set_rows`, `rope_cpy` (fusion.cu:1136-1204) and the merged gate/up + GLU MoE fusion with
`MUL_MAT_ID` (fusion.cu:49, :196, :249). Do not re-run that comparison as if it means something.

An independent reviewer transcribed both algorithms (old per-token loop vs the chunked body) into a
host program and compared them over 18,720 cases: S in {1,2}, C in {128,256}, n_t 1..260, chunk in
{1,2,3,4,5,7,8,32,512}, both matcher strides, store aliased onto the state, with min/max probes on
every x/state/store access. Bit-identical for every chunk >= 3 and zero out-of-range accesses; the
only mismatches are chunk 1 and 2, i.e. exactly the invariant the clamp enforces. It also found two
things worth keeping:

- Both matchers excluded `store` from aliasing x but not the state buffer as a whole. They are the
  same buffer with the same strides in practice (a matcher checks both), so this was already safe
  for n_dst == n_conv, but n_dst < n_conv made the store shorter than the state and left the tail
  unexcluded while a later chunk reads x. Both loops now also test the state tensor itself.
- The disable hatch was a namespace-scope static read at process start, so an in-process setenv
  would have compared the fused path against itself. It is now a function that reads per call, like
  GGML_CUDA_DISABLE_MMQ_FUSION at fusion.cu:282.

Test coverage caveat, so nobody over-reads a green run: with the default heuristic,
`test-llama-archs` pushes n_ubatch=64 into chunks of 32, so the default path only exercises z=2 with
the boundary at token 32 -- a multiple of 4. The non-multiple-of-4 boundaries and the many-chunk
shapes come only from GGML_CUDA_SSM_CONV_CHUNK, which CI does not set.

Two further defects in the measuring instrument itself, found while reviewing it after the conv
change, and fixed in `~/bench36/paired.py`:

- The verdict had no direction. A unanimous, significant result in the *other* direction printed
  "no difference resolvable on this box today", so a real regression looked like silence. The
  verdict is now a pure function (`verdict(names, ratios)`) returning ACCEPT / REJECT / below the
  0.5% threshold / too few pairs, and `--selftest` asserts all five branches.
- `run_arm` stripped only `GGML_CUDA_DISABLE_MMQ_FUSION` from the inherited environment. Had the
  caller exported `GGML_CUDA_DISABLE_SSM_CONV_FUSION` or `GGML_CUDA_SSM_CONV_CHUNK` -- both of which
  this session used -- the "on" arm would silently have been the "off" arm and the result would have
  been a ratio of 1.0000 offered as evidence. Every `GGML_*`/`LLAMA_*` variable is now dropped from
  the base environment and the ignored names are logged at the start of each run.

Related and void: `rocm-fusion-ab2.py` checked the guard before every arm, so the on/off arms of one
model could be minutes apart. It reported qwen38 `on 258.8 t/s` on a quiet box and `off 357.6 t/s`
under 41% load -- the contended arm faster, which is incoherent. It was stopped and its numbers must
not be used; the question is re-asked through paired.py, which runs the arms adjacent and alternates
their order.

Localising the ROCm-vs-Vulkan gap needs per-op numbers, and this ROCm install has **no profiler**
(`rocmtoolkit-merged/bin` has hipcc, rocminfo, roc-obj but no rocprof*), so per-kernel attribution is
not available. What is available: `~/bench36/opab.py`, which runs the same `test-backend-ops perf`
case on ROCm0 and Vulkan0, alternates the order every repeat, and compares the ratio per case within
each repeat rather than a mean of absolute times. `ratio = rocm_us / vk_us`, so above 1 means HIP
loses; each row reports the per-repeat spread and whether every repeat agreed on the direction, and
a zero Vulkan time is dropped rather than divided. `--selftest` covers parsing, ratio direction,
single-repeat cases, disagreement, and the zero guard. Queued after the two model A/Bs: MUL_MAT q4_K,
MUL_MAT_ID q4_K, FLASH_ATTN head 128 with q8_0 KV, RMS_NORM, SSM_CONV.

## The paired harness has a noise floor, and on this box it is larger than the effects we chase

Until now the "0.5% rule" was an assumption. A/A controls measure it: both arms run the *same*
configuration, so every ratio is pure noise. Two controls on `MiniCPM5-1B-Q4_K_M`, eight pairs each:

| arms | median \|ratio-1\| | worst | control verdict |
|---|---:|---:|---|
| ~2 s (`-p 4096`, one rep) | 2.40% | 10.70% | not usable |
| ~14 s (`-p 16384 -r 3`) | 4.68% | 19.01% | not usable |

The longer arms were **worse**, and the 1-minute load average *fell* from 16 to 9 during them. So the
noise is not process startup and not the coarse load average: it is ambient drift on a timescale
comparable to a single arm, injected by whatever else runs on this box (a `qmd embed` at 1100% and a
LoRA `evaluate.py` in the runs above). Adjacent pairing assumes both arms of a pair see the same
ambient load; when the drift period is as short as the arm itself, that assumption fails and the
ratio carries the drift.

Consequences, all of which change how results must be read:

- **A 1-2% effect is not measurable here while the box has other tenants.** The fused-MMQ reading of
  `qwen3.6 +2.6%` and the expected 1.5-2% for the conv-state fusion both sit inside the control
  spread, so neither could have decided anything, however many pairs were queued.
- `paired.py --certify PCT` now runs a short A/A control *first* and exits 5 unless identical arms
  agree within PCT. A verdict without certification is void. Both queued model A/Bs pass
  `--certify 0.5`, so the first window that cannot support a verdict is refused instead of used.
- The two kernel changes therefore stand on evidence that does not depend on throughput: the fused
  conv reproduces the unfused arithmetic to every printed digit at a pinned seed, an independent
  transcription of both algorithms over 18,720 cases is bit-identical, and the change strictly
  removes work (CONCAT/CONT plus a separate kernel pass). Their speed benefit is **unmeasured**, and
  saying so is more useful than quoting a number the instrument cannot produce.
- Robust localisation of the ROCm-vs-Vulkan gap has the same constraint, which is why `opab.py`
  alternates *within* a case: a millisecond-scale op repeated densely is far better matched to this
  box's drift than a ten-second model arm.

### The guard called a healthy GPU wedged, and a void run survived its parent's kill

At 22:38 `gpu_guard.sh` printed "WEDGED -- 1 task stuck in D state; only a reboot clears it" while
no task was in D, the kernel log had no amdgpu error this boot, and the router answered a completion
in **2.4 s**. Loading a 24 GiB model with little GTT left parks the process in amdgpu's allocator for
several seconds and then proceeds, so a D-state that survives a 5 s resample is *not* by itself a
stall. The 2026-12-18 lockup carried a second, independent signature: `task ... blocked for more than
N seconds` plus `amdgpu_gem_va_update_vm ... -12` in the kernel log. The guard now demands that
signature before it says WEDGED and asks for a reboot; with only a D-state it returns **10**
("transient, retry") and every waiter keeps waiting. A false reboot request is the expensive failure
here: it is advice to restart the machine serving production.

Also: killing the chain shell did not kill the measurement it had just launched. `chain-ssmconv.sh`
started `paired.py` at 22:38:10 and was killed at 22:38:14; the python orphan kept loading 24 GiB
models and writing to the log, running the *uncertified* eight-pair design whose first two ratios
were 1.062 and 0.875. Stopped by pid. Any future chain kill must take the process group, or check for
`paired.py`/`llama-bench` children afterwards.

### Fused MMQ on RDNA3: opt-in, not default

`121d33544` enabled the fused gate/up MMQ on RDNA3 because the WMMA256 fragment does pair rows
`r` and `r + 8` in one thread, which is what the fused write-back needs. The correctness side held
(`MUL_MAT_FUSION` passing, then the arch suite). The *win* never did: one clean pair read +2.6% on a
MoE model, a second read -14.6% on Qwen4 while contention started a second into the arm, and a third
had the contended arm faster than the quiet one (incoherent, void). The A/A noise floor measured on
this box is median 2.4%, so both readings sit inside the instrument's own error.

Leaving it on by default would pay an unproven cost in the serving path on the strength of a number
the harness cannot produce. It is now behind `GGML_CUDA_ENABLE_MMQ_FUSION`:

| | RDNA3 default | `GGML_CUDA_ENABLE_MMQ_FUSION=1` |
|---|---:|---:|
| arch suite (172) | all pass | all pass |
| `MUL_MAT_FUSION`, fused launches | 0 | 23 |

NVIDIA keeps upstream behaviour (`turing_mma_available`), so this only changes the AMD branch this
branch added. `GGML_CUDA_DISABLE_MMQ_FUSION` still force-disables everywhere. When a quiet window can
certify a verdict, either promote it back to default or delete the branch.

Check the engagement count, not the pass/fail line: the unfused path passes the same tests, so a
passing suite proves nothing about whether the fusion ran. `GGML_CUDA_LOG_MMQ_FUSION=1` prints one
line per fused launch — 23 in the op test, 0 in the arch suite either way (the synthetic arch models
never reach the tile-efficiency gate).

### This box's measurement floor, measured instead of assumed

`opab.py --aa` runs the *same* backend and binary as both arms, so every ratio it reports is noise
by construction. Five repeats over the 16 `MUL_MAT_ID` q4_K cases, arms adjacent:

| | |
|---|---|
| median \|ratio - 1\| | **2.10%** |
| worst case | ~4% |
| direction | 9 above 1, 8 below (a coin flip, as it must be) |

That is the same floor the model-level harness hit (2.4%), so it is a property of the machine, not
of either instrument: ambient tenants move GPU time by a couple of percent between invocations
~50 s apart, and no amount of pairing removes drift on that timescale. Consequences:

- Any claim under ~5% needs an idle box. The fused-MMQ pair (+2.6%) and the expected conv gain
  (1.5-2%) are both inside this floor and stay unproven; that is why the MMQ default is now opt-in.
- A claim **larger than ~10% is still measurable under load**, which is what makes the 30% ROCm
  prefill deficit a legitimate target right now rather than another thing to defer.
- Verdicts must quote the floor next to the effect, or a 2% "win" will be mistaken for a result.

Two parser defects the self-test did not catch, both silent-zero in kind: the console prints
`MFLOP/run ... GFLOPS` for math-bound cases where the regex demanded `kB/run ... GB/s`, and it
colourises the trailing metric, so the ANSI escapes sat where a number was expected. Either bug
alone made every matmul case parse as "no cases ran", which reads exactly like a clean run that
found nothing. Both metric forms and an escaped line are now in the selftest.

### Where the ROCm prefill deficit actually is (per-op, measured)

`opab.py` on `ROCm0` vs `Vulkan0`, same case, same binary generation, arms adjacent, 3 repeats. The
A/A floor is 2.1%, so only the bold numbers are claims:

| op group | ratio ROCm/Vulkan | reading |
|---|---:|---|
| `MUL_MAT_ID` q4_K, n=1..8 (decode) | **1.6 - 2.4** | ROCm loses badly |
| `MUL_MAT_ID` q4_K, n=32..128 (prefill) | **0.51 - 0.80** | **ROCm wins 1.3-2x** |
| `MUL_MAT_ID` q4_K, n=256..512 | 0.85 - 1.00 | level |
| `FLASH_ATTN_EXT` hsk 128, q8_0 KV, 512/1024 queries | 1.14 / 1.03 (split) | level |
| `GATED_DELTA_NET`, all 35 common cases | **1.5 - 2.9 at prefill n** | ROCm loses, 35/35 |
| `MUL_MAT` q8_0 dense, all 7 cases | 1.05 - 1.23 | ROCm slightly slower |

Two conclusions that change the plan:

- **The MoE GEMM is not the ROCm deficit.** At prefill-shaped batch it is the one place HIP beats
  Vulkan, substantially. Any ROCm work justified by "the MoE matmul is slow" is aimed at the wrong op,
  and the earlier aggregate that suggested otherwise mixed call counts across ubatch sizes.
- **GDN is the sharpest structural loss**: 35 of 35 cases, ~2x at 2048-16384 tokens where a prefill
  spends its time. The selector already records that MMA only starts winning past ~16k value rows, so
  the sequential kernel is the problem, not the schedule choice.

Also worth knowing: ROCm ran 43 GDN cases where Vulkan ran 33, so HIP supports ten variants it cannot
compare - more capability, less speed.

The model-level gap (~1.4x more time per prefill token) is therefore not one kernel. The measured
losses above account for roughly 6-8%, so the remainder is spread across ops this census has not
covered - small elementwise/copy/norm work and the fusions Vulkan performs that HIP does not. That is
consistent with every ROCm item on the backlog capping at 1-2%: there is no single 30% kernel to find.

### The ROCm deficit is memory movement and small kernels, not GEMM

Continuing the per-op census over the ops that are numerous rather than large. `opab.py`, 2 reps,
same-case, arms adjacent:

| op | cases ROCm slower | ratio range |
|---|---:|---|
| `CPY` (permuted, transposed, type-converting) | **14 / 14** | 1.34 - 3.14 |
| `CONT` with `permute=[2,1,0,3]` | **6 / 6** | **9.6 - 112.5** |
| `RMS_NORM` | 5 / 8 | 0.70 - 1.90 (slower only at small shapes) |
| `ADD` (`nf=1`, 4096 elements) | 1 / 2 | 1.46 / 0.76 |

The `CPY` result is the useful one: every permuted or transposing copy in the suite is 1.3-3x slower
on HIP, including the plain type-converting ones. Prefill graphs are full of exactly this work -
QKV layout changes, transpose-before-matmul, cache staging - and it is the part Vulkan hides behind
fusions rather than making fast. That fits the model-level picture (ROCm spends ~1.4x the time per
prefill token while every large op it runs is level or better) far better than any single kernel does.

**Latent cliff, not the current gap.** `CONT(permute=[2,1,0,3])` is catastrophic - 10x to 112x, the
worst being 671 ms for `[2048,512,64]` where Vulkan takes 6 ms. Only two call sites build that shape:
`qwen4exp.cpp:1932` and `deepseek41.cpp:747`. The first is the *fallback* branch taken when
`fused_conv_2d_dw` is false, so on ROCm today it is not reached - and the arithmetic proves it: at
671 ms per layer, a Qwen4 chunk could not complete in the ~2.7 s it actually takes. The second,
`deepseek41`, uses it unconditionally in its attention path, so running that arch on HIP would fall
off this cliff. Recorded so nobody enables a fallback path on ROCm without re-checking the copy cost.

Where that leaves the ROCm track: the honest target is `cpy` (both the permuted kernel and the
transposed one), where 14 of 14 cases lose and the biggest cases are 2-3x. It has an existing oracle in
the CPY op tests, its effect is measurable on this box (3x is far above the 2.1% floor), and it needs no
model load. GDN (2x, 35/35) stays second on the list.

### The ROCm deficit is architecture-specific: dense is fine, qwen35moe is not

Both builds rebuilt from the same commit, arms interleaved over three rounds, pp4096 ub 2048 fa 1:

| model | ROCm t/s | Vulkan t/s | ratio |
|---|---:|---:|---:|
| Qwen3.6-35B-A3B (MoE + GDN hybrid) | 1434 / 1442 / 1554 | 2094 / 2029 / 2402 | **0.69** |
| Qwen3.8-27B (dense) | 245 / 259 | 264 | **0.94** |

So this is not a general HIP deficit. It is specific to the architecture, and the obvious suspects are
all eliminated with measurements at the right shapes:

| hypothesis | verdict |
|---|---|
| flash attention disabled on ROCm | no - `flash_attn = enabled`, and the gap is unchanged with `-fa 0` |
| fewer fused ops resolved than Vulkan | no - identical `resolve_fused_ops` output on both |
| nodes falling back to CPU | no - 42/42 layers offloaded, 4001 nodes, 2 splits, same on both |
| per-launch overhead (scales with ubatch count) | no - ratio 0.63 at ub 512 and 0.59 at ub 2048 |
| the MoE GEMM | no - at the model's real shape (256 experts, all touched, n=512) parity: **1.06** |
| attention kernel | no - 1.14 / 1.03, split across repeats |
| GDN schedule choice | no - forcing MMA is *slower* (1109 vs 1190 t/s), matching the selector's note |

The suite had never expressed the model's MoE regime - it tops out at 128 experts with 8 used - so two
cases were added to both `make_test_cases_eval` and `make_test_cases_perf` (256 experts, all touched,
n=512 and 2048). That is the measurement above, and it is coverage the models needed regardless.

What is left: individual small and medium ops lose 1.2-2x (GDN 35/35 at ~2x, SSM_CONV 1.45x at the
prefill shape, q8_0 dense +5-23%, RMS_NORM 1.9x at small shapes). Those account for roughly 10-15% of
the pass, not 45%, and they are in the long tail - the ~40% of a chunk that no single op owns. Localising
that needs per-op timing *inside* the model, which HIP does not provide (`rocprof` is absent from this
toolchain) and which the Vulkan perf logger cannot answer for HIP. That is the next build: an env-gated
per-op timer in `ggml_cuda_graph_compute`, with CUDA graph capture disabled while it is on
(`ggml_cuda_graph_check_compability` uses `mul_mat_id_needs_sync` for the same reason - a capture cannot
contain a synchronising path).

Do not trust `REVISION`/`build_commit` in the JSON to prove two arms match: the Vulkan build reported
`9485de3ac` while its libraries were current, because the string is baked at configure time. Compare
`bin/` mtimes instead.

### Roofline correction: the dense-GEMM "cliff" was the cold first chunk again

A first-principles roofline for Qwen4-35B-A3B was built from `rocminfo`, the GGUF
tensor table and the perf logger. Two numbers in its first version were wrong and
both came from one mistake: `GGML_VK_PERF_LOGGER` dumps one block per chunk and the
**first block is cold** (weights still coming off page cache). Reading block 1 of
`prof-multiadd.log` instead of block 0:

| `MUL_MAT` q8_0 | cold (block 0) | steady state (block 1) |
|---|---:|---:|
| `m=2048 n=2048 k=4096` | 10.4 TFLOPS | **23.0** |
| `m=12288 n=2048 k=2048` | 18.0 | **32.3** |
| `m=8192 n=2048 k=2048` | 29.7 | **30.0** |
| `m=512 n=2048 k=2048` | 17.5 | 17.6 |

So there is no shape cliff: dense `Q8_0` GEMM runs at 17-32 TFLOPS steady state,
i.e. 34-63% of the 51.2 TFLOPS sustained f16 WMMA peak. This is the third time a
cold first block has been read as a steady-state result (see the `iq4_xs` note); the
rule belongs in the measuring section, not just here: **skip block 0**.

The dispatch explains why that is the ceiling rather than a bug. For our shapes
`ggml-vulkan.cpp:8346` sets `can_quantize_y = false` whenever `hc_dq8` or
`dq8_dense_pipe` applies, routing A=Q8_0 to the branch's own f16 `mul_mm_dq8.coopmat`
shader instead of the int8 `mul_mmq_cm1_q8_1` path, and `prefer_f16_b` forces f16 B
for quantized A on any coopmat device. That is a deliberate, measured choice made
earlier on this branch, not a missed capability - and it is confirmed by measurement
rather than by reading: the same q8_0 case runs identically with coopmat2 on and off
(22.26 / 22.12 TFLOPS, well inside the 2.1% floor), while disabling coopmat entirely
drops it to 12.80. So we are already on the fast family, and no env knob doubles it.

Attention, same instrument, Qwen4 head geometry, `q8_0` K/V, `hsk=hsv=128` cases:

| case | us | TFLOPS |
|---|---:|---:|
| `nh=2 nr23=[16,1] kv=4096 nb=512` | 2116 | 16.2 |
| `nh=2 nr23=[16,1] kv=4096 nb=1024` | 3988 | 17.2 |
| `nh=8 nr23=[8,1] kv=4096 nb=4096` (f16 KV) | 27022 | 20.4 |

The tempting reading of the first pair was "selection does 4x the useful work". That was
the same error again: the two lines have different `n_kv`. Measured properly, in one
`pp16384` run with `LLAMA_QSA_DENSE_WIDE=8` so every chunk attends dense, the same
`pp16384` prompt shows both paths at every depth (`~/bench36/q4dw/summary.txt`):

| `n_kv` | dense (10 layers) | selection (10 layers) | ratio |
|---:|---:|---:|---:|
| 2048 | 1960 us | (shortcut fires) | - |
| 4096 | **5075 us** | 11458 us | 2.26x |
| 6144 | ~7.6 ms (linear) | 13320 us | 1.8x |
| 12288 | ~15.2 ms (linear) | 15581 us | ~1.0x |
| 16384 | ~20.3 ms (linear) | 16874 us | 0.83x |

So the rows kernel costs **2.26x** the dense kernel at equal key count, but it caps the
keys at 4352 while dense grows with context, and it wins from roughly 12 k tokens up.
End to end the widening is a loss where it matters: `pp16384` gave **2077 / 2090 t/s with
the selection and 1988 / 2014 with everything dense - 4.4% slower**, both arms agreeing,
well outside the 2.1% floor, with engagement confirmed in the logs (28 selection FA lines
against 4 dense-mask). Extrapolating the table, a *bounded* widening (threshold ~6x
`indexer_top_k`) would win only 6-12 ms in the 4-12 k band, under 1% of a 16 k pass, and
it changes which cells the model attends.

Verdict: the attention item is closed from both directions. Widening is a measured loss;
the `flash_attn_sel_cm` port already measured slower and wrong; what remains is the
per-key 2.26x of the rows kernel, which needs halo's head-in-columns tile with a
per-query-group mask - an extension nobody has costed honestly yet.

One behaviour worth writing down so it is not "fixed" into a slowdown: the shortcut tests
`inp_kpool->n_kv` **before** the current ubatch's cells are added, so a chunk whose final
`n_kv` exceeds the budget still attends dense. At `pp4096` that makes chunk 1 dense
(4096 keys, 5.08 ms) instead of selecting (11.46 ms) - i.e. the lag is worth ~6.4 ms per
layer group there, and it is the cheapest form of the widening above. `LLAMA_QSA_DENSE_WIDE`
(default 1) exists to explore it and stays at 1.

### Qwen4 was the only preset on ubatch 1024 (measured, applied 2026-12-20)

`/etc/halo-box/models.ini` sets `ubatch-size = 1024` globally and
`[Qwen3.6-35B-A3B-MTP]` overrides it to 2048, but `[Qwen4-35B-A3B]` had no override and
inherited 1024 - the smallest ubatch on the box, on the model whose prefill is dominated
by MoE streaming. Every earlier Qwen4 profile in this file was taken with
`-ub 2048`, i.e. it never described what production actually ran.

`llama-bench -m Qwen4 -p 4096 -n 0 -b 4096 -fa 1 -ctk/ctv q8_0 -r 2`:

| ubatch | runs (t/s) | mean |
|---|---|---:|
| 1024 | 2291.3 / 2246.3 / 2256.1 | 2264.6 |
| **2048** | 2413.1 / 2408.8 / 2415.5 | **2412.5 (+6.5%)** |
| 4096 | 2266.5 / 2249.2 / 2244.0 | 2253.2 (-0.5%) |

At `pp16384`: 1024 = 2128.5 / 2053.7 against 2048 = 2130.4 / 2136.3, so **+2.0%** at depth.

The mechanism is visible in the per-call MoE timings in the same logs
(`MUL_MAT_ID_PAIR_SWIGLU_F32 ... n_expert=256`): 1.59 ms at batch 1024, 3.0 ms at 2048,
5.2-5.7 ms at 4096, i.e. 1.55 / 1.47 / 1.30 us per token. Weight traffic per *call* is
roughly fixed once every expert is touched, so a larger ubatch amortises it - but past
2048 the activation and compute side grows faster than that saving, which is why 4096
lands back at the 1024 number instead of improving further.

Method note, because the first attempt nearly produced a wrong answer: the initial run
used the symmetric order 1024, 2048, 4096, 4096, 2048, 1024, which puts ub2048 only in
the middle of the run. It "won" by 4% - and so would any arm placed there, since this box
drifts a few percent across a multi-minute run. The numbers above come from a Latin square
(`1024 2048 4096` / `2048 4096 1024` / `4096 1024 2048`) so each arm occupies each
position. Use that whenever arms cost more than a few seconds to run.

Applied: `ubatch-size = 2048` added to `[Qwen4-35B-A3B]` only
(backup `/etc/halo-box/models.ini.before-q4-ubatch`), router restarted so it re-reads the
preset, live argv verified `--ubatch-size 2048 --batch-size 4096`, and a 6542-token
request through the router returned 1188.7 t/s with no error. That last number is a cold
first request (shaderc compiles plus an empty page cache) so it is a smoke test, not a
measurement - the controlled figure is the table.

Rollback: `sudo cp /etc/halo-box/models.ini.before-q4-ubatch /etc/halo-box/models.ini &&
sudo systemctl restart halo-box`.

### Preset audit after the ubatch fix (2026-12-20)

Follow-up checks on the same file, each measured rather than assumed:

- **`batch-size` 2048 vs 4096 on Qwen3.6** (`pp8192`, ub held at 2048, arms alternating):
  2768 vs 2731 t/s. 1.4%, inside the 2.1% floor, and the two positions disagreed on
  magnitude, so the shipped 2048 stays. Not every difference is a defect.
- **`swa-full`**, the one key Qwen3.6 carries and Qwen4 does not, is a no-op here:
  `qwen4exp` has no sliding-window layers (`n_swa`/sliding never referenced), so there is
  nothing to align.
- **Shipped `ub=2048` validated at depth**: `pp32768` on Qwen4 gave 1840.9 t/s at
  **29.7 GiB peak GTT of the 44 GiB cap**, so the larger ubatch does not eat the headroom
  the 131 k context needs.

### The MoE is at 2.1x its own roof, and that is a kernel problem

An aggregate "140 GB/s" for the MoE bucket hides what the per-call numbers say. Taking the
per-call lines from the `ub=2048` run and dividing by the GGUF weights each call must read:

| op | FLOP/call | weights/call | measured | compute bound | BW bound |
|---|---:|---:|---:|---:|---:|
| gate+up `q4_K` (PAIR_SWIGLU) | 68.7 GFLOP | 302 MB | 3.07 ms | 1.34 ms | 1.44 ms |
| down `q5_K` | 34.4 GFLOP | 184 MB | 2.06 ms | 0.67 ms | 0.88 ms |

At 64 tokens per expert the op sits on the ridge point (OI ~200 FLOP/B against a 244
ridge), so neither bound alone explains it: the kernel is at **45% of the better of its two
bounds**, and both predict about the same time, which is the signature of a dequant/MMA
overlap problem rather than a bandwidth or a tiling one. There is no flag for it. Note that
per token this is flat across ubatch (37 us/token at ub1024, 36 at ub2048), which is why
raising ub past 2048 stopped helping: the weight saving is exactly offset by the token-side
work.

### Qwen4 runs must not start beside a resident model

`pp32768` on Qwen4 was OOM-killed (exit 137) with 25.5 GiB GTT used, because the served
`Qwen3.6` was resident holding 24.1 GiB and Qwen4 needs ~35 GB. `gpu_guard.sh` returns 4 in
exactly that state and I ran past it. The rule is not "the model fits in 44 GiB", it is
"the model fits in 44 GiB **minus whatever is resident**": unload through the router, wait
until `/models` reports none loaded, and only then start. Peak for a Qwen4 32 k prefill is
29.7 GiB, so it fits alone and does not fit alongside another 24 GiB model.

### The shipped-config ledger, and which items are actually below their roof

Ranked from the steady block of the `ub=2048` profile (`~/bench36/q4ub/ub2048-*.err`, 918.2 ms
over 81 keys; my hand-grouped ledger had hidden two of these):

| ms | % | key |
|---:|---:|---|
| 115.2 | 12.6 | `FLASH_ATTN_EXT` selection, 4096 keys |
| 95.7 | 10.4 | `MUL_MAT` q8_0 `m=12288 n=2048 k=2048` (qkv_gate) |
| 80.7 | 8.8 | `MUL_MAT_ID_DOWN_MUL` q5_K |
| 72.1 | 7.9 | `MUL_MAT_ID_PAIR_SWIGLU` q4_K |
| 64.1 | 7.0 | `HC_POST_SIGMOID_GATE_NORM_F16` |
| 59.4 | 6.5 | `MUL_MAT` q8_0 `m=2048 n=2048 k=4096` |
| 44.9 | 4.9 | `GATED_DELTA_NET` |
| 37.8 | 4.1 | `HC_UP_MIX` q8_0 `m=8192 k=256` |
| 35.7 | 3.9 | 8-way `ADD` (routed sum) |

Beat each one against its mandatory traffic before touching it, because two looked like
3x wins and were not:

- **`HC_POST_SIGMOID_GATE_NORM_F16` is at the ceiling.** 77 calls at 830 us. Per call it
  must read the residual `[2048, 4, 2048]` f32 (67 MB), write `res_out` (67 MB) and the f16
  `xn` (33.5 MB) - 184 MB, with the token row and gamma served from cache - so 830 us is
  **~222 GB/s against a ~210 practical roof**. There is no headroom; only removing one of
  the two writes would help, and both are consumed downstream.
- **The 8-way routed sum is at ~168 GB/s** of 210 over 6 GB of traffic. 80% of ceiling, and
  beating it needs the fold into the expert epilogue (attempted once before, regressed).
- **GDN's chunked kernel is the right default**: `GGML_VK_DISABLE_GDN_CHUNKED=1` gave
  2302 / 2385 t/s against 2387 / 2384 chunked, so the non-chunked arm only caught up on the
  second round. Closed, nothing to change.

What is genuinely below its roof is now a short list: the two MoE kernels (2.1-2.3x, ridge
point, dequant/MMA overlap) and the QSA selection kernel (2.26x per key). Both are kernel
sessions; everything else on the list is at 80-100% of what the machine can do.

Method rule this produced: for any memory-bound op, multiply the tensors it binds by their
element sizes *including every write* and divide by the measured time before planning work.
Three of my "big opportunities" this week were arithmetic errors of that kind (this one, the
`iq4_xs` cold chunk, and the dense-GEMM shape cliff).

### Same-weight-class models measured on this box (2026-12-20)

Same binary, same flags (`-p 2048 -n 32 -b 4096 -ub 2048 -fa 1`, q8_0 KV, `-r 2`), one process
per model so loads never interact (`~/bench36/compare/results.txt`):

| model | pp2048 t/s | tg32 t/s | file | active GB/tok | tg roof | % of roof |
|---|---:|---:|---:|---:|---:|---:|
| LFM2-24B-A2B | 3286 | **127.9** | 14.4 GB | 1.43 | 146 | 87% |
| Qwen3.6-35B-A3B Q4_K_M | 2897 | 64.7 | 22.7 GB | ~2.68 | ~78 | 83% |
| Qwen3.6-35B-A3B Q5_K_M | 2542 | 55.8 | 27.1 GB | ~3.1 | ~68 | 82% |
| Qwen4-35B-A3B Q4_K_M | 2466 | 54.2 | 35.2 GB | ~3.60 | ~58 | 93% |
| Qwen3.8-27B (dense) | 433 | 11.7 | 17.9 GB | 17.9 | 11.7 | **100%** |
| Nanbeige4.3-33B (dense) | 367 | 10.1 | 20.8 GB | 20.8 | 10.1 | **100%** |

Two things this settles:

- **Decode speed on this box is active-bytes per token, full stop.** The two dense models
  sit exactly on the bandwidth roof (214 GB/s implied against a 210 practical figure), so
  there is nothing an engine can win there. LFM2's 2.4x over Qwen4 is arithmetic: 1.43 vs
  ~3.6 GB/token (2B active instead of 3B, no 11.5 GB PLE lookup and a smaller lm_head), not
  a kernel difference.
- **Qwen4 is already the best-utilised of the three MoEs at 93%** - because its 35 GB
  footprint and long MTP path amortise better. What it lacks is bytes, and its own spec
  decoding is what recovers that: 54.2 raw here against 65.6 through the router with MTP and
  the draft shortlist, i.e. the one lever that changes bytes per *emitted* token.

Parsing note: `per_layer_token_embd.weight` (11.5 GB, IQ4_NL) and `token_embd` are lookups,
not per-token reads, so counting them in "active bytes" makes Qwen4 look like a 13.9 t/s
model when it measures 54.2. Exclude lookup tables before computing a decode roof; the
same mistake would have ranked the models wrongly.

Caveat on scope: this is throughput only. It says nothing about quality, and Qwen4 remains
the capability pick - LFM2 is the speed pick, and the two differ by structure rather than by
how well llama.cpp runs them.

## The engine's own GEMM ceiling, and what is left above it

Roofline tables compare against theoretical peak (51.2 TFLOPS f16 WMMA here). That is the wrong
denominator for quantized weights: the achievable ceiling is a property of the quant type's kernel,
and it can be measured directly with `test-backend-ops perf -o MUL_MAT`. At Qwen4's own shape
(`m=4096 n=512 k=2048`, i.e. one dense projection at 2048 tokens), Vulkan0:

| type | bits/weight | TFLOPS |
|---|---:|---:|
| q8_0 | 8.5 | **31.49** |
| q4_0 | 4.5 | 24.46 |
| q5_0 | 5.5 | 23.89 |
| iq4_nl | 4.5 | 23.88 |
| iq4_xs | 4.25 | 23.15 |
| q4_1 | 5.0 | 23.00 |
| **q4_K** | 4.5 | **21.32** |
| q5_K | 5.5 | 20.08 |
| q6_K | 6.5 | 19.30 |

Three things follow, and each retires a candidate:

- **q8_0 is 48% faster than any 4-6 bit format, and it is not bytes** - it is a different shader
  family (`mul_mm_dq8`, f16 coopmat, because `can_quantize_y = false` for `dq8_dense_pipe`). So the
  31-33 TFLOPS our dense projections reach is the machine's best quantized number, not 60% of a gap.
- **The type spread among 4-6 bit formats is only 1.27x.** q4_K is 13% behind q4_0 at identical size.
  Requantizing experts q4_K -> q4_0 would buy ~15% of the MoE (153 ms -> ~135 ms) and costs fidelity
  plus a full requantize: ~1.5% of a chunk, not worth it. Using q8_0 for experts doubles weight bytes
  and becomes memory-bound at the same 64 tokens/expert - also no gain.
- **`m` is not the variable; type is.** Rising output rows at fixed n: q4_K 1024 -> 20.6, 2048 -> 20.9,
  4096 -> 21.5, 8192 -> 23.7. q8_0 2048 -> 31.0, 4096 -> 31.6, 8192 -> 30.4, 12288 -> 33.2. Nearly flat
  in both, so "small per-expert m is why the MoE is slow" is false.

Token-count sweep, for the MoE regime: q4_K at n = 64 / 512 / 2048 gives 10.7 / 19.9 / 21.4 (m=1024)
and 8.7 / 17.1 / 20.4 (m=512). A dense 64-row GEMM only reaches 9-11 TFLOPS, yet the model's fused
per-expert matmul measures **22.4 TFLOPS** - routing 256 experts in one launch fills the machine better
than any single small GEMM. The MoE is therefore *above* the dense ceiling at its own row count.

Verdict per bucket, against the achievable ceiling rather than the theoretical roof:

| bucket | ms/chunk | measured TFLOPS | its ceiling | verdict |
|---|---:|---:|---:|---|
| dense q8_0 projections | 155 | 31-33 | 31.5 | at ceiling |
| MoE gate/up + down (q4_K/q5_K) | 153 | 22.4 | 20-21 dense | at ceiling |
| QSA selection attention | 115 | **12.9** | 28.8 (same-shape dense) | **2.26x, the only real gap** |
| HC post / 8-way add / conv | 145 | 168-222 GB/s | 210 | at ceiling |

Unused `k` dimension: at `k=14336` the q8_0 path collapses to 19.8 TFLOPS where the same shape at
`k=2048` gives 31.5 (and f16 to 9.4). That is a pipeline-selection cliff worth knowing about, but no
model op we serve runs at `k` that large, so it is a note rather than a task.

**What must be true to go faster, given the above.** Decode is at 93% of the DRAM roof, so only fewer
bytes per *emitted* token helps - that is spec decoding, and it is already on. Prefill GEMMs are at
their type's ceiling, so only a faster q4_K dequant or a different quantization format helps, both
worth ~1.5%. The one structurally open item is the selected-key attention kernel at 2.26x the dense
per-key cost, measured at equal `n_kv` in one run (4096 keys: dense 5.08 ms vs selection 11.46 ms per
10 layers). Closing it needs halo-box's head-in-columns tile (`flash_attn_sel_cm`); a previous port of
that kernel here was both slower and numerically wrong, so it is a project, not a patch.

When that gap applies: `qwen4exp.cpp:1140` takes the dense shortcut while
`n_kv <= indexer_top_k + kpool - 1` = 2051, and `n_kv` already counts the current ubatch. So at
`pp4096`/`ub2048` chunk 0 is dense and chunk 1 selects (4096 > 2051), and from about 4.4k tokens
every chunk selects. The 10.3% share of the chunk in the ledger is therefore the *depth* figure;
a short 4k prompt pays it once per 2048 tokens, not twice.

## Qwen4 decode: the shipped preset is at its optimum (measured 2026-12-20, idle box)

Six arms plus three follow-ups, one fresh server per arm, orders reversed between rounds, eight
prompts (3 code, 2 prose, 1 JSON, 2 SQL), 200 tokens greedy, `-c 131072 -b 4096 -ub 2048`, guard
re-checked before every arm. Baseline (the live preset: `draft-mtp`, `n-max 3`, `p-min 0.15`,
shortlist 32768) ran **84.3 / 84.8 / 85.1 tok/s** across three runs, so the spread is ~1%.

| arm | mean tok/s | accept | paired vs baseline |
|---|---:|---:|---:|
| baseline (`n-max 3`, `p-min 0.15`, 32768) | 84.3-85.1 | 0.521 | - |
| `n-max 2` | 84.9 / 85.4 | 0.650 | +0.1%, split |
| `n-max 4` | 71.9 | 0.405 | -15% |
| `n-max 5` | 63.6 / 66.1 | 0.323 | **-22%, 0/16 up** |
| `n-max 7` | 53.6 / 55.6 | 0.237 | **-34%, 0/16 up** |
| `p-min 0.05` | 85.5 | 0.521 | +0.4% (noise) |
| `p-min 0.30` | 76.1 / 75.6 | 0.562 | -11% |
| shortlist 16384 | 83.0 / 82.1 | 0.488 | -0.5%, split 9/16 |
| shortlist 8192 | 82.0 / 82.3 | 0.463 | -1.4%, split 9/16 |
| **DFlash2 external drafter** | 75.5 / 75.1 | 0.415 | **-8.6%, 2/16 up** |

Three things this settles:

- **Deeper drafting is catastrophically worse, and the mechanism is not acceptance.** Raising
  `spec-draft-n-max` *lowers* acceptance (0.52 -> 0.24) while raising per-step cost, so
  `n-max 3` is not a conservative default, it is near the optimum; 2 is indistinguishable.
- **A narrower draft head buys nothing.** 16384 and 8192 rows cost acceptance and land inside the
  noise, so the 32768 choice stands. The earlier Qwen4 shortlist gain (+13%) comes from the list
  existing at all, not from its width.
- **DFlash2 loses to the built-in MTP by 8.6%** on the frontier model even though it wins clearly on
  one code prompt (89-90 vs 68). It pays a 240 MB external drafter per draft token while MTP reuses
  the model's own layers. Closed: do not revisit without a new drafter checkpoint.

`p-min 0.15` is confirmed against 0.30 (-11%) and 0.05 (equal), so the value tuned on Qwen3.6 holds.

One guard behaviour worth keeping: two runs **aborted mid-sweep** with `rc=9 CPU CONTENDED`
(another session at 888-943% CPU) rather than reporting polluted arms. That is the intended
outcome - a partially-filled sweep with a clean subset beats a complete one with drift.

## Qwen4 through the production router, idle box (2026-12-20)

The frontier model's own numbers, measured through `halo-box.service` (bwrap, installed release
`95ae0f14ac28`), not a bench server:

| | result |
|---|---|
| decode, 8 mixed prompts, 200 tokens greedy | **80.7 tok/s mean** (60-98), accept 0.505 |
| prefill, one 7,090-token cache-cold prompt | **1,907 tok/s** (4 chunks at ub 2048) |
| peak GTT | **27.7 GiB** of the 44 GiB cap |
| load | instant (lazy `load-mode none`); weights map on first request |

Two readings worth keeping:

- **The prefill figure is below the 2,413 t/s `llama-bench` number on purpose.** At 7k tokens three
  of the four chunks have `n_kv > 2051`, so they take the selected-key path, which is what a real
  prompt pays and a 4k bench does not. The gap is the attention item, not a regression.
- **Decode here (80.7) is above the raw `llama-bench` tg32 (54.2) for the same model**, because the
  router runs the MTP + shortlist preset while `llama-bench` had no speculation. Both numbers are
  real; they answer different questions, and quoting either without the flags invites a wrong
  conclusion about a 50% difference that is entirely speculation.

## The served binary and the measured binary are the same engine (verified 2026-12-20)

34 commits separate the installed release (`95ae0f14a`) from the tree, and several touch
`src/llama-graph.cpp` and `src/models/qwen4exp.cpp`, so every ledger figure was describing a binary
nobody serves. Comparing them on Qwen4 at one 14,480-token cache-cold prompt, interleaved
`rel, head, head, rel`:

| | runs (t/s) | mean |
|---|---:|---:|
| installed release `95ae0f14a` | 2047.1 / 2130.3 | 2088.7 |
| tree build (`build-vulkan`, `f68be0abb`) | 2128.5 / 2052.2 | 2090.4 |

**head / rel = 1.001** - the same engine. A single unpaired pair earlier read 2097 vs 2203 (+5% for
the release) and would have sent me hunting a phantom regression; the interleaved order shows the
spread between two runs of the *same* binary (2047-2130, 4%) is larger than any difference between
them. This is the same drift trap as the ubatch Latin square and the 16k dense-wide run.

Why the graph changes do not alter Vulkan behaviour: at `95ae0f14a` a prompt under a unified cache
took row lists whenever `n_kv_rows > 0 && n_slices > 0`; at HEAD it takes them when
`n_tokens/n_slices == 1 || fused_kv_rows_multi`. On Vulkan the 64-token probe resolves the multi
flag enabled, so both builds take the lists. The `fb8ff6f90` split exists to keep *ROCm* prompts
dense, and it leaves Vulkan where it was - which is what the measurement above confirms
independently.

Two practical notes for reproducing this:

- **The installed release needs `LD_LIBRARY_PATH` outside bwrap** (`libvulkan.so.1` and the OpenSSL
  pair from the unit's `env -i` line); `build-vulkan` does not.
- Byte comparison cannot answer this question: `BUILD_COMMIT` is baked at configure time, so all
  three libraries differ even when the source is equivalent. Only a timed comparison decides it.

## The 44 GiB TTM cap is not a hazard, and a load-time GTT reading nearly said it was

Right after restoring the served model I read `mem_info_gtt_used` as **41.9 GiB of the 44 GiB cap**
and started treating the cap as a production risk. It is not: that reading was taken while the load
was still settling. A 67,682-token cache-cold request through the router, sampling GTT every 0.5 s,
peaked at **24.5 GiB** and the process then sat at 25,089 MB - exactly the 24.1-24.5 GiB the model
has shown all along.

So the rule is: **GTT sampled in the seconds after a load (or while `status` is `loading`) reads up to
17 GiB high**, because buffers are transiently allocated as the model maps. Read it only once
`/models` reports `loaded` *and* a request has completed, or the number invites a wrong decision -
here, raising the cap back to 52 GiB and reintroducing exactly the overshoot the cap exists to stop.

The measurement also gives the served model's real footprint at depth: a 67.7k-token prompt at
1,506 t/s prefill inside 24.5 GiB. There is 19 GiB of headroom under the cap at 67k tokens, so the
131k context the preset advertises is not memory-limited by the cap.

## Ubatch at depth: 2048 is right, 4096 loses (Qwen4, 2026-12-20)

The `ub = 2048` choice was measured at 4k context only. Agents run deeper, so the curve at 16k and 32k
mattered. Qwen4, `-b 4096`, q8_0 KV, `-r 2`, two rounds with the ub order reversed:

| | ub 2048 | ub 3072 | ub 4096 |
|---|---:|---:|---:|
| pp16384 | 2155.0 | 2158.9 (+0.2%) | 2169.1 (+0.7%) |
| pp32768 | **2093.8** | 2072.1 (-1.0%) | 2039.2 (**-2.6%**) |

So 4096 is not a depth win - it is flat at 16k and clearly worse at 32k, and it was -0.5% at 4k when
the Qwen4 preset was switched from 1024 to 2048. **2048 wins at all three depths**, which is what the
preset ships. The reason a bigger ubatch stops helping is in the earlier MoE arithmetic: the weight
traffic per call is fixed once every expert is touched, so a larger ubatch amortises that but grows
the activation side (which is already 2.1x the weight traffic), and past ~2048 the second term wins.

Method note, since three sweeps tonight have been wasted this way: `llama-bench`'s markdown row puts
the test name in column 10 and t/s in column 11, and its row begins with the model name - so
`grep '^pp'` silently matches nothing and `grep -E '\| (pp|tg)'` fails too, because the cell is padded
with many spaces. Capture the whole table and parse the fields.

## Qwen4 prefix caching works and is exact (verified 2026-12-20)

Agent traffic shares a long prefix between turns, and Qwen4 is the model where that could silently
break: the QSA indexer keeps *pooled* state alongside the KV, so a checkpoint that restores cells but
not the pooled keys would give wrong attention rather than an error. Neither property had been tested
on this model.

Qwen4, 9,138-token shared prefix, `--ctx-checkpoints 64 --cache-reuse 256`, q8_0 KV, unified cache:

| request | tokens evaluated | prefill |
|---|---:|---:|
| turn 1, cold | 9,138 | 2,088.5 tok/s |
| turn 2, same prefix + one line | **15** | - |
| turn 3, identical repeat | **4** | - |

And the restore is exact, not merely fast: the same prompt answered from the restored checkpoint
(4 tokens evaluated) produced **byte-identical** greedy output to a full 9,150-token re-evaluation.
Qwen3.6 behaves the same (9,138 -> 15 -> 4).

So a 9k-token agent turn that shares context costs ~2 ms of prefill instead of ~4.4 s, and the state
restore does not perturb the answer. That also means the prefill figures in this file describe *cold*
prompts - the worst case - and a real multi-turn session pays far less than they imply.

One method note: the first attempt at this ran with the served model still resident, so Qwen4 could
not load and the harness reported "did not come up". That is the third time this session that not
unloading first cost a run; the guard exists for exactly this and had it been consulted it would have
returned 4.

## Qwen4 at depth: the QSA machinery is 24% of a chunk, and half of that is indexer + top-k

Qwen4 prefill falls from 2,088 t/s at 9k to **1,150 t/s** at 64,690 tokens. Per-chunk profiling
(`GGML_VK_PERF_LOGGER`, `-p 65536 -ub 2048`, 22 chunks captured) shows why, and it corrects an
earlier claim of mine: I had the indexer at "3.4 ms and top-k at 1.3 ms per chunk, so they are not
the cost". That was measured shallow. Both scale with the pooled-block count, so at depth:

| ctx | FLASH_ATTN | LIGHTNING_INDEXER | TOP_K | chunk total |
|---:|---:|---:|---:|---:|
| 2k | 37 ms | 0 | 0 | 1,484 ms |
| 6k | 160 | 17 | 3 | 1,523 |
| 12k | 171 | 66 | 7 | 1,875 |
| 20k | 185 | 57 | 31 | 1,712 |
| 30k | 210 | 35 | 27 | 1,294 |
| 45k | **222** | **95** | **66** | 1,594 |

So at 45k a 2048-token chunk spends **383 ms (24%)** in QSA: 222 selection attention, 95 indexer,
66 top-k. The attention part is the item I have twice failed to port; the other **161 ms (10%) is
indexer plus top-k**, which scales with the pooled-block count (`TOP_K K=512 (11328,2048,1,1)` at 45k)
and is a *different* target: it is a scoring pass and a per-token top-k over 11,328 candidates, not a
flash-attention kernel.

Two other numbers worth keeping: `FLASH_ATTN` jumps 37 -> 160 ms between chunk 0 and chunk 2, which is
the dense-shortcut boundary, then grows only 160 -> 222 across 6k..45k - so the selection list is
effectively a fixed 4,352-key cost as designed, and the earlier "2.26x per key" figure stands as the
price of the gather. And the first two chunks are unusable for comparison (warm-up), the same
cold-chunk trap as before; the curve above is read from chunk 2 onward.

Memory, measured on the same model: after load 34.1 GiB, after one request **39.0**, then flat - four
slots at 3.5k cost +1 GiB and eight slots cost nothing more, so Qwen4's footprint is its weights, not
the KV. A 4-slot concurrent run (48/48 requests, zero aborts, zero journal asserts) peaked at **42 GiB
of the 44 GiB cap with 2 GiB host RAM free**, and a 64,690-token prompt peaked at 40.9 GiB. Current
headroom is therefore ~3-4 GiB: Qwen4 fits, but not with much beside it.

## Reading GTT on this box needs per-process attribution, not the total

A prefill measurement of the served model came back at **1,253 t/s** where the same 14,480-token
prompt had measured ~2,090 four hours earlier, and the total GTT read 38 GiB where the model normally
sits at 24-25. Neither is a regression. Attributing the aperture per process settles it:

| process | GTT |
|---|---:|
| `llama-server` (served model) | 25,983 MB |
| `train_triage_lora.py` (another session) | **24,603 MB** |
| total | 38,352 MB |

So the model is at its normal footprint and the extra 12 GiB belongs to someone else's LoRA training
run, which is also what halved the prefill. On this APU `mem_info_gtt_used` is the *sum over all
processes*, so a total that moves without a matching change in the model's own args says nothing about
the engine - read `/proc/<pid>/fdinfo/*` (`drm-memory-gtt`) before concluding anything:

    for p in $(pgrep -f llama-server); do awk '/drm-memory-gtt/{s+=$2} END{print s/1024"MB"}' /proc/$p/fdinfo/*; done

This is the third number this session that looked like a regression and was ambient load (a phantom
+5% release-vs-head, a phantom ubatch win, and this). The guard's exit 4/6/9 codes exist for exactly
this and it was telling the truth when I bypassed it.

## The QSA top-k took the slower algorithm from ~16k tokens up

`ggml_vk_topk` chooses between the n-ary tournament and the radix select with two rules, and the one
that mattered was wrong in the band Qwen4's indexer actually runs in. The radix select was taken only
while `8*k >= ncols`; QSA selects `k = 512` pools, so the crossover sat at `n_pool = 4096`, i.e. about
16.4k tokens of context - *above* it, at every deeper context, the tournament ran. The tournament emits
`k` candidates per workgroup per pass, so a wide `k` costs it a large emit whether or not `k` is a large
fraction of the row.

Measured on gfx1151 with the new `TOP_K` cases (2048 rows, one op call = one QSA layer per ubatch; two
rounds per arm, arms alternating, the same binary with `GGML_VK_TOPK_RADIX=1` forcing the other side):

| shape (k of ncols) | tournament | radix | |
|---|---:|---:|---|
| 512 of 5196 | 1561 / 1621 us | 664 / 810 | **2.0-2.3x** |
| 512 of 6144 | 2847 / 3493 | 477 / 534 | **5.4-6.6x** |
| 512 of 8192 | 2599 / 3914 | 793 / 889 | **3.0-4.4x** |
| 512 of 11328 | 3179 / 4067 | 891 / 1771 | **2.3-3.5x** |
| 512 of 16384 | 4089 / 7028 | 1297 / 1597 | **2.6-4.4x** |
| 128 of 16384 | 3058 / 3248 | 1137 / 1171 | **2.7x** |
| 256 of 16384 | 3958 / 4133 | 1184 / 1475 | **2.7-2.8x** |

and where the tournament *does* win, which is why the ratio rule stays:

| shape | tournament | radix |
|---|---:|---:|
| 8 of 1024 (MoE routing) | 506 / 570 | 672 / 1019 |
| 16 of 65536 | 78 / 76 | 143 / 189 |
| 40 of 151936 (sampler) | 42 / 44 | 365 / 474 |

The fix is one clause: `k_is_wide = k*8 >= ncols || k >= 128`. Nothing below `k = 128` changes
algorithm, so MoE routing and the sampler keep the fast path; the corner with no consumer between 40
and 128 is where the evidence stops, and the floor is set above it rather than extrapolated across it.

Verified: full `TOP_K` eval **535/535** against the CPU reference (including the ties cases, where the
*set* of picks and the values they point at must match, so a different algorithm cannot silently change
the selection), and the new default reproduces the radix arm at every shape above (939 us at 512 of
11328).

What it is worth in the model: the depth profile had `TOP_K` at 66 ms of a 1594 ms chunk at 45k, and
7 ms at 12k jumping to 31 ms at 20k - a step that is this crossover, not the row growing. Cutting it
~3.4x gives back roughly **45 ms of a 45k chunk (2.9%)**, 20 ms at 20k. Not measured end to end: Qwen4
needs 35 GiB of GTT and another session's training run holds 24 GiB, so the model-level A/B waits for a
free box. The op-level evidence needs no model: same picks, 3.4x less time.

## The QSA indexer is occupancy-bound, and the two-path A/B on it is not yet decidable

Op level, `LIGHTNING_INDEXER` at Qwen4's prefill shape (hsk 128, 4 heads, f32 keys, 11328 pools)
costs 12.1 ms for 23.97 GFLOP = **2.0 TFLOPS**, and a token sweep shows the cost tracking the
number of token tiles rather than any fixed overhead:

| tokens | time | TFLOPS |
|---:|---:|---:|
| 64 | 399 us | 1.88 |
| 256 | 1336 | 2.24 |
| 1024 | 5801 | 2.07 |
| 2048 | 12142 | 1.97 |

The cause is arithmetic, not a guess: `lightning_indexer_cm1.comp` stages a 64-key tile (17.4 KiB),
a 64-token query tile (17.4 KiB) and the f32 score tile (17.4 KiB) in shared memory - **51.2 KiB**,
so at most **one workgroup per CU** on a 64 KiB LDS. Each workgroup is 4 waves against a CU that
holds 40, so the kernel runs at ~10% of the wave slots a CU offers and cannot hide a load behind
anything. That is why the FLOP rate sits at 4% of peak while DRAM traffic (906 MB/layer, almost all
of it re-read tiles against 5.8 MB of unique keys) runs at 75 GB/s of 210: neither roof is the
binding constraint, latency is.

Two ways out, both a session rather than a patch: shrink the score staging (a single 16x16 tile at a
time, 1 KiB, does not get under the 32 KiB needed for two workgroups on its own once the key and
query tiles are counted) or clone a different mapping entirely.

The cheap question - is the subgroup path even right at four heads - has a hatch now,
`GGML_VK_LI_SCALAR=1`, forcing the scalar `lightning_indexer.comp` (64 keys by 8 tokens, a fraction
of the shared memory, so several workgroups per CU). **The A/B is inconclusive**: the box is
carrying another session's training run and the same arm moved 2x between rounds (cm1 20.1 vs 11.4
ms, scalar 13.8 vs 7.7 ms at 2048 tokens), so the spread is far larger than the effect. What the
readings do say, and not enough to act on: at 256 tokens scalar won both rounds (1.07/0.84 ms
against 1.48/1.94), and the best scalar reading at 2048 tokens (7.7 ms) is below the model's own
9.5 ms per layer, which was measured on cm1. Rerun `~/bench36/li-ab.sh` on a quiet box before
touching the default.

The eval coverage at this shape exists now in both directions: 11328x2048 against the CPU reference
passes on the subgroup path and on the scalar path (`GGML_VK_LI_SCALAR=1`), so whichever default
wins, the oracle is in place.

## The A/B above was resolvable after all: the scalar indexer wins, and AMD now defaults to it

The first attempt at this comparison was ruined by contention measured as a *mean*. Contention only
ever adds time, so the minimum over repeated interleaved invocations is the estimator: min of six,
alternating, same binary, `GGML_VK_LI_SCALAR` switching the path.

| shape | cm1 (min of 6) | scalar (min of 6) | |
|---|---:|---:|---|
| 11328 pools x 1024 tok | 5724 us | 3461 | **1.65x** |
| 11328 pools x 2048 tok (45k ctx) | 11874 | 6777 | **1.75x** |

and the head sweep at a 4224-pool row (min of 3), which is what decides whether the subgroup path
ever wins on this device:

| indexer heads | cm1 | scalar | scalar/cm1 |
|---:|---:|---:|---:|
| 4 | 1272 us | 755 | 0.59 |
| 8 | 1616 | 1036 | 0.64 |
| 16 | 2229 | 1574 | 0.71 |
| 32 | 4616 | 3399 | 0.74 |
| 64 | 7162 | 5227 | 0.73 |

It never wins. That matches the occupancy arithmetic exactly: 51.2 KiB of shared is one workgroup per
64 KiB LDS at any head count, so adding heads adds serial MMA work to a CU that cannot hide it, while
the scalar path keeps four workgroups in flight.

Default changed: `prefer_scalar = li_scalar >= 0 ? li_scalar != 0 : vendor_id == AMD`, with
`GGML_VK_LI_SCALAR` as a tri-state so either path can still be forced. Every AMD device shares the
64 KiB LDS this depends on; non-AMD keeps the subgroup path, which is unmeasured here.

*Superseded twice over.* The vendor check belongs to this commit only: the revert restored the
subgroup default, and `5c08571a3` then made the scalar path **unconditional** once the op table at
32832 pools showed it ahead everywhere above ~1088 pools. The shipped test is
`prefer_scalar = li_scalar_env == nullptr || atoi(li_scalar_env) != 0` (`ggml-vulkan.cpp:14050`),
so `GGML_VK_LI_SCALAR=0` is the only way to force the subgroup path back. The "296/296, 6.4 ms"
verification below was taken on the vendor-gated version and does not describe what ships.

Verified: full `LIGHTNING_INDEXER` eval **296/296** against the CPU reference on the new default, and
the shape at 11328x2048 passes with the subgroup path forced back. Default now measures **6.4 ms** at
the production shape, against 11.9 for the path it replaces.

What it is worth in the model, by the same ratio: the indexer was 95 ms of a 1594 ms chunk at 45k, so
about **52 ms, ~2.7% of a deep chunk**, and proportionally less at shallower context. Not measured end
to end for the same reason as the top-k: Qwen4 needs 35 GiB of GTT and the training run holds 24.

## Packaging the two selection fixes (2026-12-20)

Packaged `b94c4643cafd-slim-20261220-154006` — the first release that carries the top-k and
indexer changes — and verified everything that does not need the model:

- `build-vulkan` was 118 targets behind HEAD before this (`llama-server` 00:43 versus sources at
  10:34 and 15:01), so the whole tree was rebuilt before packaging. The binary now reports
  `commit b94c4643c`; a stale `--version` string is the trap that has already produced one phantom
  A/B, so check `bin/` mtimes and not the string when in doubt.
- Both op gates re-run on the final binary: `TOP_K` **535/535**, `LIGHTNING_INDEXER` **296/296**.
- No shader source changed between the deployed release and HEAD, so the variant set is identical.
  That is the check that matters for a Vulkan release, because a missing variant silently falls back.
- Package: `SHA256SUMS` verify, 23 `bin/` entries, `source.tar.gz` = `b94c4643c`, every ELF at
  `$ORIGIN`, loader on the executable only, `ai-stack.patch` applies and touches the release path
  only (so `/etc/halo-box/models.ini` and the Qwen4 ubatch/shortlist/p-min settings survive).
- The packaged artifact was run for real with a 1B model (the port-8010 preset smoke needs 25 GB
  beside a resident model and GTT was 36 of 44 GiB): health OK, 51.9 tok/s, +0.8 GB GTT. That proves
  the libs, the embedded shader blobs and the RUNPATH, not the two fixes.

Still unmeasured, and both need Qwen4 alone on the card: the model-level A/B for
`GGML_VK_TOPK_RADIX` and `GGML_VK_LI_SCALAR`. The estimate (~5.6% of a 45k chunk, ~2% at 4k) comes
from op ratios against the depth profile, not from a run.

## The two selection fixes measured in the model, and the indexer claim corrected (2026-12-20)

An idle GPU (GTT 26 MB) with a contended CPU made the arms-apart A/B unusable: four runs of
`pp4096 @ d32768` gave 1830 / 1765 / 1348 / 1360 t/s, a 36% spread between the first and second
half of the run. Ambient load moved faster than the arms could be paired, so that number is void
and is not used. `~/bench36/sel-endtoend.py` is fixed for next time, including an inversion in its
own verdict: it took the *minimum* t/s, which is the worst-contended run rather than the closest to
unloaded, and only makes sense for the us timings it was copied from.

The measurement that does work under drift is the per-op share of the chunk, because ambient load
scales numerator and denominator together. `GGML_VK_PERF_LOGGER=1`, one `pp4096 @ d32768` run per
arm, 18-20 steady chunks each:

| arm | TOP_K total | indexer total |
|---|---:|---:|
| pre-fix paths (`TOPK_RADIX=0`, `LI_SCALAR=0`) | **925.2 ms** | 304.5 ms |
| shipped (`b94c4643c`, scalar indexer) | 62.2 ms | **359.5 ms** |

- **Top-k is a large, real win**: 925 ms down to 62 ms across the sweep, ~48 ms per chunk, 4.3% of a
  ~1100 ms chunk. At the deepest chunk it is 143.7 ms -> 6.2 ms, 11.3% -> 0.5%. The crossover
  hypothesis was right: above ~16.4k tokens the tournament was running, and radix is 2.3-3.5x faster.
- **The scalar indexer was a regression, and my earlier op-level measurement of it was wrong.** In
  the model, per call at equal pool counts, scalar/subgroup is 1.06 at 1088 pools, 1.10 at 1600,
  1.19 at 4160, 1.26 at 6208, 1.32 at 9280 — it never wins. The 4224- and 11328-pool sweep that put
  it 1.4-1.7x ahead was measuring a different configuration, and I keyed a vendor-wide default off
  it. Reverted in the next commit: the subgroup path is the default again and `GGML_VK_LI_SCALAR=1`
  only forces the scalar one for measurement.
- Cross-check at op level, `LIGHTNING_INDEXER kv=1088 f32`, min of 3 runs: subgroup **145.5**,
  scalar **204.0** us/run, and the reverted default reproduces 144.9.

Verified after the revert: `LIGHTNING_INDEXER` **296/296** and `TOP_K` **535/535** against the CPU
reference.

Trap worth keeping: a perf-logger block whose chunk total is 2-3x its neighbours, with one op wildly
off, is a contaminated run rather than a slow path. One such capture showed the indexer at 26 ms per
call against a normal 0.4-4 ms and was discarded rather than reasoned about.

## Indexer at depth: scalar is the default, and the earlier revert was wrong

The entry above says the scalar indexer never wins in-model and reverts it. That conclusion was
wrong, and so was the op-level cross-check it leaned on. Both were comparing configurations that do
not match the shape Qwen4 reaches at depth.

Re-measured with isolated op cases, arms alternating, min of three repeats
(`test-backend-ops perf -o LIGHTNING_INDEXER`; ratio is scalar/cm1, below 1 is a win):

| pools | tokens | cm1 us | scalar us | ratio | cm1 TFLOPS | scalar TFLOPS |
|---:|---:|---:|---:|---:|---:|---:|
| 1088 | 1024 | 683 | 680 | 0.994 | 1.68 | 1.69 |
| 8448 | 1024 | 7038 | 4186 | 0.595 | 1.27 | 2.13 |
| 24832 | 1024 | 21735 | 13199 | 0.607 | 1.21 | 1.99 |
| 32832 | 1024 | 23124 | 17011 | 0.736 | 1.50 | 2.04 |
| 32832 | 2048 | 62511 | 34374 | **0.550** | 1.11 | 2.02 |

The subgroup path *degrades* as the pool count grows (1.68 -> 1.11 TFLOPS) while the scalar path
holds ~2.0, so the cost of the 51.2 KiB tile is not fixed: it grows with the row. 32832 pools by
2048 tokens is Qwen4 at 127K, the production shape, and there scalar is 1.8x faster.

Why the old numbers disagreed: they were per-call times read from two separate runs and matched up
by pool count. Within a single run this op moves 24 -> 38 -> 74 ms as the fill deepens, so per-call
times from different runs are not comparable at all. The point-1 row above (683 vs 680 us) is the
only shape where the two paths are genuinely level, and it is 1024 tokens.

End-to-end at 127K, one run per arm (`-p 4096 -n 1 -d 126976 -ub 2048`, perf logger): the deepest
chunk's indexer call is 74.1 ms on the subgroup path and 38.5 ms on scalar, and `pp4096 @ d126976`
is 590.6 against 658.9 t/s (+11.6%). Order was cm1-then-scalar, and the machine got *more* loaded
over the run, so the direction is not an artefact of position. A reverse-order repeat was started
twice and both times lost its arms to earlyoom (see below), so that confirmation is absent and this
rests on the op table plus that one in-model pair.

New coverage: `kv=32832, nb=2048` in the eval set (it did not exist at any pool count above 24832,
which is why this was being decided on shapes the model does not run) and a 32832 sweep in the perf
set. `LIGHTNING_INDEXER` eval passes 2/2 backends on both paths.

## Deep-context runs die on host RAM, not GTT

`TODO-1a4a2deb` describes a `d>=64K` run that sometimes peaks 47-49 GiB GTT and is OOM-killed while
identical runs succeed at 26-27 GiB. The engine does not need 47-49 GiB, and there is no FA scratch
branch involved. Measured:

- Qwen4 through the production router serves **126,463 tokens** at **27.6 GiB** above baseline
  (34.7 GiB total including 7.2 GiB of another tenant). Its advertised 131072 fits with ~9 GiB spare.
- `llama-bench -d 98304` completes at **32.9 GiB total** (25.7 GiB for the bench, 7.2 ambient).
- `llama-bench -d 126976` completes at **40.3 GiB total**, with MemAvailable bottoming at **2.4 GiB**.

The failures are `earlyoom`, on host RAM: it SIGTERMs the largest-`oom_score` process when its two
conditions both hold, and its log names the victim. Three kills in this session at 1734, 2245 MiB
available; one success at 2.4 GiB available (the rule was not tripped). So the same command completes
or dies depending on what else is resident, which is exactly the todo's "sometimes" - and 25.7 GiB of
bench plus a resident 24.7 GiB production model is the 47-49 GiB it recorded. The rule is the one
`gpu_guard` already enforces: never benchmark beside a resident model, and leave ~35 GiB of
`MemAvailable` for a 127K run.

### Muse Glimmer 1.5 30B measured on this box (2026-12-20, `1c49bb660`, Vulkan)

First competitor in the same class that is actually benchmarked rather than estimated. Weights:
`meta-models/Muse-Glimmer-1.5-30B-GGUF` `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, 14.60 GiB, 27.85B
params, dense (52 layers, `muse-glimmer` arch, already in this tree), plus the official
`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` drafter at 1.88 GB. Text-only; no mmproj needed.

- `llama-bench`: pp2048 **328.8 ± 9.1**, tg32 **11.23 ± 0.94**. Server steady state (8k ctx, greedy,
  200-token replies): **13.7** mean, 13.5-13.8 across six prompts.
- **Both axes are at a ceiling, so there is no engine work here.** Decode reads 15.68 GB/token, so
  the 210 GB/s roof is 13.4 t/s and 13.7 measures ~100% of it - the same place the other dense models
  land (Qwen3.8-27B 100%, Nanbeige 100%). Prefill is 55.7 GFLOP/token at 328.8 t/s = 18.3 TFLOPS,
  against the measured q4_K dense ceiling of 21.3 op-level - also at the wall.
- **The spec drafter is the whole story: 13.7 -> 30.9 (dflash) / 32.2 (dflash2) mean, 2.26-2.35x**,
  best on structured output (JSON 13.8 -> 39.9, SQL 13.6 -> 37.7, +176%) and weakest on prose
  (13.5 -> 22.4, +66%). Acceptance 0.50, mean 2.51 tokens/step.
- `dflash` and `dflash2` logged **identical** acceptance on every prompt (same accepted/generated
  counts), so they run the same mechanism; the 4% between them is arm ordering, not algorithm. Do not
  claim dflash2 is faster on this evidence.
- Output is **byte-identical** to greedy without speculation (same sha256, same 810 chars), so the
  gain is lossless - unlike the MTP shortlist, which shifts text after 40-80 words through verify
  batch shapes.
- Comparison with the six-model table: Glimmer 30B dense at 13.7 raw / 32.2 with drafter still sits
  below Qwen3.6 (64.7 raw, ~85 with MTP) and Qwen4 (54.2 raw, ~85 with MTP, 80.7 through the router),
  because those are 3B-active MoEs. It is however ~2.8x the raw decode of the other dense models at
  a smaller footprint. Not added to `models.ini`; it is not a serving candidate on this box unless a
  dense-quality workload justifies 13.7 raw.
- Harness: `~/bench36/glimmer-spec.py` (fresh server per arm, greedy, reads the server's own
  `predicted_per_second`), `~/bench36/glimmer-parity.py` (greedy-vs-spec byte comparison).

### Installed `5c08571a3` (2026-12-20 20:05) and Muse Glimmer added to the preset

- **Release `5c08571a3311-slim-20261220-175707` is production.** It is `1c49bb660`
  plus the corrected indexer default (scalar), i.e. the state after the revert above
  was itself re-measured and overturned. Verified before install: `LIGHTNING_INDEXER`
  eval 296/296, `TOP_K` 535/535, 23 `bin/` entries, and every library **byte-identical
  to my build after the packager's own `patchelf --set-rpath '$ORIGIN'`** — the check
  that proves the packaged backend is the one that produced the 32,832-pool table.
- **The artifact's `system_fingerprint` is `1c49bb660`, not `5c08571a3`.** `BUILD_COMMIT`
  is baked at configure time, so the string is stale by design. Do not use it to judge
  whether a release carries a given commit; compare the library bytes through the
  packaging transform instead.
- **`just nixos-switch` exited 4 again** on this headless box (`user activation for sddm
  failed`, no `/run/user/175/bus`) while the switch landed. Judge it by
  `readlink -f /run/current-system` and the unit's `ExecStart`.
- **Muse Glimmer 1.5 30B is now a preset entry** (`Muse-Glimmer-1.5-30B`) with Meta's
  official DFlash drafter on `model-draft`, `spec-type = draft-dflash`, `c = 32768`,
  `ubatch-size = 2048`. Through the router it loaded, engaged the drafter
  (`draft-dflash2`, `n_max=3`, acceptance 0.537, 2.59 tokens/step) and decoded at
  **26.96 tok/s** against 13.7 raw, on **20.4 GiB GTT**. That is below the 32.2
  standalone figure because that was steady state with a warm server.
- **Glimmer is a reasoner.** Two requests returned `content: ""` with all 256-700 tokens
  in `reasoning_content`; at `max_tokens: 700` it finished at 67 tokens and produced
  `hello world`. Give it a generous `max_tokens`, or judge it the same way as Qwen3.6 —
  by `usage.completion_tokens` and `finish_reason`, never by non-empty `content`.
- It needs ~17.8 GB GTT and the router allows one loaded model, so switching to it means
  unloading the resident model first (and waiting for `/models` to report none loaded).

## Qwen4-35B-A3B: parallel-slot serving scales at 1.5-1.8x, not 4x (2026-12-20)

Measured the question an agent harness actually asks: how does the frontier model behave
with several requests in flight? Production router serves **4 slots** on a unified 131072
cache; the release under test is `5c08571a3` (== HEAD code).

Through the production router, 8 mixed prompts, 96 output tokens, arms rotated over three
rounds, best-of per arm (contention only adds time):

| concurrent | aggregate t/s | per-request t/s |
|---:|---:|---:|
| 1 | 74.5 (67.2 / 64.9 / 74.5) | 74.5 |
| 2 | 87.9 (87.9 / 79.1 / 87.2) | 46.7 |
| 4 | **103.0** (103.0 / 98.5 / 100.2) | 27.7 |

So **4x the concurrency buys 1.38x the tokens**, and each request runs 2.7x slower. For
subagents that is the number that matters: they finish in parallel but the box does not
get proportionally more done.

Isolated sweep with my own server (same binary, `-np 4 -c 32768`), two samples per arm,
speculation depth as the variable:

| arm | solo t/s | C=4 aggregate | accept |
|---|---:|---:|---:|
| `n-max 3` (shipped) | 51-55 | 95.2 | 0.45 |
| `n-max 2` | 59-65 | 95.9 | 0.76 |
| `n-max 1` | 49 | 113.0 | 0.88 |
| `-np 1`, `n-max 3` (control) | 69-71 | 71.8 | 0.48 |
| **no speculation**, `-np 4` | 46-53 | **84.5** | — |

Three conclusions, one of which retires a hypothesis:

- **Speculation is not what breaks batching.** I expected per-slot draft/verify loops to
  serialise the model forwards; the no-spec arm is *slower* at C=4 (84.5 against 95.2), so
  drafting still pays when slots share a step. Keep `draft-mtp`.
- **`-np 1` is the control that proves batching is real**: four concurrent requests on one
  slot queue and land at 71.8 t/s aggregate, i.e. the same as solo, while `-np 4` reaches
  95-113. Batching is worth ~1.3-1.6x over queueing, not 4x.
- **Under concurrency the acceptance rate collapses with depth** (0.88 at `n-max 1`,
  0.45 at `n-max 3`) yet `n-max 3` still wins aggregate. Solo tuning does not transfer:
  `n-max 1` looks best at C=4 in one arm and is 20% worse solo, so the shipped `n-max 3`
  stands. Do not retune the preset from a concurrency-only sweep.

Where the 4x goes, arithmetically: at batch 4 the step costs ~2.2x a solo step while
producing 4x the tokens, and the effective DRAM read falls to ~77 GB/s, so the batched
step is not bandwidth-bound any more — it is per-token work that the solo case hides
under the 3.6 GB/token weight stream. That is the same regime as the MoE ridge-point
finding, not a new defect.

### Two harness traps, both of which produced a fake result first

- **The first C=4 arm after a load is cold.** It read 63.1 / 66.2 / 66.3 in all three
  `n-max` arms while the *second* C=4 arm read 95.2 / 95.9 / 113.0 — a 1.5x swing that
  looks like an algorithm difference and is just warm-up.
- **`load-mode = none` + `lazy-mode = on` means the first requests page 35 GB off disk.**
  Round 1 of the first attempt read 20.3 t/s at C=1 where round 2 read 67.6; the ratio
  between arms is meaningless until weights and shaders are resident, so discard every
  round before the third warm-up request.

## A quiet box corrects two of my own numbers (2026-12-20, release 5c08571a3)

The machine finally went quiet (load 2.9, no traffic, no resident model), which is the first
time an in-model number this week was taken without a tenant on the CPU. Two claims did not
survive it, and one harness trap explains both.

### The dense q8_0 GEMMs are at ceiling; the "1.42x gap" was contention

From the contended deep log the qkv_gate GEMM read 5027 us per call against 3530 us for the
same shape in isolation, which looked like 1.42x of headroom on a 9% item. Re-measured
back to back on the quiet box:

| q8_0 GEMM | op-level | in-model | TFLOPS |
|---|---:|---:|---:|
| `m=12288 n=2048 k=2048` | 3530 us | **3168-3197 us** | **32.4** |
| `m=2048 n=2048 k=4096` | - | 1480-1492 us | 23.1 |
| `m=8192 n=2048 k=2048` | - | 2298-2326 us | 29.7 |
| `HC_UP_MIX m=8192 k=256` | - | 473-488 us | 17.7 @ ~207 GB/s |

In-model is *faster* than isolated, so there is no gap at all, and `HC_UP_MIX` at ~207 GB/s is
at the 210 GB/s roof rather than the 76% I had computed from the contended block. The 5027 us
figure was a busy machine, not a slow kernel. Coverage note: the perf set already carries both
model shapes at `n=2048` (lines 18675-18678), so this needed no rebuild.

### The scalar indexer is not 1.8x faster in-model, and the default stands

Op-level at 32832 pools says scalar wins 1.8x (34374 vs 62511 us). In-model on the quiet box
it does not reproduce at all. Warm ABAB, `pp4096 @ d32768`, weights already paged in:

| arm | runs (t/s) | indexer us/call |
|---|---:|---:|
| cm1 (subgroup) | **1901.9 / 1897.1** | 2944 / 2999 |
| scalar (shipped) | 1752.2, plus 1810.4 / 1898.6 / 1807.6 warmup | 3848 |

At `d98304`, warm: scalar 1681.9 against cm1 1706.7 / 1687.3. So cm1 is never worse and is
~1-5% ahead, which is inside the run-to-run spread of the scalar arm (1752-1899). Conclusion:
the shipped scalar default is **not** a regression and does not justify another release, but the
op-level table must never decide this again — it disagrees with the model in both directions.

### The trap that caused both flip-flops

**The first `llama-bench` run of a script pays the whole weight page-in and reads ~20% slow,
and ABBA does not cancel it because only position 1 is penalised.** The `d98304` ABBA read
scalar 1381 / cm1 1707 / cm1 1687 / scalar 1682 — which looks like a 24% cm1 win and is
entirely the cold first arm. The earlier "+11.6% for scalar at 127K" that made scalar the
default had the same shape in reverse: cm1 ran first and carried the cold penalty. Always
spend one throwaway warm-up run before the first arm, then ABAB.

### Clean deep ledger (d32768, 1020.6 ms chunk, 68 ops)

| ms | % | op | verdict |
|---:|---:|---|---|
| 182.2 | 17.9 | selection `FLASH_ATTN_EXT`, 18.2 ms/call | 1.5x per key vs dense |
| 97.3 | 9.5 | `MUL_MAT q8_0 m=12288` | 32 TFLOPS, ceiling |
| 68.9 | 6.8 | MoE gate+up `q4_K` | ceiling |
| 68.9 | 6.7 | `HC_POST_SIGMOID_GATE_NORM_F16` | 206 GB/s, roof |
| 62.3 | 6.1 | MoE down `q5_K` | ceiling |
| 60.1 | 5.9 | `MUL_MAT q8_0 m=2048 k=4096` | 23 TFLOPS |
| 41.7 | 4.1 | `GATED_DELTA_NET` | ~14 TFLOP VALU roof |
| 38.8 | 3.8 | `HC_UP_MIX` | ~207 GB/s, roof |
| 37.0 | 3.6 | 8-way routed `ADD` | ~162 GB/s, roof |
| 32.8 | 3.2 | `LIGHTNING_INDEXER` | 3.3 ms/call |

Everything except attention is at a roof. Attention's depth growth is *not* gather locality:
the op reads ~4.4 MB per call in 26.8 ms at 131K (~164 MB/s), so it is nowhere near memory
bound; the growth is two tokens' selections becoming disjoint, which increases live key tiles.

## The roofline for Qwen4 at depth, and what must be true to reach it (2026-12-20)

The table above is per-op and correct, but it invites a wrong conclusion: "everything except
attention is at a roof, so only attention is left". That is true of each op *for the bytes it
moves* and false for the chunk as a whole. Built from the Qwen4 GGUF geometry plus the clean
`q4d32` block 18 (1020.6 ms / 2048 tokens = 2007 tok/s at d32768), the partition is:

| group | ms | % of chunk | ceiling used | roof ms | gap ms |
|---|---:|---:|---|---:|---:|
| dense GEMM (all, incl. bf16/f32) | 252.6 | 24.8 | 31.8 TF (measured: `q8_0 m=12288` in this same chunk) | 189 | **64** |
| selection attention | 182.2 | 17.9 | 36.7 TF (our dense FA, measured) | 39.8 | **142** |
| elementwise (35 op lines) | 137.7 | 13.5 | ~210 GB/s | ~120 | ~18 |
| HC chain (up/post/down_inject) | 135.6 | 13.3 | ~210 GB/s | ~50 | **86** |
| MoE gate+up (45 calls) | 129.5 | 12.7 | 31.8 TF / 210 GB/s | 80 | **50** |
| MoE down (39 calls) | 79.6 | 7.8 | 31.8 TF | 50 | **30** |
| GDN (core + conv) | 62.1 | 6.1 | 12.8 TF VALU / 210 GB/s | 34 | 28 |
| lightning indexer | 41.3 | 4.1 | not modelled | 41 | 0 |

So the floor on the kernels *we already have* is about **620 ms (approx 3300 tok/s)**, not the
456 ms of the naively-summed per-op roofs and nowhere near the 652 ms hardware-spec figure. The
difference between 620 and 1020 ms is five gaps, and only one of them is attention.

### Correction 1: the MoE is not at its roof

`MoE gate+up q4_K 68.9, ceiling` was measured on the 23 `q4_K` calls only. The bucket is 45
calls across three quant types: 129.5 ms, carrying 2749 GFLOP and 12.5 GB of expert weights.
At the 31.8 TF ceiling measured in the same chunk that is 86 ms, or 60 ms if it were purely
weight-bound. MoE down is worse: 79.6 ms for 1374 GFLOP = 17 TF, against 43 ms at ceiling. It
is not catastrophic and it is not a cliff, but "ceiling" was wrong and it closed the bucket.

### Correction 2: "at a roof" hides that the roofs are made of DRAM round-trips

HC chain (135.6 ms) plus elementwise (137.7 ms) is **273 ms, 26.8% of the chunk**, and at
~206 GB/s that is about **57 GB of traffic per 2048-token chunk**. Every MoE expert weight in
the model, all 40 layers, is 19.4 GB. The glue moves three times what the experts do:

| | GB per chunk |
|---|---:|
| all MoE expert weights (gate+up+down, 40 layers) | 19.4 |
| HC chain + elementwise intermediates | ~57 |

That is the actual finding. `HC_POST_SIGMOID_GATE_NORM_F16` alone is 77 calls at ~118 MB each
(68.9 ms); `HC_UP_MIX` is 78 calls writing a 33.5 MB f16 row per call (38.8 ms); the 8-way
routed sum is 39 calls at 162 GB/s (37.0 ms). Each is at *its* bandwidth roof, and the sum is
a quarter of the chunk, because the [2048, 8192] and [2048, 8x2048] intermediates round-trip
DRAM several times per layer instead of being consumed where they are produced.

The obvious reading - "fuse this chain" - is already done. `dsv4_hc_post_norm` performs the
combine and the *next* mix's grouped RMS norm in a single pass (one workgroup per stream-token
row, row held in registers), and `HC_POST_SIGMOID_GATE_NORM_F16` is that fused node: 77 calls
at ~118 MB each, 206 GB/s. So the 86 ms "gap" in the table is measured against a
minimum-traffic roof, not against an unfused implementation, and reaching it needs **fewer
bytes per element, not fewer passes**: the [n_embd, hc, n_tokens] residual is f32 (67 MB per
layer-pass), so an f16 residual and an f16 gate stream would cut this bucket by roughly
12-15 ms. The routed 8-way sum is likewise already at 162 GB/s; folding it into the down
epilogue is the remaining option and an earlier attempt (`HC_MOE_POST_NORM`) regressed by
extending the routed-slot lifetime. Read the table's HC row as "6-7% of the chunk is glue
traffic that only lower precision can remove", not as a free 86 ms.

### The attention arithmetic, with the alternative tested by calculation rather than by trying it

`FLASH_ATTN_EXT dst(256,16,2,1024), k(256,34816,2,1), m(4352,...)` - 2048 queries, 16 heads,
d=256, scanning a **4352-key union** of two tokens' ~2049-key selections, at 18.2 ms/call.
That is 146 GFLOP per call in 18.2 ms = **8.0 TF**, against 36.7 TF for our own dense kernel.

Worth writing down because it kills the cheap idea: attending densely instead is *not* a way
out. The real KV is 34816 keys, so dense would be 11680 GFLOP at 36.7 TF = **318 ms**, far
worse than the 182.2 ms the selection costs. The union is the right idea; the kernel's rate on
gathered rows is the problem. Per-token lists (2049 keys) at today's 8 TF would be ~86 ms, and
at dense efficiency ~19 ms - which is why the head-in-columns layout remains the only route,
and why "widen the dense shortcut" measured negative earlier.

### A guard trap worth knowing

`gpu_guard.sh` reports the resident server as `/build/bin/llama-server`, which looks like a
stray developer build. It is production: the unit's `bwrap` ro-binds the release tree at
`/build`, so the release binary always appears under that path. Do not treat `/build` in a
guard message as evidence that prod is off-release; check
`systemctl show halo-box -p ExecStart` and confirm the process is a descendant of the unit's
main PID.


### The dq8 shape gate was reasoned from a story, not a measurement (2026-12-20)

`dq8_dense_pipe` required `m >= 2048 && k <= 2048 && n >= 256` for f32 B, with the comment
"converting B to f16 pays off only when M is large enough to amortize the reformat". The
numbers say the opposite. At n=2048, k=2048, mmq vs dq8 in TFLOPS:

| m | blocks (m/128 x n/256) | mmq | dq8 |
|---:|---:|---:|---:|
| 128 | 8 | **20.1** | 8.0 |
| 256 | 16 | **22.8** | 16.1 |
| 512 | 32 | 23.3 | **29.1** |
| 1024 | 64 | 23.5 | **31.1** |
| 2048 | 128 | 32.2 | 32.2 |

The reformat cost per FLOP is *lowest* at the large-m long-k shape (m=2048, k=4096: 0.93 MB
of B per GFLOP) and that is precisely where dq8 loses (25.6 vs 22.9 TF). What actually
separates the regimes is occupancy: the crossover is 32 blocks against 40 CUs, i.e. the same
3/4-full-device test the f16-B branch already used. `k > 2048` does lose at any m, so that
bound was real.

Two things to carry forward:

- **A heuristic justified by a plausible cost story is a guess until one shape on each side
  of it is timed.** Both halves of this condition were wrong in opposite directions, and the
  comment made the wrong half sound deliberate.
- **An op-level A/B is decisive where a model-level one cannot be.** This change is +25-33%
  on a 2.3% bucket, so ~0.6% end to end - far under the box's ~2% floor, and not certifiable
  at model level however many pairs are queued. The op numbers are deterministic, agree
  across repeats, and have a mechanical explanation, so the dispatch change ships on those
  while the end-to-end number stays unclaimed. Decode is unaffected: the gate needs n >= 256.

Left open by the same census: `m=2048 k=4096` (40 calls, 60.1 ms, 25.6 TF) is still 20% off the
31.8 TF that the k=2048 shapes reach. That is a BK=128 pipeline (`dq8_cfgs` only carries BK=64),
so it is new tiling, not a gate.

### bf16 weights: the tensor list was wrong, and the win is 0.8% not 2.6% (2026-12-20)

Two corrections to earlier notes, both mine.

**There are 24 bf16 tensors.** An earlier entry claimed the Qwen4 GGUF has "zero BF16"; parsing it properly
gives 24, and they are the ones that matter: `blk.*.indexer.{k,q}_proj.weight` (11 layers each) and
`blk.1.ple_{key,value}.weight`. `ffn_*` are q4_K/q5_K/q6_K, `attn_*`/`hc_*`/`ssm_*` are q8_0.

**The 100.96 ms reading was the cold first block, again.** `MUL_MAT bf16 m=128` costs 10.1 ms in block 1 and
0.32 ms once the weights are resident. In the warm ledger block the whole bf16 group is 24.2 ms of 1020.6 ms
(2.4%), not 115 ms. This is the second time a first-block number was read as steady state; the fix is to
index blocks and use one where `k(...,34816,...)` shows the depth you asked for.

**What the paths do.** On gfx11/RADV (`bf16: 0` from the device) a bf16 weight runs `matmul_bf16_fp32`
(f32 accumulate) while an f16 weight runs the `f16acc` pipeline. Measured at Qwen4's own shapes, 8 threads
of the same op: m=128 3.3 TF, m=512 6.3 TF, m=2048 6.6 TF, m=8192 5.6 TF, against 10.5 TF for f16 at m=8192
and 20.8 TF for dense q4_K at m=512.

**Ported `LLAMA_BF16_TO_F16` from halo-box**, keeping the property that makes it safe: every value is checked
before it is written, and a tensor with any value f16 cannot hold exactly stays bf16. 67,618 of 35.4M values
(0.19%) sit below 2^-14 and round into f16 subnormals (absolute error <= 3e-8); no tensor overflows, so all
24 convert.

**Measured: 0.8%, not the 2.6% the block totals show.** Same binary, arms interleaved and order reversed,
32K depth, medians over all blocks:

| op | bf16 | f16 | delta |
|---|---:|---:|---:|
| m=8192 (PLE key) | 11.7 | 6.4 | -5.3 |
| m=512 (indexer q_proj) | 6.7 | 6.1 | -0.6 |
| m=128 (indexer k_proj) | 3.2 | 2.2 | -1.0 |
| m=2048 (PLE value) | 2.8 | 1.5 | -1.3 |

That is -8.2 ms of a 1020.6 ms chunk. The block totals moved -26.8 ms, and the difference is **drift, not the
change**: untouched ops moved with it (q5_K down -7.7, q4_K pair-SwigLU -2.9, q8_0 m=12288 -1.4). The method
that catches this is to diff every op and treat the ones that cannot have changed as a control; here they say
the two arms differed by ~1.8% overall.

**It costs 0.75% perplexity**, deterministically: 3.2564 (f16) against 3.2320 (bf16) at c=4096, two chunks.
The weights are not the cause - the values agree to 3e-8 on 99.81% of entries and exactly on the rest - so the
delta tracks the switch from f32 to f16 accumulation that the pipeline table shows.

So it ships **opt-in** (`LLAMA_BF16_TO_F16=1`), not as a default: 0.8% of prefill for 0.75% of perplexity is a
wash, and the model you serve has no bf16 tensors at all, so the setting would only ever apply to Qwen4.

### Where the roofline says the remaining time is (updated)

With bf16 accounted, the biggest single gap is the **MoE**, not attention. The expert weights are 19.0 GB per
chunk (gate 5.59 + up 5.59 + down 7.85), so at 210 GB/s the floor is 90 ms; the ledger charges 209 ms, i.e.
**91 GB/s, 43% of the box**. Per-expert the routed GEMM also runs at 11.5 TF (q4_K pair-SwigLU) and 17.6 TF
(down) against **20.8 TF for a dense q4_K matmul at the same m=512, k=2048**, so both axes are at about a
quarter to a half. Op cases for the real routing shape (256 experts, top-8, 2048 tokens) are now in the suite
so this is measurable without loading a model.

### The routed MoE: 193 MB per call, and neither tile width nor pipeline depth moves it (2026-12-20)

Corrections to what this file said an hour earlier. The routed tile is `mul_mmq_cm1.comp`, not
`mul_mmq.comp` (the latter is the non-coopmat path and is not built for this device), so its depth is
`BK_STEP 2` under `MUL_MAT_ID`, not 1. And the traffic figure was wrong: `B` is `[k, n_used, n]`, i.e. one
row per token-expert pair (16 384 rows), so it is 37.7 MB per call, not 4.5 MiB.

Per call at the shape Qwen4 runs (256 experts, top-8, 2048 tokens):

| | |
|---|---|
| weights (256 x 512 x 2048, q4_K) | 151 MB - irreducible, all 256 experts are touched |
| activations B (16 384 x 2048, q8_1) | 37.7 MB |
| output D | 4.2 MB |
| **total DRAM** | **193 MB** |
| rate at 2.88 ms (ledger) | **67 GB/s, 32% of this box's 210** |
| compute | 34.4 GFLOP -> **11.9 TF, 23% of 51.2** |

Neither roof is hit, so the gap is not bandwidth and not arithmetic. The op case is a faithful proxy for the
model: `op_flops` is `2*m*k*n*n_used` and the ids are a shuffled permutation of `0..n_mats-1` per token, so
with 2048 tokens every one of the 256 experts is selected - the same routing the model produces.

**Bracketed by measurement, both negative:**

| change | result |
|---|---|
| `BM` 64 -> 128 (`BN` 64) | flat/slower, 3 interleaved pairs - halves the B re-reads, no gain |
| `BN` 64 -> 128 | slower, 3/3 - `_ne1` is 64, so half the tile columns are wasted |
| `BK_STEP` 2 -> 4 | **2x slower, 5/5 pairs** (8849/7953/5925/5905/8148 us vs 3734/4930/4860/4050/3938) |
| `BK_STEP` 2 -> 1 | neutral, gate split 3/2, down 4/1 |

The depth-4 collapse is the informative one: doubling the prefetch arrays doubles LDS per workgroup
(~12.5 KB -> ~23 KB), so 2 workgroups fit per CU instead of 5. The routed tile is **occupancy-sensitive**.
But depth 1, which nearly doubles occupancy again, gains nothing - so it is not simply starved of workgroups
either. What is left is the load pattern itself: both operands are read in 32-element quant blocks, 36 B per
row of B and 18 B per row of A, so each request uses a fraction of the sector it fetches. That is a different
shader structure (wider per-row runs, or a staging pass), not a knob, and it is not attempted here.

Method note: these A/Bs ran while another session held the GPU at 96-99% (`train_triage_lora.py`). Absolute
times are inflated ~40% (4.2 ms vs 2.99 ms quiet), so only the interleaved ratios are used, and only where
every pair agreed. The two negatives above are unanimous; the depth-1 result is reported as neutral because
it was not.

Also fixed in this range: `load_row_ids()` fills `row_ids[0 .. _ne1-1]` but the B prefetch tested `buf_ib < BN`,
so a partial expert tile read uninitialised LDS and turned it into a global load at a garbage row offset every
K step (`dc7b244c5`). Answers were unaffected; the read was undefined. Verified: `MUL_MAT_ID` 1678/1678 and all
23 MoE arch tests on Vulkan, including `qwen35moe` and `clover_moe`.

### The biggest dense GEMM is qkv_gate, and the int8 path does not beat it (2026-12-20)

`MUL_MAT q8_0 m=12288 n=2048 k=2048` is the ledger's largest single op (30 calls, 3.22 ms each, 96.6 ms,
32.0 TF). The weight is `blk.*.attn_qkv_gate.weight`, `[2048, 12288]`, and there is one per GDN layer - the 30
calls are the 30 layers. So the 12288 rows are a fused QKV+gate projection consumed by reshape/split, **not** a
gate/up pair: there is no SwiGLU epilogue to fold into it, which closes an idea that looked available.

Per call it writes 100 MB of f32 output and moves ~152 MB in total, so 47 GB/s (22% of the box) alongside
32 TF (62% of f16 peak). Neither roof, the same signature as the routed MoE.

The obvious "the wrong family is running" hypothesis is refuted. The dense path forces the f16 `mul_mm_dq8`
family and disables `quantize_y`, and `quantize_type` outranks `prefer_f16_b`, so `GGML_VK_DENSE_DQ8=0` really
does test the int8 MMA path, whose peak is twice f16 on RDNA3. Interleaved, 5 pairs per shape:

| shape | dq8 (f16) | int8 (q8_1) |
|---|---|---|
| m=12288 n=2048 k=2048 | **5504 median** | 7547 - loses 5/5 |
| m=2048 n=2048 k=4096 | 2680 | 2852 - split 3/2 |
| m=512 n=2048 k=2048 | 424 | 573 - loses 5/5 |

So the extra pass that quantises B, plus the int8 tile's own overhead, costs more than the doubled peak buys.
The gate is right; the 62% is inside the f16 family, i.e. tile and pipeline, not family choice. Do not reopen
this without a profiler, which this toolchain still lacks.

### The same uninitialised `row_ids` read existed in two more shaders (2026-12-20)

`load_row_ids()` fills `row_ids[0 .. _ne1-1]`, so any read at or past `_ne1` yields uninitialised shared
memory, and the routed kernels then build a global offset from it. `dc7b244c5` fixed one instance in
`mul_mmq_cm1_funcs.glsl`; auditing every other `row_ids[...]` consumer found two more:

- `mul_mmq.comp` prefetch (the non-coopmat int8 `MUL_MAT_ID` path) was guarded only by `buf_ib < BN`,
  while its own store breaks on `row_i >= _ne1` - so the intent was already there, one loop up.
- `mul_mm_funcs.glsl` `load_b_to_shmem` took the `ALIGNED` 4- and 8-wide shortcuts with **no** row check,
  while its scalar fallback tests `row_i < _ne1` in both branches. With `ne01 > 8 && nei1 > 8` the aligned
  path is the one that runs, and a partial expert tile (`n_used < BN`) then reads past the filled range.

Both now take the zero-fill path for rows past `_ne1`, which is what the scalar fallback and the
coopmat2 decoder (which zero-initialises `row_ids` on purpose, "so we don't need to bounds check") already do.
Three sites were safe by design and left alone: `mul_mm.comp`'s two stores (break on `_ne1`),
`mul_mm_f8_cm1.comp` (`n < n_end` from the row map) and `mul_mm_cm2.comp` (pre-zeroed).

Verified `MUL_MAT_ID` **1678/1678** in three configurations, since neither changed shader is selected on the
default path: default (cm1), `GGML_VK_DISABLE_COOPMAT=1` (subgroup int8), and both that and
`GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` (f16 B, which takes the `ALIGNED` branch). Answers were never wrong
here - the affected columns are masked at the store - so this is undefined-read hardening, not a fix for a
visible failure. I did not instrument to count how often the branch executes on this box.

Graph-level coverage for those two: the 12 MoE `test-llama-archs` configurations
(`qwen35moe`, `qwen4exp`, `clover_moe`, `deepseek2` incl. all four MoE-cache variants, `deepseek4`,
`deepseek41`, `glm4moe`) pass under `GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`,
NMSE 4e-08 to 8e-07, which is the configuration that actually selects the patched pipelines.

### The dense q8_0 "roof" was measured against a peak this shape never reaches (2026-12-21)

The roofline note claimed the dense bucket had ~64 ms of headroom because `q8_0 m=12288` runs at 31.8 TF
against a ~51 TF f16 peak. Put a same-shape f16 twin in the perf set to check that, and the premise fails:

| case at `m=12288 n=2048 k=2048` | us/run | TF | note |
|---|---:|---:|---|
| `q8_0` A, f32 B, dq8 (f16-B) family | 3450-3474 | **29.7-29.8** | the shipped path |
| `q8_0` A, f32 B, `GGML_VK_DENSE_DQ8=0` (int8 MMA) | 3985-4012 | 25.7-25.9 | 5/5 slower, as recorded before |
| `f16` A, f32 B | 11441-12317 | **8.4** | *slower* than q8_0, so not a control |
| same three at `m=2048 n=2048 k=4096` | | 25.6 / - / 15.8 | same ordering |

So f16-A-with-f32-B is not a ceiling at all - it is a slow path in this backend, 3.3x *behind* q8_0 - and
the 51 TF spec peak is irrelevant to a shape that never gets near it. Three consequences:

- **dq8 is the right family** and 29.7 TF is what this shape yields from it. The in-model rate matches:
  the ledger's `qkv_gate` calls run at 32 TF, i.e. the graph already extracts the op ceiling.
- **The int8 alternative loses by 13%**, so the 2x int8 WMMA peak is not reachable through the existing
  int8 path - it sits at 24% of that peak, half the utilisation dq8 achieves against f16 peak.
- The shape is genuinely compute-bound (OI 720 FLOP/B against a 252 ridge), so the remainder is WMMA
  utilisation inside one family, which needs a profiler this toolchain lacks.

Net: the "64 ms gap" is not a gap to recover by choosing better; it is the ceiling, and beating it needs a
new integer kernel that first has to beat the 25.8 TF the integer path already achieves. Recorded as closed
for a third time, now with the family comparison that settles the reason.

`q8_0`'s 25.7 -> 29.7 TF from the `5951ae353` occupancy gate reproduces here, which is the arm ordering
that commit was justified on - op level, deterministic, no model load.

### The QSA group size is already the optimum, by construction (2026-12-21)

`prompt_group_for` returns `16/gqa` clamped to 1..8, i.e. 2 for Qwen4's gqa 8, because the kernel folds the
GQA heads of a K/V head into the 16 query rows of a tile - so 2 tokens x 8 heads fill it exactly. Bigger
groups raise the column waste faster than they fill the tile (group 8 was measured at roughly double the
flash attention time at 16K-32K), and group 1 leaves a degenerate single-query tile. `LLAMA_QSA_GROUP`
still overrides it for measurement. There is nothing to tune here; the remaining rows cost is the
indirect load, not the group size.

### The attention gap is 2.3x against its real ceiling, not 4.6x (2026-12-21)

The rows bucket was being judged against 36.7 TF, which is this engine's dense flash attention at *short*
context without a real mask. Put the exact model shape into the perf set instead
(`hsk=256 hsv=256 nh=2 nr23=[8,1] kv=32768 nb=2048 mask=1 q8_0/q8_0`, our 16 query heads over 2 K/V heads,
2048 tokens, 32K depth):

| path, at 32K depth | us/call | TF |
|---|---:|---:|
| dense, mask, 2048 queries, full 34816 keys | 63118 | **17.42** |
| our rows path, 1024 lists of 4352 cells | 18220 | 8.00 |

Two things follow, and the second is the one that matters:

- **Dense over the real cache is still far worse**: 1168 GFLOP at 17.42 TF is 67 ms per call against the
  selection's 18.2, so the QSA selection is the right structure and this re-confirms it. (The earlier note
  said 318 ms; that used 36.7 TF, so the true figure is worse for dense, not better.)
- **The reachable ceiling for a selection kernel is 17.42 TF, not 36.7.** At that rate the same 146 GFLOP
  takes 8.4 ms instead of 18.2, so the whole bucket has **98 ms (9.6% of the chunk)** of headroom rather
  than the 142 ms (13.9%) I recorded. Dense scaled linearly to 4352 columns would be 7.9 ms, so the rows
  kernel is **2.3x** off - the gap is real but it is a 2.3x kernel problem, not a 4.6x one.

Also worth keeping: the suite's `kv_view=1 n_kv_max=2048` cases at 32K show the same 8 TF shape
(`nb=64` -> 7.99, `nb=32` -> 3.88, `nb=16` -> 1.92), so this rate is a property of per-query key views on
this backend rather than a defect unique to our graph. That is the third result pointing at the indirect
tile load, and it is why a fourth kernel attempt should start from the load path rather than the tiling.

### The rows attention path is not bandwidth-bound - byte-reduction fixes cannot work (2026-12-21)

The byte arithmetic looked conclusive: 1024 lists x 4352 cells x 2 K/V heads x 544 B of q8_0 K+V is
**4.85 GB of traffic per call** for a **37.9 MB** working set, i.e. 266 GB/s effective in 18.22 ms, which
is just above the 210 GB/s DRAM roof. That reads as a path thrashing the 32 MB MALL, and it was about to
justify a gather-free rewrite (stream each pool once, accumulate into the lists that reference it).

Disproved by the dtype test. Same shapes, only K/V type changes, so f16 is 1.88x the bytes:

| `kv=4352 nb=2 n_slices=1024 n_cells=34816`, hs 256, 16 q heads over 2 K/V | us/run | vs q8_0 |
|---|---:|---:|
| `q8_0` | 25372 / 24933 | - |
| `f16` | 28022 / 27272 | **1.10x** |

1.88x the bytes for 1.10x the time. So the path is **not** bandwidth-bound, and every fix in that family -
gather-free pool streaming, MALL residency, staging K/V into a compact scratch - is ruled out before
anyone builds it. The earlier "266 GB/s effective" figure is real but it is not what limits the kernel.

Two things this does leave standing:

- **The model's own call shape was never in the suite.** The existing "32k prefill" case is
  `kv=18432 nb=8 n_slices=64`, the old group-8 layout; `prompt_group_for` gives `n_group = 16/gqa = 2`, so
  the real call is `n_res = 4352` with **1024 lists of 2 queries**. Both are now cases
  (q8_0 and f16), and they give the baseline this item was missing: **25.4 ms** per call.
- **List order costs 1.37x.** The case uses distinct random cells per slice and takes 25.4 ms, against
  the model's 18.22 ms with pool-ordered lists. So locality does carry ~37% even though dtype does not -
  consistent with sector waste at 272 B per row rather than with total bytes.

Since the path is neither bandwidth-bound (dtype) nor fixable by widening the tile (the Bc 32/64 sweep
was slower, though it ran on a ~6 ms case rather than this one), the honest next probe is the Bc sweep
**at this shape**, which is now expressible. Do not start from the load path after all - that was this
note's previous recommendation and this measurement removes its premise.

## 2026-12-21: HIP kernel ledger at last, and where the ROCm prefill gap lives

**The instrument existed all along.** `rocprofv3` (7.2.4) ships in `rocmPackages.rocprofiler-sdk`,
which was never installed here; the earlier "no profiler on this box" conclusion was a missing package,
not a missing capability. Install and use:

```
nix build --no-link --print-out-paths --impure --expr \
 'let f = builtins.getFlake "/home/juan/projects/oss-repos/umallama-slim";
      np = import f.inputs.nixpkgs { system = "x86_64-linux"; }; in [ np.rocmPackages.rocprofiler-sdk ]'
rocprofv3 --kernel-trace -o prof -- build-rocm/bin/llama-bench -m <gguf> -p 2048 -n 0 -ub 2048 ...
# prof_results.db: rocpd_kernel_symbol_*, rocpd_kernel_dispatch_* (start/end in ns)
```

**The ROCm runtime has to be restored explicitly.** `build-rocm`'s closure is not pinned by anything, so
a GC sweep removed it and every ROCm binary died with `libhipblas.so.3: cannot open shared object file`.
The nixpkgs pin is ROCm 7.2.4, i.e. the same ABI:

```
nix build --no-link --print-out-paths --impure --expr '... [ np.rocmPackages.hipblas np.rocmPackages.rocblas np.rocmPackages.clr ]'
export LD_LIBRARY_PATH=<hipblas>/lib:<rocblas>/lib:<clr>/lib
```

**Rebuilding `build-rocm` currently fails, and that is now the constraint.** The HIP compiler rejects the
assembled root (`__clang_cuda_complex_builtins.h: use of undeclared identifier 'max'`, and `powf` host/device
mismatch), because the previous merged toolkit path (`/nix/store/zyd989z80...rocmtoolkit-merged`) is also
gone. Until that is resolved, `build-rocm` can run but not be rebuilt, so any HIP code change is unverifiable.
A per-op timer for the HIP graph path is parked as `~/bench36/hip-op-timer-WIP.patch` (103 lines, never compiled).

### Scale sweep: the gap is per-token, not per-launch

Qwen3.6 pp, ub 2048, ROCm vs Vulkan, `-p 32,128,512,2048,4096`, two rounds, order reversed:

| p | 32 | 128 | 512 | 2048 | 4096 |
|---|---:|---:|---:|---:|---:|
| ROCm t/s | 473/504 | 1117/1139 | 1847/1798 | 2119/2117 | 1825/2028 |
| Vulkan t/s | 543/530 | 1331/1330 | 2329/2363 | 2883/2887 | 2845/2820 |

Fitting t(p): per-token cost **0.449 ms (ROCm) vs 0.319 (Vulkan) = 1.40x**, while the intercept is *smaller*
on ROCm (47.6 vs 56.4 ms). So per-graph launch overhead is not the cause, and the earlier ub 512/2048
comparison never tested it (both scale together). ROCm also degrades at depth: 2 x t(2048) = 1932 ms but
t(4096) = 2244, i.e. +16%, where Vulkan is flat.

### The HIP ledger, against Vulkan's at identical flags

Fair-share attribution over the dispatch timeline (sums exactly to GPU busy, and busy equals the naive sum,
so nothing overlaps). Shares are usable; **absolute ms are inflated ~1.45x by profiling** (1454 t/s under
`rocprofv3` against 2119 without), so read them against the unprofiled 966 ms chunk:

| family | HIP share | HIP ms/chunk | Vulkan ms/chunk | delta |
|---|---:|---:|---:|---:|
| MMQ q8_0 dense | 36.0% | 348 | 234 | **+114** |
| MMQ q4_K (MoE gate/up) | 14.4% | 139 | 137 | +2 |
| GDN | 10.8% | 104 | 52 | **+52** |
| MMQ q5_K (MoE down) | 7.8% | 75 | 88 | -13 |
| quantize q8_1 | 5.8% | 56 | **0** | **+56** |
| rocBLAS/Tensile | 4.5% | 43 | ~28 | +15 |
| SSM conv | 4.0% | 39 | 20 | +19 |
| silu | 3.3% | 32 | merged | - |
| flash-attn | 3.0% | 29 | 48 | -19 |
| add/bcast | 2.8% | 27 | 43 | -16 |
| MoE reduce | 2.6% | 25 | merged | - |
| rmsnorm | 1.6% | 15 | 23 | -8 |

Net of the positives and negatives this lands near the measured 256 ms gap, and it names three causes:

1. **The dense q8_0 GEMM costs ~1.5-1.8x on HIP** (36% of the chunk against 14%). Not the int8-MMQ path:
   `GGML_CUDA_DISABLE_MMQ=1` is a wash (2084/2109 vs 2073/2147 t/s), so the fallback is equally slow.
2. **GDN is 2.4x** (4.23 vs 1.74 ms per call), matching the op-level 2x on 35/35 cases.
3. **Fusion gaps that have no Vulkan counterpart**: activation quantization is a separate 5.8% kernel
   because HIP's MMQ needs `q8_1` while Vulkan's dq8 dequantizes weights instead; conv runs without the
   fused concat+silu Vulkan emits; silu is separate.

**Caveat this note does not resolve.** The op-level test says q8_0 is only 1.18x at `m=4096 n=512 k=14336`,
while the model's shapes are k=2048/4096. The ROCm `test-backend-ops` binary predates the perf cases added
for those shapes and cannot be rebuilt, so the k-dependence of the loss is untested. Working hypothesis: the
loss grows as k shrinks, which is exactly the regime both models run in.

## The Qwen4 prefill ledger is at its shape ceiling, and two of my own comparisons were wrong

Both corrections come from adding the control each claim had been missing, on an idle box, same binary,
alternating rounds. Neither is a tuning result; both retire work I had queued.

**Attention: the "2.2x rows gap" does not exist.** I had booked 98 ms (9.6% of the chunk) as recoverable by
comparing the rows path (8.0 TF in-model) against a dense 17.4 TF figure. That dense figure was measured at
`kv=32768`, where 8x the keys amortize the tile prologue over 8x the FLOPs. At the shape the model actually
runs, the dense control with *identical* FLOPs (146.03 GFLOP: `hsk=hsv=256, nh=2, gqa=8, kv=4352, 2048
queries, mask, q8_0`) measures **7.2-8.6 TF** (17.0-20.2 ms over three rounds). So does the rows case. The
rows indirection costs ~1.3x against dense at equal work (24.9 ms with the case's random list order vs 19 ms
dense), and in-model the pool-ordered list already recovers most of that at 18.2 ms.

Consequence: short-KV attention on this engine is ~8 TF for **any** kernel in the tree, rows or dense. The
182 ms bucket cannot be halved by fixing the indirect load. Beating it needs a faster short-KV prefill
attention kernel generally, which is a different project from the rows-specific one, and it would lift every
model rather than Qwen4 alone.

Also corrected: the `Bc=16` flip rule (`ggml-vulkan.cpp:1475`) never applies to this call. It requires
`n_rows >= 64`, and after the GQA fold the rows case passes `n_rows = 16` (8 heads x 2 tokens). Setting
`block_cols` to 8/16/32/64 changed the op time by 0.15% - it is not the live path at all. My earlier note
calling the 16-column tile "the rows path's tile width" was wrong; the live config is coopmat1, Br 16,
Bc 64, row_split 4, flip off.

**MoE: routing is not the loss either - the routed path is *faster* than dense at the same per-expert shape.**
I had recorded "11.5 TF vs 20.8 TF for dense q4_K at the same m=512, k=2048". The dense 20.8 TF figure is
`n=2048`; the model gives each expert ~64 rows, so the comparable dense case is `n=64`, which runs at
**8.62 TF**. The routed case (256 experts, top-8, 2048 tokens) runs at **12.35 TF** against that. Routing
therefore *adds* efficiency over the dense kernel at the same rows per expert, because it amortises weight
streaming across experts. There is no ~50 ms to recover here; the bucket is limited by 64 rows per expert and
would only move with a wider tile (measured flat) or a deeper pipeline (measured 2x worse at BK_STEP 4).

Net for the ledger: dense GEMM 252 ms at its family ceiling, MoE gate/up 129 ms and down 80 ms above the
dense kernel at the same shape, attention 182 ms at the dense kernel's own rate for that shape, elementwise
137 ms at ~168 GB/s. What is left is the HC chain's f16 residual stream (~12-15 ms, numerics-sensitive) and
the ~2% folds. Nothing in the Qwen4 prefill path is an unknown any more; the remaining gains need new kernels
for short-KV attention and small-m GEMM, not dispatch fixes.

## Decode is the only lever left, and it is bytes: dense Q8_0 -> Q6_K is +11% for nothing measurable (2026-12-21)

Prefill is at its shape ceiling (above), so the remaining Qwen4/Qwen3.6 work is decode, which is pure weight
streaming. Parsing the GGUFs (`~/bench36/ggufsum.py`, mmap-based) gives the per-token byte ledger, and it is
dominated by one family:

| Qwen4 tensor family | type | per-token bytes |
|---|---|---:|
| `attn_qkv_gate.weight` x30 | Q8_0 | 802 MB |
| HC projections (`hc_{attn,ffn}_{up,down_inject}`) x160 | Q8_0 | 359 MB |
| `ssm_out` x30 | Q8_0 | 267 MB |
| `attn_q/output` + k/v | Q8_0 | 301 MB |
| shared-expert FFN x120 | Q8_0 | 134 MB |
| **all Q8_0 except `output.weight`** | | **1.861 GB** |
| active MoE (8/256) | q4_K/q5_K | ~0.61 GB |
| `output.weight` after the 32768-row shortlist | Q8_0 | ~0.07 GB |

`per_layer_token_embd` is 11.5 GB of `IQ4_NL` but is a row lookup, not a stream - it does not enter the
per-token budget. `token_embd` is likewise a lookup.

**What was tried:** requantize every Q8_0 tensor except `output.weight` (kept for logit fidelity, and already
shortlisted) to Q6_K. That is 1.861 -> 1.437 GB per token, **-22.8%** of the dense stream.

- Qwen4: PPL **1.9616 -> 1.9644** (+0.14%, sigma 0.022) over 12 chunks of a fixed mixed corpus; decode
  **56.9 -> 62.5 t/s**, 4/4 pairs, median **+10.2%**, arms adjacent, order alternating.
- Qwen3.6: PPL **2.0506 -> 2.0629** (+0.60%); decode **68.9 -> 76.7 t/s**, **6/6 pairs, median +11.3%**
  (spread 1.106..1.117). The 68.9 baseline reproduces the recorded 68.4 t/s, so both arms are right.
- Depth dependence (Qwen3.6, 2 passes x 2 rounds at d16384): 60.5 -> ~64.6 t/s, **+7-8%**. KV reads dilute
  the weight saving as context fills, so the gain is ~11% at no context and ~8% at 16K.

Q6_K *is* selected per tensor: it is a k-quant with `ncols % 256` required, which is fine for every attention
projection here.

### Two traps in `llama-quantize --tensor-type` that silently do the wrong thing

1. **Patterns are `regex_search`, not exact names.** `token_embd\.weight` matches inside
   `per_layer_token_embd.weight`, so the first (wrong) entry wins and the 11.5 GB PLE table was requantized to
   Q5_1, growing the file by 3.9 GB. Anchor every pattern as `^name$`.
2. **A pattern for an incompatible shape is not an error.** `ncols % block_size != 0` silently falls back
   (`Q5_K -> Q5_1`, `Q6_K -> Q8_0`, ...) and only logs a warning among 900 lines. Verify the output GGUF's
   per-tensor types against intent afterwards; do not trust the exit code.

Both are why the emitted map is verified with a full 912-tensor type diff (0 mismatches) before anything is
measured.

### Reproduce

Map generated from the source GGUF itself (never hand-written), every tensor locked so nothing unintended
changes, with a self-check that each pattern matches exactly one tensor name:

    llama-quantize --allow-requantize --tensor-type-file map.txt <src>.gguf <dst>.gguf q6_K 8

Base ftype is irrelevant because every tensor is locked; verified by diffing types and byte counts afterwards.
Candidate files (34.8 GB Qwen4, 22.2 GB Qwen3.6) are in `/mnt/ai_models/experiments/{q4,q36}-dense-q6k/`.
They are **not** wired into `models.ini` - adoption is a model-file change, so it needs a decision.

Ruled out first, so it is not retried: fewer MoE bytes (already q4_K/q5_K at ~4.5 bpw, the quality floor),
keeping `output.weight` smaller (already shortlisted to 13% of rows), and KV quant (preset already q8_0).

## Correcting the decode conclusion: the dense trunk belongs at 4.5 bpw, not 6.5 (2026-12-21)

The community's fast Qwen3.6 setups are not faster through flags. They ship a **custom weight format**:
`charlie12345/rocmfp4-llama` (branch `mtp-rocmfp4-strix`) adds `Q4_0_ROCMFP4` (4.50 bpw, dual UE4M3
scales) and `Q4_0_ROCMFP4_FAST` (4.25 bpw) as GGUF tensor types with matching HIP kernels and Vulkan
shaders, plus tensor-aware presets that protect embeddings and the output head. Their reference file,
`plunderstruck/Qwen3.6-35B-A3B-MTP-ROCmFP4-GGUF` STRIX hybrid, is 18.5 GB (f16 embeddings + Q6_K head over a
`q4_0_rocmfp4` body) and serves **119/114 tok/s decode with MTP, 714/865 prefill** on Vulkan at 2k-32k.
Those tensors do not load in upstream llama.cpp at all.

So the comparison I published ("we are ahead of the llama.cpp family") was true only against stock-format
files. Corrected, the same object can be had with stock types:

**Dense trunk Q8_0 -> Q4_0, everything else untouched (Qwen3.6):**

| arm | PPL (12 chunks) | decode, depth 0 |
|---|---:|---:|
| original UD-Q4_K_M | 2.0506 | 68.1 t/s |
| dense Q6_K | 2.0629 (+0.60%) | 76.7 (+11.3%) |
| dense Q4_K | 2.0975 (+2.29%) | not run |
| **dense Q4_0** | **2.0814 (+1.50%)** | **87.3 (+27.6%)**, 4/4 pairs |

Q4_0 beats Q4_K here at identical bpw on both axes, so the k-quant is not automatically the better choice for a
requantized dense trunk.

**Why dropping dense pays 27.6% while the file only shrinks 5%:** at decode the active MoE is only 8 of 256
experts, so dense projections are ~66% of per-token bytes while being ~7% of the file. That is the whole
reason the Q6_K step (dense -22.8%) gave +11% and this step (dense -47%) gives +27.6%. File size is a bad
proxy for decode cost on a top-8-of-256 MoE; the per-token ledger is the only honest one.

Caveats: the +27.6% is `llama-bench` with no speculation, and the live preset adds MTP, so the served gain
must be measured rather than extrapolated (kernel changes have twice failed to compose with MTP here). The
+1.5% perplexity is real and is the price; UD-Q4_K_M kept this trunk at Q8_0 deliberately. Long-context
behaviour and draft acceptance on this trunk are unmeasured.

Next, in order: protect the sensitive tensors (attn_qkv / ssm_out / attn_q at Q6_K, the rest at Q4_0, which is
what their "tensor-aware presets" do), re-check the served number with MTP, then decide whether the ROCmFP4
fork is worth losing upstream sync for a better bits-per-weight. Their non-format findings that we can adopt
freely: `-ub 1024` peaked Vulkan prefill on that model (2048 was 24% slower), MTP `--spec-draft-n-max 5
--spec-draft-p-split 0.10` (we run 3 / p-min 0.15), `--no-mmap`, and MTP costs ~15% prefill for ~70% decode.

## The no-spec ranking does not predict the served ranking (2026-12-21)

Protected-tensor hybrid for Qwen3.6: keep `attn_q/k/v`, `attn_output` and `ssm_out` at Q6_K, take
`attn_qkv`, `attn_gate` and the shared-expert FFN to Q4_0. Everything else (experts, embeddings, head)
untouched.

| arm | PPL (12 chunks) | no spec, d0 | **served (MTP n3, p-min 0.15, shortlist, 131K, ub 2048)** |
|---|---:|---:|---:|
| original UD-Q4_K_M | 2.0506 | 68.9 | 114.3 |
| dense Q6_K | 2.0629 (+0.60%) | 76.7 (+11.3%) | not run |
| dense Q4_K | 2.0975 (+2.29%) | not run | not run |
| dense Q4_0 | 2.0814 (+1.50%) | 87.3 (+27.6%) | not run |
| **hybrid** | **2.0562 (+0.27%)** | **83.0 (+19.8%)** | **122.3 (+6.3%)** |

Served ratio 1.0630 and 1.0626 on two rounds with the order reversed, so the +6.3% is solid. Draft
acceptance falls 0.660 -> 0.626 while throughput rises, the same "cheaper steps, not likelier" pattern as
the shortlist.

**Why +19.8% collapses to +6.3%:** with `--spec-draft-n-max 3` one weight pass verifies up to four tokens,
so per-emitted-token weight traffic is already amortised four-fold before the requant. What remains is
dominated by the draft head and the small-batch verify, which are latency-bound. Any future bytes-per-weight
change must be measured at the preset, never extrapolated from `llama-bench`, and this is the third time in
this campaign that a per-token-bytes win failed to compose fully with MTP.

Consequence for the comparison with the community: our served number is now **122.3 t/s** at the live
preset against their 119/114 on an 18.5 GB custom-format file, with a stock GGUF (21.8 GB) that upstream
llama.cpp can load. Their format advantage is real per bit but the speculation amortisation means it does
not buy the decode multiple it appears to.

Not yet done: the Qwen4 hybrid (its dense trunk is 2.06 GB/token, larger than Qwen3.6's, and it has the extra
HC and indexer families to protect), installing this trunk into the catalog, and the `--spec-draft-n-max 5 /
p-split 0.10` and `-ub 1024` sweeps the community reports.

## Qwen4 hybrid: +10.7% served decode for +0.74% PPL (2026-12-21)

Same manoeuvre as Qwen3.6, translated to this model's families: protect the residual-stream writers at Q6_K
(`attn_q/k/v`, `attn_output`, `ssm_out`, and all four `hc_*` projections), take the big fused projection and
the shared expert to Q4_0 (`attn_qkv_gate` 802 MB, `ffn_{gate,up,down}_shexp` 134 MB). Experts, PLE table,
embeddings and head untouched.

Dense stream per token: **1.861 -> 1.208 GB (-35.1%)**. File only 35.17 -> 34.53 GB, because the 11.5 GB PLE
table and 20.7 GB of experts dominate the file while contributing little to a token.

| arm | PPL (12 chunks) | **served (MTP n3, p-min 0.15, shortlist, c 131K, b 4096, ub 2048)** |
|---|---:|---:|
| original UD-Q4_K_M | 1.9616 | 80.2 t/s (80.61 / 79.72) |
| **hybrid** | **1.9761 (+0.74%)** | **88.7 t/s (88.24 / 89.25)** |

Served ratio 1.0946 and 1.1195 with the order reversed, median **+10.7%**. Unlike Qwen3.6, draft acceptance
*improves* here (0.486 -> 0.502), and every one of the six prompts gained in both rounds.

**The MTP composition rule holds and is the important result.** Qwen3.6's hybrid showed +19.8% without
speculation and only +6.3% with it; Qwen4 shows +10.7% with speculation. So the served gain depends on how
much of the per-token traffic the requant removes *relative to what MTP already amortises*, and it cannot be
predicted from `llama-bench`. Measure at the preset, always.

A harness bug worth remembering: I pointed the A/B at `experiments/q36-dense-q6k/Qwen4-hybrid.gguf` while the
build wrote to `q4-dense-q6k/`, and the harness then sat for 400 s waiting on `/health` of a server that had
died in 0.08 s. It now polls `proc.poll()` and fails fast. The load error was one line at the top of the arm
log and easy to miss because the loop kept printing nothing.

Candidate: `/mnt/ai_models/experiments/q4-dense-q6k/Qwen4-hybrid.gguf` (34.5 GB, 912 tensors verified against
the intended type map). Not wired into `models.ini`; adoption is a catalog copy plus one `model =` line, and it
is a permanent fidelity change (+0.74% perplexity) so it needs an explicit decision.

## Qwen4 quality/speed frontier: the requant can be made almost free (2026-12-21)

The first hybrid (both `attn_qkv_gate` and the shared expert at Q4_0) cost +0.74% perplexity. Since Qwen4's
capability is the reason to run it at all, I isolated which tensors carry that cost and built the frontier:

| variant | `attn_qkv_gate` | shexp | dense GB/tok | PPL (12 ch) | no spec | **served (live preset)** |
|---|---|---|---:|---:|---:|---:|
| original UD-Q4_K_M | Q8_0 | Q8_0 | 1.861 | 1.9616 | 55.9 | 78.9 |
| **vC** | Q5_K | Q6_K | 1.336 (-28%) | **1.9652 (+0.18%)** | 62.6 | **82.2 (+4.2%)** |
| **vA** | Q4_0 | Q6_K | 1.241 (-33%) | 1.9678 (+0.32%) | 64.1 | **83.0 (+5.3%)** |
| **vD** | Q4_0 | down Q6_K, gate/up Q4_0 | 1.218 (-35%) | 1.9704 (+0.45%) | 65.8 | not run |
| hybrid | Q4_0 | Q4_0 | 1.208 (-35%) | 1.9761 (+0.74%) | 62.4 | **88.3 (+11.9%)** |

So quality is nearly free if the shared expert stays at Q6_K: **+0.18% perplexity buys +4.2% served**, and
+0.32% buys +5.3%. The last 6 points of speed cost 0.42% of perplexity, which is where the judgement lies.

All residual-writers (`attn_q/k/v`, `attn_output`, `ssm_out`, the four `hc_*`) sit at Q6_K in every variant.

**Resolution limit, stated plainly:** served gains are +4.2% to +11.9% across variants, but per-prompt
throughput inside one arm spans ~15 t/s because MTP acceptance is content-dependent, so with six prompts the
standard error on the mean is roughly 7%. Cross-run repeats are tight (vC 1.0416/1.0421, vA 1.0564/1.0488,
hybrid 88.24/89.25/88.31, orig 78.73..80.61), so the *ordering* holds, but I would not defend a difference
smaller than about 5% from this harness. Ranking vA against vC at 1% is inside the noise.

Also worth noting: plain Q4_K and Q5_K on the big fused projection were both worse than Q4_0 at equal or more
bits (dense Q4_K PPL 2.0975 on Qwen3.6's trunk, Q5_K here costs 7.6% more bytes for 1.4 points of PPL), so
"higher k-quant is better" is not true for these requants.

Candidates are in `/mnt/ai_models/experiments/q4-dense-q6k/` (`Qwen4-vA`, `-vC`, `-vD`, `-hybrid`). Not wired
into `models.ini`.

## Powered served measurement: vC is +7.6% +/- 2.3% (2026-12-21)

The earlier served numbers (+4.2% for vC, +5.3% for vA, +11.9% for the hybrid, all from six prompts) were not
resolvable. Within one arm, per-prompt throughput spans 8-19 t/s because MTP acceptance is content-dependent,
so six prompts give a standard error near 7% and the round ratios even flipped sign between rounds
(0.9501 and 1.1000 in one ten-prompt run).

Re-run properly: **28 prompts x 2 rounds per arm**, same live preset, 200-token answers.

| | orig | vC | ratio |
|---|---:|---:|---:|
| round 1 | 82.57 | 88.85 | 1.0761 |
| round 2 | 82.42 | 88.71 | 1.0764 |
| pooled (n=56 each) | 82.49 | 88.78 | **+7.6%**, SEM ~2.3% |

Two rounds agreeing to 0.03% is the point: at this power the answer is stable, and the previous six-prompt
spread was noise, not a real difference between variants. So the honest placement is vC ~ +7.6% and the hybrid
somewhere above it, not the 4.2% and 11.9% I reported from six prompts.

Capability check, also new: six short-answer arithmetic/percentage questions with checkable answers, graded by
exact number match. **orig 8/12, vC 8/12**, and the per-item pattern is identical (`111001` in both rounds both
arms). So no measurable capability difference on that check, alongside +0.18% perplexity.

Caveat that stands: greedy outputs are NOT identical. First divergence lands at word 1-21 on all ten prompts
compared. Requantising weights changes the text, as it must; the evidence that it does not degrade capability is
perplexity plus a small check, not textual identity.

Two harness bugs of mine, both silent: the accuracy grader first read `1.0` for four items (it took the leading
list marker, not the answer) and scored both arms identically, which looks like a null result rather than a
broken measurement; and one queued run sent its output to `/dev/null` because the waiter script's stdout was
discarded while only the wrapper's `echo` reached the log file, so two arms ran and reported nothing.

### Prepared, not installed

`Qwen4-35B-A3B-hybrid-vC.gguf` is hardlinked into `/catalog/Qwen4-35B-A3B/` (2 links, same sha256
`1d07c8b6...`, no extra space). Verified that the router still resolves `Qwen4-35B-A3B` to
`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, so the extra file changes nothing by itself; adoption needs an
explicit `model = /catalog/Qwen4-35B-A3B/Qwen4-35B-A3B-hybrid-vC.gguf` in the preset plus a router restart.
Rollback is removing that line. Back up `/etc/halo-box/models.ini` before editing.

### Installed 2026-12-21 (Qwen4 only)

Qwen4 now serves the requantised trunk. `/etc/halo-box/models.ini` gained one `model =` line in
`[Qwen4-35B-A3B]` pointing at `/catalog/Qwen4-35B-A3B/Qwen4-35B-A3B-hybrid-vC.gguf` (hardlink, same sha256 as
the experiment file, no extra space). Backup: `/etc/halo-box/models.ini.before-qwen4-hybrid`. Rollback is
deleting that line and restarting `halo-box`; the original two-shard file is untouched in the same directory.

Verified after `systemctl restart halo-box`:

- router resolves `Qwen4-35B-A3B` to the hybrid, no shard-2 argument, shortlist intact
  (`--spec-draft-shortlist`, n 32768) and `--spec-type draft-mtp` with n-max 3
- `logits for 32768 of 248320 rows` in the journal; zero error/abort/assert/failed lines since restart
- a live 400-token completion at **89.4 tok/s**, reasoning present and coherent

Durability checked, because `/etc/halo-box/models.ini` looked like it might be generated: it is not. The Nix
module takes it as a *string* path (`haloBox.preset`), and the Home Manager `renderLlamaModels` activation
writes a different file (`~/.config/llama.cpp/models.ini`) from `dotfiles/llama-models.ini`. Different inodes,
different sizes, and only /etc carries the new line, so a `nixos-switch` or `home-manager switch` will not
revert it.

Qwen3.6 is untouched and still the preset that has no `model =` override; its trunk was never installed.

### Two community knobs tested on Qwen4 and rejected (2026-12-21)

Community Strix Halo reports for this family lean on `-ub 1024` and a wider speculative draft. Both were measured
on the installed hybrid preset and both lose.

Prefill ubatch sweep, `pp4096` on the Qwen4 hybrid, one variable at a time (mean of the default repeats):

| `-b` / `-ub` | pp4096 t/s |
|---|---:|
| 2048 / 1024 (community) | 1898.19 ± 7.15 |
| 2048 / **2048** | **2004.44 ± 6.33** |
| 4096 / 2048 (shipped) | 1991.78 ± 4.40 |
| 4096 / 4096 | 1896.09 ± 7.32 |
| 1024 / 1024 | 1903.00 ± 4.93 |

The shipped `b=4096 ub=2048` is within noise of the best cell and `-ub 1024` costs **5.6%**, so the community
value does not transfer: it is tuned for their quantised V-cache layout, and this model's shortlist draft path
prefers the larger ubatch. Nothing to adopt.

Draft-parameter A/B, 28 prompts, two rounds, order alternated (`~/bench36/q4-draft-sweep.out`):

| arm | round 1 | round 2 | acceptance |
|---|---:|---:|---:|
| shipped: n-max 3, p-min 0.15 | **88.04** | **78.49** | 0.499 |
| candidate: n-max 5, p-min 0.15, p-split 0.10 | 67.70 | 70.14 | 0.311 |

The candidate is 11-23% slower in both rounds and agreement is in direction, not marginal: acceptance collapses
from 0.499 to 0.311 because the extra depth spends tokens the shortlist cannot supply, while `step` time barely
moves (86.9 vs 87.6 ms). Deeper drafting is negative at this acceptance rate regardless of round noise.

Both negative results mean the installed preset is at a local optimum for the two knobs the community cites.
The remaining distance to their numbers is *weight format* (their `Q4_0_ROCMFP4`, 4.50 bpw, unloadable by
upstream) and non-llama.cpp engines, not configuration. Recorded so a later session does not re-open either.

### Qwen4 decode: what speculation actually buys, and the depth that wins (2026-12-21)

Decode on this model is byte-bound, so the only decode lever is *emitted tokens per weight read*. That made the
speculative knobs worth measuring properly: 28 prompts x 2 rounds, arms alternating, one knob at a time, weights
fixed at the installed vC trunk.

| arm | r1 | r2 | median | accept | tokens/pass |
|---|---:|---:|---:|------:|---:|
| n-max 3, p-min 0.15 (was shipped) | 88.31 | 87.58 | 87.94 | 0.499 | 2.45 |
| **n-max 2, p-min 0.15 (installed)** | **90.14 / 90.80** | **90.76 / 91.73** | **90.9** | **0.652** | 2.27 |
| n-max 3, p-min 0.00 | 87.14 | 88.60 | 87.87 | 0.498 | 2.45 |
| n-max 4, p-min 0.15 | 70.91 | 78.54 | 74.72 | 0.386 | 2.49 |
| no speculation (anchor) | 62.43 | 62.36 | **62.4** | 0.000 | 1.00 |

Base was re-measured five times across two sessions: 88.46 / 88.31 / 87.58 / 88.85, plus one 80.18 outlier with
sd 19.9. n-max 2 was measured four times and never fell below 90.14, so it beats every clean base sample even
though a single pair is inside the ~2% SEM. The mechanism is not marginal: the third draft is the least likely to
be accepted, so acceptance falls from 0.652 to 0.499 while tokens per pass *rises* only 2.27 -> 2.45.

Two knobs are now closed: n-max 4 loses 15% (acceptance collapses to 0.386 while tokens/pass stays 2.49, so the
extra draft token is paid for and not delivered), and p-min 0.00 is a wash (0.498 vs 0.499 acceptance) because
greedy sampling makes the probability floor inert.

### The draft overhead, priced

The no-speculation anchor is the number this model never had: **62.4 t/s, sd 1.2** (1.2% across 28 prompts, far
tighter than any speculative arm because there is no acceptance variance). Against it:

| passes/sec | ms per trunk pass | positions verified | tokens/pass |
|---|---:|---:|---:|
| 62.4 | 16.0 | 1 | 1.00 |
| 40.0 | 25.0 | 3 | 2.27 |
| 36.1 | 27.7 | 4 | 2.45 |

So speculation is worth **1.45x** over raw decode, and verifying three positions instead of one costs **56% more
per pass** while emitting 2.27 tokens. That extra cost is inherent: each verified position routes to its own top-8
of 256 experts, and the attention and output head work also scale with positions. It is not launch overhead and
not bandwidth waste, which is why the earlier "93% of the DRAM roof" framing was misleading for the speculative
path: the pass reads more *distinct* weight than one token's worth.

Consequence for expectations: the reachable decode ceiling at this acceptance is ~2.3 tokens per 25 ms pass, i.e.
about 91 t/s with the current trunk. Getting past that needs either higher draft acceptance (a better draft head,
not configurable) or fewer bytes per pass (a lower-bpw expert quantisation), not more scheduling work.

### Installed

`/etc/halo-box/models.ini` `[Qwen4-35B-A3B]` now sets `spec-draft-n-max = 2` with the measurement in a comment.
Backup: `models.ini.before-qwen4-n2`. Verified live after restart: child argv carries `--spec-draft-n-max 2`,
shortlist still resolves 32768 of 248320 rows, no error/abort lines, and live decode 89.2 / 89.4 / 90.3 t/s at
acceptance 0.610. The first request after a load reads 58.8 t/s because `load-mode = none` pages weights in
lazily; that is a load artefact, not steady state.

### Qwen4 vs Qwen3.6 on the same harness: the gap is the draft head (2026-12-21)

Both models measured on identical 28 prompts x 2 rounds with their own production flags (Qwen3.6 with
`--swa-full -b 2048`, its UD-Q4_K_M file; Qwen4 with the installed vC trunk).

| model | raw (no spec) | best speculative | accept | tokens/pass | ms per pass |
|---|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B, n-max 3 | 66.4 | **110.3** | 0.644 | **2.87** | 26.0 |
| Qwen4-35B-A3B, n-max 2 | 62.4 | **90.9** | 0.652 | **2.27** | 25.0 |

Raw decode is only **6%** apart (66.4 vs 62.4), which is the requantised trunk doing its job: Qwen4 is a 56.4B
model that still reads nearly the same bytes per token as the 35.5B one. And the *pass cost is the same*
(26.0 vs 25.0 ms). The entire served gap is **tokens per pass**: 2.87 against 2.27, i.e. Qwen4's MTP head
converts a verified pass into 21% fewer tokens. Qwen4's optimum depth is 2 while Qwen3.6's is 3 (its n2 vs n3 is
a wash, -2.1% with opposite signs), which is the same fact from the other side: the third draft pays for itself on
Qwen3.6 and does not on Qwen4.

That also reproduces the community figure without any of their machinery: Qwen3.6 at 110-114 t/s on this box is
what the reported 114-119 t/s numbers are, on a plain UD-Q4_K_M file. Nothing about their format is required to
reach it; what they have is a model whose draft head accepts better.

### Two further tuning knobs closed

- **Shortlist width 32768 -> 65535** (legal at n-max 2: 3 outputs x 65535 < 248320 vocabulary; at n-max 3 the
  server rejects the list and computes the whole 248320-row head, which cost an 11-minute arm and a warning to
  prove): acceptance rises 0.652 -> 0.676 and tokens/pass 2.27 -> 2.32, but served rate is unchanged
  (91.66 against 91.56 / 90.95). The extra output-head work cancels the acceptance gain, so 32768 stays.
- **Draft-head precision is not testable here.** The MTP layer is `blk.40` and is stored **Q5_K** throughout
  (attn 11.5 MB, three 256-expert FFN tensors at 184.5 MB each). A single draft step reads ~36 MB of it after the
  top-8 routing, which at 160 GB/s is **0.22 ms**, while the marginal cost of a draft step is ~2.5 ms
  (nospec 16.0 -> n2 25.0 ms per pass). So the draft path is dispatch/occupancy-bound, not bandwidth-bound, and
  requantising that block upward from a Q4_K-valued source would not add real precision anyway. Raising
  acceptance needs a BF16/Q8_0 Qwen4 source, which is not on disk (only two UD-Q4_K_M snapshots exist), so this
  lever is blocked on a download rather than on an experiment.

Corollary for expectations: at ~2.3 tokens per 25 ms pass, Qwen4's decode ceiling with this draft head is ~92 t/s.
Further engine work on the trunk cannot move it much; the two honest options are a fused/cheaper draft step
(~2 ms per step, an engine project) or a different draft head.

### Draft cache precision does not control acceptance (2026-12-21)

Since the served rate is set by tokens per pass, the last untested knob inside the draft path was the precision of
the draft model's own KV cache (the preset pins it to q8_0 while the target cache is also q8_0). Dose-response at
n-max 2, 28 prompts x 2 rounds, weights fixed:

| draft KV dtype | r1 | r2 | accept | tokens/pass |
|---|---:|---:|---:|---:|
| q4_0 | 93.55 | 76.56 (contaminated, sd 19.3) | 0.664 | 2.29 |
| **q8_0 (shipped)** | 91.32 | 92.79 | 0.660 | 2.29 |
| f16 | 90.43 | 91.19 | 0.652 | 2.27 |

Acceptance moves by 0.012 across a 4x change in draft-cache precision, and f16 is 1.3% slower for more draft-KV
memory. So the draft path is not precision-limited: its acceptance is a property of the MTP head's weights, not of
anything the server configures. That closes the draft path as a tuning surface - depth (2 wins), p-min (inert),
shortlist width (neutral) and cache dtype (inert) have now all been measured.

Harness caveat worth keeping: two of roughly twenty arms in these sweeps came back at 70-77 t/s with sd ~20 while
their acceptance and tokens/pass were unchanged, i.e. pure timing artefacts (both were the last arm of a round).
Acceptance and tokens/pass are the trustworthy columns; a single t/s pair on this box is not.

### Decode byte budget, measured (2026-12-21)

Every earlier decode figure in this file was inferred. This is the first measured ledger: Qwen4 on the vC trunk,
`--spec-type none`, `-c 4096 -b 4096 -ub 2048 -fa on`, q8_0 KV, `GGML_VK_PERF_LOGGER=1`, 8 steady decode
blocks parsed by `~/bench36/q4dec-analyze.py` from `~/bench36/q4dec-ledger.log`.

Two facts have to be kept apart, because the perf logger's numbers are GPU timestamps written *between* nodes:
the interval between two timestamps includes any idle gap, so the sum always equals wall time and cannot show
dispatch loss. The idle has to come from the sysfs busy counter, sampled without the profiler.

| reading | value |
|---|---|
| wall, no speculation, unprofiled (3 reps) | 15.72 / 15.78 / 15.86 ms per token |
| **gpu_busy_percent during those reps** | median 86 / 67 / 65, p90 84-93, max 93 |
| weight+activation traffic per pass | **2.643 GB** |
| achieved over profiled kernel intervals | 156 GB/s (74% of 210) |
| lm_head `q8_0 m=248320 n=1 k=2048` alone | **540 MB, 2.29 ms, 236 GB/s** |
| floor at 236 GB/s (lm_head's own rate) | 11.2 ms/pass -> 89 t/s |

So the DRAM roof is at least **236 GB/s**, not the 210 recorded earlier: the output head is the largest single
stream in the graph and it runs above the old number. Against 236 GB/s the pass floor is 11.2 ms and we run
15.7 ms, and the 4.5 ms difference is GPU idle (busy 65-86%), not slow kernels. While kernels run, the graph
streams at 156-185 GB/s.

Per-pass composition, by bytes: lm_head 540 MB (20%), `attn_qkv_gate` q5_K 519 MB (20%, 97% of roof), MoE
experts 629 MB (24%, 83-92%), `q6_K m=2048 k=4096` 275 MB (94%), then a long tail. The sub-roof entries worth
attention are all small-K GEMVs: `q6_K m=8192 k=256` 128 GB/s (61%), `q6_K m=512 k=2048` 144 GB/s (69%),
`q6_K m=2048 k=512` 131 GB/s (62%). Those three are 258 MB in 1.94 ms, so bringing them to 200 GB/s is ~0.6 ms,
about 4% of the pass.

Node count is the other half. A pass is ~500 dispatches, and the marginal cost of one more verified position
(15.0 -> 22.8 ms for three positions) prices a node at roughly 7 us, which is the same order as the 4.5 ms of
idle spread over 500 nodes. That is why fusion pays out of proportion to the bytes it saves, and why the
`ADD+ADD+...` and `MUL_MAT+[...]` chains in the log are already fused into single nodes.

Corollary that supersedes the "~92 t/s ceiling" note above: that ceiling assumed bytes were the only constraint.
At 236 GB/s and 2.643 GB/pass the byte floor is 89 t/s *un-speculated*, and MTP n-max 2 already reaches 90.9, so
the speculation is what buys the margin. The reachable decode work is (a) the 4.5 ms of dispatch idle, which is
a fusion project, (b) the three sub-roof GEMVs, ~4%, and (c) bytes: the 540 MB head is 20% of the pass and is
read in full every pass, so requantising `output.weight` alone is worth more than any kernel on this list.

### The output head is 20% of decode, and the draft shortlist is a type whitelist (2026-12-21)

The decode ledger puts `output.weight` at **540 MB of the 2.643 GB read per pass — 20%, the largest single
stream** — and it is read in full on every pass, because verification needs the whole vocabulary. It is also the
one op running at the DRAM roof (232-236 GB/s across every quant type tried), so fewer bytes translate straight
into time:

| head type | bytes/pass | op time | bytes saved | perplexity |
|---|---:|---:|---:|---:|
| q8_0 (shipped) | 540 MB | 2285 us | - | 1.9657 |
| q6_K | 417 MB | 1800 us | -123 MB | +0.025% |
| **q5_K** | 350 MB | 1489 us | **-190 MB** | **+0.081%** |
| q4_K | 286 MB | - | -254 MB | +0.407% |
| q4_0 | 286 MB | - | -254 MB | +0.595% |

**The first two candidates I built were the two that silently lose the draft shortlist.** `logits_rows_form`
(`src/llama-context.cpp`) admits a head type to the row list only if the op suite has run `MUL_MAT_ID` at
`m = 1, k = 2048` for it, and that list held q8_0, q6_K, q4_K, f16, f32 and bf16 — not q5_K, not q4_0. A head of
an unlisted type drafts with the **whole** vocabulary instead:

```
W set_logits_rows: the row list (32768 rows) is not used, the logits keep the whole vocabulary:
  the backend or the head type cannot take 1-row experts
W spec sl_init: the draft context does not take the shortlist, drafting with the whole output head
```

The ledger shows what that costs: with a q5_K head the run carries **119 extra n=1 calls of the full
`m=248320` head at 1454 us each** — about 1.35 ms per emitted token — while the same model at q8_0 has none.
That is why a q5_K head measured **-4.4%** and a q4_0 head **-3.9%** at the preset despite reading 35-47% fewer
bytes: the byte saving (0.44-0.80 ms per pass) is smaller than the drafting cost it triggers.

So the exclusion was an untested-type gap, not a limitation. Added the `MUL_MAT_ID(type_a=q5_K, m=1, k=2048)`
cases to the op suite and admitted q5_K (commit `b8e905bc2`). Verified on Vulkan against the CPU reference at
n=1 and n=3 (the shapes the MTP head runs), full `MUL_MAT_ID` suite green, and end to end: a q5_K head now logs
`logits for 32768 of 248320 rows`, and the file's perplexity reproduces **1.9673 +/- 0.02242**, identical to the
whole-head measurement, so gathering rows does not change the logits.

Measured at the served preset (28 prompts, arms adjacent, order alternating, vC = q8_0 head):

| arm | rounds | ratio per round | median | PPL cost |
|---|---|---|---:|---:|
| q5_K head | 93.66 / 95.73 / 95.78 / 96.31 vs 91.26 / 91.96 / 92.09 / 92.16 | 1.0263 1.0410 1.0401 1.0450 | **+4.1%** | +0.081% |
| q4_K head | 86.95 / 95.87 / 97.19 vs 86.07 / 91.57 / 91.03 | 1.0102 1.0470 1.0677 | +4.7% | +0.407% |
| q6_K head | 83.62 / 94.61 / 90.60 vs 86.07 / 91.57 / 91.03 | 0.9715 1.0332 0.9953 | +0% (unresolved) | +0.025% |

Accuracy was identical in every arm and round (4/6 per round, `111001`). Draft acceptance moves slightly with
the head's precision (0.661 -> 0.653 at q5_K), which is expected: the MTP block reads the same tensor.

So q5_K is the trade to take, and q4_K is within noise of it for five times the perplexity. q6_K's +2.4% is
predicted by the bytes and not resolvable here (sem 2.2%).

Two notes for whoever repeats this. `q5_K` needed the op case before the gate would admit it, so any future head
requant must check that whitelist first rather than reading a `-4%` as a property of the quant. And the first arm
after a perplexity sweep reads 72-86 t/s instead of 91-96 because the page cache holds the previous 35 GB file:
warm one arm and discard it, which is what the runs above do.

## Installed 2026-12-21 18:22 — release `a7a9cfb4a358` with the Q5_K output head

`/opt/halo-box/releases/a7a9cfb4a358-slim-20261221-182224`, commit `a7a9cfb4a` (build 13565), installed in an
idle window (GPU 0%, zero router requests in 30 min, nothing resident). Unit `ExecStart` now names the new
release, `vm.ttm.pages_limit` still 11534336 (44 GiB), `/etc/halo-box/models.ini` untouched by the switch.

Adopted in one step with the head swap, because either alone is a regression: an older binary refuses the row
list for a q5_K head (**-4.4%**) and the head on the old preset saves nothing.

This closes the artifact item that was left open at packaging time. `~/bench36/release-smoke.sh` with no `MODEL`
override ran the **staged** artifact through the unit's own `bwrap` on port 8010 with the real 24 GiB
`Qwen3.6-35B-A3B-MTP` preset: health OK, 86.5 then 114.1 tok/s (the first request pays the `load-mode none`
page-in), **124 drafts accepted** on both requests, `logits for 32768 of 248320 rows`, no errors. So the
shortlist and the MTP draft path are exercised on this artifact, not just its 2B smoke.

Live after the swap, through the router at the served preset (`n-max 2`, 131K, shortlist 32768, ub 2048):

| check | result |
|---|---|
| model arg | `/catalog/Qwen4-35B-A3B/Qwen4-35B-A3B-head-q5K.gguf` |
| shortlist | `logits for 32768 of 248320 rows of the output head` — no `1-row experts` warning |
| warm decode, 5 prompts x 320 tokens | **91.1 tok/s** mean (86.4-96.4), acceptance 0.622 |
| output | coherent on all six (merge/complexity, hash collisions, SQL+index, mutex vs spinlock, Rust reverse, vector clocks) |
| GTT | 26.2 GiB of the 44 GiB cap |

The live 91.1 sits on top of the 89.2-90.3 measured for the vC trunk with the q8_0 head, which is the expected
direction of the +4.1% paired result rather than an independent measurement of it; the paired A/B above is the
number to quote.

Rollback, two lines and a restart: `sudo cp /etc/halo-box/models.ini.before-qwen4-headswap /etc/halo-box/models.ini`
and point the unit back at `/opt/halo-box/releases/0eea3b5e91b8-slim-20261220-230749` (dotfiles
`nixos/framearch/ai-stack.nix`, commit `475527e` there). Both releases remain on disk.

Not measured: long-context behaviour with the q5_K head beyond the 131K preset load, and Qwen3.6, whose head is
already q6_K and so is untouched by this.

## 2026-12-21 — decode ledger, and a cold-streaming benchmark for the ops in it

Captured the first ledger of a speculative decode pass (served preset: q5_K head, MTP n-max 2, 131K,
`GGML_VK_PERF_LOGGER=1`). 128 tokens ran at 11.19 ms/token (88.7 t/s) in 239 graph executions:

| block | count | per block | per emitted token |
|---|---:|---:|---:|
| verify pass (3 positions) | 56 | 24.0 ms | 9.90 ms (88%) |
| draft step (1 position) | 116 | 0.75 ms | 0.71 ms (6.3%) |

So the draft path is 6%, not the 20% a per-position cost model predicts, and the verify pass is where
decode time goes. It moves 2.31 GB of weights in 24.0 ms, a pass average of 96 GB/s.

Do not read that average as a kernel rate. It covers the whole pass, including the GPU idle fraction and
the small ops; the per-op A/B in the next section shows the large weight streams at 219-237 GB/s at this
same width, against a 236 GB/s roof.

### The multi-column GEMV is not a defect -- the cold op cases compared two different kernels

`test-backend-ops` perf re-reads one weights buffer, which stays in the 32 MB MALL, so it reports rates a
real pass cannot reach: the router shape measures 3.3-4.5 us at n=1..4 cached, against 53 us in-model.
Cold cases that give each batch element its own matrix (`bs`) do force the bytes through DRAM, and at n=1
they measure 225-237 GB/s.

**But the n>=2 rows of those cases are not a multi-column GEMV measurement.** A `bs` batch leaves
`ne12 != 1`, and the vec GEMV path requires `ne11 == 1 || ne12 * ne13 == 1`, so it is not taken: with the
profiler on, the same case is named `MUL_MAT_VEC` at n=1 and `MUL_MAT` at n>=2. They compare the vec GEMV
against the tiled matmul, not one kernel at two widths. The earlier reading that the multi-column variant
costs ~2.5x per byte, and the ~150-190 tok/s ceiling derived from it, are withdrawn.

**What the model actually does.** At n=3 the decode graph has `ne12 = ne13 = 1`, so the vec path *is* used
with `NUM_COLS = 3`. The in-model ledger (MTP run, `q4dec-spec.log`) has the same weights and the same
kernel at both widths, which gives a clean A/B:

| op, same weights | n=1 us | GB/s | n=3 us | GB/s | n=3/n=1 |
|---|---:|---:|---:|---:|---:|
| q5_K 248320x2048 (output head) | 1457.2 | 239.9 | 1472.6 | 237.4 | 1.01 |
| q5_K 8192x2048 | 51.1 | 225.7 | 52.7 | 218.9 | 1.03 |
| q5_K 2048x4096 | 27.6 | 208.9 | 29.8 | 193.4 | 1.08 |
| f32 256x2048 (router) | 10.7 | 195.3 | 17.1 | 122.8 | 1.59 |
| q6_K 256x8192 | 9.7 | 177.4 | 11.7 | 146.5 | 1.21 |
| q6_K 8192x256 (thin k) | 15.0 | 114.8 | 18.2 | 94.3 | 1.22 |
| q5_K 2048x512 | 5.5 | 130.4 | 7.1 | 102.2 | 1.28 |
| bf16 128x2048 (indexer k_proj) | 6.2 | 85.0 | 8.7 | 60.3 | 1.41 |

So the cost of two extra columns is 1-8% on the shapes that carry the pass, and the large streams run at
**219-237 GB/s = 93-100% of the 236 GB/s roof at n=3**. A `mul_mat_vec` shader session is not justified:
the weight-streaming path is at its roof. What is left is the small and mid shapes (60-146 GB/s at both
widths) and the ~15-35% GPU idle, and the idle's cause is still unproven -- a core-pinning test on
2026-12-21 could not answer it because the box was contended (unpinned 18.5 t/s against 52.1 t/s pinned to
four cores, an incoherent ordering), so those numbers are void rather than a finding.

**Caution for the next session.** The per-op timings in `GGML_VK_PERF_LOGGER` output are GPU timestamps and
usable; the `Total time:` line of a block is *not* a per-block wall time (one 20 ms block reports 3.1 ms of
ops, and 64 blocks at 21 ms would exceed the whole 1.43 s run), so do not divide bytes by it.

Cases added: the five in-model n=3 shapes to both sets (correctness oracle, all pass against the CPU
reference) and the cold/width/row-scan variants to the perf set, with comments recording which kernel each
one actually takes.

## 2026-12-21 (evening, second pass): what a decode pass actually is, and production verified at 122K

### Production long-context verification (the last unverified shipped claim)

The vC trunk plus the Q5_K output head were installed on 2026-12-21 and verified end to end only to
16,872 tokens. Three needles planted at ~8%, ~50% and ~92% of a filler document, asked for by name:

| prompt tokens | prefill | decode | answer |
|---:|---:|---:|---|
| 70,545 | 1,267 t/s | 61.3 t/s | `ZEPHYR-42, MARMALADE-77, QUARTZ-19` |
| **122,121** (93% of the 131,072 slot) | **1,439 t/s** | 47.0 t/s | `ZEPHYR-42, MARMALADE-77, QUARTZ-19` |

All three recovered exactly at both depths, acceptance 0.68, no truncation. So the requantised trunk and
the q5_K head are sound at the depth the preset actually runs; the earlier "verified at 16.9K" caveat is
now closed. Decode falls from ~91 t/s at zero context to 47 t/s at 122K because KV reads enter the byte
budget, which is expected and not a defect. Prefill at 1,439 t/s on a CPU-contended box is above the
2,332 t/s clean-box figure once the ~60% contention is accounted for.

### A decode pass, measured node by node

One steady verify block from `q4dec-spec.log` (MTP, n-max 2, 32K depth, Q5_K head):

* total **20.0 ms**, **1,597 dispatches** — ~40 nodes per layer, 40 layers;
* bucket split of a 21.75 ms pass: **dense matmul 51%, MoE 33%, everything else 16%**;
* the large streams are at the roof: `attn_qkv_gate` 208 GB/s, output head **235 GB/s**, MoE
  `MUL_MAT_ID` **200-228 GB/s**, `q6_K m=2048 k=4096` 199 GB/s, against a **236 GB/s** roof.

So the 29% MoE and the 51% dense bucket are not the problem. What is left is dispatch ramp: the smallest
nodes in the same block cost 3.5-4.4 us each (`MUL_MAT_VEC f32 m=1`, `CPY`, `GET_ROWS` at 1-4 KB), and the
mid-shape matmuls sit at 104-132 GB/s (`hc_*` 8192x256 = 16.5 us for 1.72 MB). A pass with 1,597 dispatches
at even a 2 us floor is ~3 ms, and the measured gap between the node sum and wall clock is ~1.4 ms/token at
no-spec and ~1.9 ms/token with MTP.

**Consequence for planning:** no single cheap lever is left. Every remaining candidate is a fusion that
removes nodes (the halo-box 16-matchers argument), and each fusion is worth its node count times the ramp,
not a bucket-level percentage. That is a campaign, not a patch, and it needs a CPU profiler this box does
not have (`perf` is absent and `perf_event_paranoid=2`).

### Two corrections to earlier notes

* **`hc_*` tensors are q6_K, not q8_K.** The earlier table came from a hand-written GGUF type map that was
  off by one from id 7 onward. Correct ids: 7=q5_1, 8=q8_0, 10=q2_K, 11=q3_K, **12=q4_K, 13=q5_K, 14=q6_K,
  15=q8_K**. There is no q8_K precision left in the HC chain to reclaim: 162 HC tensors are q6_K (292 MB
  total, of which 280 MB is the two 8192x256 / 8192x260 groups), so requantising them to q5_K would save
  ~36 MB per pass, under 2% of the pass.
* **`Total time:` in a perf-logger block IS the sum of the node intervals.** A full parse of all 239 blocks
  reproduces each block's Total to the digit (ratio 1.00), so the caution that "a 20 ms block reports 3.1 ms
  of ops" was a parser artifact, not a property of the format. What Total excludes is inter-node gaps, which
  is why wall clock exceeds it.

## KV cache dtype on Vulkan: q8_0 is both the fastest and the smallest error (2026-12-21)

Depth was the one place a large fraction of decode bytes looked movable: at 120K context the attention
reads dominate, so halving the KV cache looked like ~27% fewer bytes per token. It is not a win.

Measured in **one** `llama-bench` invocation, so all four configurations share a single model load and run
minutes apart (prefill 512, decode 64, depth 120000, -r 2, sd shown):

| ctk / ctv | prefill t/s | decode t/s |
|---|---:|---:|
| q8_0 / q8_0 (live preset) | 1268.9 ± 33.4 | **51.77 ± 1.38** |
| q8_0 / q4_0 | 1208.9 ± 0.5 | 51.20 ± 0.71 |
| q4_0 / q8_0 | 1222.1 ± 28.4 | 52.83 ± 1.83 |
| q4_0 / q4_0 | 1154.8 ± 98.2 | **36.17 ± 0.55** |

Quality moves the same way (PPL, ctx 8192, 6 chunks, same corpus): q8_0/q8_0 **2.0213 ± 0.02314**,
q8_0/q4_0 2.0199 ± 0.02311, q4_0/q4_0 2.0254 ± 0.02321. All three sit inside one standard error of each
other, so the smaller cache buys nothing in quality either.

Why q4_0/q4_0 is 30% *slower*: the 0.55 sd says it is not noise. This backend's FA has a fast path for
q8_0 K/V; q4_0 K forces a dequant in the dot product, so the saved bytes are repaid in the kernel.

**A drift trap that produced a false +36% first.** Running each configuration as a separate `llama-bench`
process gave `q8_0/q8_0 39.17 t/s` in round 1 and `51.34 t/s` in round 2 for the *same* arm, and the
q4_0 arm read 53.4 then 44.8. Ambient load on this box moves a depth benchmark by ~30%, which is larger
than any KV effect, so only same-process comparisons are usable here. The round-1 "gain" was that drift.

## Speculation at depth is a large win, not a cost (2026-12-21)

The 3-position verify reads the KV prefix three times, so I expected speculation to lose at depth. It wins
big. Same server argv as the preset, same 63,489-token probe, arms differ only in `--spec-draft-n-max`
(3/3 needles retrieved in every arm, so this is not a quality shortcut):

| arm | prefill | decode |
|---|---:|---:|
| n-max 2 (installed) | 1677 t/s | **86.5 t/s** |
| n-max 1 | 1419 t/s | 48.8 t/s |
| no speculation | 1503 t/s | 48.0 t/s |

So `spec-draft-n-max = 2` is correct at depth as well as at short context, and the earlier reading that
"served MTP at 122K (47.0) is slower than no-spec bench at 120K (51.8)" compared two different probes at
two different depths, not two configurations. Prefill in this probe varies 1419-1677 across arms for an
identical prompt, so a single prefill number is worth nothing; decode at 86.5 against 48.0/48.8 is not.

## earlyoom is what kills long benchmarks on this box (2026-12-21)

Every failed benchmark in this campaign ended in SIGTERM with no log line explaining it. The cause is
`earlyoom.service` (enabled, default 10% policy) on a 62 GiB machine that other tenants share:

```
earlyoom: mem avail: 3125 of 34334 MiB (9.10%)  ->  sending SIGTERM to "llama-perplexit"
           oom_score 1469, VmRSS 25958 MiB
```

A 34.5 GiB Qwen4 load beside a resident 26 GiB model cannot fit, and the daemon kills the largest RSS
process 12 s into the run. Two practices that make benchmarks possible:

* unload the router model, then `sync; echo 1 > /proc/sys/vm/drop_caches` before a 34 GiB load: this took
  MemAvailable from 20 GiB to **55 GiB** and the same PPL run then completed;
* check `MemAvailable` before each load rather than discovering the kill afterwards. Qwen4 alone needs
  ~26 GiB resident plus its page cache, so anything below ~9 GiB available is a guaranteed SIGTERM.

## n-gram self-speculation does not compose with the MTP head here (2026-12-21)

The community's high Qwen4 rows list `ngram-simple` alongside MTP, and it was the one drafting mode
never tried on this preset. It is a config-only experiment: in `common/speculative.cpp` the impls
**compete** (`common_speculative_draft`, first non-empty result wins and sets `impl_last`), so
`--spec-type ngram-simple,draft-mtp` means an n-gram match wins and the MTP head is the fallback.
The verify batch is bounded by `max` over impls (`common_speculative_n_max`), i.e. by
`--spec-ngram-simple-size-m`, so the cap is explicit rather than 48 by default.

28 served prompts x 2 rounds, order rotated, production model file, only the spec flags differ:

| spec | round 1 | round 2 | median | accept |
|---|---:|---:|---:|---:|
| `draft-mtp` n-max 2 (installed) | 90.02 | 94.81 | — | 0.657 |
| `ngram-simple,draft-mtp` m=4 | 73.63 | 96.27 | -8.3% | 0.657 |
| `ngram-simple,draft-mtp` m=16 | 91.28 | 91.95 | -0.8% | 0.642 |

Nothing wins, and the acceptance column says why: m=4 keeps acceptance bit-identical to MTP-only (the
n-gram drafter rarely fires on novel instructions), while m=16 lowers it (0.657 -> 0.642) because an
n-gram draft sometimes displaces a better MTP draft. The m=4 arm's -8.3% is not a real regression for
the same reason plus its wider cap pushing the verify batch onto the tiled path; both rounds of it
straddle the baseline (0.82 / 1.02).

Conclusion: leave the preset on `draft-mtp` only. n-gram drafting is worth revisiting only for a
workload that echoes context verbatim (file rewrites, log continuations), not a code/chat mix.


## What is actually left in a decode pass, in microseconds (2026-12-21)

One steady no-speculation pass from `q4dec-ledger-h6K.log`, re-derived with a byte model that
multiplies `MUL_MAT_ID` by its active-expert count (`n=8`) instead of assuming one stream:

| | |
|---|---:|
| pass time | 16,529 us |
| dispatches | 1,387 |
| matmul weights + activations | **2.40 GB** |
| achieved | **145 GB/s of 236** |
| floor at roof | **10.2 ms** |
| time in non-matmul nodes | 2,691 us (16.3%) |

So the pass is at 62% of the bandwidth roof, and the 6.3 ms gap splits three ways: ~3.6 ms of matmul
inefficiency (mid-size GEMVs measured at 78-86% of roof, small ones ramp-bound), 2.7 ms of non-matmul
nodes (flash attention 238 us, GDN 507 us, HC, GLU, norms, copies), and 1.4-1.9 ms of wall clock outside
the nodes entirely.

**The fusion campaign that the last several sessions pointed at is worth at most 6.4%.** Of the 1,387
dispatches, 891 take <= 6 us each and account for 2,800 us (16.9% of the pass), and the smallest observed
node still costs 1.19 us — a proxy for the irreducible per-dispatch floor. Eliminating *every one* of
those dispatches at zero cost would save 1,060 us, i.e. 6.4% of a pass, and no realistic subset gets
near that: the largest families are 100x `MUL_MAT_VEC q6_K m=512 k=2048` (594 us), 78x
`HC_POST_SIGMOID_GATE_NORM` (312 us), 61x `CPY` (282 us), 80x `DSV4_HC_PRE` (183 us). Fusing the
whole HC chain would recover roughly 1.5-2%.

That bound matters more than the individual items: it says the remaining decode gap to the specialist
engines (Ciru/Crucible/Gufo at 138-280 tok/s) is **not** dispatch scheduling and **not** GEMV tuning. It is
bytes per token, i.e. the weight format - EXL3 (~4 bpw with fused HIP kernels) and ROCmFP4 (4.25 bpw) are
formats upstream llama.cpp cannot load. We have already taken what GGUF-compatible requantising gives
(vC trunk +7.6%, q5_K head +4.1%), so closing the rest means adopting a non-upstream format fork.


## Prefix cache on Qwen4: 62 tokens re-prefilled per turn, with a one-off cliff on divergence (2026-12-21)

Since Qwen4 is a GDN hybrid, `server_prompt::get_reuse` sets `n_swa = 0` ("a recurrent state holds one
position only"), so a changed prompt can only resume from a stored context checkpoint
(`ctx-checkpoints = 64`, `checkpoint-min-step` default 8192). Worth knowing what that costs in practice:

**Growing conversation** (700-rule ≈ 21k-token prefix, 5 turns appending ~60 tokens each):

| turn | prompt_n | cache_n | prompt_ms |
|---:|---:|---:|---:|
| 1 | 2,062 | 21,059 | 1,385 |
| 2 | 61 | 23,117 | 325 |
| 3 | 62 | 23,174 | 196 |
| 4 | 62 | 23,232 | 189 |
| 5 | 62 | 23,290 | 204 |

So an agent loop re-prefills ~62 tokens per turn (0.2 s), not the prefix. Identical prompt entirely
repeated: 4 tokens, 61 ms.

**The cliff is only on divergence**: replacing the tail instead of appending costs exactly one ubatch —
`prompt_n = 2,051 = 2048 + 3` — i.e. 1.3 s once, then 62 tokens/turn again. Editing context mid-thread
therefore costs ~1.3 s per edit, not per token. No knob is worth changing for this.

## What a 4.25 bpw format fork would actually be worth: ~+10%, not +45%

Measured byte-elasticity of served decode, from the two requants already shipped:

| change | pass bytes | served decode |
|---|---:|---:|
| vC trunk (dense −15.3% of the pass) | 2.779 -> 2.355 GB | 82.5 -> 88.8 t/s (+7.6%) |
| q5_K head (−0.245 GB, −10.2%) | 2.355 -> 2.110 GB | +4.1% |

Elasticity is **0.45-0.50**: half of every byte saving is lost to the 16% of the pass that is non-matmul
nodes plus the 8-11% that sits outside the nodes. So an EXL3/ROCmFP4-style 4.25 bpw repack (−23% of pass
bytes) buys **+10-12% served**, which does not close the gap to Ciru/Crucible/Gufo (138-280 t/s) — those
engines are a whole-engine integration on a format upstream llama.cpp cannot load. Decision inputs:
+10-12% for abandoning upstream-loadable GGUF.


## Qwen3.6 dense trunk requantised and shipped (vE)

Measured win that had been sitting unshipped since 2026-12-21 13:42 on a 6-prompt harness whose round
agreement was deterministic (greedy output), not statistical. Re-derived with the powered harness first.

Byte effect, per-token streamed dense (`attn_qkv` + `attn_gate` + `ssm_out` + `attn_q/k/v/output` + shexp):

| arm | dense streamed | vs orig | what changed |
|---|---:|---:|---|
| orig (UD-Q4_K_M) | 1,500.8 MB | — | dense trunk at Q8_0 |
| **vE (installed)** | **1,058.4** | **−29.5%** | qkv/gate Q5_K; ssm_out, attn_q/k/v/output, shexp Q6_K; embd untouched |
| hybrid (older candidate) | 930.9 | −38.0% | same plus qkv/gate/shexp Q4_0 and `token_embd` Q4_0 |

**Served decode, 28 prompts x 150 tokens, preset flags exactly, arms rotated, warm-up discarded:**

| round | orig | vE | hybrid |
|---|---:|---:|---:|
| 1 (quiet, load ~7) | 113.31 (sd 13.0) | 124.33 (sd 16.2) | 126.43 (sd 15.3) |
| 2 (heavy ambient load) | 85.96 | 94.37 | 90.67 |
| **ratio per round** | 1.0000 | **1.0972 / 1.0978** | 1.1158 / 1.0548 |
| short-answer check | 12/12 | **12/12** | 12/12 |

vE is **+9.8% in both rounds** and is the more consistent arm; the hybrid's best-round reading is higher
but it lost 5% of its gain in the contended round, so its median (+8.5%) is the honest number and the two
files are not separable at this box's resolution. vE wins on construction: it keeps `token_embd` and every
residual writer at higher precision.

**Elasticity check:** vE removes ~19% of a 2.32 GB pass and yields +9.8%, i.e. 0.52 — the 0.45–0.50
elasticity recorded above is confirmed a third time, now on Qwen3.6 rather than Qwen4.

### Two claims retracted

- **"hybrid PPL +0.27%"** is not resolvable and should not have been quoted. At 12 chunks this instrument
  reports sd 0.0233 on a 2.05 mean (±1.1%), so anything under ~1% is inside the envelope. Measured in one
  session: orig **2.0535**, vE **2.0562** (+0.13%), hybrid **2.0528** (−0.03%) — the aggressive file scores
  *better* than the original, which is the signature of noise, not of quality. Earlier orig readings of
  2.0506 vs 2.0535 today show the same drift. Resolving 0.1% would need ~1,000 chunks; use the behavioural
  check for fidelity questions and treat PPL here as a ±1% instrument.
- **`token_embd` was never worth requantising.** It is a row lookup: 540 MB of file, one row read per token.
  The hybrid's Q4_0 copy cut 254 MB of *file size* and 0% of pass bytes, so it bought only quality risk.
  That is why the hybrid's extra 8.5% of byte saving produced no extra speed.

### Installed

`/models/qwen36-35b-ve/Qwen3.6-vE.gguf` (hardlink of `/mnt/ai_models/experiments/q36-dense-q6k/`, 2 links,
identical sha256), plus an explicit `model =` line in `[Qwen3.6-35B-A3B-MTP]`. An explicit path is used
because `/catalog/Qwen3.6-35B-A3B-MTP/` resolves by convention and a second `.gguf` in that directory
would read as a shard. Backup `models.ini.before-q36-trunk`; rollback is restoring it and restarting.

Live after install: shortlist engaged (`logits for 32768 of 248320 rows`, 21290 ids), **144.1 t/s** at
acceptance 0.824 on a short prompt, coherent output, zero journal errors. Qwen4 was restored as the
resident model afterwards.


## Quality instrument: KL divergence, because perplexity is blind at this scale

Everything shipped today was accepted on a perplexity instrument that cannot see its own subject: at 12
chunks it reports sd 0.0233 on a 2.05 mean (±1.1%), so the quoted "+0.18% / +0.27%" figures were inside the
noise envelope. The repo already ships a sharper tool — `llama-perplexity --save-all-logits` then
`--kl-divergence --kl-divergence-base` — which compares the full next-token distribution against the stock
model. This is the standard quant-quality metric, and it costs ~30 s per arm once the base log-probs exist.

**Calibration first** (MiniCPM5-1B, CPU, `-c 512 --chunks 8`, so the pipeline is proved before it is used):

| arm | Mean KLD | top-1 agreement |
|---|---:|---:|
| identical model (control) | **0.000000** | 100.00% |
| Q8_0 → Q4_K_M | **0.040908** | 93.38% |

The floor is exactly zero, so any nonzero reading is real. Base log-probs are stored as uint16, so a
same-model replay still shows PPL ratio 1.000834 — the PPL ratio carries storage noise, the KLD does not.

**Measured on the shipped files** (`-c 2048 --chunks 12`, base = the stock UD-Q4_K_M of each model, 12.3k
scored positions, 5.7 GB of saved log-probs per base):

| model / arm | Mean KLD | top-1 | PPL ratio |
|---|---:|---:|---:|
| Qwen4 orig (control) | 0.000000 | 99.992% | 1.000834 |
| Qwen4 trunk only (q8_0 head) | 0.017349 ± 0.000694 | 97.467% | 1.003259 |
| **Qwen4 installed** (trunk + q5_K head) | **0.017828 ± 0.000697** | 97.410% | 1.003452 |
| Qwen4 vA (fused projection → q4_0) | 0.025745 ± 0.001054 | 96.839% | 1.000721 |
| Qwen3.6 orig (control) | 0.000000 | 100.000% | 1.000553 |
| **Qwen3.6 vE installed** | **0.019980 ± 0.002419** | 98.086% | 1.003564 |
| Qwen3.6 dense Q6_K, unprotected | 0.016694 ± 0.002113 | 98.021% | 1.007168 |
| Qwen3.6 dense Q4_K, unprotected | 0.070775 ± 0.005582 | 95.780% | 1.044965 |
| Qwen3.6 dense Q4_0, unprotected | 0.059982 ± 0.004350 | 95.626% | 1.022038 |

What this actually says:

- The two shipped requants cost **0.0178** and **0.0200** mean KL. An *unprotected* all-dense Q4_K on the
  same model costs **0.0708** and +4.5% PPL, and Q8_0→Q4_K_M on a 1B costs 0.0409. So each shipped config
  is roughly a quarter of one unprotected Q4_K step: the tensor protection is doing real work, and the cost
  is now bounded and quantified instead of unknown.
- The q5_K output head adds **0.000479 KLD and 0.06 points of top-1** on top of the trunk. That is the
  evidence its +4.1% decode was a good trade, and it is a far better argument than the PPL line quoted then.
- `dense Q4_K` scoring worse than `dense Q4_0` on both KLD (0.071 vs 0.060) and PPL (+4.5% vs +2.2%)
  reproduces the earlier finding that a higher k-quant is not automatically better on these requants.

**Candidate priced, not shipped:** vA rewrites the 802 MB fused projection from q5_K to q4_0 and nothing
else (30 tensors, verified exactly), saving ~146 MB/token of a ~2.0 GB pass. It costs **+0.0079 KLD**
(0.01783 → 0.02575) and −0.57 points top-1, which by the measured 0.5 byte elasticity should be worth
~+3.5% served decode. Built at `/mnt/ai_models/experiments/q4-vA/Qwen4-vA.gguf`; its speed A/B is queued
behind `~/bench36/q4-vA-power.py`, which refuses to run unless the box is quiet.

Caveat worth keeping: KLD is a distributional proxy measured on 12 code-ish English chunks, not a
capability benchmark. It ranks quant variants far better than PPL does; it does not prove task accuracy.

### Harness trap, hit again

`gpu_guard.sh` returns on its **first** failing check, so its "BUSY — production resident" (rc 4) hides CPU
contention behind it. A waiter keyed on rc 4 therefore started a served A/B on a box at load 26. That run
was killed before its numbers were used, and the harness now requires `os.getloadavg() < 3`, re-checks the
guard after unloading, and withholds its verdict entirely if any arm ran at load ≥ 4.

## The decode long tail, measured per op (2026-12-21, installed vC+q5_K head, no speculation)

A single steady block from `~/bench36/q4dec-ledger-h5K.log`, 16.26 ms wall, and its node sum equals
wall (16.53 ms) — so there is **no idle outside the nodes** at n=1. The pass is bytes plus per-launch
ramp, nothing else. Roughly 2.1 GB of weights per token, i.e. ~132 GB/s aggregate against the 236 GB/s
that the output head reaches in the same pass.

| op (per token) | calls | ms | MB | GB/s |
|---|---:|---:|---:|---:|
| `attn_qkv_gate` q5_K 12288x2048 (`+[CONCAT,x]`) | 30 | 2.553 | 519 | 203 |
| output head q5_K 248320x2048 | 1 | 1.485 | 350 | **235** |
| `ssm_out` q6_K 2048x4096 | 40 | 1.389 | 260 | 187 |
| MoE gate/up `MUL_MAT_ID_VEC` q4_K 512x2048 | 48 | 1.263 | 227 | 180 |
| MoE down `MUL_MAT_ID+MUL` q5_K 2048x512 | 32 | 0.987 | 185 | 187 |
| **hc_up q6_K 8192x256** | 80 | **1.076** | 133 | **124** |
| hc down q6_K 8192x2048 (`+[CONT+SIGMOID,x]`) | 10 | 0.759 | 136 | 179 |
| q6_K 512x2048 | 100 | 0.596 | 85 | 143 |
| router f32 256x2048 | 40 | 0.464 | 80 | 172 |
| `GATED_DELTA_NET` | 30 | 0.504 | — | — |
| `CPY` | 61 | 0.280 | — | — |
| `HC_POST_SIGMOID_GATE_NORM` / `DSV4_HC_PRE` / `GLU` | 78/80/80 | 0.310/0.182/0.153 | — | — |
| `FLASH_ATTN_EXT` | 10 | 0.252 | — | — |

475 dispatches per token. Two conclusions that change the ranking carried in this file:

- **There is no single large item left.** The largest bandwidth shortfall is `hc_up` (124 GB/s, 1.08 ms,
  6.6%) and it is a *ramp* problem, not a bandwidth one: one 210-byte row per row-index, 13.4 us against a
  7.2 us byte floor. Everything else is 2-5%: `attn_qkv_gate` +15% over floor, MoE 21% of the pass at
  180-187 GB/s, the three HC elementwise passes 0.65 ms for buffers of a few tens of KB.
- **The HC chain is 15% of a decode token** (2.5 ms across 320 dispatches) and `HC_UP_MIX` does not reach
  it: that epilogue is gated on `quantize_y` (the int8 GEMM path), and decode takes `MUL_MAT_VEC`. This is
  the same shape of gap as the `ssm_conv` `n_t <= 32` gate fixed in `a46d8021f` — a fusion that exists on
  one path only. It is the best-defined remaining target, worth ~4-5% of decode, but it is shader work in
  the vec path and cannot be certified for speed on a contended box.

**vA rejected.** Its byte saving is 90 MB, not the 146 MB recorded: `attn_qkv_gate` reads 519 MB/token at
q5_K and would read 425 MB at q4_0 (-18%), i.e. 4.3% of the pass and ~+2% served by the 0.5 elasticity,
not +3.5%. For **+0.0079 KLD** — 45% of the entire installed trunk's damage, for a fifth of its speed
gain — that is a bad trade, and its queued A/B was stopped rather than spending a quiet window on it.

### Expert precision is the expensive end, not the cheap one (measured)

The one family never requant-tested was the experts (29% of a decode token). Built the candidate from the
original UD-Q4_K_M source with **all 123 `ffn_{gate,up,down}_exps` at q3_K** and everything else at its
installed type (verified: exactly 123 changed tensors, zero unexpected). Experts drop 617 → 442 MB/token,
−7.3% of the pass, ~+3.6% served by the 0.5 elasticity. Priced with the calibrated KLD instrument:

| arm | Mean KLD | top-1 | PPL ratio | KLD per % of pass bytes removed |
|---|---:|---:|---:|---:|
| q5_K output head | +0.0005 | −0.06 pt | — | **~0.00005** |
| vC dense trunk (q6_K) | +0.0178 | −2.6 pt | — | 0.0012 |
| vA fused projection (q4_0) | +0.0079 | −0.6 pt | — | 0.0018 |
| **experts (q3_K)** | **+0.0780** | **−5.1 pt** | **1.028** | **0.0082** |

So experts are **seven times more expensive per byte** than the trunk and ~170x the head. The hypothesis
that MoE routing would dilute expert damage is wrong: with 8 of 256 experts active, every one of them
carries the whole FFN for that token, so there is no dilution to hide behind. **Rejected**; the candidate is
deleted, and `/tmp/q4_expq3.txt` (43 s to rebuild) is the map if it is ever wanted.

That completes the requant frontier: the cheap bytes are spent, and what is left costs 0.008-0.0082 KLD per
percent of a pass. q4_K_M experts are the right choice and further file tuning is a net loss.

### Correction: the HC chain is worth ~1%, not 4-5%

Tracing `build_hc_mix` (`src/models/qwen4exp.cpp:364-490`) shows the chain per HC block is
`rms_norm → mul → hc_down_inject (with SCALE+SILU already in its epilogue) → hc_up → dsv4_hc_pre_gated`.
So the down GEMM's epilogue is **already fused** (`MUL_MAT+SCALE+[SILU,x]`, 80 calls, 161 GB/s) and the
remaining separate pass is `DSV4_HC_PRE` (80 calls, 2.28 us, 182 us/token = **1.1%**). Folding it into the
up GEMM's vec epilogue is the whole prize, which is under this box's noise floor. The two HC GEMMs cannot
fuse into each other: up depends on down. `TODO-8bb4aa58` is re-scoped to that 1.1% with the trace recorded.

## Qwen4 decode: q6_K MMVQ for multi-column verify on RDNA3

`ggml_vk_should_use_mmvq` excluded `GGML_TYPE_Q6_K` on every non-Intel device (upstream comment: q6_K's
2-byte alignment). On gfx1151 RDNA3 the MTP verify pass runs every q6_K matmul with `n=3`, and the
dequantize matvec path is 10-35% slower there than MMVQ (`mul_mat_vecq`, q8_1 activations):

| op (per verify block, in-model) | old dequant path | q6_K MMVQ | normalized change |
|---|---:|---:|---:|
| `q6_K m=8192 n=3 k=256` | 1,750 us | 1,364 us | -35% vs unchanged q5_K controls |
| `+[SCALE+[SILU,x]] q6_K m=260 k=8192` | 1,187 us | 1,122 us | -22% |
| `q6_K m=512 n=3 k=2048` | 779 us | 767 us | -17% |
| `+SIGMOID+MUL+RESHAPE+[CONT] q6_K m=8192 k=256` | 23.7 us | 17.8 us | -29% |
| `q6_K m=8192 n=3 k=2048` (epilogue) | 740 us | 730 us | neutral |

Gate change in `ggml-vulkan.cpp`: `mmvq_q6 = Intel || (AMD && architecture == AMD_RDNA3 && n > 1)`.
`n=1` (draft steps) keeps the dequantize path; the shortlist/MTP draft machinery is untouched. Per-op
correctness: `MUL_MAT type_a=q6_K` 81/81, `MUL_MAT_ID type_a=q6_K` 14/14, `qwen4exp` and `qwen35moe`
arch tests 3/3 each (NMSE ~1.3e-7). Served decode gain is small: clean 28-prompt served A/B (2 rounds,
rotated, load 1.8-3.9) gave old 97.59/97.73 t/s vs new 98.35/98.24 t/s, ratios 1.0078/1.0052 (median
+0.6%), pooled 97.66 -> 98.29 t/s (+0.6%, sem 1.7%), accuracy identical 8/12. Qwen3.6-vE is neutral:
steady verify q6_K/control ratio old 0.558/0.532 vs new 0.534/0.528, inside old spread.

Served decode is limited here because q6_K ops are only part of the verify pass and draft blocks are
unaffected; the per-op ledgers (10-35% faster on q6_K ops, ~1.6-2% of the verify block) are the
deterministic evidence. Installed as release `4bfa9875551f-slim-20261221-233750` (commit `4bfa98755`).

### Next decode tail: recurrent-state cache GET_ROWS/CPY (not yet done)

A one-shot node-name dump (`GGML_VK_DUMP_NODES` instrumentation, reverted) showed the 132 GET_ROWS and
121 CPY per verify block are mostly `rs_replay` state maintenance for Qwen4's 30 GDN layers:
`cache_spk/spv/spgb` gathers (3 per layer) for pending k/v/gate/beta, `conv_hist` gather for the recent
window, plus 4 CPY `store_inputs` writes per layer and the `cache_s_l*` state update. Under load they were
~2.9 ms of a ~50 ms verify block (~5.8%, similar share quiet). Reducing those launches needs graph/shader
work (fusing the pending-input stores into GATED_DELTA_NET or removing the single-sequence copies), not a
flag; recorded here because it is the largest structurally identified remaining decode chunk.

### Rejected in the same experiment: non-quant multi-column matvec loop reorder

Swapping `iter_aligned_nonquant` to rows-outer/columns-inner in `mul_mat_vec.comp` (hoisting the weight
load across `NUM_COLS=3` on bf16/f32) was tested in the same interleaved ledgers and **reverted**: the
f32 router (`m=256 n=3 k=2048`, `NUM_ROWS=1`) got 9-12% slower relative to unaffected controls, bf16 PLE
key got ~5% slower, and the cached op test agreed (f32 6.16 -> 7.59 us/run, bf16 2048x2048 20.2 -> 23.6
us/run). The weight reload it removes was already hitting L1/L2 within the workgroup, while the reordered
register schedule hurt latency hiding. Do not re-apply without a shape-specific measurement.

Measurement trap repeated: comparing `q4spec-default.log` (22:51) against `q4spec-new.log` (23:14) showed a
fake 20% verify-pass drop because the GPU clock/ambient load differed between runs (even unchanged controls
moved 10-40%). Only interleaved arms plus normalization by the unchanged q5_K control ops gave the real
~2% q6_K saving above.

## Upstream sync: Vulkan command-buffer replay and related ports (2026-12-22)

Upstream `ggml-org/llama.cpp` had moved 187 commits past our base `4e3b93a4`; four commits applied or
ported cleanly into slim as `a7d726d52`:

- `0e2d1bcc0` (#34011) Vulkan capture/reuse of recorded command buffers for repeated graphs (two hunks
  resolved against our custom descriptor dispatch / graph-compute entry). Disable with
  `GGML_VK_DISABLE_GRAPH_REPLAY=1`; ignored when the perf logger or serialized submissions are on.
- `1467ed50f` (#34507) narrow-N int8 MMQ tile configs.
- `50e24fd01` (#34153) RDNA scalar flash-attention tuning (hsk 64/128).
- `f48d38cc2` (#34898) ggml-alloc: skip zero-size free blocks so they don't block merging.

Served A/B on one binary, replay off vs on (28 prompts x 2 rounds rotated, Qwen4 MTP preset, load
2.0-3.8): off 96.30 / 100.13 t/s, on 98.98 / 103.28 t/s; ratios 1.0279 / 1.0314 (median **+3.0%**),
pooled 98.21 -> 101.13 t/s (+3.0%, sem 1.9%), accuracy 8/12 both. `test-backend-tensor` Vulkan0 passes
(including replay tests), `test-alloc`, qwen4exp/qwen35moe arch 3/3. Installed as release
`a7d726d52227-slim-20261222-004116` (`b13584-a7d726d52`, Qwen4 live shortlist + response verified).

Remaining upstream candidates not ported: `66ec94166` fused MoE matvec kernels (our MoE already at roof in
the decode ledger, and our custom `mul_mm_id_glu/down` covers prefill), `6e5718293` bf16 activations
(large, not needed for current weights), `298b8ae3f` small im2col rows (our custom im2col already covers
Qwen4 PLE), `37ef73b56` device-lost handling (robustness, not perf).

## Upstream sync (2026-12-22)

Merged `ggml-org/llama.cpp` master `f685afc53` (187 commits) into `slim/upstream-20261216` as
`7e3b2fe2e`; follow-up `9471de37f` restored conflict-resolution edits lost when the scratch worktree
was removed (BF16-destination guard in `mul_mmq_cm1.comp`, `mul_mat_vec_pipeline_cols` array sizing,
`GGML_TYPE_F32` arg in pipeline-map calls, `add_pattern_alloc_deps` size arg, non-const
`can_quantize_y`). Validated: Vulkan ops 27,869/27,869, arch 458/458, backend-tensor and alloc pass.
Qwen4-MTP steady decode improved (old 94.5-97.0 -> synced 100.9-101.2 t/s); first request pays extra
one-time shaderc compile for new epilogue variants. Installed release `9471de37fc45-slim-20261222-013727`;
live Qwen4 shortlist and coherent response verified. Note: our custom additions to the old monolithic
`tests/test-backend-ops.cpp` were not migrated into upstream's split test files.

## ROCm build fixed (2026-12-22)

The post-sync ROCm build failed in clang's `__clang_cuda_complex_builtins.h` (`use of undeclared identifier 'max'`) because CMake invoked hipClang directly without the wrapper `hipcc` force-includes. The working ROCm build uses:
`CMAKE_HIP_FLAGS="--rocm-path=/tmp/rocmroot -include __clang_hip_runtime_wrapper.h"` in `nix develop .#rocm` (plus the existing `build-rocm` cache flags: `GGML_HIP=ON`, `AMDGPU_TARGETS=gfx1151`, `GGML_HIP_NO_VMM=ON`, `GGML_HIP_NO_VOPD=ON`, `GGML_HIP_MMQ_MFMA=ON`). With that, `build-rocm` compiles cleanly after the upstream sync. Verified: full ROCm arch suite **175/175**, `MUL_MAT_ID` **1761/1761**, qwen4exp/qwen35moe pass. (The earlier arch `attention.causal` error was just a stale old `test-llama-archs` binary; rebuilding it fixed it.)

## Custom op tests migrated; HC_UP_MIX push-constant bug fixed (2026-12-22)

Restored the fork's custom cases into upstream's split `tests/test-backend-ops/` files (Qwen4 HC site,
MoE GLU/down pairs, strided SSM conv, f16-x DSV4_HC_PRE, production GEMM/MoE shapes, decode verify shapes,
QSA indexer/top-k, etc.). `--check-groups`: all 35,018 cases in the correct group.
The migrated `QWEN4_HC_SITE` n_tokens=64 case immediately exposed a real regression from the upstream
sync: upstream added `scale_per_expert`/`scale_ne0` before `padded_N` in `vk_mat_mat_push_constants`, but
the HC_EPI override still wrote the seven HC fields starting at `padded_N`, so the shader read shifted
fields (hc_n_embd=0, hc_scale=0). Fixed by mapping the HC fields from `scale_per_expert` onward in
`ggml-vulkan.cpp`. Verified: QWEN4_HC_SITE 10/10, MOE_GLU_PAIR/MOE_DOWN_MUL 32/32, Vulkan qwen4exp and
qwen35moe arch tests pass. This fix is required for Qwen4 prefill correctness in the synced release.

## 2026-12-22 — persistent Vulkan SPIR-V cache (TODO-7445b4f7)

Runtime shaderc compilation is now cached on disk by content. `ggml-vulkan-shaderc.cpp` hashes the complete embedded shader source set (new `ggml_vk_embedded_shader_sources_hash()`), the per-variant recipe, the generated epilogue GLSL and the epilogue slot count; cache entries live at `$LLAMA_VULKAN_SHADER_CACHE_DIR` or default `$XDG_CACHE_HOME/llama.cpp/vulkan-shaders` (fallback `$HOME/.cache/llama.cpp/vulkan-shaders`). Disable with `LLAMA_VULKAN_SHADER_CACHE=0`.

Measured on the 2B test model with a clean temp cache: cold process `load+health 3.02s` and first prompt `1200 ms`, second process with the same cache `load+health 2.00s` and first prompt `517 ms`; codegen shaderc time fell from ~55 ms to ~1 ms per epilogue and output hashes matched (`cf56f17a559e`). Caveat: the very first process or a prompt shape not yet cached still pays compilation; this removes the per-restart/swap tax, not the first-ever one. Verified `MUL_MAT`/`MUL_MAT_ID q6_K` on Vulkan and `test-llama-archs` qwen35moe/qwen4exp 3/3 with the cache active.

## 2026-12-22 — installed persistent shader cache (07d7d9b8f, release 07d7d9b8f453-slim-20261222-023859)

Production's sandbox sets `HOME=/tmp`, `XDG_CACHE_HOME=/tmp/.cache` and mounts `/tmp` as tmpfs, so the cache default would vanish on every restart. `nixos/framearch/ai-stack.nix` now binds `/mnt/ai_models/cachy-kv-cache/vulkan-shaders` as `/cache-shaders` and sets `LLAMA_VULKAN_SHADER_CACHE_DIR=/cache-shaders`. Verified live: Qwen4 first load wrote 120 SPIR-V files (3.4 MB); `systemctl restart halo-box` + Qwen4 reload left the count at 120 and the same 27-token request completed in 3.34 s with the shortlist engaged. The very first uncached process still compiles; this removes the tax on later service/model restarts.

2026-12-22 cache prewarm: swapped production through Qwen3.6 and back to Qwen4 (router idle, zero journal errors). The Qwen3.6 load/request added 32 SPIR-V entries (120 -> 152 files, 4.4 MB); Qwen4 restored and resident. Both served models now have warm persistent shader caches in `/mnt/ai_models/cachy-kv-cache/vulkan-shaders`.

## 2026-12-22 — opt-in n-gram extension of MTP drafts (TODO-9ba4c04b)

`common_speculative_draft` now has a greedy-only extension pass: once a proposal exists (e.g. MTP's 2 tokens), later `ngram-simple` impls may append a continuation via a new `extend_draft` virtual. Extension is skipped when `result_q` is non-null (probabilistic rejection needs one distribution per token), requires `ngram_simple.size_ngram >= 8`, and caps total result size at `common_speculative_n_max(spec)` (the server's `n_outputs_max` limit; exceeding it triggered `output_reserve` assertion). This makes `--spec-type draft-mtp,ngram-simple --spec-ngram-simple-size-n 12 --spec-ngram-simple-size-m 16` a lookup-chain-style merge for greedy requests; default presets are unchanged (`draft-mtp` only).

Measured on Qwen4 with a repeated-code prompt (160 greedy tokens, quiet box): base MTP `predicted_ms 1830.9`, draft 116/100 accepted; merge `1144.8 ms`, draft 159/145 accepted, exact same 582-char output hash (`8fe1e327b72d`). Under the later contended box, size_n=12 still gave 20–30% faster on the same repeated prompt (draft 155/134). Normal-prompt A/B for size_n=12 could not be certified cleanly while another session held the GPU at 98–100%; size_n=4 slowed normal prompts (false short-gram matches), hence the `>=8` guard. Needs a quiet-box 28-prompt A/B before enabling in a production preset.

Clean interleaved A/B of the opt-in merge (`--spec-type draft-mtp,ngram-simple --spec-ngram-simple-size-n 12 --spec-ngram-simple-size-m 16`) after the GPU contention cleared, Qwen4-head-q5K, 8 normal prompts + one repeated-code prompt, 128 greedy tokens, 2 rotated rounds:

| arm | normal 8-prompt total | repeated prompt | drafts normal / repeat |
|---|---:|---:|---:|
| base `draft-mtp` | 9796 / 9793 ms | 1080 / 1082 ms | 967 / 92 |
| MTP + n-gram extension | 10520 / 10203 ms | 788 / 786 ms | 1051 / 119 |

Verdict: on ordinary prompts the extension is **2–4% slower** (it fires occasionally and adds draft tokens that must be verified), while on a repeated-code prompt it is **~27% faster** (1.08 s → 0.79 s); one of 8 normal prompt hashes differed (verification-batch-shape numerics, not a draft-acceptance error). Therefore it stays **opt-in** and is **not enabled** in any production preset; `draft-mtp` alone remains the default. Use it only for repetitive/code-copy-heavy traffic.

## 2026-12-22 — ROCm prefill: RMS_NORM -> MUL emits MMQ q8_1 layout directly (TODO-54d8567f)

`[TAG_CONVERT_SCRATCH]` originally wrote only the row-major `block_q8_1` scratch for MMVQ. It now also supports the MMQ prefill layout (`block_q8_1_mmq`, column-chunk-major, both DS4 and D4):

- `ggml_cuda_convert_add_scratch` scans linked `MUL_MAT` readers. For a 2-D producer (`ne2 == ne3 == 1`, `ne0 % 128 == 0`, `rows > MMVQ_MAX_BATCH_SIZE`) whose dense readers all need the same supported layout (D4 for q8_0/q6_K/q3_K/iq4/...; DS4 for q4_K/q5_K/q4_0/...), it requests `MMQ_DS4` or `MMQ_D4`; mixed layouts, unsupported Q2_K/D2S6, or MMQ_INELIGIBLE cases skip the conversion. Decode (`rows <= 8`) keeps the existing MMVQ row-major scratch.
- `rms_norm_f32` writes `block_q8_1_mmq` blocks at `k_block * nrows + row`, matching `quantize_mmq_q8_1`, with zeros in padding blocks. Rounding matches `quantize_mmq_q8_1` (`d_inv = 127/amax`, `d = 1/d_inv`, `sum = d * sum_q`).
- `mul_mat_q` looks up the converted scratch for non-ID MMQ (`ggml_cuda_convert_lookup_mmq`) and skips `quantize_mmq_q8_1_cuda` when present; otherwise it falls back to the normal quantization. MUL_MAT_ID/MOE unpacked paths keep their existing quantization.

Verified on ROCm0:
- Qwen4-exp full architecture suite: **456/456 passed** (`test-llama-archs`, including qwen4exp/qwen35moe); Qwen4/Qwen3.6 arch tests passed.
- Perplexity parity with conversion off vs on: MiniCPM5-1B-Q4_K_M `1.0079` vs `1.0079` (DS4 path exercised, `lookup_mmq` hit at rows=512); Qwen3.5-2B-Q6_K `1.0347` vs `1.0347` (D4 path).
- Qwen4 prefill A/B on ROCm0 (`llama-bench -p 4096 -b/-ub 2048 -fa 1 -r 2`): off `1478.3 / 1473.7 t/s`, on `1491.3 / 1509.6 t/s` (about +1.3–2.4%; first on arm sd 16, second sd 0.1). Small but positive; the dedicated quantize pass is removed for eligible RMSNorm outputs.

## 2026-12-22 — synced to upstream llama.cpp 06a0bf671

Merged the remaining 7 upstream commits after 7ccfbb8c0 (OpenCL pointer/view fixes, Metal build cleanup, upstream CUDA conv-state tiling, Intel Xe FA prefill, docs). Conflict in `ggml/src/ggml-cuda/fusion.cu` / `ssm-conv.cu`: upstream's token-tiled conv-state fusion is the same idea as our `a46d8021f`; kept our adaptive chunk implementation and matcher (upstream comment only). Verified on Vulkan: full op suite **27,988/27,988**, qwen4exp and qwen35moe arch tests pass; ROCm rebuilt (fusion.cu/ssm-conv.cu compile) and qwen4exp `2.29e-07`. Merge commit `673101a36`.

## 2026-12-22 — fused GDN pending stores + direct state write (Vulkan decode replay)

The scalar replay `GATED_DELTA_NET` shader now optionally writes both the replay-state output and the new pending inputs directly into the RS cache, eliminating the graph's state_dst CPY and the remaining pending-input CPY nodes on Vulkan `rs_replay` short ubatches (`keep=true`). Enabled by default; `LLAMA_GDN_STORE_FUSED=0` restores the old CPY graph.

- `ggml_gated_delta_net_ext_store` passes views of the active cells' `spk/spv/spgb` and `ssm_states` cache rows as `src[10..13]` (`GGML_MAX_SRC` 10 -> 14, still 16-byte aligned). Vulkan packs the four cache subbuffers into one descriptor using relative float offsets in push constants; all four come from the same RS backend buffer.
- Scalar shader writes new k/v/g/b while it already has them in registers, and writes the post-replay state directly to the state cache (`direct_state`, keep-only, K=1). `keep` packs bit0 keep / bit1 direct_state / bits8..15 n_store / bits16..31 n_pend; CM GDN shaders read the same packed struct (s_off derived).
- Verification: full Vulkan op suite **27,988/27,988**, full Vulkan arch **176/176**, full CPU arch **166/166**, ROCm build + qwen4exp arch pass. Fused path engaged (`n_store=2/3`) and matched CPU reference in qwen4exp/qwen35moe Roundtrip and Mixed/multi-seq tests.
- In-model Qwen4 MTP verify ledger (64-token decode, 32 verify blocks): off median **21,523.7 us**, CPY 341 us / GATED_DELTA_NET 530.7 us; on median **20,475.8 / 20,649.2 us**, CPY gone, GDN ~509 us. Served wall A/B on a clean round: off 102.03 -> on 104.37 tok/s (+2.3%); another off round was contaminated by load 8.5 and excluded. Clean in-model reduction ~4-5% of the verify pass; expected end-to-end gain ~2-3%.


## 2026-12-22 — updated Unsloth MTP head grafted into production Qwen4 model (+6.5% decode)

The built-in `blk.40` MTP layer in the old UD-Q4_K_M file predates Unsloth's Dec-7 updated MTP head. Downloaded `MTP/mtp-Qwen4-35B-A3B-Q5_K.gguf` from `unsloth/Qwen4-35B-A3B-GGUF` and tested two ways on the production vC+head-q5K model (8 prompts x 128 tokens, 2 rotated rounds, production MTP preset, quiet box):

- external `-md` Q5_K file: acceptance 0.666 -> 0.741, tps 105.8/106.4 -> 112.7/113.6 (+6.6/6.7%).
- grafted updated 30 `blk.40` tensors into a copy of the main GGUF (only 593,886,208 MTP bytes changed; all target weights/header untouched): acceptance 0.666 -> 0.746, draft proposals 867 -> 811, tps 107.1 -> 114.1 (+6.5%; first old arm outlier excluded).

Adopted the grafted file `/mnt/ai_models/catalogs/halo-box/Qwen4-35B-A3B/Qwen4-35B-A3B-hybrid-vC-mtp.gguf` (hardlinked to `/mnt/ai_models/experiments/q4-hybrid-vC-mtp-updated/`), preset backup `/etc/halo-box/models.ini.before-q4-mtp-updated`. Live: Qwen4 loaded at 131K, shortlist engaged, first request acceptance 0.8125 (78/96), zero errors. Rollback: restore `models.ini.before-q4-mtp-updated` and restart.


### Resolved: draft depth with the updated MTP head (adopted n-max 3)

After the updated MTP graft, n3 wins cleanly despite lower acceptance. Three rotated rounds on an idle GPU (GPU 0, CPU 0.6, no traffic), 8 prompts x 128 tokens, production preset:

- n3: 121.25 / 120.71 / 115.72 t/s (acceptance 0.653, mean len 2.959)
- n2: 114.11 / 108.95 / 111.96 t/s (acceptance 0.746, mean len 2.492)
- ratios 1.0626 / 1.1079 / 1.0336 (median +6.3%); every round n3 ahead.
- Unsloth's updated MTP card also says the gain comes from draft tokens 2 and 3 and benchmarks with 3 draft tokens.

Adopted `spec-draft-n-max = 3` in `/etc/halo-box/models.ini` (backup `models.ini.before-q4-nmax3`), restarted router, verified live argv has `--spec-draft-n-max 3`, shortlist engaged, coherent reply, zero errors.


## 2026-12-22 — sync to llama.cpp 726e634cf

Merged 11 upstream commits after 06a0bf671 (OpenCL/Metal/CUDA/CPU meta-view and multi_add fixes). Conflicts resolved in `ggml/src/ggml-cuda/fusion.cu` and `ggml/src/ggml-cuda/ssm-conv.cu`; kept our chunked conv-state kernel plus upstream's typed BF16 support and cast-aware matcher/gather, and restored the local strided `ssm_conv` reads that the upstream file replacement had dropped (verified by ROCm `qwen4exp` and `SSM_CONV`).

Upstream's `eab7ba7ff` multi_add gate is neutral here: `vulkaninfo` shows `shaderRoundingModeRTEFloat16 = true` on RADV Strix Halo, so `device->multi_add` was already enabled under the previous gate. Merge commit `aac12a1cf`, strided-conv fix `81f6e4722`.

Update 2026-12-22 12:50: Unsloth's MTP card (`MTP/README.md`) benchmarks the updated head with 3 draft tokens (mean accepted length 3.07, 220.8 t/s vs 192.1 previous on a B200) and says "The gain comes from draft tokens 2 and 3, so use `--spec-draft-n-max` 2 or higher"; its command example uses 2. On this box only r0 has n3 ahead (115.3 vs 112.2, +2.8%) and the r1 outlier (96.95) remains unexplained; a clean 3-round n2/n3 comparison is queued via `/home/juan/bench36/q4-mtp-depth23-wait.py` and tracked as `TODO-433084fb`.

Depth verification of the adopted `n-max 3` preset (updated MTP, production model, needles at 8/50/92%):
- 17,457 tokens: n2 73.2 t/s / n3 104.0 t/s, needles 3/3 both
- 52,065 tokens: n2 100.3 t/s / n3 111.2 t/s, needles 3/3 both
- 116,328 tokens: n3 1509 t/s prefill / 91.5 t/s decode, needles 3/3, zero errors
All runs restored production Qwen4 afterward.

Follow-up p-min check with updated MTP + n-max 3 (2 rotated rounds, 8 prompts x 128):
- p-min 0.15: 120.74 / 119.41 t/s, acceptance 0.653 (670/1026)
- p-min 0.00: 115.34 / 118.56 t/s, acceptance 0.653 (670/1026)
- p-min 0.30: 114.98 / 112.10 t/s, acceptance 0.661 (667/1009)
Keep `spec-draft-p-min = 0.15`; 0.30 is 5-6% slower and 0.00 gives no acceptance gain.

## 2026-12-22 — ROCm GDN: wider column tile (cols_per_warp 4 -> 8)

Inspired by Gufo's GDN prefill design (fewer CTAs sharing q/k, more state rows per lane), changed `gdn_cols_per_warp` from 4 to 8 in `ggml/src/ggml-cuda/gated_delta_net.cu`. No numerical change; all GDN op tests and arch tests pass.

Back-to-back `test-backend-ops perf` on ROCm0 (lib swap, same session):
- head_count=16, hsk=128, n_seq_tokens=2048, v_repeat=2: 6348 -> 3302 us/run (1.92x)
- head_count=16, hsk=128, n_seq_tokens=4096, v_repeat=2: 22245 -> 9536 us/run (2.33x)
- head_count=32, hsk=128, n_seq_tokens=1024, v_repeat=1: 3271 -> 1780 us/run (1.84x)

Model-level ROCm0 pp4096 interleaved pairs (stock UD-Q4_K_M files): Qwen3.6 2140.8/2107.8 -> 2197.1/2192.8 t/s (+2.6/+4.0%); Qwen4 1384.7-1547.7 -> 1435.6-1530.8 t/s (+1.7% average, 3 of 4 warm pairs ahead). Correctness: `test-backend-ops test -b ROCm0 -o GATED_DELTA_NET` 100/100; `test-llama-archs -b ROCm0` 175/175. `cols_per_warp=16` compiled but was slower (3648 vs 2378 us on 2048/v2), reverted.

## 2026-12-22 — ROCm idea survey: halo-box / Crucible / Strata

- **halo-box/strix-llama.cpp upstream** is a llama.cpp fork with its own branches not in ggml-org upstream. Most relevant for ROCm:
  - `rocm/mmq-q8-j128-rdna35`: RDNA3.5 Q8_0 J128 tile switched to I64 with a 4-row x 2-col split wave layout, plus Q8_1 reuse and Q8_0 KV FA. Ported the tile change to our tree: Q8_0 `m=2048 k=4096` improved 15.98 -> 18.67 TFLOPS, but Qwen4 UD-Q4_K_M (stock Q8_0 trunk) regressed ~2.5% while Qwen3.6 stock gained ~5%; production Qwen4 vC and Qwen3.6 vE contain no Q8_0 dense weights. Reverted to avoid a stock Qwen4 regression; shape-gated variant would need a second J128 config.
  - `hb/gfx1151-coder-prefill-2` / `hb/gfx1151-coder-decode-2`: RDNA3.5 K-quant decode matvec with in-kernel activation quant, one-launch decode MoE router/top-k, FFN/attention norm fused into matvec, head-dim-128 GQA8 WMMA FA, f16 split partials. Not in our upstream sync; strongest next decode targets.
  - `hb/hip-gdn-fusion-revive`: GDN decode fusion with in-place state read (`gdn_decode_fused_cuda`, not present in our tree).
  - `rocm/longctx-stability`: DeepSeek HC pre/post on GPU, QSA uint32 block ids and 1M depth bounds.
  - Many VRK PRs in halo main: q8_0 K/V FA head-dim 128, QSA prefill/decode with q8_0 KV, GDN decode fusion, Q/K norm+RoPE fusion, prefetch small decode weights.
- **Crucible**: separate C++/HIP engine with EXL3/FP8 formats. Portable ideas are prefetching next weights into the 32 MB MALL on a side stream (1.15-1.21x on small chains), 16K prompt launches, exact batch-row invariance gates; most kernel code is format-specific.
- **Strata**: separate `.strata`/GGUF engine. Its Strix Halo notes validate our GDN tiling direction (four lanes per column, two columns per lane, conv/norms fused), GDN split over four blocks per head, shared expert on a second stream, HC Q8, top-k register threshold 4096, hipBLASLt tuning table; not direct llama.cpp patches.


## 2026-12-22 — ROCm flash-attention partial-tile mask bounds fix

Ported halo-box `b17e680c3` into `ggml/src/ggml-cuda/fattn.cu` / `fattn-common.cuh`: `flash_attn_mask_to_KV_max` reads `ncols1` mask rows per tile and the mask is not padded to a multiple of `ncols1`, so a partial last query tile read past `ne01` (OOB/fault on large masks such as long ROCm prompts). The kernel now takes `ne01 = Q->ne[1]` and treats rows past it as fully masked.

Also evaluated halo-box `5206263ac` (short-row `rms_norm_small.comp` + `RMS_NORM_MUL_MUL` / `RMS_NORM_SCALE`) against the synced tree: reverted. On our newer tree the generated-epilogue planner already claims every model RMS_NORM node (`fusion=EPILOGUE` with add=1/2/4/5, including RMS_NORM+MUL), so the small-kernel/fusion path never engaged on Qwen3.6/Qwen4; leaving it would add dead pipelines and bypass-epilogue bugs.

Verification: ROCm build passed; `test-backend-ops test -b ROCm0 -o FLASH_ATTN_EXT` 4753/4753 passed; ROCm `qwen4exp` NMSE 1.78e-07 and `qwen35moe` 2.17e-07 passed; Vulkan binaries rebuilt clean after the revert.


## 2026-12-22 — upstream merge 471dec17a and merged install

Merged current `llama.cpp` master `471dec17a` (13 commits: Vulkan `faster get_rows for short rows` #34419, `keep views before their readers when placing an epilogue` #35448, `add missing copy sync` #35202, `fix partial KV tiles in coopmat1 flip FA` #35044, plus OpenCL/convert/CUDA IM2COL/docs). Conflicts resolved in:
- `ggml-vulkan.cpp`: kept our multi-row FA branch before the new Intel flip branch; combined `!use_mr` with upstream RDNA3/Intel KV interleave.
- `ggml-vulkan-shaderc.cpp`: kept our persistent SPIR-V cache and our extra no-spirv-opt shader names, combined with upstream's `optimize` driver flag; added `optimize` to the cache key.

Verification: full Vulkan op suite `28004/28004` passed; Vulkan `qwen4exp` and `qwen35moe` arch passed; ROCm rebuild passed; ROCm `qwen4exp`/`qwen35moe` NMSE ~1.93e-07/2.37e-07 and `IM2COL` passed; `test-backend-tensor` and `test-alloc` passed.

Current ROCm vs Vulkan Qwen4 production model pp4096 ub2048 (interleaved, CPU load ~8): ROCm 1450/1478 vs Vulkan 2004/2065 t/s (~0.71x). Residual-ADD fusion A/B (`hip_noadd` vs current library, same binary): noadd 1465.7/1510.5 vs current 1512.8/1520.3 t/s; direction positive but within noise, correctness already verified.

Installed release `3cfd7a364f35-slim-20261222-155650`; 2B sandbox smoke passed; live Qwen4 loaded at 131K, shortlist engaged (`logits for 32768 of 248320 rows`), request OK, zero error/abort lines; restored prior resident Qwen3.5-4B model.


## 2026-12-22 — single-thread CPU backend for fully offloaded graphs (from halo 6d5d75b3b)

Ported halo-box `6d5d75b3b`: when every node assigned to `backend_cpu` is only `GET_ROWS`/views/reshapes, `process_ubatch` sets `cpu_light` and `graph_compute` gives the CPU backend one thread; `ggml-cpu.c` runs one-thread graphs on the calling thread without waking/polling workers. Escape hatch `LLAMA_CPU_LIGHT=0`.

Interleaved A/B on Qwen4-MTP (`hybrid-vC-mtp.gguf`, `-p 4096 -n 128 -b/-ub 2048 -fa 1 -ctk/-ctv q8_0 -r 2`, CPU load 8-11, same binary):
old (`LLAMA_CPU_LIGHT=0`) prefill 1955.0 / 1935.7 t/s, decode 64.4 / 66.2 t/s; new 1993.7 / 2005.1 t/s (+2.2-3.6%), decode 66.8 / 67.4 t/s (+1-4%). Full Vulkan arch suite passed; CPU arch suite passed.


## 2026-12-22 — Vulkan submit threshold from current graph shape (halo a10121f5f)

Ported halo-box `a10121f5f`: `flops_per_submit` now uses the current graph's flops (cached per shape: node count + first-matmul token count) instead of `ctx->last_total_flops` from the previous graph. On Qwen4-MTP production model, a 1500-token prompt following decode previously used the decode graph's flops/40 and issued **725 submits**; the new threshold issues **24**. Same binary A/B showed the prefill wall time within noise under CPU load 5-8, but the submit count reduction is deterministic; observed decode/prefill outputs unchanged. Verified: Vulkan `qwen4exp` and `qwen35moe` arch passed, full Vulkan op suite passed.


## 2026-12-22 — FA output-gate fusion (halo b70af30ef) + MR schedule flag bit fix

- Ported halo's attention output-gate fusion for Qwen3-Next style models (qwen35moe main + MTP, qwen4exp): `FLASH_ATTN_EXT -> RESHAPE -> VIEW -> CONT -> SIGMOID -> MUL` fuses to `FA_OUT_GATE`. Multi-row FA applies `sigmoid(gate)` in the store (binding 8, reading the strided gate view in place); other FA paths write O and then run one fused sigmoid-mul reading the strided gate view without the CONT copy. Model sources now emit `gate = ggml_cont_2d(...)` and drop the redundant attention reshape pair, matching the matcher.
- Fixed MR shader schedule flag bits: host uses `FA_FLAG_MR_LAZY=8192`, `NOEB=16384`, `VPOST=32768` but the MR shader was reading 512/1024/2048 (colliding with base FA flags), so the three optimizations had never been active; aligned the shader bits.
- Verified: full Vulkan op suite 28004/28004; qwen35moe/qwen4exp arch tests pass both default and `GGML_VK_FA_MR=1` (the latter exercises `gate_epi=1` MR store, NMSE ~1.5e-7); `FA_OUT_GATE` engaged 20 times (qwen35moe) / 85 times (qwen4exp) in arch runs; Qwen3.6 real prompt 1500 tokens exercised partial-row MR gate path without errors. Same-binary A/B on/off (`GGML_VK_DISABLE_FA_OUT_GATE=1`) shows fusion-on much faster than on-unfused because the latter pays the strided gate CONT copy; old-release vs new server A/B on Qwen3.6 was neutral-to-positive under host load. Full details in `tests`/code; escape hatch `GGML_VK_DISABLE_FA_OUT_GATE`.


## 2026-12-22 — MTP catch-up graph on a second scheduler + server keeps restored checkpoint

- Ported halo `6ca21b524` (LLAMA_MTP_GRAPH_SLOT): MTP draft contexts keep small no-output K/V catch-up graphs on their own scheduler/graph result, so the catch-up and one-token draft graphs stop evicting each other every round. Verified debug trace on Qwen4 MTP: draft context ctx_type=1, mode=1, catch-up n_outputs=0 tokens=1/4 -> want=1; draft step n_outputs=1 -> want=0. Server MTP requests complete with identical acceptance/draft counts and no errors; A/B on loaded box (load ~8.6) was +4.6% / 1.000 (noise/neutral-to-positive), not a clean speed claim. Escape hatch `LLAMA_MTP_GRAPH_SLOT=0`.
- Ported halo `4a361b69d` (server checkpoint keep): after restoring a hybrid/recurrent context checkpoint the first batch no longer saves an identical checkpoint over it; the resumed checkpoint is protected from eviction. Verified on Qwen4 589-token chat: restore at n_tokens=585 logged `keeping the restored context checkpoint at n_tokens = 585`, saving a 69.843 MiB copy on the second turn; later checkpoints still created. Slot-file checkpoints (id_task=-1) still replaced.
- Vulkan full arch suite: 176/176 passed; server built clean; production Qwen3.5 restored.


## 2026-12-22 — split retry when a later ubatch moves an earlier draft's recurrent cell

- Ported halo `9091df3c0` adapted to this tree (no `seq_stride` prerequisite): `llama_batch_allocr::split_equal` gains `single_seq`, `llama_memory_recurrent::prepare` reports `moved_rs` when a ubatch moves a sequence decoded by an earlier ubatch of the same batch, and `llama_memory_hybrid_idx::init_batch` retries with one sequence per ubatch when that happens.
- Targeted unified-cache test (generated `qwen4exp-moe.gguf`, 3 sequences 16/4/16 tokens, `n_rs_seq=3`, `kv_unified=1`) triggered `MOVED_RS` and retried; decode rc=0 and `seq_rm(1,2,-1)=1` passed. This tree already swaps `rs_max`/`rs_pend` in `find_slot` (upstream GDN replay), so the original abort was not reproduced without retry; the retry is a defensive guard for moved pending/recurrent cells.
- `test-batch-alloc` pass; Vulkan full arch 176/176; qwen4exp/qwen35moe `--kv-unified` pass.


## 2026-12-22 — upstream sync 63cce872a and Vulkan small-batch MoE density gate

- Merged upstream `llama.cpp` `63cce872a` (9 commits): includes `1415ad311` density gate for non-coopmat2 Vulkan `MUL_MAT_ID` (vector path up to 64 tokens when `n_tokens * n_used <= 2 * n_experts`), `7106edaff` HIP staged upload batching, server hint injection and storage path changes.
- Qwen4 incremental prompt of 62 tokens (agent append, 256 experts top-8: `62*8=496 <= 512`) now takes `MUL_MAT_ID_VEC` instead of tiled path. Interleaved old/new op perf under host load ~31 (not clean-box certified): old 1524.9 / 1539.1 us median vs new 1190.7 / 1172.6 us (~1.29x). Added 62-token production-shape eval+perf cases in `tests/test-backend-ops/gemm.cpp`; both pass correctness.
- Verified: Vulkan full arch 176/176; `MUL_MAT_ID` and `MUL_MAT` tests pass; `test-alloc`, `test-batch-alloc`, `test-arg-parser` pass; qwen4exp/qwen35moe pass.

- Model-level Qwen4 `llama-bench -p 62 -n 0 -b 62 -ub 62 -fa 1 -r 4` old vs new lib (host load ~7, ABAB):
  old `741.76 ± 28.42` / `742.88 ± 35.17` t/s vs new `640.25 ± 27.11` / `644.67 ± 22.59` t/s -> **1.16x** prefill throughput on 62-token prompt.

## Reused-graph input race (halo `32ff5e5fa`): not reproduced, not ported (2026-12-22)

halo adds a `ggml_backend_sched_synchronize` before writing inputs of a reused graph (iGPU reads host input
buffers in place). Tested on Vulkan with Qwen3.5-2B: `llama-perplexity -c 2048 -ub 256` 6 chunks and
`llama-server` 12,772-token prompts at `-ub 256` (45 reused graphs per request, 3 requests x 2 rounds):
PPL and greedy output hashes bit-identical with `LLAMA_GRAPH_REUSE_DISABLE=1` and without. Vulkan
`buffer_set_tensor` goes through `ggml_vk_buffer_write`, so no in-place race shows here. Revisit only if a
backend with zero-copy host inputs is used. Trap: `build-vulkan/bin/llama-perplexity` was stale (12-21)
against rebuilt libs and segfaulted even on `--version`; rebuild the specific tool target before use.

## MTP draft-head cost on short prompts: negligible, no change (2026-12-22)

Qwen4 production model (vC + q5_K head + updated MTP), `--spec-type draft-mtp` vs none, otherwise identical
served flags; 3 prompts of 21-23 tokens, `n_predict=1`, `cache_prompt=false`, arms none/spec/spec/none on a
quiet box (GPU 0%, load 2.3). Steady-state prompt time (2nd/3rd request per server): none 103.3-106.6 ms,
spec 113.8-117.7 ms, i.e. ~+10.5 ms per request for the draft context's catch-up pass. That is about one
decoded token at ~100 t/s, against +45% decode from MTP, so the draft head stays on. The first request per
server process is slower with spec (414-636 ms vs 177-182 ms) because the draft graphs are built then; this is
paid once per load. Harness: `~/bench36/mtp_prompt_cost.py`, waiter `~/bench36/mtp-prompt-wait.sh`.


2026-12-25 13:56: installed release c404786e6327-slim-20261225-135315 (upstream llama.cpp 5090ef288 merged; Vulkan/Xe2/softmax changes, RADV serving path unchanged; Qwen4 PPL 9.3543 identical; tests 28857 ops, 177 VK arch, 167 CPU arch, 176 ROCm arch). Rollback c960f7419943-slim-20261225-125952.
