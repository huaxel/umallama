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
