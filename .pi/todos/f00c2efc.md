{
  "id": "f00c2efc",
  "title": "Decide the Vulkan codegen epilogue default for MTP serving",
  "tags": [],
  "status": "closed",
  "created_at": "2026-12-17T07:50:20.936Z",
  "updated_at": "2026-12-17T10:58:00.000Z"
}

The epilogue cost is a startup, not a step, and the item is closed with no change to the service.

Corrected measurement. Same binary, same flags as the served preset, three requests in ONE process
(Qwen3.6-35B-A3B UD-Q4_K_XL, `-ub 1024 -fa 1`, q8_0 KV, `--spec-type draft-mtp --spec-draft-n-max 3
--spec-draft-p-min 0.3`):

| request | epilogues on | `GGML_VK_DISABLE_CODEGEN=1` |
|---|---:|---:|
| 1st, n=200 | 69.03 / 70.70 t/s | 80.73 / 81.77 |
| 2nd, n=200, same shape | 82.55 / 85.29 | 84.08 / 82.78 |
| 3rd, n=1000 | 86.00 / 86.70 | 87.38 / 87.16 |

So the +17.6% this item was opened with was the first request only: it is 1.4 s of shaderc compile
(61 generated pipelines, 1407 of 1451 ms in shaderc, 4-71 ms each) plus a cold page-fault pass, paid
once per shape per process. `find_or_compile_pipeline` already dedupes in-process by (anchor, generated
GLSL) and by (anchor, signature); the signature embeds each epilogue tensor's `ne`/`nb`, so a new
prompt length legitimately adds a few compiles — the first request at a new length read 38.0 ms/step
against 33.3 for the repeat at the same length.

Consequences:
1. No env change for the service. `GGML_VK_DISABLE_CODEGEN=1` is neutral in steady state and gives up
   AR decode's +3.2%.
2. The plan-churn hypothesis is dead: plan derivation costs 0.6-4.5 us per call, and the pipeline lookup
   timer that appeared to cost 2.3-3.2 ms/token recorded only ~551 resolutions across 65,569 timed
   calls, i.e. it was attributing cost to early-returning calls.
3. The shape-skip sweeps in this item's history are withdrawn: arms ran in a fixed order and each beat
   the last (68.4 -> 74.8 -> 81.3 -> 82.5), and the same arm interleaved landed below baseline.
4. Worth doing instead, if anything: warm the variants at load, or have the router send one discarded
   request after a model load, so the first user turn does not pay them.

Same artifact also explains the slim-vs-master "MTP regression" (15-18% cold): warmed, slim is 83.4
against master's 93.0 mean over three prompts, i.e. -10%, and most of the remainder is per-step
(34.0 vs 31.7 ms) rather than acceptance.
