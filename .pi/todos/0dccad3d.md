{
  "id": "0dccad3d",
  "title": "ROCm: DSV4 state restore and multi-seq replay drift with CUDA/HIP fusions on",
  "tags": [],
  "status": "closed",
  "created_at": "2026-12-15T22:39:46.234Z",
  "updated_at": "2026-12-15T22:54:23.528Z"
}

Found 2026-12-16 while checking the devshell change on build-rocm (HEAD 7b82d3749, merge e0f84f121).

Failing cases in test-llama-context, ROCm0 only (Vulkan is 95/95 green):
  - state_load, cp_h, cp_d fail on deepseek4 and deepseek41
  - replay fails on deepseek41

Measured with the per-model logs (--logs <dir>):
  state_load step 13 jumps from ~3e-7 to 5.3e-5 NMSE (threshold 1e-5); cp_h/cp_d the same step at 1.85e-5
  replay: 'multi-seq split replay logits mismatch (max diff 0.031602, nmse 0.001330)' against a 1e-4 bound

Discriminators already run:
  GGML_CUDA_DISABLE_FUSION=1 -> 156/156 pass, so a fused kernel is responsible
  GGML_CUDA_DISABLE_GRAPHS=1 -> unchanged, so HIP graph capture is not involved
  -ngl 0                         -> CPU passes, and state_load skips without a baseline

Not yet established: whether this is new with the 08c00f2be merge (the ROCm ctest suite was never run before the merge; only test-backend-ops subsets were) or a pre-existing fork-fusion interaction with the rewritten upstream MMVQ/mm.cu. Reproduce with:
  nix develop .#rocm --command bash -c 'cd build-rocm && ./bin/test-llama-context --models tests/test-models/ --test "^(baseline|state_load|cp_h|cp_d|replay)$" --logs ./test-logs'
Then bisect per fusion: fusion.cu has no per-fusion env gate, so a local edit to one matcher (recompile of fusion.cu plus link, ~2 min) is the cheap probe. Highest prior suspect is the same class as the 2026-12-14 RMS_NORM+MUL+SCALE bug (0d0cb5c3b): a fused kernel writing a tensor that the graph does not consume unless ggml-alloc aliases the two buffers, which would be nondeterministic across allocator layouts exactly like this.

Full ROCm ctest at 7b82d3749: 99% (92/93), test-llama-context is the only failure; the three python tests pass there as well. Vulkan: 95/95.

LOCALIZED 2026-12-16: the source is the inline DSV4_HC_PRE branch of ggml_cuda_try_fuse_hc_weights (fusion.cu), which runs ggml_cuda_op_dsv4_hc_pre(pre, dst) and computes the hc weights inside the pre kernel instead of materialising dst via ggml_cuda_op_dsv4_hc_weights. Evidence, both with temporary env gates that are now reverted: GGML_CUDA_NO_HC_WEIGHTS_FUSE=1 -> deepseek41 passes all five cases; GGML_CUDA_HC_NO_PRE_INLINE=1 (fall-through path only, fusion otherwise on) -> also passes. The two fused kernels are numerically correct in isolation: test-backend-ops -b ROCm0 -o DSV4_HC_PRE,QWEN4_HC_SITE is 30/30 against CPU with fusion on. So it is not a wrong-buffer bug; the inline and fall-through paths differ at fp32 rounding level, and which one the matcher picks depends on the allocator layout (ggml_node_has_n_uses and the ggml_cuda_tensors_overlap guards), which is why the failing model set moves with unrelated source changes (at HEAD~ it was deepseek4+deepseek41, now only deepseek41) and why the failing step moves with the case subset (3, 6 or 13). Same configuration reproduces the same NMSE twice, so it is layout-dependent, not racy. Next step: make the inline path bit-identical to the fall-through (diff what the pre kernel computes for the weights against ggml_cuda_op_dsv4_hc_weights), or delete the inline branch. Do not just raise the test threshold: with random dummy weights the drift is amplified, but the two paths should still agree.

FINAL 2026-12-16 (before handing back): the fused and unfused runs agree at generation level - '--test ^baseline$' on deepseek41 produces the identical token line with fusion on and with GGML_CUDA_DISABLE_FUSION=1 (63 105 77 97 109 21 24 104 21 13 1 59 43 103 11 5). So this is re-association drift, not corruption: the inline affine branch computes w = scale_out/(1+expf(-(raw*scale_in+base))) + bias_out in one kernel, while the unfused chain rounds MUL, ADD, SIGMOID and SCALE separately (mul+add also fit into one fma), and the two rounded results differ at ~1e-7 relative - which a 128-vocab random dummy model amplifies past 1e-5 over a few tokens. The open question is only why the arms land on different paths; the inline branch adds two guards (ggml_node_has_n_uses(idxs[3],1) and overlap against pre) that the fall-through does not have, so the choice can flip between two contexts whose allocators laid out the same tensors differently. Options, in order of preference: (1) make engagement layout-independent so a restored context runs the same kernels as the context that saved the state (this is the property the state tests exist to pin); (2) drop the inline branch and keep the fall-through, which was consistent in every run here (costs one weights write per layer); (3) only then consider loosening the thresholds, and note that replay would need >1.3e-3, which is close enough to the 3.2e-2 a real state bug produced that it is not a safe bound.

RESOLVED 2026-12-16, commit 35a8488c0: the real defect was in the dispatch, not the matcher. Upstream e80a04cbb added the affine (fused weights) form to dsv4_hc_pre_cuda but did not exempt it from aligned_v4, so whenever the buffers were 16-byte aligned the float4 kernel ran and silently used the raw weights, ignoring scale_in/base/scale_out/bias_out. Hence the layout dependence: same inputs, different result depending on which buffer the allocator handed out. Fixed by requiring !affine for the float4 path; the fused chain now always runs the scalar kernel that implements it. Verified: test-llama-context ROCm0 156/156 (was 155/156), DSV4_HC_PRE + QWEN4_HC_SITE 30/30, generation tokens unchanged (63 105 77 97 ...), full ROCm ctest no longer lists test-llama-context. Remaining ROCm ctest failures at that moment (test-recurrent-rollback Not Run, test-seq-rm-attn-only, test-ssd-router-namespace, test-ssd-cache-identity) belong to the parallel work in this worktree, not to this fix.
