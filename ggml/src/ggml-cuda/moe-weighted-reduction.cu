#include "common-context.cuh"
#include "moe-weighted-reduction.cuh"
#include "convert.cuh"

#include <cstdint>
#include <type_traits>

// T: type of the experts and of dst (float or nv_bfloat16), the sum is F32
template <typename T>
static __global__ void moe_weighted_reduction(const T *     __restrict__ experts,
                                              const float * __restrict__ expert_scale,
                                              const float * __restrict__ weights,
                                              T *           __restrict__ dst,
                                              const float * __restrict__ merge,
                                              const int64_t n_embd,
                                              const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (ggml_cuda_cast<float>(experts[first_row * n_embd + col]) * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (ggml_cuda_cast<float>(experts[row * n_embd + col]) * scale) * weights[row];
    }
    if constexpr (std::is_same_v<T, float>) {
        if (merge != nullptr) {
            sum += merge[token * n_embd + col];
        }
    }
    dst[token * n_embd + col] = ggml_cuda_cast<T>(sum);
}

// float4 variant: 4 consecutive columns per thread, same per-element accumulation order as the scalar kernel
// (bit-identical). Only used for an F32 destination where n_embd is a multiple of 4 and both operands are
// 16-byte aligned.
static __global__ void moe_weighted_reduction_f32_v4(const float * __restrict__ experts,
                                                     const float * __restrict__ expert_scale,
                                                     const float * __restrict__ weights,
                                                     float * __restrict__       dst,
                                                     const float * __restrict__ merge,
                                                     const int64_t n_embd,
                                                     const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col4  = ((int64_t) blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (col4 >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    const float    w0          = weights[first_row];
    const float4   e0          = *(const float4 *) (experts + first_row * n_embd + col4);
    float4 sum;
    sum.x = (e0.x * first_scale) * w0;
    sum.y = (e0.y * first_scale) * w0;
    sum.z = (e0.z * first_scale) * w0;
    sum.w = (e0.w * first_scale) * w0;

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float    scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        const float    w     = weights[row];
        const float4   e     = *(const float4 *) (experts + row * n_embd + col4);
        sum.x += (e.x * scale) * w;
        sum.y += (e.y * scale) * w;
        sum.z += (e.z * scale) * w;
        sum.w += (e.w * scale) * w;
    }
    if (merge != nullptr) {
        const float4 m = *(const float4 *) (merge + token * n_embd + col4);
        sum.x += m.x; sum.y += m.y; sum.z += m.z; sum.w += m.w;
    }
    *(float4 *) (dst + token * n_embd + col4) = sum;
}

template <typename T>
static void launch_moe_weighted_reduction(const T *     experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          T *           dst,
                                          const float * merge,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    if constexpr (std::is_same_v<T, float>) {
        if (n_embd % 4 == 0 && ((uintptr_t) experts % 16) == 0 && ((uintptr_t) dst % 16) == 0 &&
                ((uintptr_t) weights % 4) == 0 && (merge == nullptr || ((uintptr_t) merge % 16) == 0)) {
            const dim3 blocks_v4(n_tokens, (n_embd / 4 + threads - 1) / threads, 1);
            moe_weighted_reduction_f32_v4<<<blocks_v4, threads, 0, stream>>>(
                (const float *) experts, expert_scale, weights, (float *) dst, merge, n_embd, n_expert_used);
            return;
        }
    }
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction<T>
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, merge, n_embd, n_expert_used);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst,
                                         const ggml_tensor *         merge) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32 || experts->type == GGML_TYPE_BF16);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == experts->type);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(merge == nullptr || (dst->type == GGML_TYPE_F32 && merge->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(merge) && ggml_are_same_shape(merge, dst)));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    const float * expert_scale_d = expert_scale ? (const float *) expert_scale->data : nullptr;
    const float * merge_d = merge ? (const float *) merge->data : nullptr;
    if (experts->type == GGML_TYPE_BF16) {
        launch_moe_weighted_reduction((const nv_bfloat16 *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (nv_bfloat16 *) dst->data, nullptr, n_embd, n_tokens, (int) n_expert_used, stream);
    } else {
        launch_moe_weighted_reduction((const float *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (float *) dst->data, merge_d, n_embd, n_tokens, (int) n_expert_used, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}
