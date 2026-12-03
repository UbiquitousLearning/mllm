// Copyright (c) MLLM Team.
// Licensed under the MIT License.

#pragma once

#include <cmath>
#include <limits>
#include <cstdint>
#include <numbers>
#include "mllm/core/Parallel.hpp"
#include "mllm/utils/CPUArchHelper.hpp"
#include "mllm/backends/cpu/kernels/common/fa2_1/arch.hpp"

#if defined(MLLM_HOST_ARCH_ARM64) || defined(MLLM_HOST_ARCH_ARM)
#include "mllm/backends/cpu/kernels/common/fa2_1/impl-arm.hpp"
#else
#include "mllm/backends/cpu/kernels/common/fa2_1/impl-any-simd.hpp"
#endif
#include "mllm/backends/cpu/kernels/common/fa2_1/impl-any.hpp"

namespace mllm::cpu::flash_attn2 {

// QKV is BSHD
// H_KV should <= H_Q
template<typename __ArchTag, typename __QDType, typename __KDType, typename __VDType, typename __ODType, typename __AccDType,
         bool high_precession_exp = true, bool skip_identity_rescale = false, bool exact_identity_rescale = false>
void fwd_bshd(int32_t B, int32_t H_Q, int32_t H_KV, int32_t S_Q, int32_t S_KV, int32_t D, const __QDType* __restrict__ __q,
              __KDType* __k, __VDType* __v, __ODType* __restrict__ __out, int32_t thread_count) {
  int32_t head_repeat_times = H_Q / H_KV;

  __AccDType scale = scale = std::sqrt(1.0 / D) * (__AccDType)std::numbers::log2e;

  // Loop on batch size.
  for (int b_idx = 0; b_idx < B; ++b_idx) {
    // Loop on HEAD dim, should be made parallel
    MLLM_CONDITIONAL_PARALLEL_FOR(thread_count > 1, thread_count, h_q_idx, 0, H_Q, 1, {
      int h_kv_id = h_q_idx / head_repeat_times;

      // FA2's Loop
      for (int s_q_idx = 0; s_q_idx < S_Q; ++s_q_idx) {
        const __QDType* q_token = __q + b_idx * H_Q * S_Q * D + s_q_idx * H_Q * D + h_q_idx * D;
        __ODType* acc_o = __out + b_idx * H_Q * S_Q * D + s_q_idx * H_Q * D + h_q_idx * D;

        details::FilledWithConst<__ArchTag, __ODType>::run(acc_o, 0, D);

        __AccDType scores_max = -std::numeric_limits<__AccDType>::infinity();
        __AccDType scores_max_prev = -std::numeric_limits<__AccDType>::infinity();
        __AccDType logsum = 0;
        __AccDType scores_sum = 0;
        __AccDType scores_scale = 0;

        int __delta = S_KV - S_Q;
        int S_KV_BOUND = std::min(__delta + s_q_idx + 1, S_KV);

        for (int s_kv_idx = 0; s_kv_idx < S_KV_BOUND; ++s_kv_idx) {
          // k_token and v_token shape is [B, 1, H, D]
          __KDType* k_token = __k + b_idx * S_KV * H_KV * D + s_kv_idx * H_KV * D;
          __VDType* v_token = __v + b_idx * S_KV * H_KV * D + s_kv_idx * H_KV * D;

          // Offset to one head.
          // k_token and v_token shape is [D]
          k_token = k_token + h_kv_id * D;
          v_token = v_token + h_kv_id * D;

          // 1. MMA0. Q @ K -> A_i
          __AccDType acc_s;
          details::VectorDotProduct<__ArchTag, __QDType, __KDType, __AccDType>::run(q_token, k_token, &acc_s, D);

          // 2. Do softmax stuff.
          scores_max_prev = scores_max;
          scores_max = std::max(scores_max_prev, acc_s);
          const __AccDType scale_delta = scores_max_prev * scale - scores_max * scale;
          // A zero delta gives exp2(0) == 1. Skip both that call and a
          // full read/write pass over the output accumulator. A contracted
          // multiply-subtract can be nonzero for equal finite maxima, so the
          // decode specialization tests their equality directly. Preserve the
          // existing non-finite behavior.
          const bool keep_accumulator =
              skip_identity_rescale
              && (scale_delta == 0
                  || (exact_identity_rescale && scores_max_prev == scores_max && std::isfinite(scores_max * scale)));
          scores_scale = keep_accumulator ? __AccDType{1} : std::exp2(scale_delta);
          acc_s = std::exp2(acc_s * scale - scores_max * scale);
          scores_sum = acc_s;
          logsum = logsum * scores_scale + scores_sum;

          // 3. Scale
          if (!keep_accumulator) { details::MulFromConst<__ArchTag, __AccDType, __AccDType>::run(acc_o, scores_scale, D); }

          // 4. MMA1.
          details::FMAConstArray<__ArchTag, __AccDType, __AccDType, __AccDType>::run(acc_o, acc_s, v_token, D);
        }

        // 5. Final Rescale.
        details::MulFromConst<__ArchTag, __ODType, __AccDType>::run(acc_o, (1.f / logsum), D);
      }
    });
  }
}

}  // namespace mllm::cpu::flash_attn2
