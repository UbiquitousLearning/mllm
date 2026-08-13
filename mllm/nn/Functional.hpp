// Copyright (c) MLLM Team.
// Licensed under the MIT License.

#pragma once

#include <vector>
#include <cstdint>

#include "mllm/core/OpTypes.hpp"
#include "mllm/core/Tensor.hpp"
#include "mllm/core/aops/FlashAttention2Op.hpp"
#include "mllm/core/aops/MatMulOp.hpp"
#include "mllm/core/aops/SplitOp.hpp"
#include "mllm/core/aops/PadOp.hpp"
#include "mllm/core/aops/InterpolateOp.hpp"
#include "mllm/core/aops/GroupedQueryAttentionOp.hpp"
#include "mllm/core/aops/GatedDeltaRuleOp.hpp"
#include "mllm/core/aops/KimiDeltaAttentionOp.hpp"
#include "mllm/core/aops/RadixAttnWithSinkAndSwaDiffDimOp.hpp"
#include "mllm/engine/Context.hpp"

namespace mllm::nn::functional {

Tensor matmul(const Tensor& A, const Tensor& B, bool transpose_A = false, bool transpose_B = false,
              aops::MatMulOpType type = aops::MatMulOpType::kDefault);

Tensor linear(const Tensor& x, const Tensor& weight, const Tensor& bias = Tensor());

Tensor view(const Tensor& x, const std::vector<int32_t>& shape);

std::vector<Tensor> split(const Tensor& x, int32_t split_size_or_sections, int32_t dim);

std::vector<Tensor> split(const Tensor& x, const std::vector<int32_t>& split_size_or_sections, int32_t dim);

// For structure binding usage. But will increase compile time.
// e.g.:
// Tensor x = Tensor::ones({10, 2, 1024}, kFp32, kCPU);
// auto [x1, x2, x3, x4] = split<4>(x, 256, -1);
// assert(x1.shape()[2] == 1024 / 4)
// assert(x2.shape()[2] == 1024 / 4)
// assert(x3.shape()[2] == 1024 / 4)
// assert(x4.shape()[2] == 1024 / 4)
template<int32_t RET_NUM>
std::array<Tensor, RET_NUM> split(const Tensor& x, int32_t split_size_or_sections, int32_t dim) {
  auto outputs = Context::instance().buildOpAndSubmitTask(
      OpTypes::kSplit, aops::SplitOpOptions{.dim = dim, .split_size_or_sections = {split_size_or_sections}}, {x});
  std::array<Tensor, RET_NUM> ret;

#pragma unroll
  for (int i = 0; i < RET_NUM; ++i) { ret[i] = outputs[i]; }

  return ret;
}

template<int32_t RET_NUM>
std::array<Tensor, RET_NUM> split(const Tensor& x, const std::vector<int32_t>& split_size_or_sections, int32_t dim) {
  auto outputs = Context::instance().buildOpAndSubmitTask(
      OpTypes::kSplit, aops::SplitOpOptions{.dim = dim, .split_size_or_sections = split_size_or_sections}, {x});
  std::array<Tensor, RET_NUM> ret;

#pragma unroll
  for (int i = 0; i < RET_NUM; ++i) { ret[i] = outputs[i]; }

  return ret;
}

template<int32_t RET_NUM>
std::array<Tensor, RET_NUM> split(const Tensor& x, int32_t dim) {
  auto outputs = Context::instance().buildOpAndSubmitTask(
      OpTypes::kSplit, aops::SplitOpOptions{.dim = dim, .split_size_or_sections = {x.shape()[dim] / RET_NUM}}, {x});
  std::array<Tensor, RET_NUM> ret;

#pragma unroll
  for (int i = 0; i < RET_NUM; ++i) { ret[i] = outputs[i]; }

  return ret;
}

inline std::vector<Tensor> split(int32_t num, const Tensor& x, int32_t dim) {
  auto outputs = Context::instance().buildOpAndSubmitTask(
      OpTypes::kSplit, aops::SplitOpOptions{.dim = dim, .split_size_or_sections = {x.shape()[dim] / num}}, {x});
  std::vector<Tensor> ret;

  ret.reserve(num);
  for (int i = 0; i < num; ++i) { ret.push_back(outputs[i]); }

  return ret;
}

template<int32_t RET_NUM>
std::array<Tensor, RET_NUM> chunk(const Tensor& x, int32_t dim) {
  auto outputs = Context::instance().buildOpAndSubmitTask(
      OpTypes::kSplit, aops::SplitOpOptions{.dim = dim, .split_size_or_sections = {x.shape()[dim] / RET_NUM}}, {x});
  std::array<Tensor, RET_NUM> ret;

#pragma unroll
  for (int i = 0; i < RET_NUM; ++i) { ret[i] = outputs[i].contiguous(); }

  return ret;
}

inline std::vector<Tensor> chunk(int32_t num, const Tensor& x, int32_t dim) {
  auto outputs = Context::instance().buildOpAndSubmitTask(
      OpTypes::kSplit, aops::SplitOpOptions{.dim = dim, .split_size_or_sections = {x.shape()[dim] / num}}, {x});
  std::vector<Tensor> ret;
  ret.reserve(num);
  for (int i = 0; i < num; ++i) { ret.push_back(outputs[i].contiguous()); }
  return ret;
}

Tensor concat(const std::vector<Tensor>& ins, int32_t dim);

Tensor stack(const std::vector<Tensor>& ins, int32_t dim);

Tensor flashAttention2(const Tensor& Q, const Tensor& K, const Tensor& V);
// Stride-aware, tiled CPU attention. The output uses the specified layout
// and V's feature width. Causal queries align to the end of the KV history.
Tensor flashAttention2(const Tensor& Q, const Tensor& K, const Tensor& V, aops::FlashAttention2Layout layout,
                       bool causal_mask = true, int32_t sliding_window = 0);
// Conservative model-routing guard. Single-query decode stays on the caller's
// existing path; detailed attention geometry is validated by the op itself.
bool supportsCpuFlashAttention2Prefill(const Tensor& Q, const Tensor& K, const Tensor& V, aops::FlashAttention2Layout layout);

Tensor groupedQueryAttentionDecode(const Tensor& query, const Tensor& key, const Tensor& value);

Tensor groupedQueryAttention(
    const Tensor& query, const Tensor& key, const Tensor& value,
    aops::GroupedQueryAttentionImplementation implementation = aops::GroupedQueryAttentionImplementation::kDirectStrided);

std::array<Tensor, 2> gatedDeltaRule(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& a, const Tensor& b,
                                     const Tensor& a_log, const Tensor& dt_bias, const Tensor& state,
                                     bool state_inplace = false);

Tensor softmax(const Tensor& x, int32_t dim);

Tensor log(const Tensor& x);

Tensor exp(const Tensor& x);

Tensor sin(const Tensor& x);

Tensor cos(const Tensor& x);

std::array<Tensor, 2> topk(const Tensor& x, int32_t k, int32_t dim = -1, bool largest = true, bool sorted = true);

Tensor clip(const Tensor& x, float min_val, float max_val);

// Reduction operations
Tensor min(const Tensor& x, int32_t dim = std::numeric_limits<int32_t>::max(), bool keep_dim = false);
Tensor max(const Tensor& x, int32_t dim = std::numeric_limits<int32_t>::max(), bool keep_dim = false);
Tensor sum(const Tensor& x, int32_t dim = std::numeric_limits<int32_t>::max(), bool keep_dim = false);
Tensor mean(const Tensor& x, int32_t dim = std::numeric_limits<int32_t>::max(), bool keep_dim = false);

Tensor silu(const Tensor& x);
Tensor silu_(const Tensor& x);

Tensor rmsNorm(const Tensor& x, const Tensor& weight, float epsilon = 1e-5f, bool add_unit_offset = false);

void scatter2Shards(const Tensor& src, const Tensor& shards_pointer, int32_t dim);

// If you want causal mask attention. Use Flash attention instead.
Tensor scaledDotProductAttention(const Tensor& Q, const Tensor& K, const Tensor& V, const Tensor& mask = Tensor());

// Pad: apply N-D padding. pad is ordered from the last to first dimension.
Tensor pad(const Tensor& x, const std::vector<int32_t>& pad, aops::PadMode mode = aops::PadMode::kConstant, float value = 0.0f);

// Interpolate by target size
Tensor interpolateBySize(const Tensor& x, const std::vector<int32_t>& size,
                         aops::InterpolateOpMode mode = aops::InterpolateOpMode::kNearest, bool align_corners = false,
                         bool antialias = false);

// Interpolate by scale factor
Tensor interpolateByScale(const Tensor& x, const std::vector<float>& scale_factor,
                          aops::InterpolateOpMode mode = aops::InterpolateOpMode::kNearest, bool align_corners = false,
                          bool antialias = false);

void maskedScatter(const Tensor& dst, const Tensor& mask, const Tensor& src);

Tensor radixAttnSWAwSink(const mllm::Tensor& Q, const mllm::Tensor& K_idx, const mllm::Tensor& V_idx, const mllm::Tensor& s_aux,
                         int batch, int q_head, int kv_head, int d_qk, int d_v, int left_sliding_window, int seq_len,
                         aops::RadixAttnSwaSinkPattern pattern = aops::RadixAttnSwaSinkPattern::kDecode);

mllm::Tensor radixAttnRelax(const mllm::Tensor& Q, const mllm::Tensor& K_idx, const mllm::Tensor& V_idx, int batch, int q_head,
                            int kv_head, int d_qk, int d_v);

mllm::Tensor where(const Tensor& mask, const Tensor& original, const Tensor& v);

mllm::Tensor sigmoid(const Tensor& x);

std::array<Tensor, 2> kimiDeltaAttention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& gate_logits,
                                         const Tensor& beta, const Tensor& a_log, const Tensor& dt_bias, const Tensor& state,
                                         bool safe_gate = true, float lower_bound = -5.0F, bool state_inplace = false);

mllm::Tensor gather(const Tensor& x, int dim, const Tensor& indices);

}  // namespace mllm::nn::functional
