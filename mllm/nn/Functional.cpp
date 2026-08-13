// Copyright (c) MLLM Team.
// Licensed under the MIT License.

#include "mllm/nn/Functional.hpp"
#include "mllm/core/aops/ConcatOp.hpp"
#include "mllm/core/aops/ElewiseOps.hpp"
#include "mllm/core/aops/FlashAttention2Op.hpp"
#include "mllm/core/aops/GatherOp.hpp"
#include "mllm/core/aops/GroupedQueryAttentionOp.hpp"
#include "mllm/core/aops/MatMulOp.hpp"
#include "mllm/core/aops/LinearOp.hpp"
#include "mllm/core/aops/ReduceOps.hpp"
#include "mllm/core/aops/Scatter2ShardsOp.hpp"
#include "mllm/core/aops/SigmoidOp.hpp"
#include "mllm/core/aops/SoftmaxOp.hpp"
#include "mllm/core/aops/ElewiseOps.hpp"
#include "mllm/core/aops/SplitOp.hpp"
#include "mllm/core/aops/ViewOp.hpp"
#include "mllm/core/aops/TopKOp.hpp"
#include "mllm/core/aops/SiLUOp.hpp"
#include "mllm/core/aops/RMSNormOp.hpp"
#include "mllm/core/aops/PadOp.hpp"
#include "mllm/core/aops/MaskedScatterOp.hpp"
#include "mllm/core/aops/InterpolateOp.hpp"
#include "mllm/core/aops/StackOp.hpp"
#include "mllm/core/aops/RadixAttnDiffDimOp.hpp"
#include "mllm/core/aops/RadixAttnWithSinkAndSwaDiffDimOp.hpp"
#include "mllm/core/aops/WhereOp.hpp"
#include "mllm/core/aops/GatedDeltaRuleOp.hpp"
#include "mllm/core/aops/KimiDeltaAttentionOp.hpp"
#include "mllm/engine/Context.hpp"

namespace mllm::nn::functional {

Tensor matmul(const Tensor& A, const Tensor& B, bool transpose_A, bool transpose_B, aops::MatMulOpType type) {
  return Context::instance().buildOpAndSubmitTask(
      OpTypes::kMatMul, aops::MatMulOpOptions{.transpose_a = transpose_A, .transpose_b = transpose_B, .matmul_type = type},
      {A, B})[0];
}

Tensor linear(const Tensor& x, const Tensor& weight, const Tensor& bias) {
  aops::LinearOpOptions opts{};
  opts.setRedirect(true);
  if (bias.isNil()) {
    return Context::instance().buildOpAndSubmitTask(OpTypes::kLinear, opts, {x, weight})[0];
  } else {
    return Context::instance().buildOpAndSubmitTask(OpTypes::kLinear, opts, {x, weight, bias})[0];
  }
}

Tensor view(const Tensor& x, const std::vector<int32_t>& shape) {
  return Context::instance().buildOpAndSubmitTask(OpTypes::kView, aops::ViewOpOptions{.to_shape = shape}, {x})[0];
}

std::vector<Tensor> split(const Tensor& x, int32_t split_size_or_sections, int32_t dim) {
  return Context::instance().buildOpAndSubmitTask(
      OpTypes::kSplit, aops::SplitOpOptions{.dim = dim, .split_size_or_sections = {split_size_or_sections}}, {x});
}

std::vector<Tensor> split(const Tensor& x, const std::vector<int32_t>& split_size_or_sections, int32_t dim) {
  return Context::instance().buildOpAndSubmitTask(
      OpTypes::kSplit, aops::SplitOpOptions{.dim = dim, .split_size_or_sections = split_size_or_sections}, {x});
}

Tensor concat(const std::vector<Tensor>& ins, int32_t dim) {
  return Context::instance().buildOpAndSubmitTask(OpTypes::kConcat, aops::ConcatOpOptions{.dim = dim}, ins)[0];
}

Tensor stack(const std::vector<Tensor>& ins, int32_t dim) {
  return Context::instance().buildOpAndSubmitTask(OpTypes::kStack, aops::StackOpOptions{.dim = dim}, ins)[0];
}

Tensor flashAttention2(const Tensor& Q, const Tensor& K, const Tensor& V) {
  return Context::instance().buildOpAndSubmitTask(OpTypes::kFlashAttention2, aops::FlashAttention2OpOptions{}, {Q, K, V})[0];
}

Tensor flashAttention2(const Tensor& Q, const Tensor& K, const Tensor& V, aops::FlashAttention2Layout layout, bool causal_mask,
                       int32_t sliding_window) {
  return Context::instance().buildOpAndSubmitTask(
      OpTypes::kFlashAttention2,
      aops::FlashAttention2OpOptions{
          .causal_mask = causal_mask, .layout = layout, .sliding_window = sliding_window, .use_tiled = true},
      {Q, K, V})[0];
}

bool supportsCpuFlashAttention2Prefill(const Tensor& Q, const Tensor& K, const Tensor& V, aops::FlashAttention2Layout layout) {
  if (layout != aops::FlashAttention2Layout::kBSHD && layout != aops::FlashAttention2Layout::kBHSD) return false;
  for (const auto* input : {&Q, &K, &V}) {
    if (input->isNil() || input->device() != kCPU || input->dtype() != kFloat32 || input->shape().size() != 4) return false;
  }
  const int s = layout == aops::FlashAttention2Layout::kBSHD ? 1 : 2;
  return Q.shape()[s] > 1 && Q.shape()[s] <= K.shape()[s];
}

Tensor groupedQueryAttentionDecode(const Tensor& query, const Tensor& key, const Tensor& value) {
  return groupedQueryAttention(query, key, value, aops::GroupedQueryAttentionImplementation::kDecodeNativeKV);
}

Tensor groupedQueryAttention(const Tensor& query, const Tensor& key, const Tensor& value,
                             aops::GroupedQueryAttentionImplementation implementation) {
  return Context::instance().buildOpAndSubmitTask(OpTypes::kGroupedQueryAttention,
                                                  aops::GroupedQueryAttentionOpOptions{.implementation = implementation},
                                                  {query, key, value})[0];
}

std::array<Tensor, 2> gatedDeltaRule(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& a, const Tensor& b,
                                     const Tensor& a_log, const Tensor& dt_bias, const Tensor& state, bool state_inplace) {
  auto outputs = Context::instance().buildOpAndSubmitTask(OpTypes::kGatedDeltaRule,
                                                          aops::GatedDeltaRuleOpOptions{.state_inplace = state_inplace},
                                                          {q, k, v, a, b, a_log, dt_bias, state});
  return {outputs[0], outputs[1]};
}

Tensor softmax(const Tensor& x, int32_t dim) {
  return Context::instance().buildOpAndSubmitTask(OpTypes::kSoftmax, aops::SoftmaxOpOptions{.axis = dim}, {x})[0];
}

Tensor log(const Tensor& x) { return Context::instance().buildOpAndSubmitTask(OpTypes::kLog, aops::LogOpOptions{}, {x})[0]; }

Tensor exp(const Tensor& x) { return Context::instance().buildOpAndSubmitTask(OpTypes::kExp, aops::ExpOpOptions{}, {x})[0]; }

Tensor sin(const Tensor& x) { return Context::instance().buildOpAndSubmitTask(OpTypes::kSin, aops::SinOpOptions{}, {x})[0]; }

Tensor cos(const Tensor& x) { return Context::instance().buildOpAndSubmitTask(OpTypes::kCos, aops::CosOpOptions{}, {x})[0]; }

std::array<Tensor, 2> topk(const Tensor& x, int32_t k, int32_t dim, bool largest, bool sorted) {
  auto outputs = Context::instance().buildOpAndSubmitTask(
      OpTypes::kTopK, aops::TopKOpOptions{.k = k, .dim = dim, .largest = largest, .sorted = sorted}, {x});
  return {outputs[0], outputs[1]};
}

Tensor clip(const Tensor& x, float min_val, float max_val) {
  return Context::instance().buildOpAndSubmitTask(OpTypes::kClip, aops::ClipOpOptions{.min_val = min_val, .max_val = max_val},
                                                  {x})[0];
}

Tensor min(const Tensor& x, int32_t dim, bool keep_dim) {
  return Context::instance().buildOpAndSubmitTask(OpTypes::kReduceMin,
                                                  aops::ReduceMinOpOptions{.dim = dim, .keep_dim = keep_dim}, {x})[0];
}

Tensor max(const Tensor& x, int32_t dim, bool keep_dim) {
  return Context::instance().buildOpAndSubmitTask(OpTypes::kReduceMax,
                                                  aops::ReduceMaxOpOptions{.dim = dim, .keep_dim = keep_dim}, {x})[0];
}

Tensor sum(const Tensor& x, int32_t dim, bool keep_dim) {
  return Context::instance().buildOpAndSubmitTask(OpTypes::kReduceSum,
                                                  aops::ReduceSumOpOptions{.dim = dim, .keep_dim = keep_dim}, {x})[0];
}

Tensor mean(const Tensor& x, int32_t dim, bool keep_dim) {
  return Context::instance().buildOpAndSubmitTask(OpTypes::kMean, aops::MeanOpOptions{.dim = dim, .keep_dim = keep_dim},
                                                  {x})[0];
}

Tensor silu(const Tensor& x) { return Context::instance().buildOpAndSubmitTask(OpTypes::kSiLU, aops::SiLUOpOptions{}, {x})[0]; }

Tensor silu_(const Tensor& x) {
  auto opt = aops::SiLUOpOptions{};
  opt.setInplace(true);
  return Context::instance().buildOpAndSubmitTask(OpTypes::kSiLU, opt, {x})[0];
}

Tensor rmsNorm(const Tensor& x, const Tensor& weight, float epsilon, bool add_unit_offset) {
  return Context::instance().buildOpAndSubmitTask(
      OpTypes::kRMSNorm, aops::RMSNormOpOptions{.epsilon = epsilon, .add_unit_offset = add_unit_offset}, {x, weight})[0];
}

void scatter2Shards(const Tensor& src, const Tensor& shards_pointer, int32_t dim) {
  Context::instance().buildOpAndSubmitTask(OpTypes::kScatter2Shards, aops::Scatter2ShardsOpOptions{.dim = dim},
                                           {src, shards_pointer});
}

Tensor scaledDotProductAttention(const Tensor& Q, const Tensor& K, const Tensor& V, const Tensor& mask) {
  float scale = Q.size(-1);
  scale = (1.f / sqrtf((float)scale));
  auto attn_weight = matmul(Q, K, false, true) * scale;
  if (mask) { attn_weight = attn_weight + mask; }
  attn_weight = softmax(attn_weight, -1);
  return matmul(attn_weight, V);
}

Tensor pad(const Tensor& x, const std::vector<int32_t>& pad, aops::PadMode mode, float value) {
  return Context::instance().buildOpAndSubmitTask(OpTypes::kPad, aops::PadOpOptions{.pad = pad, .mode = mode, .value = value},
                                                  {x})[0];
}

Tensor interpolateBySize(const Tensor& x, const std::vector<int32_t>& size, aops::InterpolateOpMode mode, bool align_corners,
                         bool antialias) {
  aops::InterpolateOpOptions opts{};
  opts.size.assign(size.begin(), size.end());
  opts.mode = mode;
  opts.align_corners = align_corners;
  opts.antialias = antialias;
  return Context::instance().buildOpAndSubmitTask(OpTypes::kInterpolate, opts, {x})[0];
}

Tensor interpolateByScale(const Tensor& x, const std::vector<float>& scale_factor, aops::InterpolateOpMode mode,
                          bool align_corners, bool antialias) {
  aops::InterpolateOpOptions opts{};
  opts.scale_factor = scale_factor;
  opts.mode = mode;
  opts.align_corners = align_corners;
  opts.antialias = antialias;
  return Context::instance().buildOpAndSubmitTask(OpTypes::kInterpolate, opts, {x})[0];
}

void maskedScatter(const Tensor& dst, const Tensor& mask, const Tensor& src) {
  Context::instance().buildOpAndSubmitTask(OpTypes::kMaskedScatter, aops::MaskedScatterOpOptions{}, {dst, mask, src});
}

Tensor radixAttnSWAwSink(const mllm::Tensor& Q, const mllm::Tensor& K_idx, const mllm::Tensor& V_idx, const mllm::Tensor& s_aux,
                         int batch, int q_head, int kv_head, int d_qk, int d_v, int left_sliding_window, int seq_len,
                         aops::RadixAttnSwaSinkPattern pattern) {
  auto& ctx = mllm::Context::instance();
  return ctx.buildOpAndSubmitTask(OpTypes::kRadixAttnWithSinkAndSwaDiffDim,
                                  aops::RadixAttnSwaSinkOptions{
                                      .B = batch,
                                      .q_head = q_head,
                                      .kv_head = kv_head,
                                      .D_QK = d_qk,
                                      .D_V = d_v,
                                      .cur_seq_len = seq_len,
                                      .sliding_window = left_sliding_window,
                                      .s_aux_enable = true,
                                      .pattern = pattern,
                                  },
                                  {Q, K_idx, V_idx, s_aux})[0];
}

mllm::Tensor radixAttnRelax(const mllm::Tensor& Q, const mllm::Tensor& K_idx, const mllm::Tensor& V_idx, int batch, int q_head,
                            int kv_head, int d_qk, int d_v) {
  auto& ctx = mllm::Context::instance();
  return ctx.buildOpAndSubmitTask(OpTypes::kRadixAttnRelax,
                                  aops::RadixAttnRelaxOpOptions{
                                      .B = batch,
                                      .q_head = q_head,
                                      .kv_head = kv_head,
                                      .D_QK = d_qk,
                                      .D_V = d_v,
                                  },
                                  {Q, K_idx, V_idx})[0];
}

mllm::Tensor where(const Tensor& mask, const Tensor& original, const Tensor& v) {
  auto& ctx = mllm::Context::instance();
  return ctx.buildOpAndSubmitTask(OpTypes::kWhere, aops::WhereOpOptions{}, {mask, original, v})[0];
}

mllm::Tensor sigmoid(const Tensor& x) {
  auto& ctx = mllm::Context::instance();
  return ctx.buildOpAndSubmitTask(OpTypes::kSigmoid, aops::SigmoidOpOptions{}, {x})[0];
}

std::array<Tensor, 2> kimiDeltaAttention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& gate_logits,
                                         const Tensor& beta, const Tensor& a_log, const Tensor& dt_bias, const Tensor& state,
                                         bool safe_gate, float lower_bound, bool state_inplace) {
  auto outputs = Context::instance().buildOpAndSubmitTask(
      OpTypes::kKimiDeltaAttention,
      aops::KimiDeltaAttentionOpOptions{.safe_gate = safe_gate, .lower_bound = lower_bound, .state_inplace = state_inplace},
      {q, k, v, gate_logits, beta, a_log, dt_bias, state});
  return {outputs[0], outputs[1]};
}

mllm::Tensor gather(const Tensor& x, int dim, const Tensor& indices) {
  auto& ctx = mllm::Context::instance();
  return ctx.buildOpAndSubmitTask(OpTypes::kGather, aops::GatherOpOptions{.dim = dim}, {x, indices})[0];
}

}  // namespace mllm::nn::functional
