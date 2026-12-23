// Copyright (c) MLLM Team.
// Licensed under the MIT License.

#pragma once

#include "mllm/core/BaseOp.hpp"
#include "mllm/core/ParameterFile.hpp"

namespace mllm::aops {

struct KimiDeltaAttentionOpOptions : public BaseOpOptions<KimiDeltaAttentionOpOptions> {
  bool safe_gate = true;
  float lower_bound = -5.0F;
  bool state_inplace = false;
};

// Stateful Kimi Delta Attention (KDA) operation.
// Inputs:  [q, k, v, g, beta, state] with q/k/v in [B, S, H, D], g in [B, S, H, D],
//          beta in [B, S, H], and FP32 recurrent state in [B, H, D, D].
// Outputs: [output, next_state]. When `options.state_inplace` is true, `next_state`
//          aliases and updates the caller-owned `state` buffer in place; otherwise a
//          fresh updated state tensor is returned.
class KimiDeltaAttentionOp : public BaseOp {
 public:
  explicit KimiDeltaAttentionOp(const KimiDeltaAttentionOpOptions& options);

  void load(const ParameterFile::ptr_t& ploader) override;
  void trace(void* trace_context, const std::vector<Tensor>& inputs, std::vector<Tensor>& outputs) override;
  void forward(const std::vector<Tensor>& inputs, std::vector<Tensor>& outputs) override;
  void reshape(const std::vector<Tensor>& inputs, std::vector<Tensor>& outputs) override;
  void setup(const std::vector<Tensor>& inputs, std::vector<Tensor>& outputs) override;

  [[nodiscard]] inline const KimiDeltaAttentionOpOptions& options() const { return options_; }

 protected:
  KimiDeltaAttentionOpOptions options_;
};

}  // namespace mllm::aops
