// Copyright (c) MLLM Team.
// Licensed under the MIT License.

#pragma once

#include "mllm/core/BaseOp.hpp"
#include "mllm/core/ParameterFile.hpp"

namespace mllm::aops {

struct GatedDeltaRuleOpOptions : public BaseOpOptions<GatedDeltaRuleOpOptions> {
  bool state_inplace = false;
  int32_t num_householder = 1;
};

// Stateful grouped-head gated delta recurrence (and Gated DeltaProduct when num_householder > 1).
// Inputs (M = num_householder): q [B, S, Hk, Dk], k [B, S, M*Hk, Dk], v [B, S, M*Hv, Dv],
// a [B, S, Hv], b [B, S, M*Hv], A_log/dt_bias [Hv], state [B, Hv, Dv, Dk].
// Outputs: output [B, S, Hv, Dv], updated_state [B, Hv, Dv, Dk].
class GatedDeltaRuleOp : public BaseOp {
 public:
  explicit GatedDeltaRuleOp(const GatedDeltaRuleOpOptions& options);

  void load(const ParameterFile::ptr_t& ploader) override;
  void trace(void* trace_context, const std::vector<Tensor>& inputs, std::vector<Tensor>& outputs) override;
  void forward(const std::vector<Tensor>& inputs, std::vector<Tensor>& outputs) override;
  void reshape(const std::vector<Tensor>& inputs, std::vector<Tensor>& outputs) override;
  void setup(const std::vector<Tensor>& inputs, std::vector<Tensor>& outputs) override;

  [[nodiscard]] const GatedDeltaRuleOpOptions& options() const { return options_; }

 protected:
  GatedDeltaRuleOpOptions options_;
};

}  // namespace mllm::aops
