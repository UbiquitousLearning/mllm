// Copyright (c) MLLM Team.
// Licensed under the MIT License.

#include "mllm/nn/layers/GatedDeltaRule.hpp"

namespace mllm::nn {

GatedDeltaRule::GatedDeltaRule() : Layer(OpTypes::kGatedDeltaRule, aops::GatedDeltaRuleOpOptions{}) {}

GatedDeltaRule::GatedDeltaRule(const aops::GatedDeltaRuleOpOptions& options) : Layer(OpTypes::kGatedDeltaRule, options) {}

GatedDeltaRule::GatedDeltaRule(bool state_inplace)
    : Layer(OpTypes::kGatedDeltaRule, aops::GatedDeltaRuleOpOptions{.state_inplace = state_inplace}) {}

GatedDeltaRule::GatedDeltaRule(bool state_inplace, int32_t num_householder)
    : Layer(OpTypes::kGatedDeltaRule,
            aops::GatedDeltaRuleOpOptions{.state_inplace = state_inplace, .num_householder = num_householder}) {}

}  // namespace mllm::nn
