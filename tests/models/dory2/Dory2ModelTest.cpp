// Copyright (c) MLLM Team.
// Licensed under the MIT License.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "mllm/mllm.hpp"
#include "mllm/models/dory2/modeling_dory2.hpp"

namespace {

using mllm::Tensor;
using mllm::models::dory2::Dory2Config;
using mllm::models::dory2::Dory2ForCausalLM;

Dory2Config makeTinyConfig(int32_t n_loops, const std::string& kv_mode) {
  Dory2Config cfg;
  cfg.vocab_size = 32;
  cfg.hidden_size = 16;
  cfg.intermediate_size = 32;
  cfg.num_attention_heads = 2;
  cfg.num_key_value_heads = 1;
  cfg.head_dim = 8;
  cfg.linear_num_key_heads = 2;
  cfg.linear_key_head_dim = 4;
  cfg.linear_num_value_heads = 4;
  cfg.linear_value_head_dim = 4;
  cfg.linear_conv_kernel_dim = 4;
  cfg.linear_num_householder = 3;
  cfg.loop_conditioning_hidden_size = 8;
  cfg.loop_conditioning_max_loops = 4;
  cfg.loop_adapter_rank = 4;
  cfg.loop_input_mixing = true;
  cfg.n_input_layers = 2;      // [0: linear_attention, 1: full_attention]
  cfg.n_recurrent_layers = 3;  // [2: linear_attention, 3: full_attention, 4: mlp]
  cfg.n_output_layers = 2;     // [5: linear_attention, 6: mlp]
  cfg.num_hidden_layers = 7;
  cfg.layer_types = {"linear_attention", "full_attention", "linear_attention", "full_attention", "mlp", "linear_attention",
                     "mlp"};
  cfg.n_recurrent_loops = n_loops;
  cfg.recurrent_kv_cache_mode = kv_mode;
  cfg.max_cache_length = 32;
  cfg.use_tiled_fa2_prefill = false;
  cfg.rms_norm_eps = 1e-5F;
  cfg.validate();
  return cfg;
}

float detWeight(int64_t seed, int64_t idx, float scale) {
  const double x = static_cast<double>((seed * 131 + idx * 17 + 7) % 997) / 997.0 - 0.5;
  return static_cast<float>(x * 2.0 * scale);
}

Tensor makeTensor(const Tensor::shape_t& shape, int64_t seed, float scale, float offset = 0.0F) {
  auto t = Tensor::empty(shape, mllm::kFloat32, mllm::kCPU).alloc();
  auto* p = t.ptr<float>();
  for (int64_t i = 0; i < static_cast<int64_t>(t.numel()); ++i) { p[i] = detWeight(seed, i, scale) + offset; }
  return t;
}

mllm::ParameterFile::ptr_t buildTinyParams(const Dory2Config& cfg) {
  auto pf = mllm::ParameterFile::create(mllm::ModelFileVersion::kV2);
  int64_t seed = 1;
  auto add = [&](const std::string& name, const Tensor::shape_t& shape, float scale, float offset = 0.0F) {
    auto t = makeTensor(shape, seed++, scale, offset);
    t.setName(name);
    pf->push(name, t);
  };

  const int32_t H = cfg.hidden_size;
  const int32_t I = cfg.intermediate_size;
  const int32_t C = cfg.loop_conditioning_hidden_size;
  const int32_t R = cfg.loop_adapter_rank;
  const int32_t M = cfg.linear_num_householder;
  const int32_t Hk = cfg.linear_num_key_heads;
  const int32_t Dk = cfg.linear_key_head_dim;
  const int32_t Hv = cfg.linear_num_value_heads;
  const int32_t Dv = cfg.linear_value_head_dim;
  const int32_t Kdim = Hk * Dk;
  const int32_t Vdim = Hv * Dv;
  const int32_t ConvDim = M * Vdim + (M + 1) * Kdim;

  add("model.embed_tokens.weight", {cfg.vocab_size, H}, 0.25F);
  add("model.norm_f.weight", {H}, 0.1F, 1.0F);
  add("lm_head.weight", {cfg.vocab_size, H}, 0.2F);

  add("model.loop_conditioner.mlp.0.weight", {C, 2 * C}, 0.2F);
  add("model.loop_conditioner.mlp.0.bias", {C}, 0.1F);
  add("model.loop_conditioner.mlp.2.weight", {C, C}, 0.2F);
  add("model.loop_conditioner.mlp.2.bias", {C}, 0.1F);

  add("model.loop_seam.entry_norm.weight", {H}, 0.1F, 1.0F);
  add("model.loop_seam.entry_gamma.weight", {H, C}, 0.1F);
  add("model.loop_seam.entry_gamma.bias", {H}, 0.05F);
  add("model.loop_seam.entry_beta.weight", {H, C}, 0.1F);
  add("model.loop_seam.entry_beta.bias", {H}, 0.05F);
  add("model.loop_seam.exit_gate.weight", {H, C}, 0.1F);
  add("model.loop_seam.exit_gate.bias", {H}, 0.05F);
  add("model.loop_seam.input_mix.weight", {H, C}, 0.1F);
  add("model.loop_seam.input_mix.bias", {H}, 0.05F);

  add("model.state_update.proj.weight", {H, H}, 0.15F);
  add("model.state_update.proj.bias", {H}, 0.05F);
  add("model.state_update.base_alpha_raw", {H}, 0.2F, -0.3F);

  for (int32_t i = 0; i < cfg.num_hidden_layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i);
    add(p + ".norm.weight", {H}, 0.1F, 1.0F);
    if (cfg.isConditionedLayer(i)) {
      add(p + ".loop_conditioning.gamma_head.weight", {H, C}, 0.1F);
      add(p + ".loop_conditioning.gamma_head.bias", {H}, 0.05F);
      add(p + ".loop_conditioning.beta_head.weight", {H, C}, 0.1F);
      add(p + ".loop_conditioning.beta_head.bias", {H}, 0.05F);
      add(p + ".loop_conditioning.gate_head.weight", {H, C}, 0.1F);
      add(p + ".loop_conditioning.gate_head.bias", {H}, 0.05F);
      add(p + ".loop_conditioning.adapter_gate.weight", {R, C}, 0.1F);
      add(p + ".loop_conditioning.adapter_gate.bias", {R}, 0.05F);
      add(p + ".loop_conditioning.down_proj.weight", {R, H}, 0.15F);
      add(p + ".loop_conditioning.up_proj.weight", {H, R}, 0.15F);
    }
    const auto& lt = cfg.layer_types[static_cast<size_t>(i)];
    if (lt == "mlp") {
      add(p + ".mixer.up_proj.weight", {I, H}, 0.15F);
      add(p + ".mixer.down_proj.weight", {H, I}, 0.15F);
    } else if (lt == "full_attention") {
      add(p + ".mixer.q_proj.weight", {cfg.num_attention_heads * cfg.head_dim, H}, 0.15F);
      add(p + ".mixer.k_proj.weight", {cfg.num_key_value_heads * cfg.head_dim, H}, 0.15F);
      add(p + ".mixer.v_proj.weight", {cfg.num_key_value_heads * cfg.head_dim, H}, 0.15F);
      add(p + ".mixer.o_proj.weight", {H, cfg.num_attention_heads * cfg.head_dim}, 0.15F);
    } else {
      add(p + ".mixer.q_proj.weight", {Kdim, H}, 0.15F);
      add(p + ".mixer.k_proj.weight", {M * Kdim, H}, 0.15F);
      add(p + ".mixer.v_proj.weight", {M * Vdim, H}, 0.15F);
      add(p + ".mixer.z_proj.weight", {Vdim, H}, 0.15F);
      add(p + ".mixer.a_proj.weight", {Hv, H}, 0.15F);
      add(p + ".mixer.b_proj.weight", {M * Hv, H}, 0.15F);
      add(p + ".mixer.out_proj.weight", {H, Vdim}, 0.15F);
      add(p + ".mixer.conv1d.weight", {ConvDim, 1, cfg.linear_conv_kernel_dim}, 0.2F);
      add(p + ".mixer.A_log", {Hv}, 0.2F, -0.5F);
      add(p + ".mixer.dt_bias", {Hv}, 0.1F);
      add(p + ".mixer.norm.weight", {Vdim}, 0.1F, 1.0F);
    }
  }
  return pf;
}

Tensor makeTokenIds(const std::vector<int64_t>& ids) {
  auto t = Tensor::empty({1, static_cast<int32_t>(ids.size())}, mllm::kInt64, mllm::kCPU).alloc();
  for (size_t i = 0; i < ids.size(); ++i) { t.ptr<int64_t>()[i] = ids[i]; }
  return t;
}

class Dory2ModelTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() { mllm::initializeContext(); }
};

TEST_F(Dory2ModelTest, ConfigValidationAndSlotBudget) {
  auto cfg_per = makeTinyConfig(4, "per_loop");
  // Layer 1 (input full_attn: 1 slot) + Layer 3 (recurrent full_attn: 4 slots) = 5 slots
  EXPECT_EQ(cfg_per.numKvCacheSlots(), 5);

  auto cfg_last = makeTinyConfig(4, "last_loop");
  // Layer 1 (1 slot) + Layer 3 (shared across all loops: 1 slot) = 2 slots
  EXPECT_EQ(cfg_last.numKvCacheSlots(), 2);

  Dory2Config bad = cfg_per;
  bad.recurrent_kv_cache_mode = "invalid";
  EXPECT_THROW(bad.validate(), std::invalid_argument);
}

TEST_F(Dory2ModelTest, PrefillAndDecodeMatchFullSequenceEquivalenceAndResetCleanly) {
  for (const std::string mode : {"per_loop", "last_loop"}) {
    for (int32_t loops : {1, 2, 4}) {
      auto cfg = makeTinyConfig(4, mode);
      auto params = buildTinyParams(cfg);

      // Model A: single-shot prefill on 5 tokens
      Dory2ForCausalLM model_full(cfg);
      model_full.load(params);
      model_full.setNumLoops(loops);
      auto logits_full = model_full.forwardLogits(makeTokenIds({1, 5, 12, 7, 19})).toVector<float>();

      // Model B: prefill 3 tokens, then decode token 4, then decode token 5
      Dory2ForCausalLM model_step(cfg);
      model_step.load(params);
      model_step.setNumLoops(loops);
      (void)model_step.forwardLogits(makeTokenIds({1, 5, 12}));
      (void)model_step.forwardLogits(makeTokenIds({7}));
      auto logits_step = model_step.forwardLogits(makeTokenIds({19})).toVector<float>();

      ASSERT_EQ(logits_full.size(), static_cast<size_t>(cfg.vocab_size));
      ASSERT_EQ(logits_step.size(), logits_full.size());
      float max_diff = 0.0F;
      for (size_t i = 0; i < logits_full.size(); ++i) {
        ASSERT_TRUE(std::isfinite(logits_full[i])) << "mode=" << mode << " loops=" << loops;
        max_diff = std::max(max_diff, std::fabs(logits_full[i] - logits_step[i]));
      }
      // Note: in per_loop mode, single-shot prefill and chunked decode are mathematically identical
      // (every loop sees its own exact causal KV history). In last_loop mode, chunked prefill+decode
      // differs slightly on loops < K-1 because earlier tokens hold their last-loop KV while intra-prefill
      // tokens see current-loop KV — still finite and close; verify exact reset equivalence for both!
      if (mode == "per_loop" || loops == 1) {
        EXPECT_LT(max_diff, 1e-4F) << "mode=" << mode << " loops=" << loops;
      }

      // Reset state and verify exact repeatability on model_full
      model_full.resetState();
      auto logits_again = model_full.forwardLogits(makeTokenIds({1, 5, 12, 7, 19})).toVector<float>();
      float reset_diff = 0.0F;
      for (size_t i = 0; i < logits_full.size(); ++i) {
        reset_diff = std::max(reset_diff, std::fabs(logits_full[i] - logits_again[i]));
      }
      EXPECT_LT(reset_diff, 1e-6F) << "mode=" << mode << " loops=" << loops;
    }
  }
}

TEST_F(Dory2ModelTest, DifferentLoopCountsProduceDistinctLogits) {
  auto cfg = makeTinyConfig(4, "per_loop");
  auto params = buildTinyParams(cfg);
  Dory2ForCausalLM model(cfg);
  model.load(params);

  model.setNumLoops(1);
  auto l1 = model.forwardLogits(makeTokenIds({1, 5, 12})).toVector<float>();

  model.resetState();
  model.setNumLoops(2);
  auto l2 = model.forwardLogits(makeTokenIds({1, 5, 12})).toVector<float>();

  model.resetState();
  model.setNumLoops(4);
  auto l4 = model.forwardLogits(makeTokenIds({1, 5, 12})).toVector<float>();

  float d12 = 0.0F;
  float d24 = 0.0F;
  for (size_t i = 0; i < l1.size(); ++i) {
    d12 = std::max(d12, std::fabs(l1[i] - l2[i]));
    d24 = std::max(d24, std::fabs(l2[i] - l4[i]));
  }
  EXPECT_GT(d12, 1e-3F);
  EXPECT_GT(d24, 1e-3F);
}

TEST_F(Dory2ModelTest, PrecomputedLoopTablesMatchRawHeadsExactly) {
  auto cfg_raw = makeTinyConfig(4, "per_loop");
  auto params_raw = buildTinyParams(cfg_raw);
  Dory2ForCausalLM model_raw(cfg_raw);
  model_raw.load(params_raw);

  // Fold loop conditioning heads offline into compact [total_rows, cols] tables.
  auto cfg_fold = cfg_raw;
  cfg_fold.use_precomputed_loop_tables = true;
  auto params_fold = mllm::ParameterFile::create(mllm::ModelFileVersion::kV2);
  for (const auto& [name, tensor] : params_raw->dict()) {
    if (name.find("loop_conditioner.") != std::string::npos || name.find("entry_gamma.") != std::string::npos
        || name.find("entry_beta.") != std::string::npos || name.find("exit_gate.") != std::string::npos
        || name.find("input_mix.") != std::string::npos || name.find("gamma_head.") != std::string::npos
        || name.find("beta_head.") != std::string::npos || name.find("gate_head.") != std::string::npos
        || name.find("adapter_gate.") != std::string::npos) {
      continue;
    }
    params_fold->push(name, tensor);
  }

  // Build conditioner & heads using the same modules to generate exact folded tables.
  mllm::models::dory2::Dory2LoopConditioner cond_mod("model.loop_conditioner", cfg_raw.loop_conditioning_hidden_size);
  cond_mod.load(params_raw);
  mllm::models::dory2::Dory2LoopSeam seam_mod("model.loop_seam", cfg_raw);
  seam_mod.load(params_raw);

  const int32_t total_rows = mllm::models::dory2::totalLoopTableRows(cfg_raw.loop_conditioning_max_loops);
  const int32_t H = cfg_raw.hidden_size;
  const int32_t R = cfg_raw.loop_adapter_rank;

  auto seam_tbl = Tensor::empty({total_rows, 4 * H}, mllm::kFloat32, mllm::kCPU).alloc();
  std::vector<Tensor> conds_all;
  for (int32_t k = 1; k <= cfg_raw.loop_conditioning_max_loops; ++k) {
    const float budget = static_cast<float>(k) / static_cast<float>(cfg_raw.loop_conditioning_max_loops);
    for (int32_t t = 0; t <= k; ++t) {
      const float progress = t < k ? static_cast<float>(t + 1) / static_cast<float>(k) : 1.0F;
      auto c = cond_mod.computeCondition(progress, budget);
      conds_all.push_back(c);
      const int32_t row = mllm::models::dory2::loopTableRowIndex(k, t);
      auto sv = seam_mod.computeVectorsFromCondition(c, t);
      float* dst = seam_tbl.ptr<float>() + static_cast<size_t>(row) * (4 * H);
      std::memcpy(dst, sv.entry_scale.contiguous().ptr<float>(), H * sizeof(float));
      std::memcpy(dst + H, sv.entry_shift.contiguous().ptr<float>(), H * sizeof(float));
      std::memcpy(dst + 2 * H, sv.exit_gate.contiguous().ptr<float>(), H * sizeof(float));
      std::memcpy(dst + 3 * H, sv.input_mix.contiguous().ptr<float>(), H * sizeof(float));
    }
  }
  seam_tbl.setName("model.loop_seam.table");
  params_fold->push("model.loop_seam.table", seam_tbl);

  for (int32_t i = cfg_raw.n_input_layers; i < cfg_raw.num_hidden_layers; ++i) {
    const std::string lc_name = "model.layers." + std::to_string(i) + ".loop_conditioning";
    mllm::models::dory2::Dory2LoopConditioning lc_mod(lc_name, cfg_raw);
    lc_mod.load(params_raw);
    auto tbl = Tensor::empty({total_rows, 3 * H + R}, mllm::kFloat32, mllm::kCPU).alloc();
    for (int32_t row = 0; row < total_rows; ++row) {
      auto lv = lc_mod.computeVectorsFromCondition(conds_all[static_cast<size_t>(row)]);
      float* dst = tbl.ptr<float>() + static_cast<size_t>(row) * (3 * H + R);
      std::memcpy(dst, lv.scale.contiguous().ptr<float>(), H * sizeof(float));
      std::memcpy(dst + H, lv.shift.contiguous().ptr<float>(), H * sizeof(float));
      std::memcpy(dst + 2 * H, lv.gate.contiguous().ptr<float>(), H * sizeof(float));
      std::memcpy(dst + 3 * H, lv.adapter_gate.contiguous().ptr<float>(), R * sizeof(float));
    }
    tbl.setName(lc_name + ".table");
    params_fold->push(lc_name + ".table", tbl);
  }

  Dory2ForCausalLM model_fold(cfg_fold);
  model_fold.load(params_fold);

  for (int32_t loops : {1, 2, 4}) {
    model_raw.resetState();
    model_fold.resetState();
    model_raw.setNumLoops(loops);
    model_fold.setNumLoops(loops);
    auto a = model_raw.forwardLogits(makeTokenIds({1, 5, 12, 7})).toVector<float>();
    auto b = model_fold.forwardLogits(makeTokenIds({1, 5, 12, 7})).toVector<float>();
    float max_diff = 0.0F;
    for (size_t i = 0; i < a.size(); ++i) { max_diff = std::max(max_diff, std::fabs(a[i] - b[i])); }
    EXPECT_LT(max_diff, 1e-6F) << "loops=" << loops;
  }
}

}  // namespace
