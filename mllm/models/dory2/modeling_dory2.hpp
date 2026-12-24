// Copyright (c) MLLM Team.
// Licensed under the MIT License.
//
// NVIDIA Dory2.0 looped (latent-recurrent) hybrid language model.
// Architecture:
//   - Input block (n_input_layers): unconditioned sublayers
//   - Recurrent block (n_recurrent_layers): run K = 1..n_recurrent_loops times
//     with loop-conditioned AdaLN + low-rank adapter, LoopSeam entry/exit, and
//     gated StateUpdate
//   - Output block (n_output_layers): conditioned on final loop budget/progress
// Each sublayer is one of:
//   - linear_attention: Gated DeltaProduct (n_h Householder steps, gated group RMSNorm)
//   - full_attention:   GQA without positional embedding (NoPE)
//   - mlp:              Squared-ReLU 2-layer MLP

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "mllm/mllm.hpp"
#include "mllm/models/ARGeneration.hpp"
#include "mllm/models/dory2/configuration_dory2.hpp"
#include "mllm/nn/Functional.hpp"
#include "mllm/nn/Module.hpp"
#include "mllm/nn/Nn.hpp"
#include "mllm/nn/lmcache/StaticCache.hpp"

namespace mllm::models::dory2 {

// Precomputed per-sublayer conditioning vectors for a specific (step, num_loops),
// shaped [1, 1, D] for direct broadcast over [B, S, D] activations.
struct Dory2SublayerVectors {
  Tensor scale;         // [1, 1, hidden_size] = 1 + gamma_head(c)
  Tensor shift;         // [1, 1, hidden_size] = beta_head(c)
  Tensor gate;          // [1, 1, hidden_size] = 1 + gate_head(c)
  Tensor adapter_gate;  // [1, 1, adapter_rank] = adapter_gate(c) (optional)
};

// Precomputed loop entry/exit seam vectors for a specific (step, num_loops).
struct Dory2SeamVectors {
  Tensor entry_scale;  // [1, 1, hidden_size] = 1 + entry_gamma(c)
  Tensor entry_shift;  // [1, 1, hidden_size] = entry_beta(c)
  Tensor input_mix;    // [1, 1, hidden_size] = input_mix(c) (optional)
  Tensor exit_gate;    // [1, 1, hidden_size] = (loop==0 ? 1 : 0) + exit_gate(c)
};

inline auto makeSinusoidalConditionInput(float progress, float budget, int32_t cond_dim) -> Tensor {
  const int32_t half = cond_dim / 2;
  auto out = Tensor::empty({1, 2 * cond_dim}, kFloat32, kCPU).alloc();
  auto* dst = out.ptr<float>();
  const float log100 = std::log(100.0F);
  auto write_embed = [&](float value, float* base) {
    for (int32_t i = 0; i < half; ++i) {
      const float freq = std::exp(-log100 * static_cast<float>(i) / static_cast<float>(half));
      const float arg = 100.0F * value * freq;
      base[i] = std::cos(arg);
      base[half + i] = std::sin(arg);
    }
  };
  write_embed(progress, dst);
  write_embed(budget, dst + cond_dim);
  return out;
}

inline auto computeSoftplus1D(Tensor raw, int32_t hidden_size) -> Tensor {
  auto raw_f32 = raw.dtype() == kFloat32 ? raw.contiguous() : raw.to(kFloat32).contiguous();
  auto out = Tensor::empty({1, 1, hidden_size}, kFloat32, kCPU).alloc();
  const auto* src = raw_f32.ptr<float>();
  auto* dst = out.ptr<float>();
  for (int32_t i = 0; i < hidden_size; ++i) {
    const float v = src[i];
    if (v > 20.0F) {
      dst[i] = v;
    } else if (v < -20.0F) {
      dst[i] = std::exp(v);
    } else {
      dst[i] = std::log1p(std::exp(v));
    }
  }
  return out;
}

inline int32_t loopTableRowIndex(int32_t num_loops, int32_t step) {
  return (num_loops - 1) * (num_loops + 2) / 2 + step;
}

inline int32_t totalLoopTableRows(int32_t max_loops) {
  int32_t total = 0;
  for (int32_t k = 1; k <= max_loops; ++k) { total += k + 1; }
  return total;
}

// ---------------------------------------------------------------------------
// Squared-ReLU MLP
// ---------------------------------------------------------------------------

class Dory2MLP final : public nn::Module {
  nn::Linear up_proj_;
  nn::Linear down_proj_;
  nn::ReLU relu_;

 public:
  Dory2MLP() = default;

  Dory2MLP(const std::string& name, const Dory2Config& cfg) : nn::Module(name) {
    up_proj_ = reg<nn::Linear>("up_proj", cfg.hidden_size, cfg.intermediate_size, false, cfg.linear_impl_type);
    down_proj_ = reg<nn::Linear>("down_proj", cfg.intermediate_size, cfg.hidden_size, false, cfg.linear_impl_type);
    relu_ = reg<nn::ReLU>("relu");
  }

  std::vector<Tensor> forward(const std::vector<Tensor>& inputs, const std::vector<AnyValue>&) override {
    auto h = relu_(up_proj_(inputs[0]));
    h = h * h;
    return {down_proj_(h)};
  }
};

// ---------------------------------------------------------------------------
// NoPE Grouped-Query Attention (supports per_loop and last_loop KV caching)
// ---------------------------------------------------------------------------

class Dory2FullAttention final : public nn::Module {
  nn::Linear q_proj_;
  nn::Linear k_proj_;
  nn::Linear v_proj_;
  nn::Linear o_proj_;
  nn::CausalMask mask_;
  nn::Softmax softmax_;

  int32_t num_attention_heads_ = 0;
  int32_t num_key_value_heads_ = 0;
  int32_t head_dim_ = 0;
  bool use_tiled_fa2_prefill_ = true;

 public:
  Dory2FullAttention() = default;

  Dory2FullAttention(const std::string& name, const Dory2Config& cfg) : nn::Module(name) {
    num_attention_heads_ = cfg.num_attention_heads;
    num_key_value_heads_ = cfg.num_key_value_heads;
    head_dim_ = cfg.head_dim;
    use_tiled_fa2_prefill_ = cfg.use_tiled_fa2_prefill;

    q_proj_ = reg<nn::Linear>("q_proj", cfg.hidden_size, num_attention_heads_ * head_dim_, false, cfg.linear_impl_type);
    k_proj_ = reg<nn::Linear>("k_proj", cfg.hidden_size, num_key_value_heads_ * head_dim_, false, cfg.linear_impl_type);
    v_proj_ = reg<nn::Linear>("v_proj", cfg.hidden_size, num_key_value_heads_ * head_dim_, false, cfg.linear_impl_type);
    o_proj_ = reg<nn::Linear>("o_proj", num_attention_heads_ * head_dim_, cfg.hidden_size, false, cfg.linear_impl_type);
    mask_ = reg<nn::CausalMask>("mask");
    softmax_ = reg<nn::Softmax>("softmax", -1);
  }

  std::vector<Tensor> forward(const std::vector<Tensor>& inputs, const std::vector<AnyValue>& args) override {
    auto x = inputs[0];
    auto* past_kv_cache = args[0].get<nn::StaticCache*>();
    const int32_t kv_slot = args[1].get<int32_t>();

    const int32_t B = x.shape()[0];
    const int32_t S = x.shape()[1];

    auto query_states = q_proj_(x).view({B, S, num_attention_heads_, head_dim_}).transpose(1, 2);
    auto key_states = k_proj_(x).view({B, S, num_key_value_heads_, head_dim_}).transpose(1, 2);
    auto value_states = v_proj_(x).view({B, S, num_key_value_heads_, head_dim_}).transpose(1, 2);

    auto [k_cached, v_cached] = past_kv_cache->updateKVCache(kv_slot, key_states, value_states);

    constexpr auto layout = aops::FlashAttention2Layout::kBHSD;
    Tensor output;
    if (use_tiled_fa2_prefill_
        && nn::functional::supportsCpuFlashAttention2Prefill(query_states, k_cached, v_cached, layout)) {
      output = nn::functional::flashAttention2(query_states, k_cached, v_cached, layout);
    } else {
      const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim_));
      Tensor attn;
      if (k_cached.dtype() == kFloat32) {
        attn = nn::functional::matmul(query_states, k_cached, false, true) * scale;
        attn = softmax_(mask_(attn));
      } else if (k_cached.dtype() == kFloat16) {
        attn = nn::functional::matmul(query_states.to(kFloat32), k_cached.to(kFloat32), false, true) * scale;
        attn = softmax_(mask_(attn)).to(kFloat16);
      } else {
        throw std::invalid_argument("Dory2 full attention supports float32 and float16 KV caches");
      }
      output = nn::functional::matmul(attn, v_cached);
    }

    output = output.transpose(1, 2).contiguous().view({B, S, num_attention_heads_ * head_dim_});
    return {o_proj_(output)};
  }
};

// ---------------------------------------------------------------------------
// Gated DeltaProduct (GDP) Mixer: M Householder steps + gated group RMSNorm
// ---------------------------------------------------------------------------

class Dory2GDPLayer final : public nn::Module {
  nn::Linear q_proj_;
  nn::Linear k_proj_;
  nn::Linear v_proj_;
  nn::Linear z_proj_;
  nn::Linear a_proj_;
  nn::Linear b_proj_;
  nn::Linear out_proj_;

  nn::CausalDepthwiseConv1D causal_conv_;
  nn::GatedDeltaRule gated_delta_product_;
  nn::SiLU silu_;

  nn::Param A_log_;
  nn::Param dt_bias_;
  nn::Param norm_weight_;

  Tensor ones_group_;  // [group_size] of 1.0f for weightless grouped RMSNorm

  int32_t num_k_heads_ = 0;
  int32_t num_v_heads_ = 0;
  int32_t head_k_dim_ = 0;
  int32_t head_v_dim_ = 0;
  int32_t key_dim_ = 0;
  int32_t value_dim_ = 0;
  int32_t conv_kernel_size_ = 4;
  int32_t num_householder_ = 3;
  int32_t conv_dim_ = 0;
  float rms_norm_eps_ = 1e-5F;
  int32_t num_state_slots_ = 1;

  // Per-loop persistent states (GDP & conv states are ALWAYS per-loop).
  std::vector<Tensor> recurrent_states_;  // [slot] -> [B, Hv, Dv, Dk]
  std::vector<Tensor> conv_states_;       // [slot] -> [B, conv_dim, kernel_size - 1]

 public:
  Dory2GDPLayer() = default;

  Dory2GDPLayer(const std::string& name, const Dory2Config& cfg, int32_t num_state_slots)
      : nn::Module(name), num_state_slots_(num_state_slots) {
    num_k_heads_ = cfg.linear_num_key_heads;
    num_v_heads_ = cfg.linear_num_value_heads;
    head_k_dim_ = cfg.linear_key_head_dim;
    head_v_dim_ = cfg.linear_value_head_dim;
    key_dim_ = num_k_heads_ * head_k_dim_;
    value_dim_ = num_v_heads_ * head_v_dim_;
    conv_kernel_size_ = cfg.linear_conv_kernel_dim;
    num_householder_ = cfg.linear_num_householder;
    conv_dim_ = num_householder_ * value_dim_ + (num_householder_ + 1) * key_dim_;
    rms_norm_eps_ = cfg.rms_norm_eps;

    q_proj_ = reg<nn::Linear>("q_proj", cfg.hidden_size, key_dim_, false, cfg.linear_impl_type);
    k_proj_ = reg<nn::Linear>("k_proj", cfg.hidden_size, num_householder_ * key_dim_, false, cfg.linear_impl_type);
    v_proj_ = reg<nn::Linear>("v_proj", cfg.hidden_size, num_householder_ * value_dim_, false, cfg.linear_impl_type);
    z_proj_ = reg<nn::Linear>("z_proj", cfg.hidden_size, value_dim_, false, cfg.linear_impl_type);
    a_proj_ = reg<nn::Linear>("a_proj", cfg.hidden_size, num_v_heads_, false, cfg.linear_impl_type);
    b_proj_ = reg<nn::Linear>("b_proj", cfg.hidden_size, num_householder_ * num_v_heads_, false, cfg.linear_impl_type);
    out_proj_ = reg<nn::Linear>("out_proj", value_dim_, cfg.hidden_size, false, cfg.linear_impl_type);

    causal_conv_ = reg<nn::CausalDepthwiseConv1D>(
        "conv1d", conv_dim_, conv_kernel_size_, /*bias=*/false, /*state_inplace=*/true,
        aops::CausalDepthwiseConv1DAccumulationOrder::kCurrentFirst);
    gated_delta_product_ = reg<nn::GatedDeltaRule>("gated_delta_rule", /*state_inplace=*/true, num_householder_);
    silu_ = reg<nn::SiLU>("silu");

    A_log_ = reg<nn::Param>("A_log", getModuleName() + ".A_log", Tensor::shape_t{num_v_heads_});
    dt_bias_ = reg<nn::Param>("dt_bias", getModuleName() + ".dt_bias", Tensor::shape_t{num_v_heads_});
    norm_weight_ = reg<nn::Param>("norm.weight", getModuleName() + ".norm.weight", Tensor::shape_t{value_dim_});

    const int32_t group_size = value_dim_ / num_k_heads_;
    ones_group_ = Tensor::ones({group_size}, kFloat32, kCPU);

    recurrent_states_.resize(static_cast<size_t>(num_state_slots_));
    conv_states_.resize(static_cast<size_t>(num_state_slots_));
  }

  void resetStates(int32_t batch_size = 1) {
    if (batch_size <= 0) { throw std::invalid_argument("Dory2 GDP reset batch size must be positive"); }
    for (int32_t slot = 0; slot < num_state_slots_; ++slot) {
      recurrent_states_[static_cast<size_t>(slot)] =
          Tensor::zeros({batch_size, num_v_heads_, head_v_dim_, head_k_dim_}, kFloat32, kCPU);
      conv_states_[static_cast<size_t>(slot)] =
          Tensor::zeros({batch_size, conv_dim_, conv_kernel_size_ - 1}, kFloat32, kCPU);
    }
  }

  std::vector<Tensor> forward(const std::vector<Tensor>& inputs, const std::vector<AnyValue>& args) override {
    auto x = inputs[0];
    const int32_t state_slot = args.empty() ? 0 : args[0].get<int32_t>();
    const int32_t B = x.shape()[0];
    const int32_t S = x.shape()[1];

    if (state_slot < 0 || state_slot >= num_state_slots_) {
      throw std::out_of_range("Dory2 GDP state_slot out of range");
    }
    auto& rec_state = recurrent_states_[static_cast<size_t>(state_slot)];
    auto& conv_state = conv_states_[static_cast<size_t>(state_slot)];
    if (rec_state.isNil() || rec_state.shape()[0] != B) { resetStates(B); }

    auto q_in = q_proj_(x);
    auto k_in = k_proj_(x);
    auto v_in = v_proj_(x);
    auto z = z_proj_(x);
    auto a = a_proj_(x).contiguous();
    auto b = b_proj_(x).contiguous();

    // Official Dory2 conv1d channel layout: [v (M*HV*V) | k (M*H*K) | q (H*K)].
    auto mixed = nn::functional::concat({v_in, k_in, q_in}, -1).contiguous();
    auto [conv_out, updated_conv_state] = causal_conv_(mixed, conv_state);
    conv_state = updated_conv_state;

    auto activated = silu_(conv_out);
    const int32_t v_total = num_householder_ * value_dim_;
    const int32_t k_total = num_householder_ * key_dim_;
    auto v = activated[{kAll, kAll, {0, v_total}}].contiguous().view({B, S, num_householder_ * num_v_heads_, head_v_dim_});
    auto k = activated[{kAll, kAll, {v_total, v_total + k_total}}]
                 .contiguous()
                 .view({B, S, num_householder_ * num_k_heads_, head_k_dim_});
    auto q = activated[{kAll, kAll, {v_total + k_total, conv_dim_}}].contiguous().view({B, S, num_k_heads_, head_k_dim_});

    auto a_log = A_log_();
    auto dt_bias = dt_bias_();
    if (a_log.dtype() != kFloat32) { a_log = a_log.to(kFloat32).contiguous(); }
    if (dt_bias.dtype() != kFloat32) { dt_bias = dt_bias.to(kFloat32).contiguous(); }

    auto [out, updated_rec_state] = gated_delta_product_(q, k, v, a, b, a_log, dt_bias, rec_state);
    rec_state = updated_rec_state;

    // Gated Group RMSNorm (norm_before_gate = False):
    //   y = rms_norm(out * silu(z), group_size = value_dim / num_k_heads) * norm.weight
    auto gated = out.view({B, S, value_dim_}) * silu_(z);
    const int32_t group_size = value_dim_ / num_k_heads_;
    auto grouped = gated.view({B, S, num_k_heads_, group_size});
    auto normed = nn::functional::rmsNorm(grouped, ones_group_, rms_norm_eps_, false).view({B, S, value_dim_});

    auto nw = norm_weight_();
    if (nw.dtype() != kFloat32) { nw = nw.to(kFloat32).contiguous(); }
    normed = normed * nw.view({1, 1, value_dim_});

    return {out_proj_(normed)};
  }
};

// ---------------------------------------------------------------------------
// Loop Conditioning Modules (Conditioner, Sublayer Conditioning, Seam, StateUpdate)
// ---------------------------------------------------------------------------

class Dory2LoopConditioner final : public nn::Module {
  nn::Linear fc0_;
  nn::Linear fc2_;
  nn::SiLU silu_;
  int32_t cond_dim_ = 256;

 public:
  Dory2LoopConditioner() = default;

  Dory2LoopConditioner(const std::string& name, int32_t cond_dim) : nn::Module(name), cond_dim_(cond_dim) {
    fc0_ = reg<nn::Linear>("mlp.0", 2 * cond_dim, cond_dim, /*bias=*/true, aops::LinearImplTypes::kDefault);
    fc2_ = reg<nn::Linear>("mlp.2", cond_dim, cond_dim, /*bias=*/true, aops::LinearImplTypes::kDefault);
    silu_ = reg<nn::SiLU>("silu");
  }

  Tensor computeCondition(float progress, float budget) {
    auto emb = makeSinusoidalConditionInput(progress, budget, cond_dim_);
    return fc2_(silu_(fc0_(emb)));  // [1, cond_dim]
  }
};

class Dory2LoopConditioning final : public nn::Module {
  nn::Linear gamma_head_;
  nn::Linear beta_head_;
  nn::Linear gate_head_;
  nn::Linear adapter_gate_;
  nn::Linear down_proj_;
  nn::Linear up_proj_;
  nn::Param precomputed_table_;  // Optional offline folded [total_rows, 3*H + rank]

  int32_t hidden_size_ = 0;
  int32_t adapter_rank_ = 0;
  bool use_precomputed_table_ = false;

 public:
  Dory2LoopConditioning() = default;

  Dory2LoopConditioning(const std::string& name, const Dory2Config& cfg) : nn::Module(name) {
    hidden_size_ = cfg.hidden_size;
    adapter_rank_ = cfg.loop_adapter_rank;
    use_precomputed_table_ = cfg.use_precomputed_loop_tables;

    if (use_precomputed_table_) {
      const int32_t rows = totalLoopTableRows(cfg.loop_conditioning_max_loops);
      const int32_t cols = 3 * hidden_size_ + adapter_rank_;
      precomputed_table_ = reg<nn::Param>("table", getModuleName() + ".table", Tensor::shape_t{rows, cols});
    } else {
      const int32_t cond = cfg.loop_conditioning_hidden_size;
      gamma_head_ = reg<nn::Linear>("gamma_head", cond, hidden_size_, true, aops::LinearImplTypes::kDefault);
      beta_head_ = reg<nn::Linear>("beta_head", cond, hidden_size_, true, aops::LinearImplTypes::kDefault);
      gate_head_ = reg<nn::Linear>("gate_head", cond, hidden_size_, true, aops::LinearImplTypes::kDefault);
      if (adapter_rank_ > 0) {
        adapter_gate_ = reg<nn::Linear>("adapter_gate", cond, adapter_rank_, true, aops::LinearImplTypes::kDefault);
      }
    }
    if (adapter_rank_ > 0) {
      down_proj_ = reg<nn::Linear>("down_proj", hidden_size_, adapter_rank_, false, cfg.linear_impl_type);
      up_proj_ = reg<nn::Linear>("up_proj", adapter_rank_, hidden_size_, false, cfg.linear_impl_type);
    }
  }

  Dory2SublayerVectors computeVectorsFromCondition(const Tensor& c) {
    Dory2SublayerVectors v;
    v.scale = (gamma_head_(c) + 1.0F).view({1, 1, hidden_size_});
    v.shift = beta_head_(c).view({1, 1, hidden_size_});
    v.gate = (gate_head_(c) + 1.0F).view({1, 1, hidden_size_});
    if (adapter_rank_ > 0) { v.adapter_gate = adapter_gate_(c).view({1, 1, adapter_rank_}); }
    return v;
  }

  Dory2SublayerVectors loadVectorsFromTable(int32_t row_idx) {
    auto tbl = precomputed_table_();
    if (tbl.dtype() != kFloat32) { tbl = tbl.to(kFloat32).contiguous(); }
    auto row = tbl[{row_idx, kAll}].contiguous();
    Dory2SublayerVectors v;
    v.scale = row[{kAll, {0, hidden_size_}}].contiguous().view({1, 1, hidden_size_});
    v.shift = row[{kAll, {hidden_size_, 2 * hidden_size_}}].contiguous().view({1, 1, hidden_size_});
    v.gate = row[{kAll, {2 * hidden_size_, 3 * hidden_size_}}].contiguous().view({1, 1, hidden_size_});
    if (adapter_rank_ > 0) {
      v.adapter_gate = row[{kAll, {3 * hidden_size_, 3 * hidden_size_ + adapter_rank_}}].contiguous().view({1, 1, adapter_rank_});
    }
    return v;
  }

  Tensor modulate(Tensor normed, const Dory2SublayerVectors& v) {
    auto y = normed * v.scale + v.shift;
    if (adapter_rank_ > 0) {
      auto adapter = down_proj_(y) * v.adapter_gate;
      y = y + up_proj_(adapter);
    }
    return y;
  }
};

class Dory2LoopSeam final : public nn::Module {
  nn::RMSNorm entry_norm_;
  nn::Linear entry_gamma_;
  nn::Linear entry_beta_;
  nn::Linear exit_gate_;
  nn::Linear input_mix_;
  nn::Param precomputed_table_;  // Optional offline folded [total_rows, 3*H (+ H)]

  int32_t hidden_size_ = 0;
  bool input_mixing_ = true;
  bool use_precomputed_table_ = false;

 public:
  Dory2LoopSeam() = default;

  Dory2LoopSeam(const std::string& name, const Dory2Config& cfg) : nn::Module(name) {
    hidden_size_ = cfg.hidden_size;
    input_mixing_ = cfg.loop_input_mixing;
    use_precomputed_table_ = cfg.use_precomputed_loop_tables;

    entry_norm_ = reg<nn::RMSNorm>("entry_norm", cfg.rms_norm_eps, /*add_unit_offset=*/false);
    if (use_precomputed_table_) {
      const int32_t rows = totalLoopTableRows(cfg.loop_conditioning_max_loops);
      const int32_t cols = (input_mixing_ ? 4 : 3) * hidden_size_;
      precomputed_table_ = reg<nn::Param>("table", getModuleName() + ".table", Tensor::shape_t{rows, cols});
    } else {
      const int32_t cond = cfg.loop_conditioning_hidden_size;
      entry_gamma_ = reg<nn::Linear>("entry_gamma", cond, hidden_size_, true, aops::LinearImplTypes::kDefault);
      entry_beta_ = reg<nn::Linear>("entry_beta", cond, hidden_size_, true, aops::LinearImplTypes::kDefault);
      exit_gate_ = reg<nn::Linear>("exit_gate", cond, hidden_size_, true, aops::LinearImplTypes::kDefault);
      if (input_mixing_) {
        input_mix_ = reg<nn::Linear>("input_mix", cond, hidden_size_, true, aops::LinearImplTypes::kDefault);
      }
    }
  }

  Dory2SeamVectors computeVectorsFromCondition(const Tensor& c, int32_t loop_idx) {
    Dory2SeamVectors v;
    v.entry_scale = (entry_gamma_(c) + 1.0F).view({1, 1, hidden_size_});
    v.entry_shift = entry_beta_(c).view({1, 1, hidden_size_});
    if (input_mixing_) { v.input_mix = input_mix_(c).view({1, 1, hidden_size_}); }
    auto eg = exit_gate_(c);
    v.exit_gate = (loop_idx == 0 ? (eg + 1.0F) : eg).view({1, 1, hidden_size_});
    return v;
  }

  Dory2SeamVectors loadVectorsFromTable(int32_t row_idx) {
    auto tbl = precomputed_table_();
    if (tbl.dtype() != kFloat32) { tbl = tbl.to(kFloat32).contiguous(); }
    auto row = tbl[{row_idx, kAll}].contiguous();
    Dory2SeamVectors v;
    v.entry_scale = row[{kAll, {0, hidden_size_}}].contiguous().view({1, 1, hidden_size_});
    v.entry_shift = row[{kAll, {hidden_size_, 2 * hidden_size_}}].contiguous().view({1, 1, hidden_size_});
    v.exit_gate = row[{kAll, {2 * hidden_size_, 3 * hidden_size_}}].contiguous().view({1, 1, hidden_size_});
    if (input_mixing_) {
      v.input_mix = row[{kAll, {3 * hidden_size_, 4 * hidden_size_}}].contiguous().view({1, 1, hidden_size_});
    }
    return v;
  }

  Tensor entry(Tensor loop_input, Tensor input_h, const Dory2SeamVectors& v) {
    auto out = entry_norm_(loop_input) * v.entry_scale + v.entry_shift;
    if (input_mixing_) { out = out + input_h * v.input_mix; }
    return out;
  }

  static Tensor exit(Tensor state, Tensor new_state, const Dory2SeamVectors& v) {
    return state + (new_state - state) * v.exit_gate;
  }
};

class Dory2StateUpdate final : public nn::Module {
  nn::Linear proj_;
  nn::Param base_alpha_raw_;
  nn::Sigmoid sigmoid_;
  int32_t hidden_size_ = 0;
  Tensor cached_alpha_;  // [1, 1, hidden_size] = softplus(base_alpha_raw)

 public:
  Dory2StateUpdate() = default;

  Dory2StateUpdate(const std::string& name, const Dory2Config& cfg) : nn::Module(name), hidden_size_(cfg.hidden_size) {
    proj_ = reg<nn::Linear>("proj", cfg.hidden_size, cfg.hidden_size, /*bias=*/true, cfg.linear_impl_type);
    base_alpha_raw_ = reg<nn::Param>("base_alpha_raw", getModuleName() + ".base_alpha_raw", Tensor::shape_t{cfg.hidden_size});
    sigmoid_ = reg<nn::Sigmoid>("sigmoid");
  }

  void invalidateCache() { cached_alpha_ = Tensor::nil(); }

  Tensor update(Tensor state, Tensor x_out, Tensor loop_input) {
    if (cached_alpha_.isNil()) { cached_alpha_ = computeSoftplus1D(base_alpha_raw_(), hidden_size_); }
    auto beta = sigmoid_(proj_(loop_input)) * cached_alpha_;
    return state + (x_out - state) * beta;
  }
};

// ---------------------------------------------------------------------------
// Single Pre-Norm Residual Sublayer (GDP | FullAttention | MLP)
// ---------------------------------------------------------------------------

class Dory2DecoderLayer final : public nn::Module {
  std::string layer_type_;
  bool has_conditioning_ = false;
  nn::RMSNorm norm_;
  Dory2LoopConditioning loop_conditioning_;
  Dory2MLP mlp_;
  Dory2FullAttention full_attn_;
  Dory2GDPLayer gdp_;

 public:
  Dory2DecoderLayer() = default;

  Dory2DecoderLayer(const std::string& name, const Dory2Config& cfg, int32_t layer_idx)
      : nn::Module(name),
        layer_type_(cfg.layer_types.at(static_cast<size_t>(layer_idx))),
        has_conditioning_(cfg.isConditionedLayer(layer_idx)) {
    norm_ = reg<nn::RMSNorm>("norm", cfg.rms_norm_eps, /*add_unit_offset=*/false);
    if (has_conditioning_) { loop_conditioning_ = reg<Dory2LoopConditioning>("loop_conditioning", cfg); }
    if (layer_type_ == "mlp") {
      mlp_ = reg<Dory2MLP>("mixer", cfg);
    } else if (layer_type_ == "full_attention") {
      full_attn_ = reg<Dory2FullAttention>("mixer", cfg);
    } else if (layer_type_ == "linear_attention") {
      const int32_t state_slots = cfg.isRecurrentLayer(layer_idx) ? cfg.n_recurrent_loops : 1;
      gdp_ = reg<Dory2GDPLayer>("mixer", cfg, state_slots);
    } else {
      throw std::invalid_argument("Unsupported Dory2 layer_type: " + layer_type_);
    }
  }

  [[nodiscard]] const std::string& layerType() const { return layer_type_; }
  [[nodiscard]] bool hasConditioning() const { return has_conditioning_; }
  Dory2LoopConditioning& loopConditioning() { return loop_conditioning_; }

  void resetGDPStates(int32_t batch_size = 1) {
    if (layer_type_ == "linear_attention") { gdp_.resetStates(batch_size); }
  }

  Tensor forwardLayer(Tensor x, const Dory2SublayerVectors* cond, nn::StaticCache* kv_cache, int32_t kv_slot,
                      int32_t gdp_slot) {
    auto residual = x;
    auto h = norm_(x);
    if (cond != nullptr) { h = loop_conditioning_.modulate(h, *cond); }
    if (layer_type_ == "mlp") {
      h = mlp_(h)[0];
    } else if (layer_type_ == "full_attention") {
      h = full_attn_(h, AnyValue(kv_cache), AnyValue(kv_slot))[0];
    } else {
      h = gdp_(h, AnyValue(gdp_slot))[0];
    }
    if (cond != nullptr) { h = h * cond->gate; }
    return residual + h;
  }
};

// ---------------------------------------------------------------------------
// Dory2 Backbone ("model")
// ---------------------------------------------------------------------------

class Dory2Model final : public nn::Module {
  Dory2Config cfg_;
  nn::Embedding embed_tokens_;
  std::vector<Dory2DecoderLayer> layers_;
  nn::RMSNorm norm_f_;
  Dory2LoopConditioner loop_conditioner_;
  Dory2LoopSeam loop_seam_;
  Dory2StateUpdate state_update_;

  // kv_slot_base_[physical_layer]: first KV slot index (-1 for non-attention layers).
  std::vector<int32_t> kv_slot_base_;

  // Lazily precomputed conditioning tables for active_num_loops_.
  int32_t cached_num_loops_ = -1;
  std::vector<Dory2SeamVectors> seam_vecs_;                        // [loop = 0..K-1]
  std::vector<std::vector<Dory2SublayerVectors>> sublayer_vecs_;   // [physical_layer][step]

 public:
  Dory2Model() = default;

  Dory2Model(const std::string& name, const Dory2Config& cfg) : nn::Module(name), cfg_(cfg) {
    embed_tokens_ = reg<nn::Embedding>("embed_tokens", cfg.vocab_size, cfg.hidden_size);
    layers_.reserve(static_cast<size_t>(cfg.num_hidden_layers));
    kv_slot_base_.assign(static_cast<size_t>(cfg.num_hidden_layers), -1);

    int32_t next_kv_slot = 0;
    for (int32_t i = 0; i < cfg.num_hidden_layers; ++i) {
      layers_.push_back(reg<Dory2DecoderLayer>("layers." + std::to_string(i), cfg, i));
      if (cfg.layer_types[static_cast<size_t>(i)] == "full_attention") {
        kv_slot_base_[static_cast<size_t>(i)] = next_kv_slot;
        if (cfg.isRecurrentLayer(i) && cfg.recurrent_kv_cache_mode == "per_loop") {
          next_kv_slot += cfg.n_recurrent_loops;
        } else {
          next_kv_slot += 1;
        }
      }
    }

    norm_f_ = reg<nn::RMSNorm>("norm_f", cfg.rms_norm_eps, /*add_unit_offset=*/false);
    if (!cfg.use_precomputed_loop_tables) {
      loop_conditioner_ = reg<Dory2LoopConditioner>("loop_conditioner", cfg.loop_conditioning_hidden_size);
    }
    loop_seam_ = reg<Dory2LoopSeam>("loop_seam", cfg);
    state_update_ = reg<Dory2StateUpdate>("state_update", cfg);
  }

  void invalidateLoopTables() {
    cached_num_loops_ = -1;
    state_update_.invalidateCache();
  }

  void resetGDPStates(int32_t batch_size = 1) {
    for (auto& layer : layers_) { layer.resetGDPStates(batch_size); }
  }

  void prepareLoopTables(int32_t num_loops) {
    if (num_loops <= 0 || num_loops > cfg_.n_recurrent_loops) {
      throw std::invalid_argument("Dory2 active num_loops must be in [1, n_recurrent_loops]");
    }
    if (cached_num_loops_ == num_loops) { return; }

    seam_vecs_.clear();
    seam_vecs_.resize(static_cast<size_t>(num_loops));
    sublayer_vecs_.clear();
    sublayer_vecs_.resize(static_cast<size_t>(cfg_.num_hidden_layers));

    if (cfg_.use_precomputed_loop_tables) {
      if (num_loops > cfg_.loop_conditioning_max_loops) {
        throw std::invalid_argument("Dory2 precomputed loop tables only cover up to loop_conditioning_max_loops");
      }
      for (int32_t k = 0; k < num_loops; ++k) {
        const int32_t row = loopTableRowIndex(num_loops, k);
        seam_vecs_[static_cast<size_t>(k)] = loop_seam_.loadVectorsFromTable(row);
      }
      for (int32_t i = cfg_.n_input_layers; i < cfg_.num_hidden_layers; ++i) {
        auto& dst = sublayer_vecs_[static_cast<size_t>(i)];
        if (cfg_.isRecurrentLayer(i)) {
          dst.resize(static_cast<size_t>(num_loops));
          for (int32_t k = 0; k < num_loops; ++k) {
            dst[static_cast<size_t>(k)] = layers_[static_cast<size_t>(i)].loopConditioning().loadVectorsFromTable(
                loopTableRowIndex(num_loops, k));
          }
        } else {
          dst.resize(1);
          dst[0] = layers_[static_cast<size_t>(i)].loopConditioning().loadVectorsFromTable(
              loopTableRowIndex(num_loops, num_loops));
        }
      }
    } else {
      const float budget =
          static_cast<float>(std::min(num_loops, cfg_.loop_conditioning_max_loops)) / cfg_.loop_conditioning_max_loops;
      std::vector<Tensor> conds;
      conds.reserve(static_cast<size_t>(num_loops));
      for (int32_t k = 0; k < num_loops; ++k) {
        const float progress = static_cast<float>(k + 1) / static_cast<float>(num_loops);
        conds.push_back(loop_conditioner_.computeCondition(progress, budget));
        seam_vecs_[static_cast<size_t>(k)] = loop_seam_.computeVectorsFromCondition(conds.back(), k);
      }
      const Tensor& final_cond = conds.back();
      for (int32_t i = cfg_.n_input_layers; i < cfg_.num_hidden_layers; ++i) {
        auto& dst = sublayer_vecs_[static_cast<size_t>(i)];
        if (cfg_.isRecurrentLayer(i)) {
          dst.resize(static_cast<size_t>(num_loops));
          for (int32_t k = 0; k < num_loops; ++k) {
            dst[static_cast<size_t>(k)] =
                layers_[static_cast<size_t>(i)].loopConditioning().computeVectorsFromCondition(conds[static_cast<size_t>(k)]);
          }
        } else {
          dst.resize(1);
          dst[0] = layers_[static_cast<size_t>(i)].loopConditioning().computeVectorsFromCondition(final_cond);
        }
      }
    }

    cached_num_loops_ = num_loops;
  }

  Tensor forwardHidden(Tensor input_ids, nn::StaticCache* kv_cache, int32_t num_loops) {
    prepareLoopTables(num_loops);

    auto x = embed_tokens_(input_ids);
    if (x.dtype() != kFloat32) { x = x.to(kFloat32); }

    // 1. Input block (0 .. n_input_layers - 1)
    for (int32_t i = 0; i < cfg_.n_input_layers; ++i) {
      x = layers_[static_cast<size_t>(i)].forwardLayer(x, nullptr, kv_cache, kv_slot_base_[static_cast<size_t>(i)], 0);
    }

    // Record base KV length for recurrent loop-shared attention layers before looping.
    std::vector<int32_t> shared_kv_slots;
    std::vector<int32_t> shared_kv_base_lens;
    if (cfg_.recurrent_kv_cache_mode == "last_loop") {
      for (int32_t i = cfg_.n_input_layers; i < cfg_.n_input_layers + cfg_.n_recurrent_layers; ++i) {
        if (cfg_.isLoopSharedKvLayer(i)) {
          const int32_t slot = kv_slot_base_[static_cast<size_t>(i)];
          shared_kv_slots.push_back(slot);
          shared_kv_base_lens.push_back(kv_cache->getCurrentSeqCnt(slot));
        }
      }
    }

    // 2. Recurrent block (n_input_layers .. n_input_layers + n_recurrent_layers - 1) x num_loops
    auto input_h = x;
    auto state = x;
    for (int32_t k = 0; k < num_loops; ++k) {
      // In last_loop mode, rewind the recurrent attention KV cursors before loops k > 0
      // so each loop overwrites the same token positions and the final loop persists.
      if (k > 0 && !shared_kv_slots.empty()) {
        for (size_t idx = 0; idx < shared_kv_slots.size(); ++idx) {
          kv_cache->setLayerSeqCnt(shared_kv_slots[idx], shared_kv_base_lens[idx]);
        }
      }

      const auto& seam = seam_vecs_[static_cast<size_t>(k)];
      auto loop_input = state + input_h;
      auto cur = (k > 0) ? loop_seam_.entry(loop_input, input_h, seam) : loop_input;

      for (int32_t i = cfg_.n_input_layers; i < cfg_.n_input_layers + cfg_.n_recurrent_layers; ++i) {
        const int32_t base_slot = kv_slot_base_[static_cast<size_t>(i)];
        const int32_t kv_slot =
            (base_slot >= 0 && cfg_.recurrent_kv_cache_mode == "per_loop") ? (base_slot + k) : base_slot;
        const auto& cond = sublayer_vecs_[static_cast<size_t>(i)][static_cast<size_t>(k)];
        cur = layers_[static_cast<size_t>(i)].forwardLayer(cur, &cond, kv_cache, kv_slot, k);
      }

      auto new_state = state_update_.update(state, cur, loop_input);
      state = Dory2LoopSeam::exit(state, new_state, seam);
    }

    // 3. Output block (n_input_layers + n_recurrent_layers .. num_hidden_layers - 1)
    auto out = state;
    for (int32_t i = cfg_.n_input_layers + cfg_.n_recurrent_layers; i < cfg_.num_hidden_layers; ++i) {
      const auto& cond = sublayer_vecs_[static_cast<size_t>(i)][0];
      out = layers_[static_cast<size_t>(i)].forwardLayer(out, &cond, kv_cache, kv_slot_base_[static_cast<size_t>(i)], 0);
    }

    return norm_f_(out);
  }
};

// ---------------------------------------------------------------------------
// Dory2ForCausalLM
// ---------------------------------------------------------------------------

class Dory2ForCausalLM : public ARGeneration, public nn::Module {
 public:
  explicit Dory2ForCausalLM(const Dory2Config& cfg) : cfg_(cfg), active_num_loops_(cfg.n_recurrent_loops) {
    cfg_.validate();
    kv_cache_ = nn::StaticCache(cfg_.max_cache_length, std::max(cfg_.numKvCacheSlots(), 1), cfg_.num_attention_heads,
                                cfg_.num_key_value_heads, cfg_.head_dim, kFloat32, kFloat32, kCPU, false);
    eos_token_id_ = cfg_.eos_token_id;
    for (auto id : cfg_.eos_token_ids) { additional_eos_token_ids_.insert(id); }
    max_length_ = cfg_.max_cache_length;

    model_ = reg<Dory2Model>("model", cfg_);
    lm_head_ = reg<nn::Linear>("lm_head", cfg_.hidden_size, cfg_.vocab_size, false, cfg_.linear_impl_type);
  }

  void setNumLoops(int32_t num_loops) {
    if (num_loops <= 0 || num_loops > cfg_.n_recurrent_loops) {
      throw std::invalid_argument("Dory2 setNumLoops must be within [1, config.n_recurrent_loops]");
    }
    active_num_loops_ = num_loops;
  }

  [[nodiscard]] int32_t numLoops() const { return active_num_loops_; }
  [[nodiscard]] const Dory2Config& config() const { return cfg_; }
  nn::StaticCache& kvCache() { return kv_cache_; }

  void resetState(int32_t batch_size = 1) {
    kv_cache_.clearCache();
    model_.resetGDPStates(batch_size);
  }

  void invalidateLoopTables() { model_.invalidateLoopTables(); }

  Tensor forwardLogits(Tensor sequence, int32_t num_loops = -1) {
    const auto shape = sequence.shape();
    if (shape.size() != 2 || shape[0] != 1 || shape[1] <= 0 || sequence.dtype() != kInt64 || sequence.device() != kCPU) {
      throw std::invalid_argument("Dory2 CPU expects a non-empty rank-2 int64 CPU sequence with batch size 1");
    }
    const int32_t loops = num_loops > 0 ? num_loops : active_num_loops_;
    auto hidden = model_.forwardHidden(sequence, &kv_cache_, loops);
    const int32_t seq_len = shape[1];
    if (seq_len > 1) { hidden = hidden[{kAll, {seq_len - 1}, kAll}].contiguous(); }
    return lm_head_(hidden);
  }

  ARGenerationOutputPast forward(const ARGenerationOutputPast& input, const ARGenerationArgs& args) override {
    auto sequence = input.at("sequence");
    int32_t loops = active_num_loops_;
    if (args.count("num_loops")) { loops = args.at("num_loops").get<int32_t>(); }
    auto logits = forwardLogits(sequence, loops);
    return {{"sequence", logits}};
  }

 private:
  Dory2Config cfg_;
  int32_t active_num_loops_ = 4;
  nn::StaticCache kv_cache_;
  Dory2Model model_;
  nn::Linear lm_head_;
};

}  // namespace mllm::models::dory2
