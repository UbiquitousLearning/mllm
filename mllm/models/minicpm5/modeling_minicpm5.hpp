// Copyright (c) MLLM Team.
// Licensed under the MIT License.

#pragma once

#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

#include "mllm/mllm.hpp"
#include "mllm/models/ARGeneration.hpp"
#include "mllm/models/common/rope_tables.hpp"
#include "mllm/models/minicpm5/configuration_minicpm5.hpp"
#include "mllm/nn/Functional.hpp"
#include "mllm/nn/Module.hpp"
#include "mllm/nn/Nn.hpp"
#include "mllm/nn/llm_components/GroupedQueryAttention.hpp"
#include "mllm/nn/lmcache/KVHeadStaticCache.hpp"

namespace mllm::models::minicpm5 {

// Rotation itself remains the registered nn::RoPE operation; only the
// immutable analytical tables are materialized here.
using common::makeRoPEInvFreq;
using common::makeRotaryPosEmbedding;

class MiniCPM5MLP final : public nn::Module {
 public:
  MiniCPM5MLP() = default;
  MiniCPM5MLP(const std::string& name, const MiniCPM5Config& config) : MiniCPM5MLP(name, config, config.intermediate_size) {}
  MiniCPM5MLP(const std::string& name, const MiniCPM5Config& config, int32_t width) : nn::Module(name) {
    gate_proj_ = reg<nn::Linear>("gate_proj", config.hidden_size, width, false, config.linear_impl_type);
    up_proj_ = reg<nn::Linear>("up_proj", config.hidden_size, width, false, config.linear_impl_type);
    down_proj_ = reg<nn::Linear>("down_proj", width, config.hidden_size, false, config.linear_impl_type);
    activation_ = reg<nn::SiLU>("act");
  }

  std::vector<Tensor> forward(const std::vector<Tensor>& inputs, const std::vector<AnyValue>& args) override {
    auto gate = activation_(gate_proj_(inputs[0]));
    auto up = up_proj_(inputs[0]);
    return {down_proj_(gate * up)};
  }

 private:
  nn::Linear gate_proj_;
  nn::Linear up_proj_;
  nn::Linear down_proj_;
  nn::SiLU activation_;
};

// The checkpoint has one routing group. Bias changes expert selection only.
class MiniCPM5SparseMLP final : public nn::Module {
 public:
  MiniCPM5SparseMLP() = default;
  MiniCPM5SparseMLP(const std::string& name, const MiniCPM5Config& config)
      : nn::Module(name), top_k_(config.experts_per_token), scale_(config.routing_scale) {
    router_ = reg<nn::Param>("gate.weight", name + ".gate.weight");
    bias_ = reg<nn::Param>("gate.e_score_correction_bias", name + ".gate.e_score_correction_bias");
    shared_ = reg<MiniCPM5MLP>("shared_experts", config, config.expert_size * config.num_shared_experts);
    experts_ = reg<nn::ModuleList<MiniCPM5MLP>>("experts", config.num_experts, config, config.expert_size);
  }

  std::vector<Tensor> forward(const std::vector<Tensor>& inputs, const std::vector<AnyValue>& args) override {
    auto input = inputs[0];
    const int tokens = input.size(1), hidden = input.size(2);
    auto rows = input.view({tokens, hidden});
    auto scores = nn::functional::sigmoid(nn::functional::matmul(rows, router_(), false, true));
    auto choices = nn::functional::topk(scores + bias_().view({1, -1}), top_k_, -1, true, false)[1];

    // Group token rows by expert for prefill. Restore token/route order before
    // weighting so repeated expert selections across tokens stay independent.
    const int expert_count = scores.size(1);
    const int routes = tokens * top_k_;
    std::vector<std::vector<int32_t>> slots(expert_count);
    std::vector<int32_t> score_indices(routes), restore(routes);
    const auto* ids = choices.ptr<int32_t>();
    for (int slot = 0; slot < routes; ++slot) {
      slots[ids[slot]].push_back(slot);
      score_indices[slot] = (slot / top_k_) * expert_count + ids[slot];
    }
    auto selected = nn::functional::gather(scores.view({-1}), 0, Tensor::fromVector(score_indices, {routes}, kInt32))
                        .view({tokens, top_k_});
    auto weights = (selected / (selected.sum(-1, true) + 1.e-20F)) * scale_;
    std::vector<Tensor> outputs;
    int grouped_row = 0;
    for (int expert = 0; expert < expert_count; ++expert) {
      if (slots[expert].empty()) { continue; }
      std::vector<int32_t> token_ids;
      for (int slot : slots[expert]) {
        token_ids.push_back(slot / top_k_);
        restore[slot] = grouped_row++;
      }
      auto expert_input =
          tokens == 1
              ? rows
              : nn::functional::gather(rows, 0, Tensor::fromVector(token_ids, {static_cast<int>(token_ids.size())}, kInt32));
      outputs.push_back(experts_.list()[expert](expert_input)[0]);
    }
    auto grouped = nn::functional::concat(outputs, 0);
    auto ordered =
        nn::functional::gather(grouped, 0, Tensor::fromVector(restore, {routes}, kInt32)).view({tokens, top_k_, hidden});
    auto mixed = nn::functional::matmul(weights.view({tokens, 1, top_k_}), ordered).view(input.shape());
    return {shared_(input)[0] + mixed};
  }

 private:
  nn::Param router_, bias_;
  nn::ModuleList<MiniCPM5MLP> experts_;
  MiniCPM5MLP shared_;
  int32_t top_k_ = 0;
  float scale_ = 1.0F;
};

class MiniCPM5Attention final : public nn::Module {
 public:
  MiniCPM5Attention() = default;
  MiniCPM5Attention(const std::string& name, const MiniCPM5Config& config) : nn::Module(name) {
    use_tiled_fa2_prefill_ = config.use_tiled_fa2_prefill;
    hidden_size_ = config.hidden_size;
    head_dim_ = config.head_dim;
    query_heads_ = config.num_attention_heads;
    kv_heads_ = config.num_key_value_heads;
    gated_ = config.is_moe;
    q_proj_ = reg<nn::Linear>("q_proj", hidden_size_, (gated_ ? 2 : 1) * query_heads_ * head_dim_, config.attention_bias,
                              config.linear_impl_type);
    k_proj_ = reg<nn::Linear>("k_proj", hidden_size_, kv_heads_ * head_dim_, config.attention_bias, config.linear_impl_type);
    v_proj_ = reg<nn::Linear>("v_proj", hidden_size_, kv_heads_ * head_dim_, config.attention_bias, config.linear_impl_type);
    o_proj_ = reg<nn::Linear>("o_proj", query_heads_ * head_dim_, hidden_size_, config.attention_bias, config.linear_impl_type);
    q_rope_ = reg<nn::RoPE>("q_rope", config.rope_theta, config.max_position_embeddings, config.head_dim);
    k_rope_ = reg<nn::RoPE>("k_rope", config.rope_theta, config.max_position_embeddings, config.head_dim);
    gqa_decode_ = reg<nn::GroupedQueryAttention>("gqa_decode", aops::GroupedQueryAttentionImplementation::kDecodeNativeKV);
  }

  std::vector<Tensor> forward(const std::vector<Tensor>& inputs, const std::vector<AnyValue>& args) override {
    const auto& input = inputs[0];
    const int32_t batch = input.shape()[0];
    const int32_t sequence = input.shape()[1];
    auto* cache = args[0].get<nn::KVHeadStaticCache*>();

    auto query = q_proj_(input);
    auto gate = Tensor::nil();
    if (gated_) {
      // The original checkpoint interleaves a query and its gate within each head.
      auto [q, g] = nn::functional::split<2>(query.view({batch, sequence, query_heads_, 2 * head_dim_}), head_dim_, -1);
      query = q.contiguous();
      gate = nn::functional::sigmoid(g.contiguous().view({batch, sequence, query_heads_ * head_dim_}));
    }
    query = query.view({batch, sequence, query_heads_, head_dim_}).transpose(1, 2);
    auto key = k_proj_(input).view({batch, sequence, kv_heads_, head_dim_}).transpose(1, 2);
    auto value = v_proj_(input).view({batch, sequence, kv_heads_, head_dim_}).transpose(1, 2);
    query = q_rope_(query, inputs[1], inputs[2]);
    key = k_rope_(key, inputs[1], inputs[2]);

    auto [cached_key, cached_value] = cache->updateKVCache(logical_cache_slot_, key, value);
    constexpr auto layout = aops::FlashAttention2Layout::kBHSD;
    Tensor output;
    if (sequence == 1 && query.dtype() == kFloat32) {
      output = gqa_decode_(query, cached_key, cached_value);
    } else if (use_tiled_fa2_prefill_
               && nn::functional::supportsCpuFlashAttention2Prefill(query, cached_key, cached_value, layout)) {
      output = nn::functional::flashAttention2(query, cached_key, cached_value, layout);
    } else {
      output = nn::llm_components::groupedQueryAttention(query, cached_key, cached_value);
    }
    output = output.transpose(1, 2).view({batch, sequence, query_heads_ * head_dim_});
    if (gated_) { output = output * gate; }
    return {o_proj_(output)};
  }

  int32_t logical_cache_slot_ = 0;

 private:
  bool use_tiled_fa2_prefill_ = false;
  bool gated_ = false;
  nn::Linear q_proj_;
  nn::Linear k_proj_;
  nn::Linear v_proj_;
  nn::Linear o_proj_;
  nn::RoPE q_rope_;
  nn::RoPE k_rope_;
  nn::GroupedQueryAttention gqa_decode_;
  int32_t hidden_size_ = 0;
  int32_t head_dim_ = 0;
  int32_t query_heads_ = 0;
  int32_t kv_heads_ = 0;
};

class MiniCPM5Decoder final : public nn::Module {
 public:
  MiniCPM5Decoder() = default;
  MiniCPM5Decoder(const std::string& name, const MiniCPM5Config& config, int32_t layer_index = 0) : nn::Module(name) {
    self_attn_ = reg<MiniCPM5Attention>("self_attn", config);
    self_attn_.logical_cache_slot_ = layer_index;
    sparse_ = config.is_moe && layer_index >= config.dense_layers;
    if (sparse_) {
      sparse_mlp_ = reg<MiniCPM5SparseMLP>("mlp", config);
    } else {
      mlp_ = reg<MiniCPM5MLP>("mlp", config, config.intermediate_size);
    }
    input_layer_norm_ = reg<nn::RMSNorm>("input_layernorm", config.rms_norm_eps);
    post_attention_layer_norm_ = reg<nn::RMSNorm>("post_attention_layernorm", config.rms_norm_eps);
  }

  std::vector<Tensor> forward(const std::vector<Tensor>& inputs, const std::vector<AnyValue>& args) override {
    auto hidden = input_layer_norm_(inputs[0]);
    hidden = self_attn_(hidden, inputs[1], inputs[2], args[0])[0] + inputs[0];
    auto normalized = post_attention_layer_norm_(hidden);
    auto ffn = sparse_ ? sparse_mlp_(normalized)[0] : mlp_(normalized)[0];
    return {ffn + hidden};
  }

  MiniCPM5Attention self_attn_;

 private:
  bool sparse_ = false;
  MiniCPM5SparseMLP sparse_mlp_;
  MiniCPM5MLP mlp_;
  nn::RMSNorm input_layer_norm_;
  nn::RMSNorm post_attention_layer_norm_;
};

class MiniCPM5Text final : public nn::Module {
 public:
  MiniCPM5Text() = default;
  MiniCPM5Text(const std::string& name, const MiniCPM5Config& config) : nn::Module(name) {
    embedding_ = reg<nn::Embedding>("embed_tokens", config.vocab_size, config.hidden_size);
    layers_ = reg<nn::ModuleListWithIdx<MiniCPM5Decoder>>("layers", config.num_hidden_layers, config);
    norm_ = reg<nn::RMSNorm>("norm", config.rms_norm_eps);
  }

  std::vector<Tensor> forward(const std::vector<Tensor>& inputs, const std::vector<AnyValue>& args) override {
    auto hidden = embedding_(inputs[0]);
    for (auto& layer : layers_.list()) { hidden = layer(hidden, inputs[1], inputs[2], args[0])[0]; }
    return {norm_(hidden)};
  }

 private:
  nn::Embedding embedding_;
  nn::ModuleListWithIdx<MiniCPM5Decoder> layers_;
  nn::RMSNorm norm_;
};

class MiniCPM5ForCausalLM final : public ARGeneration, public nn::Module {
 public:
  explicit MiniCPM5ForCausalLM(const MiniCPM5Config& config)
      : config_(config),
        kv_cache_(config.max_cache_length, config.num_hidden_layers, config.num_key_value_heads, config.head_dim) {
    eos_token_id_ = config.eos_token_ids.front();
    for (size_t index = 1; index < config.eos_token_ids.size(); ++index) {
      additional_eos_token_ids_.insert(config.eos_token_ids[index]);
    }
    max_length_ = config.max_cache_length;
    model_ = reg<MiniCPM5Text>("model", config);
    lm_head_ = reg<nn::Linear>("lm_head", config.hidden_size, config.vocab_size, false, config.linear_impl_type);
    registerBuffer("inv_freq", makeRoPEInvFreq(config.head_dim, config.rope_theta));
  }

  ARGenerationOutputPast forward(const ARGenerationOutputPast& input, const ARGenerationArgs& args) override {
    const auto sequence = input.at("sequence");
    const auto shape = sequence.shape();
    if (shape.size() != 2 || shape[0] != 1 || shape[1] <= 0 || sequence.dtype() != kInt64 || sequence.device() != kCPU) {
      throw std::invalid_argument("MiniCPM5 CPU expects a non-empty rank-2 int64 CPU sequence with batch size 1");
    }

    const int32_t cached_tokens = kv_cache_.getCurrentSeqCnt(0);
    if (shape[1] > config_.max_cache_length || cached_tokens > config_.max_cache_length - shape[1]) {
      throw std::invalid_argument("MiniCPM5 sequence exceeds the configured KV-cache capacity");
    }
    for (int32_t index = 0; index < shape[1]; ++index) {
      const auto token_id = sequence.ptr<int64_t>()[index];
      if (token_id < 0 || token_id >= config_.vocab_size) {
        throw std::invalid_argument("MiniCPM5 sequence contains a token id outside the vocabulary");
      }
    }

    auto position_ids = Tensor::empty({1, shape[1]}, kInt64, kCPU).alloc();
    for (int32_t index = 0; index < shape[1]; ++index) { position_ids.ptr<int64_t>()[index] = cached_tokens + index; }
    auto [sine, cosine] = makeRotaryPosEmbedding(position_ids, getBuffer("inv_freq"));
    auto hidden = model_(sequence, sine, cosine, AnyValue(&kv_cache_))[0];
    hidden = hidden[{kAll, {hidden.shape()[1] - 1}, kAll}];

    return {
        {"sequence", lm_head_(hidden)},
        {"position_ids", position_ids},
    };
  }

  void resetState(int32_t batch_size = 1) {
    if (batch_size != 1) { throw std::invalid_argument("MiniCPM5 CPU currently supports batch size 1 only"); }
    kv_cache_.clearCache();
  }

  [[nodiscard]] nn::KVHeadStaticCache& kvCache() { return kv_cache_; }

 private:
  MiniCPM5Config config_;
  MiniCPM5Text model_;
  nn::Linear lm_head_;
  nn::KVHeadStaticCache kv_cache_;
};

}  // namespace mllm::models::minicpm5
