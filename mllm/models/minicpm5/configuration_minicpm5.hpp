// Copyright (c) MLLM Team.
// Licensed under the MIT License.

#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "mllm/core/ParameterFile.hpp"
#include "mllm/core/aops/LinearOp.hpp"
#include "mllm/engine/ConfigFile.hpp"

namespace mllm::models::minicpm5 {

struct MiniCPM5Config : protected ConfigFile {
  MiniCPM5Config() = default;

  explicit MiniCPM5Config(const std::string& file_path) : ConfigFile(file_path) {
    const auto& config = data();
    use_tiled_fa2_prefill = config.value("use_tiled_fa2_prefill", false);
    if (!config.contains("head_dim") || !config.contains("eos_token_id")) {
      throw std::invalid_argument("MiniCPM5 config must explicitly define head_dim and eos_token_id");
    }
    if (config.contains("rope_scaling") && !config["rope_scaling"].is_null()) {
      throw std::invalid_argument("MiniCPM5 CPU currently supports the official unscaled RoPE contract only");
    }
    vocab_size = config.value("vocab_size", vocab_size);
    hidden_size = config.value("hidden_size", hidden_size);
    intermediate_size = config.value("intermediate_size", intermediate_size);
    num_hidden_layers = config.value("num_hidden_layers", num_hidden_layers);
    num_attention_heads = config.value("num_attention_heads", num_attention_heads);
    num_key_value_heads = config.value("num_key_value_heads", num_key_value_heads);
    head_dim = config.value("head_dim", head_dim);
    hidden_act = config.value("hidden_act", hidden_act);
    max_position_embeddings = config.value("max_position_embeddings", max_position_embeddings);
    rms_norm_eps = config.value("rms_norm_eps", rms_norm_eps);
    rope_theta = config.value("rope_theta", rope_theta);
    attention_bias = config.value("attention_bias", attention_bias);
    tie_word_embeddings = config.value("tie_word_embeddings", tie_word_embeddings);
    bos_token_id = config.value("bos_token_id", bos_token_id);
    pad_token_id = config.value("pad_token_id", pad_token_id);
    max_cache_length = config.value("max_cache_length", max_cache_length);

    is_moe = config.value("model_type", std::string{}) == "minicpm5_moe";
    if (is_moe) {
      num_experts = config.at("n_routed_experts");
      num_shared_experts = config.at("n_shared_experts");
      experts_per_token = config.at("num_experts_per_tok");
      expert_size = config.at("moe_intermediate_size");
      dense_layers = config.at("first_k_dense_replace");
      routing_scale = config.at("routed_scaling_factor");
      if (!config.value("use_gated_attention", false) || !config.value("norm_topk_prob", true)
          || config.value("n_group", 1) != 1 || config.value("topk_group", 1) != 1) {
        throw std::invalid_argument("MiniCPM5 MoE requires gated attention and normalized single-group routing");
      }
    }

    if (config.contains("eos_token_id")) {
      if (config["eos_token_id"].is_array()) {
        eos_token_ids = config["eos_token_id"].get<std::vector<int64_t>>();
      } else {
        eos_token_ids = {config["eos_token_id"].get<int64_t>()};
      }
    }

    if (config.contains("linear_impl_type")) {
      const auto linear_impl_name = config["linear_impl_type"].get<std::string>();
      linear_impl_type = aops::str2LinearImplTypes(linear_impl_name);
      if (linear_impl_type == aops::LinearImplTypes::kDefault && linear_impl_name != "Default") {
        throw std::invalid_argument("MiniCPM5 contains an unsupported linear_impl_type: " + linear_impl_name);
      }
    }

    if (vocab_size <= 0 || hidden_size <= 0 || intermediate_size <= 0 || num_hidden_layers <= 0 || num_attention_heads <= 0
        || num_key_value_heads <= 0 || head_dim <= 0 || num_attention_heads % num_key_value_heads != 0) {
      throw std::invalid_argument("MiniCPM5 contains invalid transformer dimensions");
    }
    if (max_position_embeddings <= 0 || max_cache_length <= 0 || max_cache_length > max_position_embeddings) {
      throw std::invalid_argument("MiniCPM5 contains an invalid cache or position limit");
    }
    if (!std::isfinite(rms_norm_eps) || rms_norm_eps <= 0.0F || !std::isfinite(rope_theta) || rope_theta <= 0.0F) {
      throw std::invalid_argument("MiniCPM5 rms_norm_eps and rope_theta must be finite and positive");
    }
    if (eos_token_ids.empty()) { throw std::invalid_argument("MiniCPM5 must define at least one EOS token id"); }
    for (const auto token_id : eos_token_ids) {
      if (token_id < 0 || token_id >= vocab_size) { throw std::invalid_argument("MiniCPM5 contains an invalid EOS token id"); }
    }
  }

  bool use_tiled_fa2_prefill = false;
  bool is_moe = false;
  int32_t num_experts = 0;
  int32_t num_shared_experts = 0;
  int32_t experts_per_token = 0;
  int32_t expert_size = 0;
  int32_t dense_layers = 0;
  float routing_scale = 1.0F;
  int32_t vocab_size = 130560;
  int32_t hidden_size = 1536;
  int32_t intermediate_size = 4608;
  int32_t num_hidden_layers = 24;
  int32_t num_attention_heads = 16;
  int32_t num_key_value_heads = 2;
  int32_t head_dim = 128;
  std::string hidden_act = "silu";
  int32_t max_position_embeddings = 131072;
  float rms_norm_eps = 1.0e-6F;
  float rope_theta = 5000000.0F;
  bool attention_bias = false;
  bool tie_word_embeddings = false;
  int64_t bos_token_id = 0;
  int64_t pad_token_id = 1;
  std::vector<int64_t> eos_token_ids = {1, 130073};
  int32_t max_cache_length = 2048;
  aops::LinearImplTypes linear_impl_type = aops::LinearImplTypes::kDefault;
};

inline auto matchesOfficialMiniCPM5RuntimeContract(const MiniCPM5Config& config) -> bool {
  constexpr auto kKaiLinearImpl = aops::LinearImplTypes::kKaiLinear_f32_qai8dxp_qsi4c32p_mxk_nxk_qai8dxp1x8_qsi4c32p8x8_1x8x32;
  const bool dense_dimensions =
      (config.hidden_size == 1536 && config.intermediate_size == 4608 && config.num_hidden_layers == 24)
      || (config.hidden_size == 2048 && config.intermediate_size == 6144 && config.num_hidden_layers == 42);
  const bool dense =
      !config.is_moe && dense_dimensions && config.num_attention_heads == 16 && config.max_position_embeddings == 131072;
  const bool moe = config.is_moe && config.hidden_size == 2048 && config.intermediate_size == 8192
                   && config.num_hidden_layers == 28 && config.num_attention_heads == 32
                   && config.max_position_embeddings == 524288 && config.num_experts == 160 && config.num_shared_experts == 1
                   && config.experts_per_token == 16 && config.expert_size == 512 && config.dense_layers == 1
                   && config.routing_scale == 3.66F;
  return (dense || moe) && config.vocab_size == 130560 && config.num_key_value_heads == 2 && config.head_dim == 128
         && config.hidden_act == "silu" && config.rms_norm_eps == 1.0e-6F && config.rope_theta == 5000000.0F
         && !config.attention_bias && !config.tie_word_embeddings && config.bos_token_id == 0 && config.pad_token_id == 1
         && config.eos_token_ids == std::vector<int64_t>({1, 130073}) && config.max_cache_length == 2048
         && config.linear_impl_type == kKaiLinearImpl;
}

inline auto matchesOfficialMiniCPM5_1BRuntimeContract(const MiniCPM5Config& config) -> bool {
  return matchesOfficialMiniCPM5RuntimeContract(config) && config.hidden_size == 1536;
}

// KAI W4A32 tensors in v2 are flat byte arrays. Check the packed geometry
// before handing a checkpoint to kernels that use the configured dimensions.
inline void validateMiniCPM5MoEWeights(const MiniCPM5Config& c, const ParameterFile::ptr_t& file) {
  if (file->version() != ModelFileVersion::kV2) { throw std::invalid_argument("MiniCPM5 MoE requires a v2 model file"); }
  auto require = [&](const std::string& name, DataTypes dtype, const Tensor::shape_t& shape) {
    if (!file->has(name) || file->pull(name).dtype() != dtype || file->pull(name).shape() != shape) {
      throw std::invalid_argument("MiniCPM5 MoE missing or incompatible parameter: " + name);
    }
  };
  auto packed = [&](const std::string& name, int out, int in) {
    // All official widths are multiples of 32. Each row contains 18 bytes
    // per 32 weights plus a four-byte row sum and a four-byte bias.
    require(name + ".weight", kByte, {out * (18 * (in / 32) + 8)});
  };
  auto mlp = [&](const std::string& name, int width) {
    packed(name + ".gate_proj", width, c.hidden_size);
    packed(name + ".up_proj", width, c.hidden_size);
    packed(name + ".down_proj", c.hidden_size, width);
  };
  require("model.norm.weight", kFloat32, {c.hidden_size});
  packed("lm_head", c.vocab_size, c.hidden_size);
  for (int i = 0; i < c.num_hidden_layers; ++i) {
    const auto layer = "model.layers." + std::to_string(i);
    require(layer + ".input_layernorm.weight", kFloat32, {c.hidden_size});
    require(layer + ".post_attention_layernorm.weight", kFloat32, {c.hidden_size});
    const auto attn = layer + ".self_attn.";
    packed(attn + "q_proj", 2 * c.num_attention_heads * c.head_dim, c.hidden_size);
    packed(attn + "k_proj", c.num_key_value_heads * c.head_dim, c.hidden_size);
    packed(attn + "v_proj", c.num_key_value_heads * c.head_dim, c.hidden_size);
    packed(attn + "o_proj", c.hidden_size, c.num_attention_heads * c.head_dim);
    const auto ffn = layer + ".mlp";
    if (i < c.dense_layers) {
      mlp(ffn, c.intermediate_size);
      continue;
    }
    require(ffn + ".gate.weight", kFloat32, {c.num_experts, c.hidden_size});
    require(ffn + ".gate.e_score_correction_bias", kFloat32, {c.num_experts});
    mlp(ffn + ".shared_experts", c.expert_size * c.num_shared_experts);
    for (int e = 0; e < c.num_experts; ++e) { mlp(ffn + ".experts." + std::to_string(e), c.expert_size); }
  }
}

inline void validateModelConfigMatch(const MiniCPM5Config& config, const ParameterFile::ptr_t& parameter_file) {
  constexpr auto kEmbeddingWeight = "model.embed_tokens.weight";
  constexpr auto kLmHeadWeight = "lm_head.weight";
  if (!matchesOfficialMiniCPM5RuntimeContract(config)) {
    throw std::invalid_argument(
        "MiniCPM5 model/config mismatch: CPU runner supports the official 1B, 2B and 15B-A2.5B runtime contracts");
  }
  if (parameter_file == nullptr || !parameter_file->has(kEmbeddingWeight) || !parameter_file->has(kLmHeadWeight)) {
    throw std::invalid_argument("MiniCPM5 model/config mismatch: checkpoint requires model.embed_tokens.weight and "
                                "lm_head.weight");
  }

  if (parameter_file->has("model.layers.1.mlp.gate.weight") != config.is_moe) {
    throw std::invalid_argument("MiniCPM5 model/config mismatch: routed expert weights do not match the architecture");
  }
  if (config.is_moe) { validateMiniCPM5MoEWeights(config, parameter_file); }
  const auto embedding = parameter_file->pull(kEmbeddingWeight);
  if (embedding.dtype() != kFloat32) {
    throw std::invalid_argument("MiniCPM5 model/config mismatch: embedding tensor must remain float32");
  }
  const auto expected_numel = static_cast<size_t>(config.vocab_size) * static_cast<size_t>(config.hidden_size);
  if (parameter_file->version() == ModelFileVersion::kV1) {
    if (embedding.numel() != expected_numel) {
      throw std::invalid_argument("MiniCPM5 model/config mismatch: embedding element count does not match config");
    }
    return;
  }

  const auto shape = embedding.shape();
  if (shape.size() != 2 || shape[0] != config.vocab_size || shape[1] != config.hidden_size) {
    throw std::invalid_argument("MiniCPM5 model/config mismatch: embedding shape must match [vocab_size, hidden_size]");
  }
}

}  // namespace mllm::models::minicpm5
