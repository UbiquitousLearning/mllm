// Copyright (c) MLLM Team.
// Licensed under the MIT License.
#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "mllm/core/aops/LinearOp.hpp"
#include "mllm/engine/ConfigFile.hpp"

namespace mllm::models::dory2 {

struct Dory2Config : protected ConfigFile {
  Dory2Config() { populateDefaultLayerTypes(); }

  explicit Dory2Config(const std::string& file_path) : ConfigFile(file_path) {
    const auto& root = data();
    vocab_size = root.value("vocab_size", vocab_size);
    hidden_size = root.value("hidden_size", hidden_size);
    num_hidden_layers = root.value("num_hidden_layers", num_hidden_layers);
    n_input_layers = root.value("n_input_layers", n_input_layers);
    n_recurrent_layers = root.value("n_recurrent_layers", n_recurrent_layers);
    n_output_layers = root.value("n_output_layers", n_output_layers);
    n_recurrent_loops = root.value("n_recurrent_loops", n_recurrent_loops);
    recurrent_kv_cache_mode = root.value("recurrent_kv_cache_mode", recurrent_kv_cache_mode);
    num_attention_heads = root.value("num_attention_heads", num_attention_heads);
    num_key_value_heads = root.value("num_key_value_heads", num_key_value_heads);
    head_dim = root.value("head_dim", head_dim);
    intermediate_size = root.value("intermediate_size", intermediate_size);
    hidden_act = root.value("hidden_act", hidden_act);
    linear_num_value_heads = root.value("linear_num_value_heads", linear_num_value_heads);
    linear_value_head_dim = root.value("linear_value_head_dim", linear_value_head_dim);
    linear_num_key_heads = root.value("linear_num_key_heads", linear_num_key_heads);
    linear_key_head_dim = root.value("linear_key_head_dim", linear_key_head_dim);
    linear_conv_kernel_dim = root.value("linear_conv_kernel_dim", linear_conv_kernel_dim);
    linear_num_householder = root.value("linear_num_householder", linear_num_householder);
    loop_conditioning_hidden_size = root.value("loop_conditioning_hidden_size", loop_conditioning_hidden_size);
    loop_conditioning_max_loops = root.value("loop_conditioning_max_loops", loop_conditioning_max_loops);
    loop_adapter_rank = root.value("loop_adapter_rank", loop_adapter_rank);
    loop_input_mixing = root.value("loop_input_mixing", loop_input_mixing);
    rms_norm_eps = root.value("rms_norm_eps", rms_norm_eps);
    max_position_embeddings = root.value("max_position_embeddings", max_position_embeddings);
    tie_word_embeddings = root.value("tie_word_embeddings", tie_word_embeddings);
    bos_token_id = root.value("bos_token_id", bos_token_id);
    pad_token_id = root.value("pad_token_id", pad_token_id);
    if (root.contains("eos_token_id")) {
      if (root["eos_token_id"].is_array() && !root["eos_token_id"].empty()) {
        eos_token_ids = root["eos_token_id"].get<std::vector<int64_t>>();
        eos_token_id = eos_token_ids.front();
      } else if (root["eos_token_id"].is_number_integer()) {
        eos_token_id = root["eos_token_id"].get<int64_t>();
        eos_token_ids = {eos_token_id};
      }
    }

    if (root.contains("layer_types")) {
      layer_types = root["layer_types"].get<std::vector<std::string>>();
    } else {
      populateDefaultLayerTypes();
    }

    max_cache_length = root.value("max_cache_length", max_cache_length);
    use_tiled_fa2_prefill = root.value("use_tiled_fa2_prefill", use_tiled_fa2_prefill);
    use_precomputed_loop_tables = root.value("use_precomputed_loop_tables", use_precomputed_loop_tables);
    if (root.contains("linear_impl_type")) {
      const auto impl_name = root["linear_impl_type"].get<std::string>();
      linear_impl_type = aops::str2LinearImplTypes(impl_name);
      if (linear_impl_type == aops::LinearImplTypes::kDefault && impl_name != "Default") {
        throw std::invalid_argument("Dory2 contains an unsupported linear_impl_type: " + impl_name);
      }
    }

    validate();
  }

  void validate() const {
    if (vocab_size <= 0 || hidden_size <= 0 || num_hidden_layers <= 0 || intermediate_size <= 0 || head_dim <= 0
        || num_attention_heads <= 0 || num_key_value_heads <= 0 || num_attention_heads % num_key_value_heads != 0) {
      throw std::invalid_argument("Dory2 contains invalid transformer dimensions");
    }
    if (n_input_layers < 0 || n_recurrent_layers <= 0 || n_output_layers < 0
        || n_input_layers + n_recurrent_layers + n_output_layers != num_hidden_layers) {
      throw std::invalid_argument("Dory2 layer partitions must sum to num_hidden_layers with n_recurrent_layers > 0");
    }
    if (n_recurrent_loops <= 0 || loop_conditioning_max_loops <= 0) {
      throw std::invalid_argument("Dory2 loop counts must be positive");
    }
    if (recurrent_kv_cache_mode != "per_loop" && recurrent_kv_cache_mode != "last_loop") {
      throw std::invalid_argument("Dory2 recurrent_kv_cache_mode must be per_loop or last_loop");
    }
    if (layer_types.size() != static_cast<size_t>(num_hidden_layers)) {
      throw std::invalid_argument("Dory2 layer_types size must equal num_hidden_layers");
    }
    for (const auto& lt : layer_types) {
      if (lt != "linear_attention" && lt != "full_attention" && lt != "mlp") {
        throw std::invalid_argument("Dory2 layer_types contains unsupported type: " + lt);
      }
    }
    if (hidden_act != "relu2") { throw std::invalid_argument("Dory2 requires hidden_act=relu2"); }
    if (linear_num_value_heads <= 0 || linear_num_key_heads <= 0 || linear_num_value_heads % linear_num_key_heads != 0
        || linear_key_head_dim <= 0 || linear_value_head_dim <= 0 || linear_conv_kernel_dim < 2 || linear_num_householder <= 0) {
      throw std::invalid_argument("Dory2 contains invalid Gated DeltaProduct dimensions");
    }
    if (loop_conditioning_hidden_size <= 0 || loop_conditioning_hidden_size % 2 != 0 || loop_adapter_rank < 0) {
      throw std::invalid_argument("Dory2 loop_conditioning_hidden_size must be positive even and loop_adapter_rank >= 0");
    }
    if (!std::isfinite(rms_norm_eps) || rms_norm_eps <= 0.0F || max_cache_length <= 0) {
      throw std::invalid_argument("Dory2 rms_norm_eps and max_cache_length must be positive");
    }
  }

  [[nodiscard]] bool isRecurrentLayer(int32_t layer_idx) const {
    return layer_idx >= n_input_layers && layer_idx < n_input_layers + n_recurrent_layers;
  }

  [[nodiscard]] bool isConditionedLayer(int32_t layer_idx) const { return layer_idx >= n_input_layers; }

  [[nodiscard]] bool isLoopSharedKvLayer(int32_t layer_idx) const {
    return recurrent_kv_cache_mode == "last_loop" && isRecurrentLayer(layer_idx)
           && layer_types.at(static_cast<size_t>(layer_idx)) == "full_attention";
  }

  [[nodiscard]] int32_t numKvCacheSlots() const {
    int32_t slots = 0;
    for (int32_t i = 0; i < num_hidden_layers; ++i) {
      if (layer_types[static_cast<size_t>(i)] != "full_attention") { continue; }
      if (isRecurrentLayer(i) && recurrent_kv_cache_mode == "per_loop") {
        slots += n_recurrent_loops;
      } else {
        slots += 1;
      }
    }
    return slots;
  }

  void populateDefaultLayerTypes() {
    static constexpr const char* kDefaultPattern = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-";
    layer_types.clear();
    for (const char* p = kDefaultPattern; *p != '\0'; ++p) {
      if (*p == 'M') {
        layer_types.emplace_back("linear_attention");
      } else if (*p == '*') {
        layer_types.emplace_back("full_attention");
      } else {
        layer_types.emplace_back("mlp");
      }
    }
  }

  int32_t vocab_size = 131072;
  int32_t hidden_size = 3072;
  int32_t num_hidden_layers = 52;
  int32_t n_input_layers = 14;
  int32_t n_recurrent_layers = 24;
  int32_t n_output_layers = 14;
  int32_t n_recurrent_loops = 4;
  std::string recurrent_kv_cache_mode = "per_loop";

  int32_t num_attention_heads = 24;
  int32_t num_key_value_heads = 8;
  int32_t head_dim = 128;
  int32_t intermediate_size = 12288;
  std::string hidden_act = "relu2";

  int32_t linear_num_value_heads = 96;
  int32_t linear_value_head_dim = 32;
  int32_t linear_num_key_heads = 8;
  int32_t linear_key_head_dim = 64;
  int32_t linear_conv_kernel_dim = 4;
  int32_t linear_num_householder = 3;

  int32_t loop_conditioning_hidden_size = 256;
  int32_t loop_conditioning_max_loops = 4;
  int32_t loop_adapter_rank = 256;
  bool loop_input_mixing = true;

  float rms_norm_eps = 1e-5F;
  int32_t max_position_embeddings = 262144;
  bool tie_word_embeddings = false;
  int64_t bos_token_id = 1;
  int64_t eos_token_id = 11;
  int64_t pad_token_id = 11;
  std::vector<int64_t> eos_token_ids = {2, 11};
  std::vector<std::string> layer_types;

  int32_t max_cache_length = 4096;
  bool use_tiled_fa2_prefill = true;
  bool use_precomputed_loop_tables = false;
  aops::LinearImplTypes linear_impl_type = aops::LinearImplTypes::kDefault;
};

}  // namespace mllm::models::dory2
