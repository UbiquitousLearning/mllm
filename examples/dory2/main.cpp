// Copyright (c) MLLM Team.
// Licensed under the MIT License.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mllm/mllm.hpp"
#include "mllm/models/dory2/modeling_dory2.hpp"
#include "mllm/utils/Argparse.hpp"

using mllm::Argparse;
using mllm::Tensor;

namespace {

std::vector<int64_t> parseCommaSeparatedIds(const std::string& raw) {
  std::vector<int64_t> ids;
  std::stringstream ss(raw);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) { ids.push_back(std::stoll(item)); }
  }
  return ids;
}

int64_t argmaxLogits(Tensor logits) {
  auto flat = logits.dtype() == mllm::kFloat32 ? logits.contiguous() : logits.to(mllm::kFloat32).contiguous();
  const auto* p = flat.ptr<float>();
  const size_t n = flat.numel();
  size_t best = 0;
  float best_val = p[0];
  for (size_t i = 1; i < n; ++i) {
    if (p[i] > best_val) {
      best_val = p[i];
      best = i;
    }
  }
  return static_cast<int64_t>(best);
}

}  // namespace

MLLM_MAIN({
  auto& help = Argparse::add<bool>("-h|--help").help("Show help message");
  auto& model_path = Argparse::add<std::string>("-m|--model_path").help("Path to Dory2 .mllm model file").required(true);
  auto& model_version = Argparse::add<std::string>("-mv|--model_version").def("v2").help("Model file version (v2)");
  auto& config_path = Argparse::add<std::string>("-c|--config_path").help("Path to Dory2 config JSON").required(true);
  auto& input_ids_str = Argparse::add<std::string>("--input_ids").def("1").help("Comma-separated prompt token IDs");
  auto& num_loops = Argparse::add<int32_t>("--num_loops").def(-1).help("Override active loop count (1..n_recurrent_loops)");
  auto& kv_mode = Argparse::add<std::string>("--kv_cache_mode").def("").help("Override KV cache mode (per_loop|last_loop)");
  auto& max_new_tokens = Argparse::add<int32_t>("--max_new_tokens").def(16).help("Number of greedy decode tokens");
  auto& dump_logits_path = Argparse::add<std::string>("--dump_logits").def("").help("Optional path to dump prefill FP32 logits");

  Argparse::parse(argc, argv);
  if (help.isSet()) {
    Argparse::printHelp();
    return 0;
  }

  mllm::models::dory2::Dory2Config cfg(config_path.get());
  if (!kv_mode.get().empty()) {
    cfg.recurrent_kv_cache_mode = kv_mode.get();
    cfg.validate();
  }
  if (num_loops.get() > 0) {
    if (num_loops.get() > cfg.n_recurrent_loops) { cfg.n_recurrent_loops = num_loops.get(); }
  }

  auto model = mllm::models::dory2::Dory2ForCausalLM(cfg);
  auto mv = model_version.get() == "v1" ? mllm::ModelFileVersion::kV1 : mllm::ModelFileVersion::kV2;
  auto param = mllm::load(model_path.get(), mv);
  model.load(param);
  if (num_loops.get() > 0) { model.setNumLoops(num_loops.get()); }

  auto prompt_ids = parseCommaSeparatedIds(input_ids_str.get());
  if (prompt_ids.empty()) { throw std::invalid_argument("--input_ids must contain at least one token ID"); }

  auto prompt = Tensor::empty({1, static_cast<int32_t>(prompt_ids.size())}, mllm::kInt64, mllm::kCPU).alloc();
  for (size_t i = 0; i < prompt_ids.size(); ++i) { prompt.ptr<int64_t>()[i] = prompt_ids[i]; }

  const auto t0 = std::chrono::steady_clock::now();
  auto logits = model.forwardLogits(prompt);
  const auto t1 = std::chrono::steady_clock::now();

  if (!dump_logits_path.get().empty()) {
    auto f32 = logits.dtype() == mllm::kFloat32 ? logits.contiguous() : logits.to(mllm::kFloat32).contiguous();
    std::ofstream ofs(dump_logits_path.get(), std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(f32.ptr<float>()), static_cast<std::streamsize>(f32.numel() * sizeof(float)));
  }

  std::vector<int64_t> generated;
  int64_t next_id = argmaxLogits(logits);
  generated.push_back(next_id);

  const auto td0 = std::chrono::steady_clock::now();
  for (int32_t step = 1; step < max_new_tokens.get(); ++step) {
    bool is_eos = false;
    for (auto eos : cfg.eos_token_ids) {
      if (next_id == eos) { is_eos = true; }
    }
    if (is_eos) { break; }
    auto tok = Tensor::empty({1, 1}, mllm::kInt64, mllm::kCPU).alloc();
    tok.ptr<int64_t>()[0] = next_id;
    logits = model.forwardLogits(tok);
    next_id = argmaxLogits(logits);
    generated.push_back(next_id);
  }
  const auto td1 = std::chrono::steady_clock::now();

  const double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
  const int32_t decode_steps = std::max<int32_t>(static_cast<int32_t>(generated.size()) - 1, 0);
  const double prefill_tps = static_cast<double>(prompt_ids.size()) * 1000.0 / std::max(prefill_ms, 1e-6);
  const double decode_tps = decode_steps > 0 ? static_cast<double>(decode_steps) * 1000.0 / std::max(decode_ms, 1e-6) : 0.0;

  std::cout << "DORY2_RUN_OK loops=" << model.numLoops() << " kv_mode=" << cfg.recurrent_kv_cache_mode
            << " prompt_tokens=" << prompt_ids.size() << " generated_tokens=" << generated.size()
            << " prefill_ms=" << prefill_ms << " prefill_tps=" << prefill_tps << " decode_ms=" << decode_ms
            << " decode_tps=" << decode_tps << "\n";
  std::cout << "GENERATED_IDS=";
  for (size_t i = 0; i < generated.size(); ++i) {
    if (i > 0) { std::cout << ","; }
    std::cout << generated[i];
  }
  std::cout << "\n";
})
