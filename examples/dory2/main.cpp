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

#include "mllm/engine/Context.hpp"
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

double readProcStatusMiB(const std::string& key) {
  std::ifstream ifs("/proc/self/status");
  if (!ifs.is_open()) { return -1.0; }
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.rfind(key, 0) == 0) {
      std::istringstream iss(line.substr(key.size()));
      double kb = 0.0;
      if (iss >> kb) { return kb / 1024.0; }
    }
  }
  return -1.0;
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
  auto& max_cache_len = Argparse::add<int32_t>("--max_cache_length").def(-1).help("Override max_cache_length when > 0");
  auto& threads = Argparse::add<int32_t>("--threads").def(-1).help("Override CPU op thread count when > 0");
  auto& warmup = Argparse::add<int32_t>("--warmup").def(0).help("Number of untimed warmup runs");
  auto& repeat = Argparse::add<int32_t>("--repeat").def(1).help("Number of timed runs");
  auto& max_new_tokens = Argparse::add<int32_t>("--max_new_tokens").def(16).help("Number of greedy decode tokens");
  auto& dump_logits_path = Argparse::add<std::string>("--dump_logits").def("").help("Optional path to dump prefill FP32 logits");

  Argparse::parse(argc, argv);
  if (help.isSet()) {
    Argparse::printHelp();
    return 0;
  }

  if (threads.get() > 0) { mllm::Context::instance().setCpuOpThreads(threads.get()); }

  mllm::models::dory2::Dory2Config cfg(config_path.get());
  if (!kv_mode.get().empty()) {
    cfg.recurrent_kv_cache_mode = kv_mode.get();
  }
  if (max_cache_len.get() > 0) {
    cfg.max_cache_length = max_cache_len.get();
  }
  if (num_loops.get() > 0 && num_loops.get() > cfg.n_recurrent_loops) {
    cfg.n_recurrent_loops = num_loops.get();
  }
  cfg.validate();

  const auto t_load0 = std::chrono::steady_clock::now();
  auto model = mllm::models::dory2::Dory2ForCausalLM(cfg);
  auto mv = model_version.get() == "v1" ? mllm::ModelFileVersion::kV1 : mllm::ModelFileVersion::kV2;
  auto param = mllm::load(model_path.get(), mv);
  model.load(param);
  if (num_loops.get() > 0) { model.setNumLoops(num_loops.get()); }
  const auto t_load1 = std::chrono::steady_clock::now();
  const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

  auto prompt_ids = parseCommaSeparatedIds(input_ids_str.get());
  if (prompt_ids.empty()) { throw std::invalid_argument("--input_ids must contain at least one token ID"); }

  auto prompt = Tensor::empty({1, static_cast<int32_t>(prompt_ids.size())}, mllm::kInt64, mllm::kCPU).alloc();
  for (size_t i = 0; i < prompt_ids.size(); ++i) { prompt.ptr<int64_t>()[i] = prompt_ids[i]; }

  auto run_once = [&](bool dump_logits, std::vector<int64_t>& generated_out, double& prefill_ms_out, double& decode_ms_out) {
    model.resetState(1);
    const auto t0 = std::chrono::steady_clock::now();
    auto logits = model.forwardLogits(prompt);
    const auto t1 = std::chrono::steady_clock::now();

    if (dump_logits && !dump_logits_path.get().empty()) {
      auto f32 = logits.dtype() == mllm::kFloat32 ? logits.contiguous() : logits.to(mllm::kFloat32).contiguous();
      std::ofstream ofs(dump_logits_path.get(), std::ios::binary);
      ofs.write(reinterpret_cast<const char*>(f32.ptr<float>()), static_cast<std::streamsize>(f32.numel() * sizeof(float)));
    }

    generated_out.clear();
    int64_t next_id = argmaxLogits(logits);
    generated_out.push_back(next_id);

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
      generated_out.push_back(next_id);
    }
    const auto td1 = std::chrono::steady_clock::now();

    prefill_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
    decode_ms_out = std::chrono::duration<double, std::milli>(td1 - td0).count();
  };

  std::vector<int64_t> generated;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;

  for (int32_t w = 0; w < warmup.get(); ++w) {
    run_once(false, generated, prefill_ms, decode_ms);
  }

  const int32_t n_rep = std::max<int32_t>(repeat.get(), 1);
  std::vector<double> prefill_list;
  std::vector<double> decode_list;
  prefill_list.reserve(static_cast<size_t>(n_rep));
  decode_list.reserve(static_cast<size_t>(n_rep));

  for (int32_t r = 0; r < n_rep; ++r) {
    run_once(r == 0, generated, prefill_ms, decode_ms);
    prefill_list.push_back(prefill_ms);
    decode_list.push_back(decode_ms);
    if (n_rep > 1) {
      const int32_t steps = std::max<int32_t>(static_cast<int32_t>(generated.size()) - 1, 0);
      const double ptps = static_cast<double>(prompt_ids.size()) * 1000.0 / std::max(prefill_ms, 1e-6);
      const double dtps = steps > 0 ? static_cast<double>(steps) * 1000.0 / std::max(decode_ms, 1e-6) : 0.0;
      std::cout << "DORY2_TRIAL idx=" << r << " prefill_ms=" << prefill_ms << " prefill_tps=" << ptps
                << " decode_ms=" << decode_ms << " decode_tps=" << dtps << "\n";
    }
  }

  auto median_of = [](std::vector<double> vals) {
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    return (n % 2 == 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
  };
  const double med_prefill_ms = median_of(prefill_list);
  const double med_decode_ms = median_of(decode_list);
  const int32_t decode_steps = std::max<int32_t>(static_cast<int32_t>(generated.size()) - 1, 0);
  const double prefill_tps = static_cast<double>(prompt_ids.size()) * 1000.0 / std::max(med_prefill_ms, 1e-6);
  const double decode_tps = decode_steps > 0 ? static_cast<double>(decode_steps) * 1000.0 / std::max(med_decode_ms, 1e-6) : 0.0;
  const double peak_rss_mib = readProcStatusMiB("VmHWM:");
  const double cur_rss_mib = readProcStatusMiB("VmRSS:");

  std::cout << "DORY2_RUN_OK loops=" << model.numLoops() << " kv_mode=" << cfg.recurrent_kv_cache_mode
            << " threads=" << mllm::Context::instance().getCpuOpThreads() << " prompt_tokens=" << prompt_ids.size()
            << " generated_tokens=" << generated.size() << " load_ms=" << load_ms << " prefill_ms=" << med_prefill_ms
            << " prefill_tps=" << prefill_tps << " decode_ms=" << med_decode_ms << " decode_tps=" << decode_tps
            << " peak_rss_mib=" << peak_rss_mib << " cur_rss_mib=" << cur_rss_mib << "\n";
  std::cout << "GENERATED_IDS=";
  for (size_t i = 0; i < generated.size(); ++i) {
    if (i > 0) { std::cout << ","; }
    std::cout << generated[i];
  }
  std::cout << "\n";
})
