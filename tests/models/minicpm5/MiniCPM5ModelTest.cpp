// Copyright (c) MLLM Team.
// Licensed under the MIT License.

#include <gtest/gtest.h>

#include <cstdlib>
#include <string>

#include "mllm/mllm.hpp"
#include "mllm/models/minicpm5/modeling_minicpm5.hpp"

namespace {

auto exampleDir() -> std::string {
  const char* example_dir_override = std::getenv("MLLM_MINICPM5_EXAMPLE_DIR");
  return example_dir_override == nullptr ? std::string(MINICPM5_EXAMPLE_DIR) : std::string(example_dir_override);
}

}  // namespace

class MiniCPM5ModelTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() { mllm::initializeContext(); }
};

TEST_F(MiniCPM5ModelTest, BuildsNativeKVHeadLogicalSlotsAndResetsThem) {
  const auto config = mllm::models::minicpm5::MiniCPM5Config(exampleDir() + "/config_1B_w4a32_kai.json");
  auto model = mllm::models::minicpm5::MiniCPM5ForCausalLM(config);
  auto& cache = model.kvCache();

  EXPECT_EQ(cache.getLayerNums(), 24);
  EXPECT_EQ(cache.kvHeads(), 2);
  EXPECT_EQ(cache.headDim(), 128);
  EXPECT_EQ(cache.maxCacheLength(), 2048);
  EXPECT_EQ(cache.getKCacheBuffer(0).shape(), (mllm::Tensor::shape_t{1, 2, 2048, 128}));

  auto key = mllm::Tensor::zeros({1, 2, 1, 128}, mllm::kFloat32, mllm::kCPU);
  auto value = mllm::Tensor::zeros({1, 2, 1, 128}, mllm::kFloat32, mllm::kCPU);
  cache.updateKVCache(7, key, value);
  EXPECT_EQ(cache.getCurrentSeqCnt(7), 1);
  EXPECT_EQ(cache.getCurrentSeqCnt(6), 0);
  model.resetState();
  EXPECT_EQ(cache.getCurrentSeqCnt(7), 0);
}

TEST_F(MiniCPM5ModelTest, TwoBillionParameterModelResetsLastLogicalSlot) {
  const auto config = mllm::models::minicpm5::MiniCPM5Config(exampleDir() + "/config_2B_w4a32_kai.json");
  auto model = mllm::models::minicpm5::MiniCPM5ForCausalLM(config);
  auto& cache = model.kvCache();
  EXPECT_EQ(cache.getLayerNums(), 42);
  EXPECT_EQ(cache.getKCacheBuffer(41).shape(), (mllm::Tensor::shape_t{1, 2, 2048, 128}));
  auto key = mllm::Tensor::zeros({1, 2, 1, 128}, mllm::kFloat32, mllm::kCPU);
  cache.updateKVCache(41, key, key);
  EXPECT_EQ(cache.getCurrentSeqCnt(41), 1);
  EXPECT_EQ(cache.getCurrentSeqCnt(0), 0);
  model.resetState();
  EXPECT_EQ(cache.getCurrentSeqCnt(41), 0);
}

TEST_F(MiniCPM5ModelTest, SparseExpertsUseUnbiasedWeightsAndRestoreTokenOrder) {
  using namespace mllm;
  models::minicpm5::MiniCPM5Config config;
  constexpr int width = 32;
  config.hidden_size = config.expert_size = width;
  config.num_experts = 3;
  config.experts_per_token = 2;
  config.num_shared_experts = 1;
  config.routing_scale = 3.66F;
  models::minicpm5::MiniCPM5SparseMLP mlp("mlp", config);
  auto parameters = ParameterFile::create(ModelFileVersion::kV2);
  auto router = Tensor::zeros({3, width});
  router.ptr<float>()[0] = -1;
  router.ptr<float>()[2 * width] = 1;
  parameters->push("mlp.gate.weight", router);
  parameters->push("mlp.gate.e_score_correction_bias", Tensor::fromVector(std::vector<float>{0.3F, 0, 0}, {3}));
  auto add_expert = [&](const std::string& name, float multiplier) {
    for (const auto& projection : {"gate_proj", "up_proj", "down_proj"}) {
      auto matrix = Tensor::zeros({width, width});
      for (int i = 0; i < width; ++i) {
        matrix.ptr<float>()[i * width + i] = std::string(projection) == "down_proj" ? multiplier : 1.F;
      }
      parameters->push("mlp." + name + "." + projection + ".weight", matrix);
    }
  };
  for (int i = 0; i < 3; ++i) add_expert("experts." + std::to_string(i), i + 1.F);
  add_expert("shared_experts", 0.5F);
  mlp.load(parameters);

  const std::vector<float> values{0.5F, -1.5F, 2.F};
  auto input = Tensor::empty({1, 3, width}).alloc();
  for (int t = 0; t < 3; ++t) std::fill_n(input.ptr<float>() + t * width, width, values[t]);
  auto prefill = mlp(input)[0];
  auto sigmoid = [](float x) { return 1.F / (1.F + std::exp(-x)); };
  // These pairs are the top two *after* adding the correction to expert zero.
  const int chosen[3][2] = {{0, 2}, {0, 1}, {1, 2}};
  for (int t = 0; t < 3; ++t) {
    const float x = values[t];
    const float scores[] = {sigmoid(-x), 0.5F, sigmoid(x)};
    const auto [a, b] = chosen[t];
    const float mix = (scores[a] * (a + 1) + scores[b] * (b + 1)) / (scores[a] + scores[b]);
    const float expected = x * x * sigmoid(x) * (0.5F + config.routing_scale * mix);
    auto single = mlp(input[{kAll, {t, t + 1}, kAll}].contiguous())[0];
    for (int c = 0; c < width; ++c) {
      const float prefill_v = prefill.ptr<float>()[t * width + c];
      const float single_v = single.ptr<float>()[c];
      EXPECT_NEAR(prefill_v, expected, 5.e-3F);
      EXPECT_NEAR(single_v, expected, 5.e-3F);
      EXPECT_NEAR(prefill_v, single_v, 2.e-4F);
    }
  }
}

TEST_F(MiniCPM5ModelTest, GatesEachQueryHeadAfterCausalAttention) {
  using namespace mllm;
  constexpr int dim = 16, width = 2 * dim;
  models::minicpm5::MiniCPM5Config config;
  config.is_moe = true;
  config.hidden_size = width;
  config.head_dim = dim;
  config.num_attention_heads = 2;
  config.num_key_value_heads = 1;
  models::minicpm5::MiniCPM5Attention attention("attn", config);
  auto params = ParameterFile::create(ModelFileVersion::kV2);
  auto q = Tensor::zeros({2 * width, width});
  auto v = Tensor::zeros({dim, width});
  auto out = Tensor::zeros({width, width});
  for (int i = 0; i < dim; ++i) {
    q.ptr<float>()[(dim + i) * width] = 1.F;
    q.ptr<float>()[(3 * dim + i) * width] = -1.F;
    v.ptr<float>()[i * width + i] = 1.F;
  }
  for (int i = 0; i < width; ++i) out.ptr<float>()[i * width + i] = 1.F;
  params->push("attn.q_proj.weight", q);
  params->push("attn.k_proj.weight", Tensor::zeros({dim, width}));
  params->push("attn.v_proj.weight", v);
  params->push("attn.o_proj.weight", out);
  attention.load(params);

  auto input = Tensor::empty({1, 2, width}).alloc();
  std::fill_n(input.ptr<float>(), width, 1.F);
  std::fill_n(input.ptr<float>() + width, width, 3.F);
  auto position = Tensor::fromVector(std::vector<int64_t>{0, 1}, {1, 2}, kInt64);
  auto [sin, cos] = models::common::makeRotaryPosEmbedding(position, models::common::makeRoPEInvFreq(dim, config.rope_theta));
  nn::KVHeadStaticCache cache(8, 1, 1, dim);
  auto prefill = attention(input, sin, cos, AnyValue(&cache))[0];
  config.use_tiled_fa2_prefill = true;
  models::minicpm5::MiniCPM5Attention tiled_attention("attn", config);
  tiled_attention.load(params);
  nn::KVHeadStaticCache tiled_cache(8, 1, 1, dim);
  auto prefill_tiled = tiled_attention(input, sin, cos, AnyValue(&tiled_cache))[0];
  cache.clearCache();
  for (int t = 0; t < 2; ++t) {
    auto step = attention(input[{kAll, {t, t + 1}, kAll}].contiguous(), sin[{kAll, {t, t + 1}, kAll}].contiguous(),
                          cos[{kAll, {t, t + 1}, kAll}].contiguous(), AnyValue(&cache))[0];
    // Zero keys give uniform attention over the visible prefix. The two
    // interleaved output gates see opposite logits for the current token.
    for (int i = 0; i < width; ++i) {
      const float gate = (t == 0 ? 1.F : 3.F) * (i < dim ? 1.F : -1.F);
      const float expected = (t == 0 ? 1.F : 2.F) / (1.F + std::exp(-gate));
      EXPECT_NEAR(prefill.ptr<float>()[t * width + i], expected, 2.e-4F);
      EXPECT_NEAR(prefill_tiled.ptr<float>()[t * width + i], expected, 2.e-4F);
      EXPECT_NEAR(step.ptr<float>()[i], expected, 2.e-4F);
    }
  }
}
