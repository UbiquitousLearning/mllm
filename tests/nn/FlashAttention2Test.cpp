// Copyright (c) MLLM Team.
// Licensed under the MIT License.

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "mllm/compile/ir/Trace.hpp"
#include "mllm/compile/ir/linalg/Op.hpp"
#include "mllm/compile/jit/binary/LinalgIRSerialization.hpp"
#include "mllm/compile/jit/interpreter/AopsFromJson.hpp"
#include "mllm/mllm.hpp"
#include "mllm/nn/Functional.hpp"
#include "mllm/nn/lmcache/KVHeadStaticCache.hpp"

namespace {

using mllm::Tensor;
using mllm::aops::FlashAttention2Layout;
using mllm::nn::functional::flashAttention2;

class FlashAttention2Test : public testing::Test {
 protected:
  static void SetUpTestSuite() { mllm::initializeContext(); }
};

class FlashAttention2TraceModule final : public mllm::nn::Module {
 public:
  FlashAttention2TraceModule() : Module("fa2_trace") {}
  std::vector<Tensor> forward(const std::vector<Tensor>& inputs, const std::vector<mllm::AnyValue>&) override {
    return {flashAttention2(inputs[0], inputs[1], inputs[2], FlashAttention2Layout::kBHSD, true, 7)};
  }
};

mllm::ir::linalg::FlashAttention2Op::ptr_t findAttention(const mllm::ir::node_ptr_t& node) {
  if (node->isa_<mllm::ir::linalg::FlashAttention2Op>()) return node->cast_<mllm::ir::linalg::FlashAttention2Op>();
  if (!node->isa_<mllm::ir::Op>()) return nullptr;
  for (const auto& region : node->cast_<mllm::ir::Op>()->regions()) {
    for (const auto& op : region->ops()) {
      if (auto found = findAttention(op)) return found;
    }
  }
  return nullptr;
}

Tensor pattern(const Tensor::shape_t& shape, float phase) {
  auto tensor = Tensor::empty(shape, mllm::kFloat32, mllm::kCPU).alloc();
  for (int64_t i = 0; i < tensor.numel(); ++i) tensor.ptr<float>()[i] = std::sin(phase * static_cast<float>(i + 1));
  return tensor;
}

TEST_F(FlashAttention2Test, CachedWindowMatchesOneShotWithNativeKvHeads) {
  const auto q = pattern({2, 23, 8, 19}, 0.07f).transpose(1, 2);
  const auto key_cache = pattern({2, 2, 41, 19}, 0.19f);
  const auto value_cache = pattern({2, 2, 41, 5}, 0.11f);
  const auto k = key_cache[{mllm::kAll, mllm::kAll, {0, 23}, mllm::kAll}];
  const auto v = value_cache[{mllm::kAll, mllm::kAll, {0, 23}, mllm::kAll}];
  const auto suffix = q[{mllm::kAll, mllm::kAll, {17, 23}, mllm::kAll}];
  const auto full = flashAttention2(q, k, v, FlashAttention2Layout::kBHSD, true, 7);
  const auto chunk = flashAttention2(suffix, k, v, FlashAttention2Layout::kBHSD, true, 7);
  ASSERT_EQ(chunk.shape(), (Tensor::shape_t{2, 8, 6, 5}));
  ASSERT_GT(k.stride()[1], k.shape()[2] * k.shape()[3]);
  const auto q_len = chunk.shape()[2];
  for (int b = 0; b < 2; ++b) {
    for (int h = 0; h < 8; ++h) {
      for (int s = 0; s < q_len; ++s) {
        for (int d = 0; d < 5; ++d) {
          EXPECT_FLOAT_EQ(*chunk.cptrAt<float>({b, h, s, d}), *full.cptrAt<float>({b, h, 17 + s, d}));
        }
      }
    }
  }
}

TEST_F(FlashAttention2Test, LegacyEntryStillReadsPaddedBshdCacheViews) {
  const auto q = pattern({2, 5, 4, 8}, 0.07f);
  const auto key_cache = pattern({2, 41, 2, 8}, 0.19f);
  const auto value_cache = pattern({2, 41, 2, 8}, 0.11f);
  auto k = key_cache[{mllm::kAll, {0, 11}, mllm::kAll, mllm::kAll}];
  auto v = value_cache[{mllm::kAll, {0, 11}, mllm::kAll, mllm::kAll}];
  ASSERT_GT(k.stride()[0], k.shape()[1] * k.shape()[2] * k.shape()[3]);
  const auto actual = flashAttention2(q, k, v);
  const auto dense = flashAttention2(q, k.contiguous(), v.contiguous());
  ASSERT_EQ(actual.shape(), dense.shape());
  for (int64_t i = 0; i < actual.numel(); ++i) { EXPECT_NEAR(actual.ptr<float>()[i], dense.ptr<float>()[i], 1e-4f); }
}

TEST_F(FlashAttention2Test, ShortAppendsRespectWindowAndIndependentNativeKvSlots) {
  constexpr int capacity = 272, window = 256, dim = 19, heads = 8, kv_heads = 2;
  mllm::nn::StaticCache sequence_first(capacity, 2, heads, kv_heads, dim, mllm::kFloat32, mllm::kFloat32);
  mllm::nn::KVHeadStaticCache head_first(capacity, 2, kv_heads, dim);
  for (const auto layout : {FlashAttention2Layout::kBSHD, FlashAttention2Layout::kBHSD}) {
    SCOPED_TRACE(static_cast<int>(layout));
    const bool bshd = layout == FlashAttention2Layout::kBSHD;
    auto& cache = bshd ? static_cast<mllm::nn::AbstractStaticCache&>(sequence_first)
                       : static_cast<mllm::nn::AbstractStaticCache&>(head_first);
    cache.clearCache();
    ASSERT_EQ(cache.getCurrentSeqCnt(0), 0);
    ASSERT_EQ(cache.getCurrentSeqCnt(1), 0);
    auto storage = bshd ? sequence_first.getVCacheBuffer(0) : head_first.getVCacheBuffer(0);
    std::fill_n(storage.ptr<float>(), storage.numel(), 16384.f);  // Unpublished values must not contribute.
    const auto read = [&](int slot) { return bshd ? sequence_first.getKVCache(slot) : head_first.getKVCache(slot); };
    auto append = [&](int slot, int position, int count, float offset) {
      const auto value = [&](int h, int t, int d) { return offset + 1024 * h + position + t + d / 8.f; };
      if (bshd) {
        // Use the BSHD cache's direct producer view. Transposing a padded
        // BHSD view with the dense Transpose op would alter the input values.
        auto [k, v] = sequence_first.preGetKVWriteLocation(slot, count);
        std::fill_n(k.ptr<float>(), k.numel(), 0.f);
        for (int t = 0; t < count; ++t) {
          for (int h = 0; h < kv_heads; ++h) {
            for (int d = 0; d < dim; ++d) { *v.ptrAt<float>({0, t, h * dim + d}) = value(h, t, d); }
          }
        }
        return read(slot);
      }
      auto v = Tensor::empty({1, kv_heads, count, dim}, mllm::kFloat32, mllm::kCPU).alloc();
      for (int h = 0; h < kv_heads; ++h) {
        for (int t = 0; t < count; ++t) {
          for (int d = 0; d < dim; ++d) { *v.ptrAt<float>({0, h, t, d}) = value(h, t, d); }
        }
      }
      return head_first.updateKVCache(slot, Tensor::zeros(v.shape(), mllm::kFloat32, mllm::kCPU), v);
    };

    append(1, 0, 3, 4096.f);
    append(0, 0, 247, 0.f);
    for (int position : {247, 255}) {
      const auto [k, v] = append(0, position, 8, 0.f);
      const auto q_shape = bshd ? Tensor::shape_t{1, 8, heads, dim} : Tensor::shape_t{1, heads, 8, dim};
      const auto q = Tensor::zeros(q_shape, mllm::kFloat32, mllm::kCPU);
      ASSERT_TRUE(mllm::nn::functional::supportsCpuFlashAttention2Prefill(q, k, v, layout));
      const auto y = flashAttention2(q, k, v, layout, true, window);
      ASSERT_EQ(y.shape(), q.shape());
      for (int t = 0; t < 8; ++t) {
        const int last = position + t;
        const double mean = (std::max(0, last - window + 1) + last) / 2.0;
        for (int h = 0; h < heads; ++h) {
          for (int d = 0; d < dim; ++d) {
            const auto actual = *y.cptrAt<float>({0, bshd ? t : h, bshd ? h : t, d});
            EXPECT_NEAR(actual, mean + 1024 * (h / (heads / kv_heads)) + d / 8.0, 1e-3);
          }
        }
      }
      EXPECT_EQ(cache.getCurrentSeqCnt(0), position + 8);
      EXPECT_EQ(cache.getCurrentSeqCnt(1), 3);
      EXPECT_EQ(*v.cptrAt<float>({0, bshd ? 0 : 1, bshd ? 1 : 0, 0}), 1024.f);
      EXPECT_EQ(*read(1)[1].cptrAt<float>({0, bshd ? 2 : 1, bshd ? 1 : 2, dim - 1}), 5122.f + (dim - 1) / 8.f);
    }
  }
}

TEST_F(FlashAttention2Test, ValidatesLayoutAndGeometry) {
  const auto q = pattern({1, 3, 2, 8}, 0.07f);
  const auto k = pattern({1, 7, 2, 8}, 0.11f);
  const auto short_k = pattern({1, 2, 2, 8}, 0.13f);
  EXPECT_THROW(flashAttention2(q, k, k, FlashAttention2Layout::kBSHD, false, 2), std::invalid_argument);
  EXPECT_THROW(flashAttention2(q, short_k, short_k), std::invalid_argument);
  EXPECT_THROW(flashAttention2(q, k, k, static_cast<FlashAttention2Layout>(99)), std::invalid_argument);
  EXPECT_EQ(flashAttention2(q, short_k, short_k, FlashAttention2Layout::kBSHD, false).shape(), q.shape());
}

TEST_F(FlashAttention2Test, LegacySingleQueryRescalesWhenMaximumRises) {
  constexpr int dim = 32;
  auto q = Tensor::zeros({1, 1, 1, dim}, mllm::kFloat32, mllm::kCPU);
  auto k = Tensor::zeros({1, 4, 1, dim}, mllm::kFloat32, mllm::kCPU);
  auto v = Tensor::zeros(k.shape(), mllm::kFloat32, mllm::kCPU);
  q.ptr<float>()[0] = 1.f;
  constexpr float scores[] = {1.f, 1.f, 8.f, 8.f};
  constexpr float values[] = {12.f, -3.f, 2.f, 4.f};
  double numerator = 0, denominator = 0;
  for (int t = 0; t < 4; ++t) {
    *k.ptrAt<float>({0, t, 0, 0}) = scores[t];
    *v.ptrAt<float>({0, t, 0, 0}) = values[t];
    const double p = std::exp((scores[t] - scores[3]) / std::sqrt(static_cast<double>(dim)));
    denominator += p;
    numerator += p * values[t];
  }
  const auto result = flashAttention2(q, k, v);
  const double reference = numerator / denominator;
  EXPECT_NEAR(result.ptr<float>()[0], reference, 3e-4 + 2e-4 * std::abs(reference));
}

TEST_F(FlashAttention2Test, LegacySingleQueryRetainsNonfiniteAndRejectsEmptyKv) {
  constexpr int dim = 32;
  auto q = Tensor::zeros({1, 1, 1, dim}, mllm::kFloat32, mllm::kCPU);
  auto k = Tensor::zeros({1, 4, 1, dim}, mllm::kFloat32, mllm::kCPU);
  const auto v = Tensor::zeros(k.shape(), mllm::kFloat32, mllm::kCPU);
  q.ptr<float>()[0] = 1.f;
  // A floating-point infinity constant can disappear under the test TU's
  // Android fast-math flags. Write its FP32 object representation instead.
  constexpr uint32_t positive_infinity_bits = 0x7f800000U;
  auto* leading_key = k.ptrAt<float>({0, 0, 0, 0});
  std::memcpy(leading_key, &positive_infinity_bits, sizeof(positive_infinity_bits));
  ASSERT_EQ(std::bit_cast<uint32_t>(*leading_key), positive_infinity_bits);
  const auto result = flashAttention2(q, k, v);
  for (int d = 0; d < dim; ++d) {
    // Test code can inherit the Android fast-math flags; classify the output bits.
    EXPECT_GT(std::bit_cast<uint32_t>(result.ptr<float>()[d]) & 0x7fffffffU, 0x7f800000U);
  }
  const auto empty = Tensor::empty({1, 0, 1, dim}, mllm::kFloat32, mllm::kCPU);
  EXPECT_THROW((void)flashAttention2(q, empty, empty), std::invalid_argument);
  EXPECT_THROW((void)flashAttention2(q, empty, empty, FlashAttention2Layout::kBSHD, true, 1), std::invalid_argument);
}

TEST_F(FlashAttention2Test, ModelRoutingKeepsSingleQueryAndNonFp32OnIncumbent) {
  using mllm::nn::functional::supportsCpuFlashAttention2Prefill;
  const auto layout = FlashAttention2Layout::kBHSD;
  const auto q = Tensor::empty({1, 8, 3, 16}, mllm::kFloat32, mllm::kCPU);
  const auto decode_q = Tensor::empty({1, 8, 1, 16}, mllm::kFloat32, mllm::kCPU);
  const auto k = Tensor::empty({1, 2, 11, 16}, mllm::kFloat32, mllm::kCPU);
  const auto v16 = Tensor::empty({1, 2, 11, 16}, mllm::kFloat16, mllm::kCPU);
  EXPECT_TRUE(supportsCpuFlashAttention2Prefill(q, k, k, layout));
  EXPECT_FALSE(supportsCpuFlashAttention2Prefill(decode_q, k, k, layout));
  EXPECT_FALSE(supportsCpuFlashAttention2Prefill(q, k, v16, layout));
  EXPECT_FALSE(supportsCpuFlashAttention2Prefill(q, k, Tensor::nil(), layout));
}

TEST_F(FlashAttention2Test, TracePreservesLayoutAndCausalWindow) {
  FlashAttention2TraceModule module;
  auto ir_ctx = mllm::ir::trace(module, Tensor::empty({1, 4, 2, 5}, mllm::kFloat32, mllm::kCPU),
                                Tensor::empty({1, 2, 9, 5}, mllm::kFloat32, mllm::kCPU),
                                Tensor::empty({1, 2, 9, 3}, mllm::kFloat32, mllm::kCPU));
  const auto op = findAttention(ir_ctx->topLevelOp());
  ASSERT_NE(op, nullptr);
  const auto options = mllm::jit::binary::dumpLinalgIROptions(op);
  const auto restored =
      mllm::jit::interpreter::aopsFromJson({{"op_type", "FlashAttention2"}, {"backend", "CPU"}, {"op_options", options}});
  const auto fa2 = std::dynamic_pointer_cast<mllm::aops::FlashAttention2Op>(restored);
  ASSERT_NE(fa2, nullptr);
  EXPECT_EQ(fa2->options().layout, FlashAttention2Layout::kBHSD);
  EXPECT_EQ(fa2->options().sliding_window, 7);
  EXPECT_TRUE(fa2->options().causal_mask);
  EXPECT_TRUE(fa2->options().use_tiled);
}

TEST_F(FlashAttention2Test, LegacyGraphsDefaultToCausalBshd) {
  const auto restored =
      mllm::jit::interpreter::aopsFromJson({{"op_type", "FlashAttention2"},
                                            {"backend", "CPU"},
                                            {"op_options", {{"B", 1}, {"q_head", 4}, {"kv_head", 2}, {"D", 8}}}});
  const auto fa2 = std::dynamic_pointer_cast<mllm::aops::FlashAttention2Op>(restored);
  ASSERT_NE(fa2, nullptr);
  EXPECT_EQ(fa2->options().layout, FlashAttention2Layout::kBSHD);
  EXPECT_EQ(fa2->options().sliding_window, 0);
  EXPECT_TRUE(fa2->options().causal_mask);
  EXPECT_FALSE(fa2->options().use_tiled);
}

}  // namespace
