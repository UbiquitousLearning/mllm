// Copyright (c) MLLM Team.
// Licensed under the MIT License.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "mllm/backends/cpu/kernels/common/kai_w4a32_pack.hpp"

#if defined(__aarch64__)
#include "kai_lhs_quant_pack_qai8dxp_f32.h"
#include "kai_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4x4_1x4_neon_dotprod.h"
#include "kai_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod.h"
#include "kai_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod.h"
#include "kai_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm.h"
#include "kai_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm.h"
#include "kai_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm.h"
#endif

namespace {

constexpr auto kTileName = "qai8dxp1x8_qsi4c32p8x8_1x8x32";

TEST(KaiW4A32PackTest, PacksDeterministicallyOnHost) {
  constexpr int kOutChannels = 17;
  constexpr int kInChannels = 64;

  std::vector<float> weights(kOutChannels * kInChannels);
  for (int index = 0; index < static_cast<int>(weights.size()); ++index) {
    weights[index] =
        std::sin(static_cast<float>(index) * 0.071F) * 0.30F - std::cos(static_cast<float>(index) * 0.019F) * 0.05F;
  }

  const auto packed_size = mllm::cpu::common::kaiW4A32PackedSize(kOutChannels, kInChannels, kTileName);
  EXPECT_EQ(packed_size, 1056);

  std::vector<std::uint8_t> first(packed_size, 0xA5);
  std::vector<std::uint8_t> second(packed_size, 0x5A);
  mllm::cpu::common::kaiW4A32QuantizeAndPack(first.data(), weights.data(), nullptr, kOutChannels, kInChannels, kTileName);
  mllm::cpu::common::kaiW4A32QuantizeAndPack(second.data(), weights.data(), nullptr, kOutChannels, kInChannels, kTileName);

  EXPECT_EQ(first, second);
  EXPECT_TRUE(std::any_of(first.begin(), first.end(), [](std::uint8_t value) { return value != 0; }));
}

TEST(KaiW4A32PackTest, RejectsInvalidDimensionsAndTile) {
  EXPECT_THROW(mllm::cpu::common::kaiW4A32PackedSize(17, 63, kTileName), std::invalid_argument);
  EXPECT_THROW(mllm::cpu::common::kaiW4A32PackedSize(17, 64, "unsupported"), std::invalid_argument);
}

TEST(KaiW4A32PackTest, PreQuantizedPackingMatchesFloatQuantizeByteForByte) {
  constexpr size_t kOutChannels = 19;
  constexpr size_t kInChannels = 64;
  constexpr size_t kBlockLength = 32;
  constexpr size_t kBlocks = kInChannels / kBlockLength;

  std::vector<float> weights(kOutChannels * kInChannels);
  std::vector<float> bias(kOutChannels);
  for (size_t i = 0; i < weights.size(); ++i) {
    weights[i] = std::sin(static_cast<float>(i) * 0.113F) * 0.45F - std::cos(static_cast<float>(i) * 0.037F) * 0.12F;
  }
  for (size_t row = 0; row < kOutChannels; ++row) { bias[row] = static_cast<float>(row) * 0.05F - 0.3F; }

  std::vector<int8_t> qweight(kOutChannels * kInChannels);
  std::vector<uint16_t> scales(kOutChannels * kBlocks);
  for (size_t row = 0; row < kOutChannels; ++row) {
    for (size_t blk = 0; blk < kBlocks; ++blk) {
      float absmax = 0.0F;
      float signed_max = 0.0F;
      for (size_t off = 0; off < kBlockLength; ++off) {
        const float v = weights[row * kInChannels + blk * kBlockLength + off];
        if (std::fabs(v) > absmax) {
          absmax = std::fabs(v);
          signed_max = v;
        }
      }
      const float scale = signed_max / -8.0F;
      const float inv = scale == 0.0F ? 0.0F : 1.0F / scale;
      uint32_t bits = 0;
      std::memcpy(&bits, &scale, sizeof(bits));
      scales[row * kBlocks + blk] = static_cast<uint16_t>(bits >> 16);
      for (size_t off = 0; off < kBlockLength; ++off) {
        const float v = weights[row * kInChannels + blk * kBlockLength + off];
        const int32_t q = std::clamp(static_cast<int32_t>(std::round(v * inv)), -8, 7);
        qweight[row * kInChannels + blk * kBlockLength + off] = static_cast<int8_t>(q);
      }
    }
  }

  const auto packed_size = mllm::cpu::common::kaiW4A32PackedSize(kOutChannels, kInChannels, kTileName);
  std::vector<uint8_t> packed_fp32(packed_size, 0xCC);
  std::vector<uint8_t> packed_preq(packed_size, 0x33);

  mllm::cpu::common::kaiW4A32QuantizeAndPack(packed_fp32.data(), weights.data(), bias.data(), kOutChannels, kInChannels,
                                             kTileName);
  mllm::cpu::common::kaiW4A32PackPreQuantized(packed_preq.data(), qweight.data(), scales.data(), bias.data(), kOutChannels,
                                              kInChannels, kTileName);

  EXPECT_EQ(packed_fp32, packed_preq);
}

TEST(KaiW4A32PackTest, PreQuantizedPackingRejectsOutOfRangeValues) {
  constexpr size_t kOutChannels = 4;
  constexpr size_t kInChannels = 32;
  const auto packed_size = mllm::cpu::common::kaiW4A32PackedSize(kOutChannels, kInChannels, kTileName);
  std::vector<uint8_t> packed(packed_size, 0);
  std::vector<int8_t> qweight(kOutChannels * kInChannels, 0);
  std::vector<uint16_t> scales(kOutChannels, 0x3F80);

  qweight[3] = 8;
  EXPECT_THROW(mllm::cpu::common::kaiW4A32PackPreQuantized(packed.data(), qweight.data(), scales.data(), nullptr, kOutChannels,
                                                           kInChannels, kTileName),
               std::invalid_argument);
  qweight[3] = -9;
  EXPECT_THROW(mllm::cpu::common::kaiW4A32PackPreQuantized(packed.data(), qweight.data(), scales.data(), nullptr, kOutChannels,
                                                           kInChannels, kTileName),
               std::invalid_argument);
  EXPECT_THROW(
      mllm::cpu::common::kaiW4A32PackPreQuantized(packed.data(), nullptr, scales.data(), nullptr, kOutChannels, kInChannels, kTileName),
      std::invalid_argument);
}

#if defined(__aarch64__)
TEST(KaiW4A32PackTest, PreQuantizedMatmulMatchesDequantizedReferenceOnArm64) {
  constexpr size_t kM = 1;
  constexpr size_t kN = 16;
  constexpr size_t kK = 64;
  constexpr size_t kBlockLength = 32;
  constexpr size_t kBlocks = kK / kBlockLength;

  std::vector<int8_t> qweight(kN * kK);
  std::vector<uint16_t> scales_u16(kN * kBlocks);
  std::vector<float> scales_f32(kN * kBlocks);
  std::vector<float> bias(kN);
  for (size_t row = 0; row < kN; ++row) {
    bias[row] = -0.25F + 0.03F * static_cast<float>(row);
    for (size_t blk = 0; blk < kBlocks; ++blk) {
      const float raw_s = 0.04F * (1.0F + 0.15F * static_cast<float>((row + blk) % 5));
      uint32_t bits = 0;
      std::memcpy(&bits, &raw_s, sizeof(bits));
      const uint16_t bf16 = static_cast<uint16_t>(bits >> 16);
      scales_u16[row * kBlocks + blk] = bf16;
      const uint32_t recon = static_cast<uint32_t>(bf16) << 16;
      std::memcpy(&scales_f32[row * kBlocks + blk], &recon, sizeof(float));
      for (size_t off = 0; off < kBlockLength; ++off) {
        qweight[row * kK + blk * kBlockLength + off] = static_cast<int8_t>(((row * 7 + blk * 3 + off) % 16) - 8);
      }
    }
  }

  std::vector<float> lhs(kM * kK);
  for (size_t i = 0; i < kK; ++i) { lhs[i] = std::cos(static_cast<float>(i) * 0.17F) * 0.7F; }

  const auto packed_rhs_size = mllm::cpu::common::kaiW4A32PackedSize(kN, kK, kTileName);
  std::vector<uint8_t> packed_rhs(packed_rhs_size, 0);
  mllm::cpu::common::kaiW4A32PackPreQuantized(packed_rhs.data(), qweight.data(), scales_u16.data(), bias.data(), kN, kK,
                                              kTileName);

  const size_t mr = kai_get_mr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod();
  const size_t kr = kai_get_kr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod();
  const size_t sr = kai_get_sr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod();
  const size_t lhs_packed_size = kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(kM, kK, mr, kr, sr);
  std::vector<uint8_t> packed_lhs(lhs_packed_size, 0);
  kai_run_lhs_quant_pack_qai8dxp_f32(kM, kK, mr, kr, sr, 0, lhs.data(), kK * sizeof(float), packed_lhs.data());

  std::vector<float> actual(kM * kN, 0.0F);
  kai_run_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod(
      kM, kN, kK, kBlockLength, packed_lhs.data(), packed_rhs.data(), actual.data(), kN * sizeof(float), sizeof(float),
      -1e30F, 1e30F);

  for (size_t row = 0; row < kN; ++row) {
    float ref = bias[row];
    for (size_t col = 0; col < kK; ++col) {
      ref += lhs[col] * static_cast<float>(qweight[row * kK + col]) * scales_f32[row * kBlocks + col / kBlockLength];
    }
    EXPECT_NEAR(actual[row], ref, 0.08F) << "row=" << row;
  }
}

TEST(KaiW4A32PackTest, SharedTileParametersMatchArmUkernels) {
  using Getter = std::size_t (*)();
  struct TileCase {
    std::string_view name;
    Getter get_nr;
    Getter get_kr;
    Getter get_sr;
  };

  const std::array<TileCase, 6> cases = {{
      {"qai8dxp1x8_qsi4c32p4x8_1x4x32", kai_get_nr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod,
       kai_get_kr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod,
       kai_get_sr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod},
      {"qai8dxp1x8_qsi4c32p8x8_1x8x32", kai_get_nr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod,
       kai_get_kr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod,
       kai_get_sr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod},
      {"qai8dxp4x8_qsi4c32p4x8_8x4x32", kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm,
       kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm,
       kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm},
      {"qai8dxp4x8_qsi4c32p4x8_16x4x32", kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm,
       kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm,
       kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm},
      {"qai8dxp4x8_qsi4c32p8x8_4x8x32", kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
       kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
       kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm},
      {"qai8dxp1x4_qsi4c32p4x4_1x4", kai_get_nr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4x4_1x4_neon_dotprod,
       kai_get_kr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4x4_1x4_neon_dotprod,
       kai_get_sr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4x4_1x4_neon_dotprod},
  }};

  for (const auto& test_case : cases) {
    const auto tile = mllm::cpu::common::kaiW4A32TileFromName(test_case.name);
    EXPECT_EQ(tile.nr, test_case.get_nr()) << test_case.name;
    EXPECT_EQ(tile.kr, test_case.get_kr()) << test_case.name;
    EXPECT_EQ(tile.sr, test_case.get_sr()) << test_case.name;
  }
}
#endif

}  // namespace
