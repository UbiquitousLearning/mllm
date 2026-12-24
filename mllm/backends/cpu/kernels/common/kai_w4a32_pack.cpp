// Copyright (c) MLLM Team.
// Licensed under the MIT License.

#include "mllm/backends/cpu/kernels/common/kai_w4a32_pack.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "kai/kai_common.h"
#include "kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0.h"

namespace mllm::cpu::common {
namespace {

constexpr size_t kBlockLength = 32;

size_t roundup(size_t value, size_t multiple) { return ((value + multiple - 1) / multiple) * multiple; }

size_t nativeStride(size_t k) { return roundup(k, 2) / 2; }

size_t scaleStride(size_t k) { return (roundup(k, kBlockLength) / kBlockLength) * sizeof(uint16_t); }

uint16_t truncateToBFloat16(float value) {
  // Match KleidiAI's portable kai_cast_bf16_f32 conversion so model files are
  // deterministic across converter hosts without native BF16 instructions.
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return static_cast<uint16_t>(bits >> 16);
}

void quantizeNxk(const float* weight, size_t n, size_t k, uint8_t* quantized, uint16_t* scales) {
  constexpr int32_t kInt4Min = -8;
  constexpr int32_t kInt4Max = 7;

  const size_t row_stride = nativeStride(k);
  const size_t blocks_per_row = roundup(k, kBlockLength) / kBlockLength;
  std::memset(quantized, 0, n * row_stride);

  for (size_t row = 0; row < n; ++row) {
    const float* src = weight + row * k;
    for (size_t block = 0; block < blocks_per_row; ++block) {
      float absmax = 0.0F;
      float signed_max = 0.0F;
      for (size_t offset = 0; offset < kBlockLength; ++offset) {
        const size_t column = block * kBlockLength + offset;
        if (column >= k) { break; }
        const float absolute = std::fabs(src[column]);
        if (absmax < absolute) {
          absmax = absolute;
          signed_max = src[column];
        }
      }

      const float scale = signed_max / -8.0F;
      const float reciprocal = scale == 0.0F ? 0.0F : 1.0F / scale;
      scales[row * blocks_per_row + block] = truncateToBFloat16(scale);

      for (size_t offset = 0; offset < kBlockLength; ++offset) {
        const size_t column = block * kBlockLength + offset;
        if (column >= k) { break; }
        int32_t quantized_value = static_cast<int32_t>(std::round(src[column] * reciprocal));
        quantized_value = std::clamp(quantized_value, kInt4Min, kInt4Max);
        const uint8_t nibble = static_cast<uint8_t>(quantized_value + 8);
        uint8_t& byte = quantized[row * row_stride + column / 2];
        if ((column % 2) == 0) {
          byte = nibble;
        } else {
          byte |= static_cast<uint8_t>(nibble << 4);
        }
      }
    }
  }
}

}  // namespace

KaiW4A32Tile kaiW4A32TileFromName(std::string_view tile_name) {
  if (tile_name == "qai8dxp1x8_qsi4c32p4x8_1x4x32" || tile_name == "qai8dxp4x8_qsi4c32p4x8_8x4x32"
      || tile_name == "qai8dxp4x8_qsi4c32p4x8_16x4x32") {
    return {.nr = 4, .kr = 16, .sr = 2};
  }
  if (tile_name == "qai8dxp1x8_qsi4c32p8x8_1x8x32" || tile_name == "qai8dxp4x8_qsi4c32p8x8_4x8x32") {
    return {.nr = 8, .kr = 16, .sr = 2};
  }
  if (tile_name == "qai8dxp1x4_qsi4c32p4x4_1x4") { return {.nr = 4, .kr = 8, .sr = 2}; }
  throw std::invalid_argument("Unsupported KAI W4A32 tile configuration: " + std::string(tile_name));
}

size_t kaiW4A32PackedSize(size_t out_channels, size_t in_channels, std::string_view tile_name) {
  if (out_channels == 0 || in_channels == 0 || (in_channels % kBlockLength) != 0) {
    throw std::invalid_argument("KAI W4A32 requires non-zero dimensions and input channels divisible by 32");
  }
  const auto tile = kaiW4A32TileFromName(tile_name);
  return kai_get_rhs_packed_size_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(out_channels, in_channels, tile.nr, tile.kr, tile.sr,
                                                                   kBlockLength, kai_dt_bf16);
}

void kaiW4A32QuantizeAndPack(uint8_t* packed_weight, const float* weight, const float* bias, size_t out_channels,
                             size_t in_channels, std::string_view tile_name) {
  if (packed_weight == nullptr || weight == nullptr) {
    throw std::invalid_argument("KAI W4A32 packing requires non-null output and weight buffers");
  }
  (void)kaiW4A32PackedSize(out_channels, in_channels, tile_name);
  const auto tile = kaiW4A32TileFromName(tile_name);

  std::vector<uint8_t> quantized(out_channels * nativeStride(in_channels));
  std::vector<uint16_t> scales(out_channels * scaleStride(in_channels) / sizeof(uint16_t));
  quantizeNxk(weight, out_channels, in_channels, quantized.data(), scales.data());

  kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0_params params{
      .lhs_zero_point = 1,
      .rhs_zero_point = 8,
      .scale_dt = kai_dt_bf16,
  };
  kai_run_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(1, out_channels, in_channels, tile.nr, tile.kr, tile.sr, kBlockLength,
                                            quantized.data(), nativeStride(in_channels), bias, scales.data(),
                                            scaleStride(in_channels), packed_weight, 0, &params);
}

void kaiW4A32PackPreQuantized(uint8_t* packed_weight, const int8_t* qweight, const uint16_t* bf16_scales, const float* bias,
                              size_t out_channels, size_t in_channels, std::string_view tile_name) {
  if (packed_weight == nullptr || qweight == nullptr || bf16_scales == nullptr) {
    throw std::invalid_argument("KAI W4A32 pre-quantized packing requires non-null output, qweight, and scale buffers");
  }
  (void)kaiW4A32PackedSize(out_channels, in_channels, tile_name);
  const auto tile = kaiW4A32TileFromName(tile_name);

  const size_t row_stride = nativeStride(in_channels);
  std::vector<uint8_t> quantized(out_channels * row_stride, 0);

  for (size_t row = 0; row < out_channels; ++row) {
    const int8_t* src_row = qweight + row * in_channels;
    uint8_t* dst_row = quantized.data() + row * row_stride;
    for (size_t col = 0; col < in_channels; col += 2) {
      const int32_t v0 = src_row[col];
      const int32_t v1 = src_row[col + 1];
      if (v0 < -8 || v0 > 7 || v1 < -8 || v1 > 7) {
        throw std::invalid_argument("KAI W4A32 pre-quantized qweight values must lie in [-8, 7]");
      }
      const uint8_t n0 = static_cast<uint8_t>(v0 + 8);
      const uint8_t n1 = static_cast<uint8_t>(v1 + 8);
      dst_row[col / 2] = static_cast<uint8_t>(n0 | (n1 << 4));
    }
  }

  kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0_params params{
      .lhs_zero_point = 1,
      .rhs_zero_point = 8,
      .scale_dt = kai_dt_bf16,
  };
  kai_run_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(1, out_channels, in_channels, tile.nr, tile.kr, tile.sr, kBlockLength,
                                            quantized.data(), row_stride, bias, bf16_scales, scaleStride(in_channels),
                                            packed_weight, 0, &params);
}

KaiW4A32Tile kaiQai4c32pTileFromName(std::string_view tile_name) {
  if (tile_name == "qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod" || tile_name == "qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm") {
    return {.nr = 4, .kr = 16, .sr = 2};
  }
  if (tile_name == "qsi8d32p1x4_qai4c32p4x4_1x4_neon_dotprod" || tile_name == "qsi8d32p4x4_qai4c32p4x4_8x4_neon_dotprod") {
    return {.nr = 4, .kr = 8, .sr = 2};
  }
  throw std::invalid_argument("Unsupported KAI f32_qsi8d32p_qai4c32p tile configuration: " + std::string(tile_name));
}

size_t kaiQai4c32pPackedSize(size_t out_channels, size_t in_channels, std::string_view tile_name) {
  if (out_channels == 0 || in_channels == 0 || (in_channels % kBlockLength) != 0) {
    throw std::invalid_argument("KAI qai4c32p requires non-zero dimensions and input channels divisible by 32");
  }
  const auto tile = kaiQai4c32pTileFromName(tile_name);
  const size_t num_blocks_per_row = in_channels / kBlockLength;
  constexpr size_t kNumBytesPerBlock = (kBlockLength / 2) + sizeof(float) + sizeof(float);  // 16 + 4 + 4 = 24
  const size_t rhs_packed_stride = tile.nr * (kNumBytesPerBlock * num_blocks_per_row + sizeof(float));
  const size_t num_row_groups = roundup(out_channels, tile.nr) / tile.nr;
  return num_row_groups * rhs_packed_stride;
}

void kaiQai4c32pPackPreQuantized(uint8_t* packed_weight, const int8_t* qweight, const float* scales, const float* offsets,
                                 const float* bias, size_t out_channels, size_t in_channels, std::string_view tile_name) {
  if (packed_weight == nullptr || qweight == nullptr || scales == nullptr || offsets == nullptr) {
    throw std::invalid_argument("KAI qai4c32p pre-quantized packing requires non-null output, qweight, scale, and offset buffers");
  }
  (void)kaiQai4c32pPackedSize(out_channels, in_channels, tile_name);
  const auto tile = kaiQai4c32pTileFromName(tile_name);

  // Portable implementation byte-identical to KleidiAI's
  // kai_run_rhs_pack_nxk_qai4c32p_qau4c32s0s1_f32_f32_f32_neon (rhs_zero_point = 8).
  const size_t num_blocks_per_row = in_channels / kBlockLength;
  const size_t row_stride = nativeStride(in_channels);
  std::vector<uint8_t> qau4_s0s1(out_channels * row_stride, 0);

  for (size_t row = 0; row < out_channels; ++row) {
    const int8_t* src_row = qweight + row * in_channels;
    uint8_t* dst_row = qau4_s0s1.data() + row * row_stride;
    for (size_t col = 0; col < in_channels; col += 2) {
      const int32_t v0 = src_row[col];
      const int32_t v1 = src_row[col + 1];
      if (v0 < -8 || v0 > 7 || v1 < -8 || v1 > 7) {
        throw std::invalid_argument("KAI qai4c32p pre-quantized qweight values must lie in [-8, 7]");
      }
      // qau4c32s0s1 stores even element in high nibble (bits 7..4), odd in low nibble (bits 3..0)
      const uint8_t u0 = static_cast<uint8_t>(v0 + 8);
      const uint8_t u1 = static_cast<uint8_t>(v1 + 8);
      dst_row[col / 2] = static_cast<uint8_t>((u0 << 4) | u1);
    }
  }

  constexpr size_t kNumBytesPerBlock = (kBlockLength / 2) + sizeof(float) + sizeof(float);
  const size_t rhs_packed_stride = tile.nr * (kNumBytesPerBlock * num_blocks_per_row + sizeof(float));
  const size_t dst_packed_block_size = kNumBytesPerBlock * tile.nr;
  const size_t dst_block_data_size = (kBlockLength / 2) * tile.nr;
  const size_t dst_num_rows = roundup(out_channels, tile.nr) / tile.nr;
  const size_t dst_bias_offset = num_blocks_per_row * dst_packed_block_size;
  const size_t k_block_length_in_bytes = tile.kr / tile.sr;
  constexpr size_t kInterleavedV = 16U;

  for (size_t dst_row_idx = 0; dst_row_idx < dst_num_rows; ++dst_row_idx) {
    uint8_t* dst_row = packed_weight + dst_row_idx * rhs_packed_stride;
    uint8_t* dst_row_bias = dst_row + dst_bias_offset;

    for (size_t block_idx = 0; block_idx < num_blocks_per_row; ++block_idx) {
      uint8_t* block_dst_row = dst_row + block_idx * dst_packed_block_size;
      uint8_t* block_dst_zp = block_dst_row + dst_block_data_size;
      uint8_t* block_dst_scale = block_dst_zp + tile.nr * sizeof(float);

      for (size_t dst_byte_idx = 0; dst_byte_idx < dst_block_data_size; ++dst_byte_idx) {
        const size_t k_block_idx = dst_byte_idx / k_block_length_in_bytes;
        const size_t k_block_byte_idx = dst_byte_idx % k_block_length_in_bytes;
        const size_t super_k_block_idx = k_block_idx / tile.nr;
        const size_t nr_idx = k_block_idx % tile.nr;

        const size_t k_adjustment =
            ((k_block_byte_idx + super_k_block_idx * k_block_length_in_bytes) / kInterleavedV) * kInterleavedV;
        const size_t k0_idx = k_block_byte_idx + super_k_block_idx * k_block_length_in_bytes + k_adjustment;
        const size_t k1_idx = k0_idx + kInterleavedV;
        const size_t n0_idx = dst_row_idx * tile.nr + nr_idx;
        const size_t n0_valid_idx = std::min(n0_idx, out_channels - 1);

        const size_t src_addr_byte0 = (k0_idx + n0_valid_idx * in_channels + block_idx * kBlockLength) / 2;
        const size_t src_addr_byte1 = (k1_idx + n0_valid_idx * in_channels + block_idx * kBlockLength) / 2;

        uint8_t byte0 = 0x88;
        uint8_t byte1 = 0x88;
        if (k0_idx < in_channels) { byte0 = qau4_s0s1[src_addr_byte0]; }
        if (k1_idx < in_channels) { byte1 = qau4_s0s1[src_addr_byte1]; }

        const size_t shift_right_x0 = (k0_idx % 2 == 0) ? 4 : 0;
        const size_t shift_right_x1 = (k1_idx % 2 == 0) ? 4 : 0;
        const uint8_t src_x0_lo = (byte0 >> shift_right_x0) & 0x0F;
        const uint8_t src_x0_hi = (byte1 >> shift_right_x1) & 0x0F;
        const uint8_t dst_qs0 = static_cast<uint8_t>(src_x0_lo | (src_x0_hi << 4));
        *block_dst_row++ = static_cast<uint8_t>(dst_qs0 ^ 0x88);
      }

      for (size_t i = 0; i < tile.nr; ++i) {
        const size_t src_row_idx = std::min(dst_row_idx * tile.nr + i, out_channels - 1);
        const float zp_off = offsets[src_row_idx * num_blocks_per_row + block_idx];
        const float scaled_s = scales[src_row_idx * num_blocks_per_row + block_idx] * 0.0625F;
        std::memcpy(block_dst_zp + i * sizeof(float), &zp_off, sizeof(float));
        std::memcpy(block_dst_scale + i * sizeof(float), &scaled_s, sizeof(float));
      }
    }

    if (bias == nullptr) {
      std::memset(dst_row_bias, 0, tile.nr * sizeof(float));
    } else {
      for (size_t i = 0; i < tile.nr; ++i) {
        const size_t src_row_idx = std::min(dst_row_idx * tile.nr + i, out_channels - 1);
        const float b = bias[src_row_idx];
        std::memcpy(dst_row_bias + i * sizeof(float), &b, sizeof(float));
      }
    }
  }
}

void kaiQai4c32pQuantizeAndPack(uint8_t* packed_weight, const float* weight, const float* bias, size_t out_channels,
                                size_t in_channels, std::string_view tile_name) {
  if (packed_weight == nullptr || weight == nullptr) {
    throw std::invalid_argument("KAI qai4c32p packing requires non-null output and weight buffers");
  }
  (void)kaiQai4c32pPackedSize(out_channels, in_channels, tile_name);
  const size_t num_blocks = in_channels / kBlockLength;
  std::vector<int8_t> qweight(out_channels * in_channels, 0);
  std::vector<float> scales(out_channels * num_blocks, 0.0F);
  std::vector<float> offsets(out_channels * num_blocks, 0.0F);

  for (size_t row = 0; row < out_channels; ++row) {
    const float* src = weight + row * in_channels;
    for (size_t blk = 0; blk < num_blocks; ++blk) {
      float lo = src[blk * kBlockLength];
      float hi = lo;
      for (size_t off = 1; off < kBlockLength; ++off) {
        const float v = src[blk * kBlockLength + off];
        lo = std::min(lo, v);
        hi = std::max(hi, v);
      }
      lo = std::min(lo, 0.0F);
      hi = std::max(hi, 0.0F);
      const float scale = (hi - lo) / 15.0F;
      const float inv = scale > 0.0F ? 1.0F / scale : 0.0F;
      // Integer zero-point in unsigned [0, 15] -> offset = (8 - zp_u) * scale so 0.0 is
      // always representable by an exact integer bin without clipping one-sided blocks.
      const float zp_u = scale > 0.0F ? std::clamp(std::round(-lo * inv), 0.0F, 15.0F) : 8.0F;
      const float offset = (8.0F - zp_u) * scale;
      scales[row * num_blocks + blk] = scale;
      offsets[row * num_blocks + blk] = offset;
      for (size_t off = 0; off < kBlockLength; ++off) {
        const float v = src[blk * kBlockLength + off];
        const int32_t q = scale > 0.0F ? std::clamp(static_cast<int32_t>(std::round((v - offset) * inv)), -8, 7) : 0;
        qweight[row * in_channels + blk * kBlockLength + off] = static_cast<int8_t>(q);
      }
    }
  }

  kaiQai4c32pPackPreQuantized(packed_weight, qweight.data(), scales.data(), offsets.data(), bias, out_channels, in_channels,
                              tile_name);
}

}  // namespace mllm::cpu::common
