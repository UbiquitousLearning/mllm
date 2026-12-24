// Copyright (c) MLLM Team.
// Licensed under the MIT License.

#include <tvm/ffi/any.h>
#include <tvm/ffi/string.h>
#include <tvm/ffi/container/shape.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/reflection/registry.h>

#include <string>
#include <sstream>
#include <limits>
#include <stdexcept>
#include <fmt/core.h>
#include <fmt/base.h>
#include <fmt/ostream.h>

#include "mllm/mllm.hpp"
#include "mllm/backends/cpu/kernels/common/kai_w4a32_pack.hpp"
#include "mllm/nn/Functional.hpp"
#include "mllm/ffi/Object.hh"
#include "mllm/utils/CPUArchHelper.hpp"
#include "mllm/engine/service/Service.hpp"

namespace mllm::ffi {
//===----------------------------------------------------------------------===//
// Helper Functions. [Test if FFI works]
//===----------------------------------------------------------------------===//
void echo(const tvm::ffi::String& a) { fmt::print("{}", a.c_str()); }

::mllm::ffi::Tensor empty(const tvm::ffi::Shape& shape, const ::mllm::ffi::DType& dtype, const ::mllm::ffi::Device& device) {
  ::mllm::Tensor::shape_t mllm_shape;
  for (int64_t i : shape) { mllm_shape.push_back(i); }
  auto container = ::mllm::Tensor::empty(mllm_shape, dtype->dtype, device->device);
  container.alloc();
  return ::mllm::ffi::Tensor(container);
}

}  // namespace mllm::ffi

//===----------------------------------------------------------------------===//
// REGISTER: Helper Functions. [Test if FFI works]
//===----------------------------------------------------------------------===//
TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;

  // Runtime related
  refl::GlobalDef().def("mllm.echo", mllm::ffi::echo);
  refl::GlobalDef().def("mllm.initialize_context", mllm::initializeContext);
  refl::GlobalDef().def("mllm.shutdown_context", mllm::shutdownContext);
  refl::GlobalDef().def("mllm.is_qnn_aot_on_x86_enabled", mllm::isQnnAOTOnX86Enabled);

  // Primitives
  refl::ObjectDef<::mllm::ffi::DeviceObj>();
  refl::ObjectDef<::mllm::ffi::DTypeObj>();
  refl::GlobalDef().def("mllm.cpu_", []() -> mllm::ffi::Device { return mllm::ffi::Device(::mllm::DeviceTypes::kCPU); });
  refl::GlobalDef().def("mllm.cuda_", []() -> mllm::ffi::Device { return mllm::ffi::Device(::mllm::DeviceTypes::kCUDA); });
  refl::GlobalDef().def("mllm.qnn_", []() -> mllm::ffi::Device { return mllm::ffi::Device(::mllm::DeviceTypes::kQNN); });
  // Floating point types
  refl::GlobalDef().def("mllm.float32_", []() -> mllm::ffi::DType { return mllm::ffi::DType(::mllm::DataTypes::kFloat32); });
  refl::GlobalDef().def("mllm.float16_", []() -> mllm::ffi::DType { return mllm::ffi::DType(::mllm::DataTypes::kFloat16); });
  refl::GlobalDef().def("mllm.bfloat16_", []() -> mllm::ffi::DType { return mllm::ffi::DType(::mllm::DataTypes::kBFloat16); });

  // Signed integer types
  refl::GlobalDef().def("mllm.int8_", []() -> mllm::ffi::DType { return mllm::ffi::DType(::mllm::DataTypes::kInt8); });
  refl::GlobalDef().def("mllm.int16_", []() -> mllm::ffi::DType { return mllm::ffi::DType(::mllm::DataTypes::kInt16); });
  refl::GlobalDef().def("mllm.int32_", []() -> mllm::ffi::DType { return mllm::ffi::DType(::mllm::DataTypes::kInt32); });
  refl::GlobalDef().def("mllm.int64_", []() -> mllm::ffi::DType { return mllm::ffi::DType(::mllm::DataTypes::kInt64); });

  // Unsigned integer types
  refl::GlobalDef().def("mllm.uint8_", []() -> mllm::ffi::DType { return mllm::ffi::DType(::mllm::DataTypes::kUInt8); });
  refl::GlobalDef().def("mllm.uint16_", []() -> mllm::ffi::DType { return mllm::ffi::DType(::mllm::DataTypes::kUInt16); });
  refl::GlobalDef().def("mllm.uint32_", []() -> mllm::ffi::DType { return mllm::ffi::DType(::mllm::DataTypes::kUInt32); });
  refl::GlobalDef().def("mllm.uint64_", []() -> mllm::ffi::DType { return mllm::ffi::DType(::mllm::DataTypes::kUInt64); });

  // Bool type
  refl::GlobalDef().def("mllm.bool_", []() -> mllm::ffi::DType { return mllm::ffi::DType(::mllm::DataTypes::kUInt8); });
}

//===----------------------------------------------------------------------===//
// REGISTER: Tensor Object
//===----------------------------------------------------------------------===//
TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;

  // Tensor related
  refl::GlobalDef().def("mllm.empty", mllm::ffi::empty);
  refl::GlobalDef().def("mllm.from_torch", [](const tvm::ffi::Tensor& t) -> mllm::ffi::Tensor {
    auto dl_pack = t.ToDLPack();
    return ::mllm::ffi::Tensor(mllm::ffi::__from_dlpack(dl_pack));
  });

  refl::GlobalDef().def("mllm.from_numpy", [](const tvm::ffi::Tensor& t) -> mllm::ffi::Tensor {
    auto dl_pack = t.ToDLPack();
    return ::mllm::ffi::Tensor(mllm::ffi::__from_dlpack(dl_pack));
  });

  refl::GlobalDef().def("mllm.Device.to_pod",
                        [](const mllm::ffi::Device& obj) -> int32_t { return (int32_t)obj.get()->device; });
  refl::GlobalDef().def("mllm.DType.to_pod", [](const mllm::ffi::DType& obj) -> int32_t { return (int32_t)obj.get()->dtype; });

  refl::ObjectDef<mllm::ffi::TensorObj>().def_static(
      "__create__", []() -> mllm::ffi::Tensor { return ::mllm::ffi::Tensor(mllm::Tensor::nil()); });
  refl::GlobalDef().def("mllm.Tensor.str", [](const mllm::ffi::Tensor& obj) -> std::string {
    std::stringstream ss;
    fmt::print(ss, "{}", obj.get()->mllm_tensor_);
    return ss.str();
  });
  refl::GlobalDef().def("mllm.Tensor.shape", [](const mllm::ffi::Tensor& obj) -> tvm::ffi::Shape {
    const auto& mllm_shape = obj.get()->mllm_tensor_.shape();
    std::vector<int64_t> shape_int64(mllm_shape.begin(), mllm_shape.end());
    tvm::ffi::Shape ret(shape_int64);
    return ret;
  });
  refl::GlobalDef().def("mllm.Tensor.dtype", [](const mllm::ffi::Tensor& obj) -> ::mllm::ffi::DType {
    return ::mllm::ffi::DType(obj.get()->mllm_tensor_.dtype());
  });
  refl::GlobalDef().def("mllm.Tensor.device", [](const mllm::ffi::Tensor& obj) -> ::mllm::ffi::Device {
    return ::mllm::ffi::Device(obj.get()->mllm_tensor_.device());
  });
  refl::GlobalDef().def("mllm.Tensor.tobytes", [](const mllm::ffi::Tensor& obj) -> ::tvm::ffi::Bytes {
    return {obj.get()->mllm_tensor_.ptr<char>(), obj.get()->mllm_tensor_.bytes()};
  });

  // Tensor operations bindings
  refl::GlobalDef().def("mllm.Tensor.alloc", [](const mllm::ffi::Tensor& obj) -> mllm::ffi::Tensor {
    auto tensor = obj.get()->mllm_tensor_;
    tensor.alloc();
    return mllm::ffi::Tensor(tensor);
  });
  refl::GlobalDef().def("mllm.zeros",
                        [](const tvm::ffi::Shape& shape, const ::mllm::ffi::DType& dtype,
                           const ::mllm::ffi::Device& device) -> mllm::ffi::Tensor {
                          ::mllm::Tensor::shape_t mllm_shape;
                          for (int64_t i : shape) { mllm_shape.push_back(i); }
                          auto tensor = ::mllm::Tensor::zeros(mllm_shape, dtype->dtype, device->device);
                          return ::mllm::ffi::Tensor(tensor);
                        });
  refl::GlobalDef().def("mllm.ones",
                        [](const tvm::ffi::Shape& shape, const ::mllm::ffi::DType& dtype,
                           const ::mllm::ffi::Device& device) -> mllm::ffi::Tensor {
                          ::mllm::Tensor::shape_t mllm_shape;
                          for (int64_t i : shape) { mllm_shape.push_back(i); }
                          auto tensor = ::mllm::Tensor::ones(mllm_shape, dtype->dtype, device->device);
                          return ::mllm::ffi::Tensor(tensor);
                        });
  refl::GlobalDef().def("mllm.arange",
                        [](float start, float end, float step, const ::mllm::ffi::DType& dtype,
                           const ::mllm::ffi::Device& device) -> mllm::ffi::Tensor {
                          auto tensor = ::mllm::Tensor::arange(start, end, step, dtype->dtype, device->device);
                          return ::mllm::ffi::Tensor(tensor);
                        });
  refl::GlobalDef().def("mllm.random",
                        [](const tvm::ffi::Shape& shape, float start, float end, const ::mllm::ffi::DType& dtype,
                           const ::mllm::ffi::Device& device) -> mllm::ffi::Tensor {
                          ::mllm::Tensor::shape_t mllm_shape;
                          for (int64_t i : shape) { mllm_shape.push_back(i); }
                          auto tensor = ::mllm::Tensor::random(mllm_shape, start, end, dtype->dtype, device->device);
                          return ::mllm::ffi::Tensor(tensor);
                        });

  // Binary operations with tensor
  refl::GlobalDef().def("mllm.Tensor.add", [](const mllm::ffi::Tensor& lhs, const mllm::ffi::Tensor& rhs) -> mllm::ffi::Tensor {
    auto lhs_tensor = lhs.get()->mllm_tensor_;
    auto rhs_tensor = rhs.get()->mllm_tensor_;
    return mllm::ffi::Tensor(lhs_tensor + rhs_tensor);
  });
  refl::GlobalDef().def("mllm.Tensor.sub", [](const mllm::ffi::Tensor& lhs, const mllm::ffi::Tensor& rhs) -> mllm::ffi::Tensor {
    auto lhs_tensor = lhs.get()->mllm_tensor_;
    auto rhs_tensor = rhs.get()->mllm_tensor_;
    return mllm::ffi::Tensor(lhs_tensor - rhs_tensor);
  });
  refl::GlobalDef().def("mllm.Tensor.mul", [](const mllm::ffi::Tensor& lhs, const mllm::ffi::Tensor& rhs) -> mllm::ffi::Tensor {
    auto lhs_tensor = lhs.get()->mllm_tensor_;
    auto rhs_tensor = rhs.get()->mllm_tensor_;
    return mllm::ffi::Tensor(lhs_tensor * rhs_tensor);
  });
  refl::GlobalDef().def("mllm.Tensor.div", [](const mllm::ffi::Tensor& lhs, const mllm::ffi::Tensor& rhs) -> mllm::ffi::Tensor {
    auto lhs_tensor = lhs.get()->mllm_tensor_;
    auto rhs_tensor = rhs.get()->mllm_tensor_;
    return mllm::ffi::Tensor(lhs_tensor / rhs_tensor);
  });

  // Binary operations with scalar
  refl::GlobalDef().def("mllm.Tensor.add_scalar", [](const mllm::ffi::Tensor& lhs, float rhs) -> mllm::ffi::Tensor {
    auto result = lhs.get()->mllm_tensor_;
    result = result + rhs;
    return mllm::ffi::Tensor(result);
  });
  refl::GlobalDef().def("mllm.Tensor.sub_scalar", [](const mllm::ffi::Tensor& lhs, float rhs) -> mllm::ffi::Tensor {
    auto result = lhs.get()->mllm_tensor_;
    result = result - rhs;
    return mllm::ffi::Tensor(result);
  });
  refl::GlobalDef().def("mllm.Tensor.mul_scalar", [](const mllm::ffi::Tensor& lhs, float rhs) -> mllm::ffi::Tensor {
    auto result = lhs.get()->mllm_tensor_;
    result = result * rhs;
    return mllm::ffi::Tensor(result);
  });
  refl::GlobalDef().def("mllm.Tensor.div_scalar", [](const mllm::ffi::Tensor& lhs, float rhs) -> mllm::ffi::Tensor {
    auto result = lhs.get()->mllm_tensor_;
    result = result / rhs;
    return mllm::ffi::Tensor(result);
  });

  // Unary operations
  refl::GlobalDef().def("mllm.Tensor.abs", [](const mllm::ffi::Tensor& obj) -> mllm::ffi::Tensor {
    auto result = obj.get()->mllm_tensor_;
    return mllm::ffi::Tensor(result.abs());
  });
  refl::GlobalDef().def("mllm.Tensor.neg", [](const mllm::ffi::Tensor& obj) -> mllm::ffi::Tensor {
    auto result = obj.get()->mllm_tensor_;
    return mllm::ffi::Tensor(-result);
  });
  refl::GlobalDef().def("mllm.Tensor.clip",
                        [](const mllm::ffi::Tensor& obj, float min_val, float max_val) -> mllm::ffi::Tensor {
                          auto result = obj.get()->mllm_tensor_;
                          return mllm::ffi::Tensor(result.clip(min_val, max_val));
                        });

  // Reduction operations
  refl::GlobalDef().def("mllm.Tensor.min", [](const mllm::ffi::Tensor& obj, int32_t dim, bool keep_dim) -> mllm::ffi::Tensor {
    auto result = obj.get()->mllm_tensor_;
    return mllm::ffi::Tensor(result.min(dim, keep_dim));
  });

  refl::GlobalDef().def("mllm.Tensor.max", [](const mllm::ffi::Tensor& obj, int32_t dim, bool keep_dim) -> mllm::ffi::Tensor {
    auto result = obj.get()->mllm_tensor_;
    return mllm::ffi::Tensor(result.max(dim, keep_dim));
  });

  refl::GlobalDef().def("mllm.Tensor.sum", [](const mllm::ffi::Tensor& obj, int32_t dim, bool keep_dim) -> mllm::ffi::Tensor {
    auto result = obj.get()->mllm_tensor_;
    return mllm::ffi::Tensor(result.sum(dim, keep_dim));
  });

  refl::GlobalDef().def("mllm.Tensor.mean", [](const mllm::ffi::Tensor& obj, int32_t dim, bool keep_dim) -> mllm::ffi::Tensor {
    auto result = obj.get()->mllm_tensor_;
    return mllm::ffi::Tensor(result.mean(dim, keep_dim));
  });

  // Shape operations
  refl::GlobalDef().def("mllm.Tensor.transpose", [](const mllm::ffi::Tensor& obj, int dim0, int dim1) -> mllm::ffi::Tensor {
    auto result = obj.get()->mllm_tensor_;
    return mllm::ffi::Tensor(result.transpose(dim0, dim1));
  });
  refl::GlobalDef().def("mllm.Tensor.T", [](const mllm::ffi::Tensor& obj) -> mllm::ffi::Tensor {
    auto result = obj.get()->mllm_tensor_;
    return mllm::ffi::Tensor(result.T());
  });

  refl::GlobalDef().def("mllm.Tensor.view",
                        [](const mllm::ffi::Tensor& obj, const tvm::ffi::Shape& indicies) -> mllm::ffi::Tensor {
                          ::mllm::Tensor::shape_t mllm_indicies;
                          for (int64_t i : indicies) { mllm_indicies.push_back(i); }
                          auto result = obj.get()->mllm_tensor_;
                          return mllm::ffi::Tensor(result.view(mllm_indicies));
                        });
  refl::GlobalDef().def("mllm.Tensor.unsqueeze", [](const mllm::ffi::Tensor& obj, int32_t dim) -> mllm::ffi::Tensor {
    auto result = obj.get()->mllm_tensor_;
    return mllm::ffi::Tensor(result.unsqueeze(dim));
  });
  refl::GlobalDef().def("mllm.Tensor.squeeze", [](const mllm::ffi::Tensor& obj, int32_t dim) -> mllm::ffi::Tensor {
    auto result = obj.get()->mllm_tensor_;
    return mllm::ffi::Tensor(result.squeeze(dim));
  });
  refl::GlobalDef().def("mllm.Tensor.permute",
                        [](const mllm::ffi::Tensor& obj, const tvm::ffi::Shape& indices) -> mllm::ffi::Tensor {
                          ::mllm::Tensor::shape_t mllm_indices;
                          for (int64_t i : indices) { mllm_indices.push_back(i); }
                          auto result = obj.get()->mllm_tensor_;
                          return mllm::ffi::Tensor(result.permute(mllm_indices));
                        });
  refl::GlobalDef().def("mllm.Tensor.contiguous", [](const mllm::ffi::Tensor& obj) -> mllm::ffi::Tensor {
    auto result = obj.get()->mllm_tensor_;
    return mllm::ffi::Tensor(result.contiguous());
  });
  refl::GlobalDef().def("mllm.Tensor.clone", [](const mllm::ffi::Tensor& obj) -> mllm::ffi::Tensor {
    auto result = obj.get()->mllm_tensor_;
    return mllm::ffi::Tensor(result.clone());
  });
  refl::GlobalDef().def("mllm.Tensor.repeat",
                        [](const mllm::ffi::Tensor& obj, int32_t multiplier, int32_t dim) -> mllm::ffi::Tensor {
                          auto result = obj.get()->mllm_tensor_;
                          return mllm::ffi::Tensor(result.repeat(multiplier, dim));
                        });

  // Device and dtype conversion
  refl::GlobalDef().def("mllm.Tensor.to_device",
                        [](const mllm::ffi::Tensor& obj, const ::mllm::ffi::Device& device) -> mllm::ffi::Tensor {
                          auto result = obj.get()->mllm_tensor_;
                          return mllm::ffi::Tensor(result.to(device->device));
                        });
  refl::GlobalDef().def("mllm.Tensor.to_dtype",
                        [](const mllm::ffi::Tensor& obj, const ::mllm::ffi::DType& dtype) -> mllm::ffi::Tensor {
                          auto result = obj.get()->mllm_tensor_;
                          return mllm::ffi::Tensor(result.to(dtype->dtype));
                        });
  refl::GlobalDef().def("mllm.Tensor.cpu", [](const mllm::ffi::Tensor& obj) -> mllm::ffi::Tensor {
    auto result = obj.get()->mllm_tensor_;
    return mllm::ffi::Tensor(result.cpu());
  });
  refl::GlobalDef().def("mllm.Tensor.cuda", [](const mllm::ffi::Tensor& obj) -> mllm::ffi::Tensor {
    auto result = obj.get()->mllm_tensor_;
    return mllm::ffi::Tensor(result.cuda());
  });

  // Property accessors
  refl::GlobalDef().def("mllm.Tensor.get_name",
                        [](const mllm::ffi::Tensor& obj) -> std::string { return obj.get()->mllm_tensor_.name(); });
  refl::GlobalDef().def("mllm.Tensor.set_name", [](const mllm::ffi::Tensor& obj, const std::string& name) -> mllm::ffi::Tensor {
    auto tensor = obj.get()->mllm_tensor_;
    tensor.setName(name);
    return mllm::ffi::Tensor(tensor);
  });
  refl::GlobalDef().def("mllm.Tensor.numel",
                        [](const mllm::ffi::Tensor& obj) -> size_t { return obj.get()->mllm_tensor_.numel(); });
  refl::GlobalDef().def("mllm.Tensor.rank",
                        [](const mllm::ffi::Tensor& obj) -> size_t { return obj.get()->mllm_tensor_.rank(); });
  refl::GlobalDef().def("mllm.Tensor.is_contiguous",
                        [](const mllm::ffi::Tensor& obj) -> bool { return obj.get()->mllm_tensor_.isContiguous(); });
}

//===----------------------------------------------------------------------===//
// REGISTER: NN Functions.
//===----------------------------------------------------------------------===//
TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;

  refl::GlobalDef().def("mllm.matmul_impl_default", []() -> int { return (int)(::mllm::aops::MatMulOpType::kDefault); });
  refl::GlobalDef().def("mllm.matmul_impl_gguf", []() -> int { return (int)(::mllm::aops::MatMulOpType::kGGUF); });
  refl::GlobalDef().def("mllm.matmul_impl_blas", []() -> int { return (int)(::mllm::aops::MatMulOpType::kBLAS); });
  refl::GlobalDef().def("mllm.matmul_impl_mllmblas", []() -> int { return (int)(::mllm::aops::MatMulOpType::kMllmBlas); });
  refl::GlobalDef().def("mllm.nn.functional.matmul",
                        [](const mllm::ffi::Tensor& lhs, const mllm::ffi::Tensor& rhs, bool transpose_A, bool transpose_B,
                           int type) -> ::mllm::ffi::Tensor {
                          auto ll = lhs.get()->mllm_tensor_;
                          auto rr = rhs.get()->mllm_tensor_;
                          return ::mllm::ffi::Tensor{::mllm::nn::functional::matmul(ll, rr, transpose_A, transpose_B,
                                                                                    (::mllm::aops::MatMulOpType)type)};
                        });
}

//===----------------------------------------------------------------------===//
// REGISTER: BaseOp Functions.
//===----------------------------------------------------------------------===//
TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;

  refl::ObjectDef<::mllm::ffi::BaseOpObj>();
  refl::ObjectDef<::mllm::ffi::ParameterFileObj>();
  refl::GlobalDef().def("mllm.BaseOp.load", [](const mllm::ffi::BaseOp& self, const mllm::ffi::ParameterFile& obj) -> void {
    self.get()->op_ptr_->load(obj.get()->pf_ptr_);
  });
}

//===----------------------------------------------------------------------===//
// REGISTER: Service Functions.
//===----------------------------------------------------------------------===//
TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;

  refl::ObjectDef<::mllm::ffi::SessionObj>();
  refl::GlobalDef().def("mllm.service.startService",
                        [](int work_threads = 1) -> void { ::mllm::service::startService(work_threads); });
  refl::GlobalDef().def("mllm.service.stopService", []() -> void { ::mllm::service::stopService(); });
  refl::GlobalDef().def("mllm.service.sendRequest",
                        [](const std::string& json_str) -> void { ::mllm::service::sendRequest(json_str); });
  refl::GlobalDef().def("mllm.service.getResponse",
                        [](const std::string& id) -> std::string { return ::mllm::service::getResponse(id); });
  refl::GlobalDef().def("mllm.service.insertSession",
                        [](const std::string& session_id, const mllm::ffi::Session& session) -> void {
                          ::mllm::service::insertSession(session_id, session.get()->session_ptr_);
                        });
}

//===----------------------------------------------------------------------===//
// REGISTER: _Context Functions.
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// REGISTER: Quantize && Packing Functions.
//===----------------------------------------------------------------------===//
TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def(
      "mllm.quantize_pack.KaiLinear_f32_qai8dxp_qsi4c32p_mxk_nxk",
      [](const std::string& tile_cfg_name, const mllm::ffi::Tensor& ffi_weight,
         const mllm::ffi::Tensor& ffi_bias) -> mllm::ffi::Tensor {
        auto weight = ffi_weight.get()->mllm_tensor_;
        auto bias = ffi_bias.get()->mllm_tensor_;

        auto weight_shape = weight.shape();
        if (weight_shape.size() != 2 || weight_shape[0] <= 0 || weight_shape[1] <= 0 || weight.dtype() != mllm::kFloat32) {
          throw std::invalid_argument("KAI W4A32 packing requires a non-empty rank-2 float32 weight tensor");
        }
        auto out_channels = weight_shape[0];
        auto in_channels = weight_shape[1];
        if (bias) {
          auto bias_shape = bias.shape();
          if (bias_shape.size() != 1 || bias_shape[0] != out_channels || bias.dtype() != mllm::kFloat32) {
            throw std::invalid_argument("KAI W4A32 bias must be a float32 vector matching the output channels");
          }
        }

        // pack_rhs_size return byte size.
        const auto new_weights_size = ::mllm::cpu::common::kaiW4A32PackedSize(out_channels, in_channels, tile_cfg_name);
        if (new_weights_size > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
          throw std::overflow_error("KAI W4A32 packed tensor exceeds the supported tensor dimension");
        }

        // NOTE:
        // We used a flatter byte buffer to represent the packed weight.
        // The packed weight can't be read or manipulated as a normal tensor.
        mllm::Tensor new_weights = mllm::Tensor::empty({static_cast<int>(new_weights_size)}, mllm::kByte, mllm::kCPU).alloc();

        // Perform quantize
        ::mllm::cpu::common::kaiW4A32QuantizeAndPack(new_weights.ptr<mllm::mllm_byte_t>(), weight.ptr<mllm::mllm_fp32_t>(),
                                                     bias ? bias.ptr<mllm::mllm_fp32_t>() : nullptr, out_channels, in_channels,
                                                     tile_cfg_name);

        // Assign new weights to the linear op
        new_weights.setName(weight.name());

        return mllm::ffi::Tensor(new_weights);
      });

  refl::GlobalDef().def(
      "mllm.quantize_pack.KaiLinear_f32_qai8dxp_qsi4c32p_mxk_nxk_prequant",
      [](const std::string& tile_cfg_name, const mllm::ffi::Tensor& ffi_qweight, const mllm::ffi::Tensor& ffi_scales,
         const mllm::ffi::Tensor& ffi_bias) -> mllm::ffi::Tensor {
        auto qweight = ffi_qweight.get()->mllm_tensor_;
        auto scales = ffi_scales.get()->mllm_tensor_;
        auto bias = ffi_bias.get()->mllm_tensor_;

        auto qweight_shape = qweight.shape();
        if (qweight_shape.size() != 2 || qweight_shape[0] <= 0 || qweight_shape[1] <= 0 || qweight.dtype() != mllm::kInt8) {
          throw std::invalid_argument("KAI W4A32 pre-quantized packing requires a non-empty rank-2 int8 qweight tensor");
        }
        const auto out_channels = qweight_shape[0];
        const auto in_channels = qweight_shape[1];
        if ((in_channels % 32) != 0) {
          throw std::invalid_argument("KAI W4A32 pre-quantized packing requires in_channels divisible by 32");
        }
        auto scales_shape = scales.shape();
        if (scales_shape.size() != 2 || scales_shape[0] != out_channels || scales_shape[1] != in_channels / 32
            || scales.dtype() != mllm::kUInt16) {
          throw std::invalid_argument("KAI W4A32 pre-quantized scales must be uint16 [out_channels, in_channels / 32]");
        }
        if (bias) {
          auto bias_shape = bias.shape();
          if (bias_shape.size() != 1 || bias_shape[0] != out_channels || bias.dtype() != mllm::kFloat32) {
            throw std::invalid_argument("KAI W4A32 bias must be a float32 vector matching the output channels");
          }
        }

        const auto new_weights_size = ::mllm::cpu::common::kaiW4A32PackedSize(out_channels, in_channels, tile_cfg_name);
        if (new_weights_size > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
          throw std::overflow_error("KAI W4A32 packed tensor exceeds the supported tensor dimension");
        }

        mllm::Tensor new_weights = mllm::Tensor::empty({static_cast<int>(new_weights_size)}, mllm::kByte, mllm::kCPU).alloc();
        ::mllm::cpu::common::kaiW4A32PackPreQuantized(
            new_weights.ptr<mllm::mllm_byte_t>(), qweight.ptr<mllm::mllm_int8_t>(), scales.ptr<mllm::mllm_uint16_t>(),
            bias ? bias.ptr<mllm::mllm_fp32_t>() : nullptr, out_channels, in_channels, tile_cfg_name);
        new_weights.setName(qweight.name());
        return mllm::ffi::Tensor(new_weights);
      });

  refl::GlobalDef().def(
      "mllm.quantize_pack.KaiLinear_f32_qsi8d32p_qai4c32p_mxk_nxk",
      [](const std::string& tile_cfg_name, const mllm::ffi::Tensor& ffi_weight,
         const mllm::ffi::Tensor& ffi_bias) -> mllm::ffi::Tensor {
        auto weight = ffi_weight.get()->mllm_tensor_;
        auto bias = ffi_bias.get()->mllm_tensor_;

        auto weight_shape = weight.shape();
        if (weight_shape.size() != 2 || weight_shape[0] <= 0 || weight_shape[1] <= 0 || weight.dtype() != mllm::kFloat32) {
          throw std::invalid_argument("KAI qai4c32p packing requires a non-empty rank-2 float32 weight tensor");
        }
        const auto out_channels = weight_shape[0];
        const auto in_channels = weight_shape[1];
        if (bias) {
          auto bias_shape = bias.shape();
          if (bias_shape.size() != 1 || bias_shape[0] != out_channels || bias.dtype() != mllm::kFloat32) {
            throw std::invalid_argument("KAI qai4c32p bias must be a float32 vector matching the output channels");
          }
        }

        const auto new_weights_size = ::mllm::cpu::common::kaiQai4c32pPackedSize(out_channels, in_channels, tile_cfg_name);
        if (new_weights_size > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
          throw std::overflow_error("KAI qai4c32p packed tensor exceeds the supported tensor dimension");
        }
        mllm::Tensor new_weights = mllm::Tensor::empty({static_cast<int>(new_weights_size)}, mllm::kByte, mllm::kCPU).alloc();
        ::mllm::cpu::common::kaiQai4c32pQuantizeAndPack(new_weights.ptr<mllm::mllm_byte_t>(), weight.ptr<mllm::mllm_fp32_t>(),
                                                        bias ? bias.ptr<mllm::mllm_fp32_t>() : nullptr, out_channels,
                                                        in_channels, tile_cfg_name);
        new_weights.setName(weight.name());
        return mllm::ffi::Tensor(new_weights);
      });

  refl::GlobalDef().def(
      "mllm.quantize_pack.KaiLinear_f32_qsi8d32p_qai4c32p_mxk_nxk_prequant",
      [](const std::string& tile_cfg_name, const mllm::ffi::Tensor& ffi_qweight, const mllm::ffi::Tensor& ffi_scales,
         const mllm::ffi::Tensor& ffi_offsets, const mllm::ffi::Tensor& ffi_bias) -> mllm::ffi::Tensor {
        auto qweight = ffi_qweight.get()->mllm_tensor_;
        auto scales = ffi_scales.get()->mllm_tensor_;
        auto offsets = ffi_offsets.get()->mllm_tensor_;
        auto bias = ffi_bias.get()->mllm_tensor_;

        auto qweight_shape = qweight.shape();
        if (qweight_shape.size() != 2 || qweight_shape[0] <= 0 || qweight_shape[1] <= 0 || qweight.dtype() != mllm::kInt8) {
          throw std::invalid_argument("KAI qai4c32p pre-quantized packing requires a non-empty rank-2 int8 qweight tensor");
        }
        const auto out_channels = qweight_shape[0];
        const auto in_channels = qweight_shape[1];
        if ((in_channels % 32) != 0) {
          throw std::invalid_argument("KAI qai4c32p pre-quantized packing requires in_channels divisible by 32");
        }
        auto scales_shape = scales.shape();
        if (scales_shape.size() != 2 || scales_shape[0] != out_channels || scales_shape[1] != in_channels / 32
            || scales.dtype() != mllm::kFloat32) {
          throw std::invalid_argument("KAI qai4c32p pre-quantized scales must be float32 [out_channels, in_channels / 32]");
        }
        auto offsets_shape = offsets.shape();
        if (offsets_shape.size() != 2 || offsets_shape[0] != out_channels || offsets_shape[1] != in_channels / 32
            || offsets.dtype() != mllm::kFloat32) {
          throw std::invalid_argument("KAI qai4c32p pre-quantized offsets must be float32 [out_channels, in_channels / 32]");
        }
        if (bias) {
          auto bias_shape = bias.shape();
          if (bias_shape.size() != 1 || bias_shape[0] != out_channels || bias.dtype() != mllm::kFloat32) {
            throw std::invalid_argument("KAI qai4c32p bias must be a float32 vector matching the output channels");
          }
        }

        const auto new_weights_size = ::mllm::cpu::common::kaiQai4c32pPackedSize(out_channels, in_channels, tile_cfg_name);
        if (new_weights_size > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
          throw std::overflow_error("KAI qai4c32p packed tensor exceeds the supported tensor dimension");
        }
        mllm::Tensor new_weights = mllm::Tensor::empty({static_cast<int>(new_weights_size)}, mllm::kByte, mllm::kCPU).alloc();
        ::mllm::cpu::common::kaiQai4c32pPackPreQuantized(
            new_weights.ptr<mllm::mllm_byte_t>(), qweight.ptr<mllm::mllm_int8_t>(), scales.ptr<mllm::mllm_fp32_t>(),
            offsets.ptr<mllm::mllm_fp32_t>(), bias ? bias.ptr<mllm::mllm_fp32_t>() : nullptr, out_channels, in_channels,
            tile_cfg_name);
        new_weights.setName(qweight.name());
        return mllm::ffi::Tensor(new_weights);
      });
}
