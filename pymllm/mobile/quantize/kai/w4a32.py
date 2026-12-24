# Copyright (c) MLLM Team.
# Licensed under the MIT License.
from typing import Dict
import tvm_ffi
from ...ffi import (
    from_numpy,
    from_torch,
    Tensor,
    MLLM_FIND_NUMPY_AVAILABLE,
    MLLM_FIND_TORCH_AVAILABLE,
)
from ..quantize_pass import QuantizeBasePass, QuantizePlanPayload
from ..gptq.gptq import PreQuantizedKaiAsymTensor, PreQuantizedKaiTensor

if MLLM_FIND_TORCH_AVAILABLE:
    import torch
if MLLM_FIND_NUMPY_AVAILABLE:
    import numpy as np


class W4A32KAIQuantizePass(QuantizeBasePass):
    def __init__(self):
        super().__init__()

    def prepare(
        self, quantize_config, tensor_dict: Dict, **kwargs
    ) -> QuantizePlanPayload:
        replace: bool = quantize_config["replace"]
        rename: str = quantize_config.get("rename")

        if len(tensor_dict) not in (1, 2):
            raise ValueError("KAI W4A32 expects one weight and an optional bias")
        weight_keys = [key for key in tensor_dict if key.endswith(".weight")]
        bias_keys = [key for key in tensor_dict if key.endswith(".bias")]
        if len(weight_keys) != 1:
            raise ValueError("KAI W4A32 expects exactly one weight tensor")
        if len(bias_keys) > 1 or set(weight_keys + bias_keys) != set(tensor_dict):
            raise ValueError("KAI W4A32 accepts only one weight and an optional bias")
        if not replace and not rename:
            raise ValueError("KAI W4A32 requires a non-empty rename when replace=false")

        raw_weight = tensor_dict[weight_keys[0]]
        if isinstance(raw_weight, PreQuantizedKaiTensor):
            actual_shape = list(raw_weight.qweight.shape)
        else:
            actual_shape = list(raw_weight.shape)
        if len(actual_shape) != 2 or any(dimension <= 0 for dimension in actual_shape):
            raise ValueError("KAI W4A32 weight must be a non-empty rank-2 tensor")
        expected_shape = quantize_config.get("shape")
        if expected_shape is not None and list(expected_shape) != actual_shape:
            raise ValueError(
                f"KAI W4A32 expected weight shape {expected_shape}, got {actual_shape}"
            )
        if bias_keys and list(tensor_dict[bias_keys[0]].shape) != [actual_shape[0]]:
            raise ValueError(
                "KAI W4A32 bias shape must match the weight output channels"
            )
        if (
            isinstance(raw_weight, PreQuantizedKaiTensor)
            and raw_weight.bias is not None
            and list(raw_weight.bias.shape) != [actual_shape[0]]
        ):
            raise ValueError(
                "KAI W4A32 pre-quantized bias shape must match the weight output channels"
            )

        ret = QuantizePlanPayload()
        ret.inputs_num = len(tensor_dict)
        ret.inputs_dict = tensor_dict

        output_name = rename if rename else weight_keys[0]
        ret.outputs_num = 1
        ret.outputs_dict = {output_name: None}
        return ret

    def match(self, quantize_config, tensor_dict: Dict, **kwargs) -> bool:
        if quantize_config.get("quant_method") != "kai":
            return False
        if quantize_config.get("kai_matmul_triplet") != "f32_qai8dxp_qsi4c32p":
            return False
        if quantize_config.get("kai_matmul_layout") != "mxk_nxk":
            return False
        return True

    def run(self, quantize_config, tensor_dict: Dict, **kwargs) -> Dict:
        tile_cfg_name = quantize_config["kai_matmul_tile_cfg"]
        rename: str = quantize_config.get("rename")

        weight_keys = [k for k in tensor_dict if k.endswith(".weight")]
        bias_keys = [k for k in tensor_dict if k.endswith(".bias")]
        if len(weight_keys) != 1 or len(bias_keys) > 1:
            raise ValueError(
                "KAI W4A32 expects exactly one weight and at most one bias"
            )
        w_key = weight_keys[0]
        raw_weight = tensor_dict[w_key]

        if isinstance(raw_weight, PreQuantizedKaiTensor):
            qweight_t: Tensor = from_numpy(
                np.ascontiguousarray(raw_weight.qweight, dtype=np.int8)
            )
            qweight_t.set_name(w_key)
            scales_t: Tensor = from_numpy(
                np.ascontiguousarray(raw_weight.bf16_scales, dtype=np.uint16)
            )
            bias_t: Tensor = Tensor()
            if bias_keys:
                b_raw = tensor_dict[bias_keys[0]]
                if isinstance(b_raw, Tensor):
                    bias_t = b_raw
                elif MLLM_FIND_TORCH_AVAILABLE and isinstance(b_raw, torch.Tensor):
                    bias_t = from_torch(b_raw.to(torch.float32).contiguous())
                else:
                    bias_t = from_numpy(np.ascontiguousarray(b_raw, dtype=np.float32))
            elif raw_weight.bias is not None:
                bias_t = from_numpy(
                    np.ascontiguousarray(raw_weight.bias, dtype=np.float32)
                )

            packed: Tensor = tvm_ffi.get_global_func(
                "mllm.quantize_pack.KaiLinear_f32_qai8dxp_qsi4c32p_mxk_nxk_prequant"
            )(tile_cfg_name, qweight_t, scales_t, bias_t)
            output_name = rename if rename else packed.name
            if output_name != packed.name:
                packed.set_name(output_name)
            return {output_name: packed}

        normalized_tensor_dict = {}

        # Preprocess
        for k, v in tensor_dict.items():
            if isinstance(v, Tensor):
                normalized_tensor_dict.update({k: v})
            elif MLLM_FIND_TORCH_AVAILABLE and isinstance(v, torch.Tensor):
                tmp_v: Tensor = from_torch(v.to(torch.float32))
                tmp_v.set_name(k)
                normalized_tensor_dict.update({k: tmp_v})
            elif MLLM_FIND_NUMPY_AVAILABLE and isinstance(v, np.ndarray):
                tmp_v: Tensor = from_numpy(v.astype(np.float32, copy=False))
                tmp_v.set_name(k)
                normalized_tensor_dict.update({k: tmp_v})
            else:
                raise TypeError(
                    f"KAI W4A32 does not support tensor type {type(v).__name__} for {k}"
                )

        weight: Tensor = normalized_tensor_dict[w_key]
        bias: Tensor = normalized_tensor_dict[bias_keys[0]] if bias_keys else Tensor()
        weight = tvm_ffi.get_global_func(
            "mllm.quantize_pack.KaiLinear_f32_qai8dxp_qsi4c32p_mxk_nxk"
        )(tile_cfg_name, weight, bias)

        output_name = rename if rename else weight.name
        if output_name != weight.name:
            weight.set_name(output_name)
        return {output_name: weight}


class W4A32KAIAsymQuantizePass(QuantizeBasePass):
    """Packs asymmetric block-32 INT4 weights for KleidiAI f32_qsi8d32p_qai4c32p."""

    def __init__(self):
        super().__init__()

    def prepare(
        self, quantize_config, tensor_dict: Dict, **kwargs
    ) -> QuantizePlanPayload:
        replace: bool = quantize_config["replace"]
        rename: str = quantize_config.get("rename")

        if len(tensor_dict) not in (1, 2):
            raise ValueError("KAI qai4c32p expects one weight and an optional bias")
        weight_keys = [key for key in tensor_dict if key.endswith(".weight")]
        bias_keys = [key for key in tensor_dict if key.endswith(".bias")]
        if len(weight_keys) != 1:
            raise ValueError("KAI qai4c32p expects exactly one weight tensor")
        if len(bias_keys) > 1 or set(weight_keys + bias_keys) != set(tensor_dict):
            raise ValueError("KAI qai4c32p accepts only one weight and an optional bias")
        if not replace and not rename:
            raise ValueError("KAI qai4c32p requires a non-empty rename when replace=false")

        raw_weight = tensor_dict[weight_keys[0]]
        actual_shape = (
            list(raw_weight.qweight.shape)
            if isinstance(raw_weight, PreQuantizedKaiAsymTensor)
            else list(raw_weight.shape)
        )
        if len(actual_shape) != 2 or any(dimension <= 0 for dimension in actual_shape):
            raise ValueError("KAI qai4c32p weight must be a non-empty rank-2 tensor")
        expected_shape = quantize_config.get("shape")
        if expected_shape is not None and list(expected_shape) != actual_shape:
            raise ValueError(
                f"KAI qai4c32p expected weight shape {expected_shape}, got {actual_shape}"
            )
        if bias_keys and list(tensor_dict[bias_keys[0]].shape) != [actual_shape[0]]:
            raise ValueError(
                "KAI qai4c32p bias shape must match the weight output channels"
            )

        ret = QuantizePlanPayload()
        ret.inputs_num = len(tensor_dict)
        ret.inputs_dict = tensor_dict
        output_name = rename if rename else weight_keys[0]
        ret.outputs_num = 1
        ret.outputs_dict = {output_name: None}
        return ret

    def match(self, quantize_config, tensor_dict: Dict, **kwargs) -> bool:
        if quantize_config.get("quant_method") != "kai":
            return False
        if quantize_config.get("kai_matmul_triplet") != "f32_qsi8d32p_qai4c32p":
            return False
        if quantize_config.get("kai_matmul_layout") != "mxk_nxk":
            return False
        return True

    def run(self, quantize_config, tensor_dict: Dict, **kwargs) -> Dict:
        tile_cfg_name = quantize_config["kai_matmul_tile_cfg"]
        rename: str = quantize_config.get("rename")

        weight_keys = [k for k in tensor_dict if k.endswith(".weight")]
        bias_keys = [k for k in tensor_dict if k.endswith(".bias")]
        if len(weight_keys) != 1 or len(bias_keys) > 1:
            raise ValueError("KAI qai4c32p expects exactly one weight and at most one bias")
        w_key = weight_keys[0]
        raw_weight = tensor_dict[w_key]

        if isinstance(raw_weight, PreQuantizedKaiAsymTensor):
            qweight_t: Tensor = from_numpy(
                np.ascontiguousarray(raw_weight.qweight, dtype=np.int8)
            )
            qweight_t.set_name(w_key)
            scales_t: Tensor = from_numpy(
                np.ascontiguousarray(raw_weight.scales, dtype=np.float32)
            )
            offsets_t: Tensor = from_numpy(
                np.ascontiguousarray(raw_weight.offsets, dtype=np.float32)
            )
            bias_t: Tensor = Tensor()
            if bias_keys:
                b_raw = tensor_dict[bias_keys[0]]
                if isinstance(b_raw, Tensor):
                    bias_t = b_raw
                elif MLLM_FIND_TORCH_AVAILABLE and isinstance(b_raw, torch.Tensor):
                    bias_t = from_torch(b_raw.to(torch.float32).contiguous())
                else:
                    bias_t = from_numpy(np.ascontiguousarray(b_raw, dtype=np.float32))
            elif raw_weight.bias is not None:
                bias_t = from_numpy(
                    np.ascontiguousarray(raw_weight.bias, dtype=np.float32)
                )

            packed: Tensor = tvm_ffi.get_global_func(
                "mllm.quantize_pack.KaiLinear_f32_qsi8d32p_qai4c32p_mxk_nxk_prequant"
            )(tile_cfg_name, qweight_t, scales_t, offsets_t, bias_t)
            output_name = rename if rename else packed.name
            if output_name != packed.name:
                packed.set_name(output_name)
            return {output_name: packed}

        normalized_tensor_dict = {}
        for k, v in tensor_dict.items():
            if isinstance(v, Tensor):
                normalized_tensor_dict[k] = v
            elif MLLM_FIND_TORCH_AVAILABLE and isinstance(v, torch.Tensor):
                tmp_v: Tensor = from_torch(v.to(torch.float32))
                tmp_v.set_name(k)
                normalized_tensor_dict[k] = tmp_v
            elif MLLM_FIND_NUMPY_AVAILABLE and isinstance(v, np.ndarray):
                tmp_v: Tensor = from_numpy(v.astype(np.float32, copy=False))
                tmp_v.set_name(k)
                normalized_tensor_dict[k] = tmp_v
            else:
                raise TypeError(
                    f"KAI qai4c32p does not support tensor type {type(v).__name__} for {k}"
                )

        weight: Tensor = normalized_tensor_dict[w_key]
        bias: Tensor = normalized_tensor_dict[bias_keys[0]] if bias_keys else Tensor()
        packed = tvm_ffi.get_global_func(
            "mllm.quantize_pack.KaiLinear_f32_qsi8d32p_qai4c32p_mxk_nxk"
        )(tile_cfg_name, weight, bias)
        output_name = rename if rename else packed.name
        if output_name != packed.name:
            packed.set_name(output_name)
        return {output_name: packed}
