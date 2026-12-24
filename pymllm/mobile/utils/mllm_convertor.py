# Copyright (c) MLLM Team.
# Licensed under the MIT License.

import json
import argparse
from pathlib import Path

from .. import convertor
from ..convertor.model_file_v2 import ModelFileV2
from ..quantize.solver import QuantizeSolver
from ..quantize.pipeline import (
    BUILTIN_QUANTIZE_PIPELINE,
    CALIBRATED_KAI_PIPELINE_METHODS,
)


def _load_calibrated_kai_params(args, method: str, asymmetric: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ..quantize.gptq import calibrate_and_quantize_kai_w4a32

    if not args.calib_text:
        raise ValueError(
            f"--pipeline {args.pipeline} requires --calib_text pointing to a UTF-8 calibration corpus"
        )
    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)

    tokenizer = AutoTokenizer.from_pretrained(args.input_path, local_files_only=True)
    text = Path(args.calib_text).read_text(encoding="utf-8")
    token_ids = tokenizer(
        text, return_tensors="pt", add_special_tokens=False
    ).input_ids[0]
    n_chunks = min(len(token_ids) // args.calib_seq_len, args.calib_samples)
    if n_chunks == 0:
        raise ValueError(
            f"Calibration text has only {len(token_ids)} tokens (< calib_seq_len={args.calib_seq_len})"
        )
    calib_batches = [
        token_ids[i * args.calib_seq_len : (i + 1) * args.calib_seq_len].unsqueeze(0)
        for i in range(n_chunks)
    ]
    if args.verbose:
        print(
            f"[mllm-quant] method={method} asymmetric={asymmetric} device={dev} calib={n_chunks}x{args.calib_seq_len}"
        )

    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        args.input_path,
        dtype=torch.float32,
        device_map={"": dev},
        local_files_only=True,
        use_kernels=False,
    )
    model.eval()

    with open(args.cfg_path) as f:
        cfg = json.load(f)
    quantize_lm_head = any("lm_head" in pattern for pattern in cfg)

    fp_params, prequant_params = calibrate_and_quantize_kai_w4a32(
        model,
        calib_batches,
        method=method,
        quantize_lm_head=quantize_lm_head,
        quarot_seed=args.quarot_seed,
        use_r2=not args.no_r2,
        asymmetric=asymmetric,
        verbose=args.verbose,
    )
    merged = {}
    merged.update(fp_params)
    merged.update(prequant_params)
    return merged


def main():
    parser = argparse.ArgumentParser(description="MLLM Model Converter")
    parser.add_argument(
        "--input_path", type=str, help="Path to input model file", required=True
    )
    parser.add_argument(
        "--output_path", type=str, help="Path to output model file", required=True
    )
    parser.add_argument("--model_name", type=str, help="Model name", required=True)
    parser.add_argument("--cfg_path", type=str, help="Quantization config file path")
    parser.add_argument(
        "--format",
        type=str,
        default="v2",
        choices=["v1", "v2"],
        help="Output format version (default: v2)",
    )
    parser.add_argument(
        "--pipeline",
        type=str,
        choices=sorted(BUILTIN_QUANTIZE_PIPELINE),
        help=f"Choose builtin pipeline in {BUILTIN_QUANTIZE_PIPELINE.keys()}",
    )
    parser.add_argument(
        "--include_prefix",
        action="append",
        default=[],
        help=(
            "Only convert parameters whose names start with this prefix. "
            "Repeat the option to keep multiple prefixes."
        ),
    )
    parser.add_argument(
        "--calib_text",
        type=str,
        default=None,
        help="UTF-8 calibration text file for calibrated KAI pipelines (quarot_gptq/awq_gptq/gptq)",
    )
    parser.add_argument(
        "--calib_samples",
        type=int,
        default=64,
        help="Maximum calibration sequences for GPTQ/AWQ (default: 64)",
    )
    parser.add_argument(
        "--calib_seq_len",
        type=int,
        default=1024,
        help="Sequence length per calibration sample (default: 1024)",
    )
    parser.add_argument(
        "--quarot_seed",
        type=int,
        default=42,
        help="Deterministic seed for QuaRot R1/R2 Hadamard signs (default: 42)",
    )
    parser.add_argument(
        "--no_r2",
        action="store_true",
        help="Disable per-head R2 rotation in w4a32_kai_quarot_gptq_pipeline",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Calibration device ('auto', 'cuda:0', 'cpu')",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")

    args = parser.parse_args()
    if args.format != "v2":
        parser.error("this converter entry point currently supports only --format v2")
    if args.cfg_path is not None and args.pipeline is None:
        parser.error("--cfg_path requires --pipeline")
    if args.pipeline in CALIBRATED_KAI_PIPELINE_METHODS and args.cfg_path is None:
        parser.error(f"--pipeline {args.pipeline} requires --cfg_path")
    if any(not prefix for prefix in args.include_prefix):
        parser.error("--include_prefix values must be non-empty")
    if args.verbose:
        print(f"Converting {args.input_path} to {args.output_path}")
        print(f"Output format: {args.format}")

    # Get params
    if args.pipeline in CALIBRATED_KAI_PIPELINE_METHODS:
        method, asymmetric = CALIBRATED_KAI_PIPELINE_METHODS[args.pipeline]
        params = _load_calibrated_kai_params(args, method, asymmetric)
    else:
        params = convertor.load_model(args.input_path, args.include_prefix)
        if args.include_prefix:
            if not params:
                parser.error(
                    "--include_prefix did not match any parameters; refusing to write an empty model"
                )
            if args.verbose:
                print(
                    f"Kept {len(params)} parameters matching prefixes: "
                    + ", ".join(args.include_prefix)
                )

    # Build pipeline
    if args.cfg_path is None and args.pipeline is not None and args.format == "v2":
        cfg = None
        pipeline: QuantizeSolver = BUILTIN_QUANTIZE_PIPELINE[args.pipeline]()
        old_param_size = len(params)
        new_param_size = pipeline.stream_quantize_params_size(cfg, params)
        print(f"Params Num: Before: {old_param_size}, After: {new_param_size}")
        pipeline.stream_quantize(
            cfg,
            params,
            writer=ModelFileV2(
                args.output_path,
                args.model_name,
                "Streaming",
                max_params_descriptor_buffer_num=new_param_size,
            ),
            cast_left_2_fp32=True,
            verbose=args.verbose,
        )
    elif args.cfg_path is None and args.pipeline is None and args.format == "v2":
        cfg = None
        pipeline: QuantizeSolver = BUILTIN_QUANTIZE_PIPELINE["_raw"]()
        old_param_size = len(params)
        new_param_size = pipeline.stream_quantize_params_size(cfg, params)
        print(f"Params Num: Before: {old_param_size}, After: {new_param_size}")
        pipeline.stream_quantize(
            cfg,
            params,
            writer=ModelFileV2(
                args.output_path,
                args.model_name,
                "Streaming",
                max_params_descriptor_buffer_num=new_param_size,
            ),
            cast_left_2_fp32=False,
            verbose=args.verbose,
        )
    elif (
        args.cfg_path is not None and args.pipeline is not None and args.format == "v2"
    ):
        cfg = None
        with open(args.cfg_path) as f:
            cfg = json.load(f)
        pipeline: QuantizeSolver = BUILTIN_QUANTIZE_PIPELINE[args.pipeline]()

        old_param_size = len(params)
        new_param_size = pipeline.stream_quantize_params_size(cfg, params)

        print(f"Params Num: Before: {old_param_size}, After: {new_param_size}")

        pipeline.stream_quantize(
            cfg,
            params,
            writer=ModelFileV2(
                args.output_path,
                args.model_name,
                "Streaming",
                max_params_descriptor_buffer_num=new_param_size,
            ),
            cast_left_2_fp32=True,
            verbose=args.verbose,
        )
    else:
        parser.error("unsupported converter configuration")


if __name__ == "__main__":
    main()
