# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Weight-only quantization for ONNX models.

Supports int8 (asymmetric, ORT-matching) and int4 (signed) block quantization
of MatMul weight initializers.  Optionally dequantizes the weights back into the model as fp32.
"""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

from torq.lab.logging import add_logging_args, configure_logging
from ._config import QuantizationConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class QuantizedWeight:
    """Result of quantizing a single weight tensor."""

    quantized: np.ndarray  # uint8 (int8) or int8 (int4), shape (K, N)
    scales: np.ndarray  # fp32, shape (n_blocks, N)
    zero_points: np.ndarray  # uint8 (int8) or int8 (int4), shape (n_blocks, N)
    block_size: int
    bits: int  # 4 or 8
    original_shape: tuple[int, ...]  # (K, N)


# ---------------------------------------------------------------------------
# Core quantization functions
# ---------------------------------------------------------------------------


def quantize_int8_asymmetric(
    weight: np.ndarray,
    block_size: int = 32,
) -> QuantizedWeight:
    """ORT-matching asymmetric uint8 block quantization.

    Blocks are along the K dimension (axis 0) of a (K, N) weight matrix.
    Internally the weight is transposed to (N, K) and reshaped into
    (N, n_blocks, block_size) — the same layout ORT ``MatMulNBits`` uses.

    Parameters
    ----------
    weight : (K, N) fp32 array
    block_size : number of elements per quantization block

    Returns
    -------
    QuantizedWeight with int8 quantized values, fp32 scales, int8 zero points.
    """
    weight = weight.astype(np.float32)
    K, N = weight.shape
    n_blocks = (K + block_size - 1) // block_size

    # Transpose to (N, K) and pad K to multiple of block_size
    w_t = weight.T
    pad_k = n_blocks * block_size - K
    if pad_k > 0:
        w_t = np.pad(w_t, ((0, 0), (0, pad_k)))
    w_blocked = w_t.reshape(N, n_blocks, block_size)

    w_min = w_blocked.min(axis=2, keepdims=True)
    w_max = w_blocked.max(axis=2, keepdims=True)

    scale = (w_max - w_min) / 255.0
    scale = np.maximum(scale, 1e-10)
    # Compute in uint8 space then convert to int8 (subtract 128)
    zp_u8 = np.round(-w_min / scale).clip(0, 255).astype(np.uint8)
    q_u8 = np.round(w_blocked / scale + zp_u8.astype(np.float32)).clip(0, 255).astype(
        np.uint8
    )
    # Convert to int8: int8 = uint8 - 128
    # (int8_q - int8_zp) * scale = (uint8_q - uint8_zp) * scale
    q = (q_u8.astype(np.int16) - 128).astype(np.int8)
    zp = (zp_u8.astype(np.int16) - 128).astype(np.int8)

    # Reshape back to (K, N) storage layout for DequantizeLinear axis=0
    q_kn = q.reshape(N, n_blocks * block_size)[:, :K].T.copy()  # (K, N) int8
    s_kn = scale.reshape(N, n_blocks).T.copy()  # (n_blocks, N) fp32
    zp_kn = zp.reshape(N, n_blocks).T.copy()  # (n_blocks, N) int8

    return QuantizedWeight(
        quantized=q_kn,
        scales=s_kn,
        zero_points=zp_kn,
        block_size=block_size,
        bits=8,
        original_shape=(K, N),
    )


def quantize_int4_signed(
    weight: np.ndarray,
    block_size: int = 32,
) -> QuantizedWeight:
    """Signed int4 [-8, 7] block quantization.

    Same block layout as :func:`quantize_int8_asymmetric` but with 15 levels
    instead of 255.

    Parameters
    ----------
    weight : (K, N) fp32 array
    block_size : number of elements per quantization block

    Returns
    -------
    QuantizedWeight with int8 quantized values (range [-8, 7]), fp32 scales,
    int8 zero points.
    """
    weight = weight.astype(np.float32)
    K, N = weight.shape
    n_blocks = (K + block_size - 1) // block_size

    w_t = weight.T
    pad_k = n_blocks * block_size - K
    if pad_k > 0:
        w_t = np.pad(w_t, ((0, 0), (0, pad_k)))
    w_blocked = w_t.reshape(N, n_blocks, block_size)

    w_min = w_blocked.min(axis=2, keepdims=True)
    w_max = w_blocked.max(axis=2, keepdims=True)

    scale = (w_max - w_min) / 15.0
    scale = np.maximum(scale, 1e-10)
    zp = np.round(-8.0 - w_min / scale).clip(-8, 7).astype(np.int8)
    q = np.round(w_blocked / scale + zp.astype(np.float32)).clip(-8, 7).astype(
        np.int8
    )

    q_kn = q.reshape(N, n_blocks * block_size)[:, :K].T.copy()
    s_kn = scale.reshape(N, n_blocks).T.copy()
    zp_kn = zp.reshape(N, n_blocks).T.copy()

    return QuantizedWeight(
        quantized=q_kn,
        scales=s_kn,
        zero_points=zp_kn,
        block_size=block_size,
        bits=4,
        original_shape=(K, N),
    )


def quantize_weight(
    weight: np.ndarray,
    bits: int,
    block_size: int = 32,
) -> QuantizedWeight:
    """Quantize *weight* to the given precision.

    Parameters
    ----------
    weight : (K, N) fp32 array
    bits : 4 or 8
    block_size : block size for block quantization
    """
    if bits == 8:
        return quantize_int8_asymmetric(weight, block_size)
    if bits == 4:
        return quantize_int4_signed(weight, block_size)
    raise ValueError(f"Unsupported bits={bits}; expected 4 or 8")


def dequantize_weight(qw: QuantizedWeight) -> np.ndarray:
    """Dequantize a :class:`QuantizedWeight` back to fp32.

    Uses bf16-truncated scales so the result matches what the hardware
    computes at runtime.

    Returns (K, N) fp32 array.
    """
    K, N = qw.original_shape
    bs = qw.block_size
    n_blocks = qw.scales.shape[0]

    # Truncate scales to bf16 precision
    scales_bf16 = _fp32_to_bf16_precision(qw.scales)

    q = qw.quantized.astype(np.float32)  # (K, N)
    zp = qw.zero_points.astype(np.float32)  # (n_blocks, N)
    deq = np.zeros((K, N), dtype=np.float32)
    for b in range(n_blocks):
        start = b * bs
        end = min(start + bs, K)
        deq[start:end, :] = (q[start:end, :] - zp[b, :]) * scales_bf16[b, :]
    return deq


# ---------------------------------------------------------------------------
# bf16 helpers
# ---------------------------------------------------------------------------


def _fp32_to_bf16_precision(arr: np.ndarray) -> np.ndarray:
    """Round fp32 values to bf16 precision (truncation)."""
    u32 = arr.view(np.uint32)
    truncated = (u32 & np.uint32(0xFFFF0000)).view(np.float32)
    return truncated.copy()


def _pack_int4(values: np.ndarray) -> bytes:
    """Pack int4 values (range [-8, 7]) into bytes, 2 values per byte.

    ONNX INT4 packing: low nibble first, high nibble second.
    Values are stored as unsigned nibbles: ``(val & 0xF)``.
    """
    flat = values.flatten().astype(np.int8)
    # Pad to even length
    if len(flat) % 2 != 0:
        flat = np.append(flat, np.int8(0))
    low = flat[0::2].astype(np.uint8) & 0x0F
    high = flat[1::2].astype(np.uint8) & 0x0F
    packed = low | (high << 4)
    return packed.tobytes()


def _make_int4_initializer(
    name: str, values: np.ndarray, shape: tuple[int, ...]
) -> TensorProto:
    """Create an ONNX TensorProto with INT4 dtype from int8 values [-8, 7]."""
    init = TensorProto()
    init.name = name
    init.dims[:] = list(shape)
    init.data_type = TensorProto.INT4
    init.raw_data = _pack_int4(values)
    return init


# ---------------------------------------------------------------------------
# WeightQuantizer — operates on an ONNX model
# ---------------------------------------------------------------------------


def _require_fp32_source(model: onnx.ModelProto) -> None:
    graph = model.graph
    if any(init.data_type == TensorProto.BFLOAT16 for init in graph.initializer) or any(
        value.type.tensor_type.elem_type == TensorProto.BFLOAT16
        for value in (*graph.input, *graph.output, *graph.value_info)
    ):
        raise ValueError("Weight quantization and analysis require FP32 source ONNX")


class WeightQuantizer:
    """Quantize MatMul weights in an ONNX model.

    Parameters
    ----------
    model_path : path to the input fp32 ONNX model
    output_path : path to write the quantized model
    skip_layers : layer name substrings to skip (e.g. ``["lm_head"]``)
    """

    def __init__(
        self,
        model_path: str | os.PathLike | None = None,
        output_path: str | os.PathLike | None = None,
        skip_layers: list[str] | None = None,
    ):
        self.model_path = Path(model_path) if model_path is not None else None
        self.output_path = Path(output_path) if output_path is not None else None
        self.skip_layers = skip_layers or []
        self._model: onnx.ModelProto | None = None

    # --- public API ----------------------------------------------------------

    def quantize_uniform(
        self,
        bits: int,
        block_size: int = 32,
        dequantize_weights: bool = False,
    ) -> Path:
        """Quantize all MatMul weights uniformly.

        Parameters
        ----------
        bits : 4 or 8
        block_size : block size for int4/int8 quantization
        dequantize_weights : if True, dequantize back into the model
        """
        config = QuantizationConfig.uniform(bits, block_size)
        return self.quantize(config, dequantize_weights=dequantize_weights)

    def quantize(
        self,
        config: QuantizationConfig,
        dequantize_weights: bool = False,
    ) -> Path:
        """Main quantization entry point (file I/O).

        Parameters
        ----------
        config : quantization configuration
        dequantize_weights : if True, dequantize all weights and produce a
            single model ready for compilation
        """
        model = self._load_model()
        self.quantize_model(model, config, dequantize_weights=dequantize_weights)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(model, str(self.output_path))
        size_mb = self.output_path.stat().st_size / 1e6
        logger.info("Saved quantized model to %s (%.1f MB)", self.output_path, size_mb)
        return self.output_path

    def quantize_model(
        self,
        model: onnx.ModelProto,
        config: QuantizationConfig,
        dequantize_weights: bool = False,
    ) -> onnx.ModelProto:
        """Quantize MatMul weights in an in-memory model (no file I/O).

        Parameters
        ----------
        model : the fp32 ONNX model to quantize
        config : quantization configuration
        dequantize_weights : if True, dequantize all weights and produce a
            single model ready for compilation
        """
        _require_fp32_source(model)
        matmul_info = self._find_matmul_weights(model)
        logger.info("Found %d MatMul weight layers", len(matmul_info))

        if all(config.get(node.name) is None for node, _, _ in matmul_info):
            logger.warning("No MatMul weights selected for quantization.")
        elif dequantize_weights:
            self._quantize_dequantize(model, matmul_info, config)
        else:
            self._quantize_to_dql(model, matmul_info, config)
        return model

    # --- internals -----------------------------------------------------------

    def _load_model(self) -> onnx.ModelProto:
        if self._model is None:
            logger.info("Loading model from %s", self.model_path)
            self._model = onnx.load(str(self.model_path), load_external_data=True)
        return self._model

    def _should_skip(self, node_name: str) -> bool:
        return any(s in node_name for s in self.skip_layers)

    def _find_matmul_weights(
        self, model: onnx.ModelProto
    ) -> list[tuple[onnx.NodeProto, str, onnx.TensorProto]]:
        """Find MatMul nodes whose second input is a 2-D fp32 initializer.

        Returns list of ``(node, weight_name, initializer)``.
        """
        init_map = {i.name: i for i in model.graph.initializer}
        results = []
        for node in model.graph.node:
            if node.op_type != "MatMul":
                continue
            if self._should_skip(node.name):
                logger.debug("Skipping %s (matches skip_layers)", node.name)
                continue
            # Weight is typically the second input
            for inp in node.input:
                if inp in init_map:
                    init = init_map[inp]
                    if len(init.dims) == 2 and init.data_type == TensorProto.FLOAT:
                        results.append((node, inp, init))
                        break
        return results

    def _quantize_to_dql(
        self,
        model: onnx.ModelProto,
        matmul_info: list[tuple[onnx.NodeProto, str, onnx.TensorProto]],
        config: QuantizationConfig,
        precomputed: dict[str, QuantizedWeight] | None = None,
    ) -> None:
        """Replace MatMul weights with DequantizeLinear + MatMul.

        Produces int8/int4 weights with fp32 scales.

        ``precomputed`` maps MatMul node names to weights that are already
        quantized, for example by GPTQ (see :mod:`._gptq`). These weights are
        used instead of round-to-nearest quantization of the fp32 initializer.
        """
        precomputed = precomputed or {}
        # Ensure opset >= 21 for DequantizeLinear with block_size
        _ensure_opset(model, 21)
        init_map = {i.name: i for i in model.graph.initializer}
        nodes_to_add = []

        counts = {"int4": 0, "int8": 0, "unquantized": 0}

        for node, weight_name, init in matmul_info:
            layer_cfg = config.get(node.name)
            if layer_cfg is None:
                counts["unquantized"] += 1
                continue

            if node.name in precomputed:
                qw = precomputed[node.name]
            else:
                fp32_w = numpy_helper.to_array(init).astype(np.float32)
                qw = quantize_weight(fp32_w, layer_cfg.bits, layer_cfg.block_size)
            tag = "int4" if qw.bits == 4 else "int8"
            counts[tag] += 1

            # Create initializer names
            q_name = f"{weight_name}_quantized"
            s_name = f"{weight_name}_scales"
            zp_name = f"{weight_name}_zero_points"

            # Quantized weight initializer
            if qw.bits == 4:
                q_init = _make_int4_initializer(q_name, qw.quantized, qw.quantized.shape)
            else:
                q_init = numpy_helper.from_array(qw.quantized, name=q_name)

            # DequantizeLinear returns the scale dtype, matching the fp32 MatMul input.
            s_init = numpy_helper.from_array(qw.scales.astype(np.float32, copy=False), name=s_name)

            # Zero points
            if qw.bits == 4:
                zp_init = _make_int4_initializer(zp_name, qw.zero_points, qw.zero_points.shape)
            else:
                zp_init = numpy_helper.from_array(qw.zero_points, name=zp_name)

            # Remove old weight initializer
            if weight_name in init_map:
                for i, existing in enumerate(model.graph.initializer):
                    if existing.name == weight_name:
                        model.graph.initializer.remove(existing)
                        break
                del init_map[weight_name]

            # Add new initializers
            model.graph.initializer.extend([q_init, s_init, zp_init])

            # Create DequantizeLinear node
            dql_output = f"{weight_name}_dequantized"
            dql_node = onnx.helper.make_node(
                "DequantizeLinear",
                inputs=[q_name, s_name, zp_name],
                outputs=[dql_output],
                name=f"{node.name}/DequantizeLinear",
                axis=0,
                block_size=qw.block_size,
            )
            nodes_to_add.append(dql_node)

            # Rewire MatMul to use dequantized output
            for i, inp in enumerate(node.input):
                if inp == weight_name:
                    node.input[i] = dql_output

        # Insert DQL nodes before their consumers
        for dql in nodes_to_add:
            model.graph.node.insert(0, dql)

        logger.info(
            "Quantized layers: %d int4, %d int8, %d unquantized",
            counts["int4"],
            counts["int8"],
            counts["unquantized"],
        )

    def _quantize_dequantize(
        self,
        model: onnx.ModelProto,
        matmul_info: list[tuple[onnx.NodeProto, str, onnx.TensorProto]],
        config: QuantizationConfig,
    ) -> None:
        """Quantize → dequantize → replace weights inline.

        The result is a single model with no DQL nodes: weights have the quantization
        error baked in. Their dtype is left alone — narrowing to bf16 is the compiler's
        --torq-convert-dtypes, not this quantizer's.
        """
        counts = {"int4": 0, "int8": 0, "unquantized": 0}

        for node, weight_name, init in matmul_info:
            layer_cfg = config.get(node.name)
            if layer_cfg is None:
                counts["unquantized"] += 1
                continue

            fp32_w = numpy_helper.to_array(init).astype(np.float32)
            qw = quantize_weight(fp32_w, layer_cfg.bits, layer_cfg.block_size)
            deq_w = dequantize_weight(qw)
            tag = "int4" if layer_cfg.bits == 4 else "int8"
            counts[tag] += 1

            # Replace initializer data with dequantized fp32
            for existing in model.graph.initializer:
                if existing.name == weight_name:
                    new_init = numpy_helper.from_array(deq_w, name=weight_name)
                    existing.CopyFrom(new_init)
                    break

        logger.info(
            "Dequantized layers: %d int4, %d int8, %d unquantized",
            counts["int4"],
            counts["int8"],
            counts["unquantized"],
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ensure_opset(model: onnx.ModelProto, min_opset: int) -> None:
    """Ensure the default ONNX opset is at least *min_opset*."""
    for opset in model.opset_import:
        if opset.domain == "" or opset.domain == "ai.onnx":
            if opset.version < min_opset:
                opset.version = min_opset
            return
    model.opset_import.append(onnx.helper.make_opsetid("", min_opset))


# ---------------------------------------------------------------------------
# Lab entry points (ModelProto / file I/O)
# ---------------------------------------------------------------------------


def onnx_weights_quantize(
    model: onnx.ModelProto,
    *,
    bits: int = 8,
    block_size: int = 32,
    config: QuantizationConfig | None = None,
    dequantize_weights: bool = False,
    skip_layers: list[str] | None = None,
) -> onnx.ModelProto:
    """Weight-only quantize an in-memory ONNX model.

    Quantizes MatMul weight initializers to int8 (asymmetric) or int4
    (signed) with per-block fp32 scales, emitted as ``DequantizeLinear``
    nodes. With ``dequantize_weights``, the quantization error is baked into
    fp32 weights and no DQL nodes are added.

    Args:
        model: The fp32 ONNX model to quantize.
        bits: Uniform bit-width (4 or 8) when *config* is
            omitted.
        block_size: Block size for int4/int8 block quantization.
        config: Per-layer quantization configuration; overrides *bits* and
            *block_size*.
        dequantize_weights: Dequantize weights back and keep them as fp32 (no DQL nodes).
        skip_layers: Layer name substrings to skip.

    Returns:
        The quantized ONNX model.
    """
    if config is None:
        config = QuantizationConfig.uniform(bits, block_size)
    quantizer = WeightQuantizer(skip_layers=skip_layers)
    quantizer.quantize_model(model, config, dequantize_weights=dequantize_weights)
    return model


def onnx_weights_quantize_file(
    model_input: str | os.PathLike,
    model_output: str | os.PathLike,
    *,
    bits: int = 8,
    block_size: int = 32,
    config: QuantizationConfig | None = None,
    dequantize_weights: bool = False,
    skip_layers: list[str] | None = None,
) -> Path:
    """Weight-only quantize an ONNX model file.

    Thin file-I/O wrapper around :func:`onnx_weights_quantize`.

    Args:
        model_input: Path to the fp32 ONNX model.
        model_output: Path where the quantized ONNX model will be written.
        bits: Uniform bit-width (4 or 8) when *config* is
            omitted.
        block_size: Block size for int4/int8 block quantization.
        config: Per-layer quantization configuration; overrides *bits* and
            *block_size*.
        dequantize_weights: Dequantize weights back and keep them as fp32 (no DQL nodes).
        skip_layers: Layer name substrings to skip.

    Returns:
        The path to the written quantized model.
    """
    model = onnx.load(str(model_input), load_external_data=True)
    onnx_weights_quantize(
        model,
        bits=bits,
        block_size=block_size,
        config=config,
        dequantize_weights=dequantize_weights,
        skip_layers=skip_layers,
    )
    model_output = Path(model_output)
    model_output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(model_output))
    size_mb = model_output.stat().st_size / 1e6
    logger.info("Saved quantized model to %s (%.1f MB)", model_output, size_mb)
    return model_output


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def add_weights_quantize_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        required=True,
        help="Input fp32 ONNX model path",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        required=True,
        help="Output quantized ONNX model path",
    )
    parser.add_argument(
        "--bits",
        type=int,
        choices=[4, 8],
        default=None,
        help="Uniform quantization bit-width (4=int4, 8=int8). Ignored when --config is provided.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=32,
        help="Block size for block quantization (default: %(default)s)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to quantization config JSON (from sensitivity analysis). "
        "Overrides --bits. Set a layer entry to null to skip quantizing it.",
    )
    parser.add_argument(
        "--dequantize-weights",
        action="store_true",
        help="Dequantize weights and output a single model "
        "ready for IREE compilation (no DQL nodes).",
    )
    parser.add_argument(
        "--skip-layers",
        type=str,
        nargs="*",
        default=[],
        help="Layer name substrings to skip (e.g. lm_head)",
    )
    add_logging_args(parser)


def weights_quantize_from_args(args: argparse.Namespace) -> Path:
    configure_logging(args.logging)

    model_path = Path(args.input)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if args.config:
        config = QuantizationConfig.load(args.config)
        logger.info("Loaded per-layer config from %s", args.config)
    elif args.bits is not None:
        config = QuantizationConfig.uniform(args.bits, args.block_size)
        logger.info(
            "Uniform %d-bit quantization, block_size=%d", args.bits, args.block_size
        )
    else:
        raise ValueError("Either --bits or --config is required for quantize")

    return onnx_weights_quantize_file(
        args.input,
        args.output,
        config=config,
        dequantize_weights=args.dequantize_weights,
        skip_layers=args.skip_layers,
    )
