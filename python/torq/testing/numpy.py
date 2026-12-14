import re
from pathlib import Path

import ml_dtypes
import numpy as np
import onnx
import onnxruntime
from onnx import numpy_helper, TensorProto

from .versioned_fixtures import versioned_cached_data_fixture, versioned_unhashable_object_fixture

# The pure numpy/ONNX reference implementations live in torq.lab.verification.reference.
# They are imported here so the pytest fixtures below can delegate to them and so
# torq.testing.onnx (and its test consumers) keep importing them from this module.
from torq.lab.verification.reference import (  # noqa: F401
    torch_tanh_gelu_numpy,
    has_gelu,
    numpy_maxpool,
    numpy_global_average_pool,
    execute_onnx_model_numpy,
    parse_instance_norm_params,
    numpy_instance_norm,
    numpy_reduce_mean,
    _parse_conv_params,
    _parse_const_filter,
    _numpy_conv,
)


@versioned_cached_data_fixture
def numpy_gelu_reference_results(request, input_data, mlir_io_spec):
    assert len(input_data) == 1
    assert len(mlir_io_spec.outputs) == 1

    from .iree import get_dtype

    output_dtype = get_dtype(mlir_io_spec.outputs[0].fmt)
    return [torch_tanh_gelu_numpy(input_data[0], output_dtype)]


@versioned_cached_data_fixture
def numpy_matmul_reference_results(request, input_data, mlir_io_spec):
    """Compute matmul reference in float32 then cast back to output dtype."""
    assert len(input_data) == 2
    assert len(mlir_io_spec.outputs) == 1

    from .iree import get_dtype

    output_dtype = get_dtype(mlir_io_spec.outputs[0].fmt)
    result = np.matmul(input_data[0], input_data[1])
    return [result.astype(output_dtype)]


def _parse_uniform_bf16_constant(mlir_model_file):
    """Extract (value, shape) from a uniform bf16 dense constant in an MLIR file.

    The const-weight matmul repro cases bake the weight as
    ``dense<6.250000e-02> : tensor<768x3072xbf16>``, so the golden can be
    computed directly in numpy instead of routing through the llvm-cpu
    reference (whose bf16 accumulation differs from the fp32 accumulation the
    NSS kernels actually use).
    """
    text = Path(str(mlir_model_file)).read_text()
    match = re.search(r"dense<([0-9.eE+-]+)>\s*:\s*tensor<([0-9x]+)xbf16>", text)
    if not match:
        raise ValueError(f"no uniform bf16 constant found in {mlir_model_file}")
    value = float(match.group(1))
    shape = [int(dim) for dim in match.group(2).split("x")]
    return value, shape


def _parse_uniform_bf16_constant_onnx(onnx_model_file):
    """Same, but from the ONNX model (generated MLIR externalizes big constants)."""
    model = onnx.load(str(onnx_model_file.file_path))
    constants = {t.name: t for t in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
                    constants[node.output[0]] = attr.t
    for node in model.graph.node:
        if node.op_type != "MatMul" or node.input[1] not in constants:
            continue
        t = constants[node.input[1]]
        if t.data_type != TensorProto.BFLOAT16:
            continue
        arr = numpy_helper.to_array(t).reshape(-1)
        if arr.size and (arr == arr[0]).all():
            return float(arr[0]), list(t.dims)
    raise ValueError(f"no uniform bf16 constant in {onnx_model_file.file_path}")


@versioned_cached_data_fixture
def numpy_matmul_const_weight_reference_results(request, input_data, mlir_io_spec, mlir_model_file):
    """Compute a uniform-const-weight matmul reference in fp32, round once to bf16.

    The model has a single external input (the activation); the weight is a
    uniform bf16 constant parsed out of the MLIR (static fixtures) or the ONNX
    model (generated fixtures, where the constant is externalized). Accumulating
    in fp32 and rounding the output once matches what the NSS matmul kernels do,
    so this is a genuine numpy golden for the K-split repros (whose bf16
    chunk-boundary rounding is what we want to compare, not an llvm-cpu
    bf16-accumulated one).
    """
    from .iree import get_dtype

    data = input_data.data if hasattr(input_data, "data") else input_data
    assert len(data) == 1
    assert len(mlir_io_spec.outputs) == 1

    output_dtype = get_dtype(mlir_io_spec.outputs[0].fmt)
    try:
        value, shape = _parse_uniform_bf16_constant(mlir_model_file)
    except ValueError:
        # the MLIR model is generated from this ONNX model: its version, part of the version of
        # this result, covers the ONNX model
        value, shape = _parse_uniform_bf16_constant_onnx(
            request.getfixturevalue("onnx_model_file"))
    weight = np.full(shape, value, dtype=np.float32)
    result = np.matmul(data[0].astype(np.float32, copy=False), weight)
    return [result.astype(output_dtype)]


@versioned_cached_data_fixture
def numpy_conv_reference_results(request, input_data, mlir_io_spec, mlir_model_file):
    """Reference for linalg.conv_1d/conv_2d computed in numpy with fp32 accumulation.

    Bypasses the llvm-cpu reference, which accumulates the bf16 conv in bf16
    (order-dependent, and catastrophically wrong when the taps partially cancel),
    while the NSS conv kernels accumulate in fp32 and round to the output dtype once.
    """
    from .iree import get_dtype

    data = input_data.data if hasattr(input_data, "data") else input_data
    assert len(data) in (1, 2)
    assert len(mlir_io_spec.outputs) == 1
    output_dtype = get_dtype(mlir_io_spec.outputs[0].fmt)
    strides, dilations = _parse_conv_params(mlir_model_file)
    if len(data) == 2:
        result = _numpy_conv(data[0], data[1], strides, dilations)
    else:
        result = _numpy_conv(data[0], _parse_const_filter(mlir_model_file), strides, dilations)
    return [result.astype(output_dtype)]


@versioned_cached_data_fixture
def numpy_global_average_pool_reference_results(request, input_data):
    """Compute GlobalAveragePool reference in numpy with FP32 accumulation.

    For bf16 inputs, numpy promotes to float32 for accumulation
    (same as np.matmul behavior), matching the TORQ NPU.
    """
    data = input_data.data if hasattr(input_data, 'data') else input_data
    assert len(data) == 1
    return [numpy_global_average_pool(data[0])]


@versioned_cached_data_fixture
def numpy_instancenorm_reference_results(request, input_data, mlir_io_spec, mlir_model_file):
    """InstanceNormalization reference computed in numpy with fp32 accumulation.

    Bypasses the llvm-cpu reference, whose bf16-accumulated mean/variance is wildly
    inaccurate for large spatial reductions (and order-dependent), while the TORQ NPU
    accumulates in fp32.
    """
    from .iree import get_dtype

    data = input_data.data if hasattr(input_data, 'data') else input_data
    assert len(data) == 1
    assert len(mlir_io_spec.outputs) == 1
    output_dtype = get_dtype(mlir_io_spec.outputs[0].fmt)
    scale, bias, eps = parse_instance_norm_params(mlir_model_file)
    return [numpy_instance_norm(data[0], scale, bias, eps, output_dtype)]


@versioned_cached_data_fixture
def numpy_reducemean_reference_results(request, input_data, mlir_io_spec, mlir_model_file):
    """ReduceMean reference computed in numpy with fp32 accumulation.

    Bypasses the llvm-cpu reference, whose bf16-accumulated mean is wildly
    inaccurate for large spatial reductions (and order-dependent), and for
    small reductions whose large-amplitude inputs cancel. The TORQ NPU
    accumulates in fp32, so the numpy reference matches it.
    """
    from .iree import get_dtype

    data = input_data.data if hasattr(input_data, 'data') else input_data
    assert len(data) == 1
    assert len(mlir_io_spec.outputs) == 1
    output_dtype = get_dtype(mlir_io_spec.outputs[0].fmt)

    in_shape = np.shape(data[0])
    out_shape = tuple(mlir_io_spec.outputs[0].shape)
    if len(out_shape) == len(in_shape) - 1:
        # keepdims=0: the reduced axis is dropped from the output shape.
        keepdims = False
        candidates = [
            i for i in range(len(in_shape)) if in_shape[:i] + in_shape[i + 1:] == out_shape
        ]
    else:
        # keepdims=1: the reduced axis becomes 1 in the output shape.
        keepdims = True
        candidates = [
            i for i in range(len(in_shape)) if out_shape[i] == 1 and in_shape[i] != 1
        ]
    assert len(candidates) == 1, f"cannot infer reduced axis from {in_shape} -> {out_shape}"

    return [numpy_reduce_mean(data[0], candidates[0], keepdims, output_dtype)]


def has_bf16_matmul(model):
    """Check if model contains MatMul with bf16."""
    graph = model.graph
    value_info = {vi.name: vi.type.tensor_type.elem_type
                  for vi in list(graph.value_info) + list(graph.input) + list(graph.output)
                  if hasattr(vi.type, 'tensor_type')}
    for node in graph.node:
        if node.op_type == 'MatMul':
            node_inputs = list(node.input)
            node_outputs = list(node.output)
            if any(value_info.get(name) == TensorProto.BFLOAT16 for name in node_inputs + node_outputs):
                return True
            if any(init.data_type == TensorProto.BFLOAT16 for init in graph.initializer
                   if init.name in node_inputs):
                return True
    return False


def has_bf16_einsum(model):
    """Check if model contains Einsum with bf16."""
    graph = model.graph
    value_info = {vi.name: vi.type.tensor_type.elem_type
                  for vi in list(graph.value_info) + list(graph.input) + list(graph.output)
                  if hasattr(vi.type, 'tensor_type')}
    for node in graph.node:
        if node.op_type == 'Einsum':
            node_inputs = list(node.input)
            node_outputs = list(node.output)
            if any(value_info.get(name) == TensorProto.BFLOAT16 for name in node_inputs + node_outputs):
                return True
            if any(init.data_type == TensorProto.BFLOAT16 for init in graph.initializer
                   if init.name in node_inputs):
                return True
    return False


def run_onnxruntime_or_numpy(onnx_model_file, input_data):
    """The outputs of the ONNX model on input_data: from onnxruntime, else (e.g. for a bf16 MatMul,
    which onnxruntime doesn't support) from the numpy executor. None if neither can run it."""
    onnx_model = onnx.load(str(onnx_model_file))

    if not has_bf16_matmul(onnx_model) or not has_bf16_einsum(onnx_model):
        try:
            ort_session = onnxruntime.InferenceSession(str(onnx_model_file))
            ort_inputs = {inp.name: input_data[i] for i, inp in enumerate(ort_session.get_inputs())}
            return ort_session.run(None, ort_inputs)
        except Exception:
            pass
    try:
        return execute_onnx_model_numpy(onnx_model, input_data)
    except Exception as e:
        print(f"Warning: Numpy reference failed: {e}")
        return None


@versioned_cached_data_fixture
def onnxruntime_or_numpy_reference_results(request, onnx_model_file, input_data):
    """run_onnxruntime_or_numpy on the ONNX model of the case, cached: None if neither can run it."""
    return run_onnxruntime_or_numpy(onnx_model_file, input_data)


@versioned_unhashable_object_fixture
def numpy_reference_results(request, onnxruntime_or_numpy_reference_results):
    """Generate reference using numpy for bf16 MatMul (onnxruntime doesn't support it).
    Falls back to llvmcpu if numpy cannot handle an operation. Both are cached."""
    if onnxruntime_or_numpy_reference_results is not None:
        return onnxruntime_or_numpy_reference_results
    print("Warning: falling back to the llvmcpu reference")
    return request.getfixturevalue("llvmcpu_reference_results").data


def _cast_bf16_model_to_fp32(model):
    """Return a copy of an ONNX model with all bf16 initializers and tensor types
    cast to fp32 so onnxruntime (which has no bf16 kernels) can execute it. Used to
    build a reference for full bf16 models that ORT/numpy/llvm-cpu cannot run."""
    import copy

    m = copy.deepcopy(model)
    graph = m.graph
    for init in graph.initializer:
        if init.data_type == TensorProto.BFLOAT16:
            dims = list(init.dims)
            arr = np.frombuffer(init.raw_data, dtype=ml_dtypes.bfloat16).astype(np.float32)
            if dims:
                arr = arr.reshape(dims)
            init.CopyFrom(numpy_helper.from_array(arr, init.name))
    for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type == TensorProto.BFLOAT16:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT
    for node in graph.node:
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.BFLOAT16:
                    attr.i = TensorProto.FLOAT
    return m


# onnxruntime type strings of the input types a model cast to fp32 can have.
_ORT_TENSOR_TYPES = {
    "tensor(float)": TensorProto.FLOAT,
    "tensor(double)": TensorProto.DOUBLE,
    "tensor(float16)": TensorProto.FLOAT16,
    "tensor(bool)": TensorProto.BOOL,
    "tensor(int8)": TensorProto.INT8,
    "tensor(int16)": TensorProto.INT16,
    "tensor(int32)": TensorProto.INT32,
    "tensor(int64)": TensorProto.INT64,
    "tensor(uint8)": TensorProto.UINT8,
    "tensor(uint16)": TensorProto.UINT16,
    "tensor(uint32)": TensorProto.UINT32,
    "tensor(uint64)": TensorProto.UINT64,
}


def _run_ort_fp32(onnx_model, input_data):
    """Cast a bf16 model to fp32 and run it through onnxruntime. Each input is cast to the type
    the session expects. The float outputs are rounded back to bf16 precision so the comparison
    against the (bf16) torq result is bf16-vs-bf16; integer and bool outputs are returned as
    they are."""
    fp32_model = _cast_bf16_model_to_fp32(onnx_model)
    ort_session = onnxruntime.InferenceSession(fp32_model.SerializeToString())
    ort_inputs = {}
    for i, inp in enumerate(ort_session.get_inputs()):
        data = input_data[i]
        elem_type = _ORT_TENSOR_TYPES.get(inp.type)
        if hasattr(data, "astype") and elem_type is not None:
            data = data.astype(onnx.helper.tensor_dtype_to_np_dtype(elem_type))
        ort_inputs[inp.name] = data
    outputs = [np.asarray(o) for o in ort_session.run(None, ort_inputs)]
    return [
        o.astype(ml_dtypes.bfloat16).astype(np.float32) if np.issubdtype(o.dtype, np.floating)
        else o
        for o in outputs
    ]
