import subprocess
import sys

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

# A graph with a dynamic sequence dim, a matmul, and a reshape whose target is computed from
# onnx.Shape -> Gather like exported decoders do. The whole graph must still form a single
# dispatch, with the sequence dim as a workload ordinal.


def _dynamic_reshape_model(path):
    w = numpy_helper.from_array(np.ones((8, 16), np.float32), "w")
    one = numpy_helper.from_array(np.array(1, np.int64), "one")
    axes = numpy_helper.from_array(np.array([0], np.int64), "axes")
    head = numpy_helper.from_array(np.array([1], np.int64), "head")
    tail = numpy_helper.from_array(np.array([4, 4], np.int64), "tail")
    nodes = [
        helper.make_node("MatMul", ["x", "w"], ["mm"]),
        helper.make_node("Shape", ["x"], ["shape"]),
        helper.make_node("Gather", ["shape", "one"], ["seq"], axis=0),
        helper.make_node("Unsqueeze", ["seq", "axes"], ["seq1"]),
        helper.make_node("Concat", ["head", "seq1", "tail"], ["target"], axis=0),
        helper.make_node("Reshape", ["mm", "target"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, "seq", 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, "seq", 4, 4])],
        [w, one, axes, head, tail],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, path)


@pytest.mark.ci
# runtime_hw_type is unused, but requesting it makes the plugin run the test for each chip.
def test_dynamic_graph_forms_one_dispatch(torq_compiler, runtime_hw_type, chip_config, tmp_path):
    _dynamic_reshape_model(tmp_path / "m.onnx")
    subprocess.run(
        [sys.executable, "-m", "iree.compiler.tools.import_onnx", str(tmp_path / "m.onnx"), "-o", str(tmp_path / "m.mlir")],
        check=True,
    )
    cmd = [
        str(torq_compiler.file_path),
        str(tmp_path / "m.mlir"),
        "-o",
        "-",
        f"--torq-hw={chip_config.data['target']}",
        "--torq-target-host-triple=native",
        "--compile-to=executable-configurations",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"compile failed:\n{proc.stderr[-4000:]}"
    assert proc.stdout.count("hal.executable.export") == 1, proc.stdout
    assert "dispatch.workload.ordinal" in proc.stdout, proc.stdout
