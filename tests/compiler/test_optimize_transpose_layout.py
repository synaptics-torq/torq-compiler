"""Exercise expand-shape layout conversion without earlier pipeline rewrites.

The reduction inherits the transpose-propagation state but is not rewritten by
this pass. This makes its rank-three result a stable input to expand_shape.
"""

import re
import subprocess

import pytest


def expand_shape_ir(batch, *, compatible):
    # Unequal H/W expose spatial permutations in the printed tensor types.
    source_shape = "5x7x3" if compatible else f"{batch}x5x7"
    result_shape = "1x5x7x3" if compatible else f"{batch}x5x7x1"
    axis = 0 if compatible else 3
    reassociation = "[[0, 1], [2], [3]]" if compatible else "[[0], [1], [2, 3]]"
    output_shape = "1, 5, 7, 3" if compatible else f"{batch}, 5, 7, 1"
    return f"""
    module {{
      func.func @main(%input: tensor<{batch}x3x5x7xi32>) -> tensor<{result_shape}xi32> {{
        %empty = tensor.empty() : tensor<{batch}x5x7x3xi32>
        %nhwc = linalg.transpose ins(%input : tensor<{batch}x3x5x7xi32>)
            outs(%empty : tensor<{batch}x5x7x3xi32>) permutation = [0, 2, 3, 1]
        %zero = arith.constant 0 : i32
        %init = tensor.empty() : tensor<{source_shape}xi32>
        %zeros = linalg.fill ins(%zero : i32) outs(%init : tensor<{source_shape}xi32>)
            -> tensor<{source_shape}xi32>
        %reduced = linalg.reduce ins(%nhwc : tensor<{batch}x5x7x3xi32>)
            outs(%zeros : tensor<{source_shape}xi32>) dimensions = [{axis}]
            (%value: i32, %acc: i32) {{
          %sum = arith.addi %value, %acc : i32
          linalg.yield %sum : i32
        }}
        %expanded = tensor.expand_shape %reduced {reassociation}
            output_shape [{output_shape}]
            : tensor<{source_shape}xi32> into tensor<{result_shape}xi32>
        return %expanded : tensor<{result_shape}xi32>
      }}
    }}
    """


def optimize(iree_opt, source):
    result = subprocess.run(
        [str(iree_opt.data),
         "--pass-pipeline=builtin.module(func.func(torq-optimize-transpose-layout))",
         "--verify-each"],
        input=source, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.ci
@pytest.mark.parametrize("batch", [1, 2])
def test_incompatible_expand_shape_is_unchanged(iree_opt, batch):
    ir = optimize(iree_opt, expand_shape_ir(batch, compatible=False))
    # The seed transpose must remain. No transpose (including a dead one) may
    # be introduced on the rank-three reduction result by the rejected rewrite.
    assert ir.count("linalg.transpose") == 1, ir
    assert "permutation = [0, 2, 3, 1]" in ir, ir
    assert ir.count("tensor.expand_shape") == 1, ir
    expanded = re.search(
        rf"(%\w+) = tensor.expand_shape (%\w+) \[\[0\], \[1\], \[2, 3\]\]"
        rf"[^\n]*: tensor<{batch}x5x7xi32> into tensor<{batch}x5x7x1xi32>", ir,
    )
    assert expanded, ir
    assert re.search(rf"{re.escape(expanded[2])} = linalg.reduce\b", ir), ir
    assert f"return {expanded[1]} : tensor<{batch}x5x7x1xi32>" in ir, ir


@pytest.mark.ci
@pytest.mark.parametrize("batch", [1, 2])
def test_compatible_expand_shape_is_converted(iree_opt, batch):
    ir = optimize(iree_opt, expand_shape_ir(batch, compatible=True))
    # Adding a leading unit batch to HWC is compatible with HWC -> CHW.
    assert ir.count("tensor.expand_shape") == 1, ir
    expanded = re.search(
        r"(%\w+) = tensor.expand_shape (%\w+) \[\[0, 1\], \[2\], \[3\]\]"
        r"[^\n]*: tensor<3x5x7xi32> into tensor<1x3x5x7xi32>", ir,
    )
    assert expanded, ir
    assert "permutation = [2, 0, 1]" in ir, ir
    assert re.search(
        rf"linalg.transpose ins\({re.escape(expanded[1])} : tensor<1x3x5x7xi32>\)"
        r"[^\n]*permutation = \[0, 2, 3, 1\]", ir,
    ), ir
    assert "-> tensor<1x5x7x3xi32>" in ir, ir