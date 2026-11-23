"""Exercise the TOSA fusion's match guards independently of the importer."""

import subprocess

import pytest

from torq.testing.iree import _find_iree_tool


def decomposed_conv(input_channels, bias_channels, dynamic_scale):
    input_type = f"tensor<1x2x2x{input_channels}xi8>"
    bias_type = f"tensor<{bias_channels}xi32>"
    scale_types = {"mult": "tensor<1xi32>", "shift": "tensor<1xi8>"}
    scale_arg = f", %{dynamic_scale}: {scale_types[dynamic_scale]}" if dynamic_scale else ""
    scales = {"mult": "1073741824", "shift": "30"}
    scale_consts = "\n".join(
        f'%{name} = "tosa.const"() <{{values = dense<{value}> : {scale_types[name]}}}>'
        f' : () -> {scale_types[name]}'
        for name, value in scales.items()
        if name != dynamic_scale
    )
    branches = []
    for c in range(2):
        branches.append(f"""
      %io{c} = "tosa.const_shape"() <{{values = dense<[0, 0, 0, {c}]> : tensor<4xindex>}}> : () -> !tosa.shape<4>
      %wo{c} = "tosa.const_shape"() <{{values = dense<[{c}, 0, 0, 0]> : tensor<4xindex>}}> : () -> !tosa.shape<4>
      %bo{c} = "tosa.const_shape"() <{{values = dense<{c}> : tensor<1xindex>}}> : () -> !tosa.shape<1>
      %i{c} = "tosa.slice"(%input, %io{c}, %is) : ({input_type}, !tosa.shape<4>, !tosa.shape<4>) -> tensor<1x2x2x1xi8>
      %w{c} = "tosa.slice"(%weight, %wo{c}, %ws) : (tensor<2x1x1x1xi8>, !tosa.shape<4>, !tosa.shape<4>) -> tensor<1x1x1x1xi8>
      %b{c} = "tosa.slice"(%bias, %bo{c}, %bs) : ({bias_type}, !tosa.shape<1>, !tosa.shape<1>) -> tensor<1xi32>
      %conv{c} = "tosa.conv2d"(%i{c}, %w{c}, %b{c}, %zp8, %zp8) <{{
        pad = array<i64: 0, 0, 0, 0>, stride = array<i64: 1, 1>, dilation = array<i64: 1, 1>, acc_type = i32
      }}> : (tensor<1x2x2x1xi8>, tensor<1x1x1x1xi8>, tensor<1xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x2x2x1xi32>
      %res{c} = "tosa.rescale"(%conv{c}, %mult, %shift, %zp32, %zp8) <{{
        scale32 = true, rounding_mode = #tosa.rounding_mode<SINGLE_ROUND>, per_channel = true,
        input_unsigned = false, output_unsigned = false
      }}> : (tensor<1x2x2x1xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x2x2x1xi8>
        """)
    return f"""
    func.func @main(%input: {input_type}, %bias: {bias_type}{scale_arg}) -> tensor<1x2x2x2xi8> {{
      %weight = "tosa.const"() <{{values = dense<1> : tensor<2x1x1x1xi8>}}> : () -> tensor<2x1x1x1xi8>
      %zp8 = "tosa.const"() <{{values = dense<0> : tensor<1xi8>}}> : () -> tensor<1xi8>
      %zp32 = "tosa.const"() <{{values = dense<0> : tensor<1xi32>}}> : () -> tensor<1xi32>
      %is = "tosa.const_shape"() <{{values = dense<[1, 2, 2, 1]> : tensor<4xindex>}}> : () -> !tosa.shape<4>
      %ws = "tosa.const_shape"() <{{values = dense<1> : tensor<4xindex>}}> : () -> !tosa.shape<4>
      %bs = "tosa.const_shape"() <{{values = dense<1> : tensor<1xindex>}}> : () -> !tosa.shape<1>
      {scale_consts}
      {''.join(branches)}
      %out = "tosa.concat"(%res0, %res1) <{{axis = 3 : i32}}> : (tensor<1x2x2x1xi8>, tensor<1x2x2x1xi8>) -> tensor<1x2x2x2xi8>
      return %out : tensor<1x2x2x2xi8>
    }}
    """


@pytest.mark.ci
@pytest.mark.parametrize(
    "input_channels,bias_channels,dynamic_scale,fuses",
    [
        pytest.param(2, 2, None, True, id="complete-constant-branches"),
        pytest.param(2, 2, "mult", False, id="nonconstant-multiplier"),
        pytest.param(2, 2, "shift", False, id="nonconstant-shift"),
        pytest.param(3, 2, None, False, id="partial-input-channels"),
        pytest.param(2, 3, None, False, id="partial-bias-channels"),
    ],
)
def test_fusion_requires_constants_and_complete_channels(
    input_channels, bias_channels, dynamic_scale, fuses
):
    proc = subprocess.run(
        [
            _find_iree_tool("IREE_OPT", "iree-opt"),
            "--pass-pipeline=builtin.module(func.func(torq-optimize-tosa-for-torq))",
        ],
        text=True,
        input=decomposed_conv(input_channels, bias_channels, dynamic_scale),
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.count("tosa.depthwise_conv2d") == int(fuses), proc.stdout
    assert proc.stdout.count("tosa.conv2d") == (0 if fuses else 2), proc.stdout
    assert proc.stdout.count("tosa.concat") == (0 if fuses else 1), proc.stdout
    assert proc.stdout.count("tosa.rescale") == (1 if fuses else 2), proc.stdout