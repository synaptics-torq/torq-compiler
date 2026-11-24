"""Cos operator fixtures built with PyTorch."""

import torch
import torch.nn as nn

KIND = "torch"


class CosModule(nn.Module):
    def forward(self, x):
        return torch.cos(x)


def make_cos():
    return CosModule().eval()


IO = {
    "cos-coarse-1024x32xbf16": [[[1024, 32], "bf16"]],
    "cos-exact-1024x32xbf16": [[[1024, 32], "bf16"]],
    "cos-coarse-halfpi-64x32xbf16": [[[64, 32], "bf16"]],
}

CASES = {
    "cos-coarse-1024x32xbf16": make_cos,
    "cos-exact-1024x32xbf16": make_cos,
    "cos-coarse-halfpi-64x32xbf16": make_cos,
}

# cos is optimized for RoPE, which only runs on (often small) positive inputs: negative inputs
# are not quite as accurate.
CONFIG = {
    "cos-coarse-1024x32xbf16": {"input_range": [0, 12], "comparison": {"allowed_wrong": 0.07}},
    "cos-exact-1024x32xbf16": {"input_range": [0, 1.5]},
    # the bf16 values around pi/2 (1.5625, 1.5703125 and 1.578125), where the range reduction
    # folds the angle into the first quadrant: on the FPGA, cos(1.5703125), bf16 pi/2 itself,
    # came out as 1 instead of the C model's 0.000484 (see the bit-exact comparison with the C model)
    # The outputs are close to 0, where the coarse cos is off by about 0.001: compare them against
    # an absolute tolerance (a fifth of the largest output) instead of a relative one.
    "cos-coarse-halfpi-64x32xbf16": {
        "input_range": [1.56, 1.582],
        "comparison": {"use_abs_tol_gate": True, "fp_abs_tol_frac": 0.2},
    },
}
