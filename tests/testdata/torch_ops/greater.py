"""Greater-than operator fixtures built with PyTorch."""

import torch
import torch.nn as nn

KIND = "torch"

# pi/2 rounded to bf16: the threshold of the cos range reduction (see cos.py)
HALF_PI_BF16 = 1.5703125


class GreaterThanModule(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        return (x > self.threshold).to(x.dtype)


def make_greater_halfpi():
    return GreaterThanModule(HALF_PI_BF16).eval()


IO = {
    "greater-halfpi-64x32xbf16": [[[64, 32], "bf16"]],
}

CASES = {
    "greater-halfpi-64x32xbf16": make_greater_halfpi,
}

# inputs below, equal to and above the threshold (bf16 values 1.5625, 1.5703125 and 1.578125): an
# input equal to it must give 0
CONFIG = {
    "greater-halfpi-64x32xbf16": {"input_range": [1.56, 1.582]},
}
