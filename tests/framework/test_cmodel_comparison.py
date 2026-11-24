# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests of the bit-exact comparison of runs on hardware with the C model (torq.testing.cmodel_comparison)."""

import ml_dtypes
import numpy as np
import pytest

from torq.testing.cmodel_comparison import compare_exact

pytestmark = pytest.mark.ci


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.float32, ml_dtypes.bfloat16, np.bool_])
def test_same_bits(dtype):
    outputs = [np.arange(12).reshape(3, 4).astype(dtype)]
    assert compare_exact(outputs, [o.copy() for o in outputs]) is None


def test_different_elements():
    expected = np.zeros((2, 8), np.int8)
    observed = expected.copy()
    observed[1, 3] = 2
    observed[0, 0] = -1
    assert compare_exact([observed], [expected]) == "output 0: 2 of 16 elements differ, max abs diff 2, first [0, 0] -1 vs 0, [1, 3] 2 vs 0"


def test_bf16_one_ulp():
    expected = np.array([1.0, 2.0], ml_dtypes.bfloat16)
    observed = expected.copy()
    observed.view(np.uint16)[0] += 1
    assert compare_exact([observed], [expected]) == "output 0: 1 of 2 elements differ, max abs diff 0.0078125, first [0] 1.00781 vs 1"


def test_nan_is_compared_by_bits():
    nan = np.array([np.nan], np.float32)
    assert compare_exact([nan], [nan.copy()]) is None
    assert compare_exact([nan], [np.array([0.0], np.float32)]).startswith("output 0: 1 of 1 elements differ")


def test_not_contiguous():
    expected = np.arange(16, dtype=np.int32).reshape(4, 4)
    assert compare_exact([expected.T], [np.ascontiguousarray(expected.T)]) is None


def test_shape_dtype_and_count():
    a = np.zeros((2, 2), np.int8)
    assert compare_exact([a], [a, a]) == "1 outputs, the C model 2"
    assert compare_exact([a], [a.reshape(4)]) == "output 0: int8[2, 2], the C model int8[4]"
    assert compare_exact([a], [a.astype(np.int16)]) == "output 0: int8[2, 2], the C model int16[2, 2]"


def test_only_differing_outputs_reported():
    same = np.ones(3, np.int8)
    assert compare_exact([same, same + 1], [same, same]) == "output 1: 3 of 3 elements differ, max abs diff 1, first [0] 2 vs 1, [1] 2 vs 1, [2] 2 vs 1"
