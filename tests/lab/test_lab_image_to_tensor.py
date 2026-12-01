# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests for torq-image-to-tensor (torq.lab.model_tools.input_conversion.image)."""

import builtins

import numpy as np
import pytest

from torq.lab import LabError
from torq.lab.model_tools.input_conversion import image

cv2 = pytest.importorskip("cv2")


@pytest.fixture
def png(tmp_path):
    # 4x2 BGR image: left half blue, right half red (as OpenCV stores it).
    pixels = np.zeros((2, 4, 3), dtype=np.uint8)
    pixels[:, :2] = (255, 0, 0)
    pixels[:, 2:] = (0, 0, 255)
    path = tmp_path / "image.png"
    assert cv2.imwrite(str(path), pixels)
    return path


def test_npy_is_rgb_with_a_batch_dimension(png, tmp_path):
    out = tmp_path / "input.npy"
    assert image.main(["--src", str(png), "--dst", str(out), "--format", "npy"]) == 0
    tensor = np.load(out)
    assert tensor.shape == (1, 2, 4, 3) and tensor.dtype == np.uint8
    assert tuple(tensor[0, 0, 0]) == (0, 0, 255)   # blue, as RGB
    assert tuple(tensor[0, 0, 3]) == (255, 0, 0)   # red, as RGB


def test_resize_and_no_batch(png, tmp_path):
    out = tmp_path / "input.npy"
    assert image.main(["--src", str(png), "--dst", str(out), "--size", "8x4", "--no-batch"]) == 0
    assert np.load(out).shape == (4, 8, 3)


def test_raw_rgb(png, tmp_path):
    out = tmp_path / "input.bin"
    assert image.main(["--src", str(png), "--dst", str(out), "--format", "rgb"]) == 0
    assert out.stat().st_size == 2 * 4 * 3


def test_errors_return_1(png, tmp_path):
    assert image.main(["--src", str(tmp_path / "missing.png"), "--dst", str(tmp_path / "x.npy")]) == 1
    assert image.main(["--src", str(png), "--dst", str(tmp_path / "x.bin")]) == 1   # unknown format
    assert image.main(["--src", str(png), "--dst", str(tmp_path / "x.npy"), "--size", "8"]) == 1


def test_without_opencv_names_the_extra(png, tmp_path, monkeypatch):
    real_import = builtins.__import__

    def no_cv2(name, *args, **kwargs):
        if name == "cv2":
            raise ImportError("no cv2")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_cv2)
    with pytest.raises(LabError, match=r"torq-compiler\[image\]"):
        image.image_to_raw(str(png), str(tmp_path / "x.npy"), 0, 0, "npy")
