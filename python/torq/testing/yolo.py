# Copyright 2026 SYNAPTICS Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Pre/post-processing helpers shared by the YOLO object-detection tests."""

from pathlib import Path

import cv2
import numpy as np


def fixture_data(value):
    """The raw value behind a versioned fixture (VersionedData, VersionedFile, ...)."""
    if isinstance(value, Path):
        return str(value)
    data = value.data if hasattr(value, "data") else value
    if hasattr(data, "file_path"):
        return str(data.file_path)
    return data


def letterbox(img, new_shape=(320, 320), normalize=True):
    """Letterbox-resize a BGR image as the Ultralytics pipeline does.

    Returns (NHWC RGB image, pad=(top_frac, left_frac)). By default the image
    is float32 in [0, 1]; with normalize=False it is UINT8 in [0, 255].
    """
    shape = img.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw = (new_shape[1] - new_unpad[0]) / 2
    dh = (new_shape[0] - new_unpad[1]) / 2
    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    pad = (top / img.shape[0], left / img.shape[1])
    img = img[..., ::-1][None]  # BGR -> RGB, add batch dim
    if normalize:
        img = np.ascontiguousarray(img, dtype=np.float32) / 255.0
    else:
        img = np.ascontiguousarray(img)
    return img, pad


def bbox_iou(a, b):
    """IoU of two boxes in [x, y, w, h] format."""
    inter_x1 = max(a[0], b[0])
    inter_y1 = max(a[1], b[1])
    inter_x2 = min(a[0] + a[2], b[0] + b[2])
    inter_y2 = min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0
