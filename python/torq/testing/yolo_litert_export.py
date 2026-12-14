# Copyright 2026 SYNAPTICS Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""LiteRT export of an ultralytics YOLO model, in this process or in a child process.

The LiteRT converter that ultralytics uses bundles its own copy of LLVM and MLIR. On macOS, dyld
merges the weak symbols of all the loaded libraries, so the export can't run in a process that
loaded TensorFlow or IREE:
- TensorFlow loaded: the process aborts ("CommandLine Error: Option 'enable-knowledge-retention'
  registered more than once!")
- IREE loaded: the process crashes (segmentation fault)

torq.testing loads both, so on macOS the export runs in a child process that imports neither.

The child runs this file as a script: it must not import torq.testing, which imports IREE.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path


def _export(pt_file, data_yaml, input_size, output):
    from unittest.mock import patch

    from ultralytics import YOLO
    from ultralytics.data import utils as data_utils
    from ultralytics.utils import checks

    # no automatic install of missing packages, and no font download
    with patch.object(checks, "AUTOINSTALL", False), patch.object(data_utils, "check_font"):
        exported = YOLO(str(pt_file)).export(format="litert", quantize=8, data=str(data_yaml),
                                             imgsz=input_size)
    shutil.copyfile(exported, output)


def _export_in_child_process():
    """True if the export must run in a child process (see the module).

    TORQ_YOLO_EXPORT_IN_CHILD=1 or 0 forces the choice.
    """
    forced = os.environ.get("TORQ_YOLO_EXPORT_IN_CHILD")
    if forced is not None:
        return forced == "1"
    return sys.platform == "darwin" and ("iree.compiler" in sys.modules or "tensorflow" in sys.modules)


def export_int8_litert(pt_file, data_yaml, input_size, output):
    """Export the YOLO model of pt_file to an INT8 TFLite model with FP32 I/O, written to output.

    data_yaml is the dataset YAML of the calibration images, input_size the side of the square
    input image.
    """
    if not _export_in_child_process():
        _export(pt_file, data_yaml, input_size, output)
        return
    # -P: don't put the directory of this file on sys.path, its numpy.py would hide numpy
    cmd = [sys.executable, "-P", __file__, str(pt_file), str(data_yaml), str(input_size), str(output)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"YOLO LiteRT export in a child process failed ({result.returncode}):\n"
            f"{result.stderr[-4000:]}"
        )


if __name__ == "__main__":
    # Usage: yolo_litert_export.py <.pt file> <dataset YAML> <input size> <output .tflite>
    _export(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
