# Copyright 2025-2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""TFLite-to-MLIR model import.

Source-model importing for the pipeline: converts a TFLite model to MLIR
via ``tosa-converter-for-tflite``. FlatBuffer layer extraction lives in
:mod:`torq.lab.model_tools.extraction.tflite`.

tosa-converter-for-tflite is built against its own LLVM. Its ``--text`` output
uses that LLVM's TOSA syntax, which the compiler's MLIR no longer parses since
IREE 3.13 (TOSA ops print their properties as ``pad([...])``, not in an attribute
dictionary). Its bytecode stays readable across MLIR versions, so convert to
bytecode and print it with the compiler's own MLIR.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Union

from torq.lab.logging import is_verbose

PathLike = Union[str, Path]


def write_mlir_text_from_bytecode(bytecode_path: PathLike, text_path: PathLike) -> None:
    """Print an MLIR bytecode file as text with the compiler's MLIR."""
    from iree.compiler import ir

    with ir.Context():
        module = ir.Module.parse(Path(bytecode_path).read_bytes())
        Path(text_path).write_text(str(module))


def run_tflite_to_tosa(
    tflite_model_path: PathLike,
    output_mlir_path: PathLike,
    tool: str = "tosa-converter-for-tflite",
    **run_kwargs,
) -> subprocess.CompletedProcess:
    """Run the converter on a TFLite model and write TOSA MLIR text.

    ``run_kwargs`` are passed to ``subprocess.run`` (e.g. ``capture_output``,
    ``timeout``, ``check``). The text is written only when the converter
    succeeds; the converter's result is returned either way.
    """
    with tempfile.TemporaryDirectory(prefix="torq_tflite_to_tosa_") as tmp:
        bytecode = Path(tmp) / "model.tosa.mlirbc"
        result = subprocess.run(
            [tool, str(tflite_model_path), "--bytecode", "-o", str(bytecode)], **run_kwargs
        )
        if result.returncode == 0:
            write_mlir_text_from_bytecode(bytecode, output_mlir_path)
    return result


def convert_tflite_to_mlir(model_path, output_path, timeout=300):
    """Convert a TFLite model file to MLIR via ``tosa-converter-for-tflite``.

    Runs the converter in a subprocess and prints its bytecode as text with the
    compiler's MLIR (see :func:`run_tflite_to_tosa`). Raises ``RuntimeError``
    with full diagnostics on failure.
    """
    model_path = Path(model_path)
    output_path = Path(output_path)

    tool = shutil.which("tosa-converter-for-tflite")
    if tool is None:
        raise RuntimeError(
            "tosa-converter-for-tflite not found on PATH; install the [tflite] extra"
        )

    try:
        result = run_tflite_to_tosa(
            model_path, output_path, tool=tool,
            capture_output=True, text=True, timeout=timeout
        )

        if result.returncode != 0:
            # Provide full diagnostic information
            error_msg = f"tosa-converter-for-tflite failed for {model_path}\n"
            error_msg += f"Return code: {result.returncode}\n"
            error_msg += f"stdout:\n{result.stdout or '(empty)'}\n"
            error_msg += f"stderr:\n{result.stderr or '(empty)'}\n"
            error_msg += f"Model file size: {model_path.stat().st_size if model_path.exists() else 'N/A'} bytes"
            raise RuntimeError(error_msg)

        if is_verbose():
            print(f"[MLIR] Successfully converted {model_path} to {output_path}")

    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"tosa-converter-for-tflite timed out for {model_path}\n"
            "This may indicate the model is too large or complex for the current environment."
        )
    except Exception as e:
        raise RuntimeError(
            f"tosa-converter-for-tflite failed with exception for {model_path}\n"
            f"Error: {type(e).__name__}: {e}"
        )
