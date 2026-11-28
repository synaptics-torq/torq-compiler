from __future__ import annotations

import mmap as mmap_mod
import os
import logging
import time
import subprocess
from collections.abc import Iterable, Mapping
from typing import Literal

import numpy.typing as npt
try:
    import iree.runtime as iree_rt
    IREE_RT_AVAILABLE = True
except ImportError:
    IREE_RT_AVAILABLE = False

from .base import InferenceRunner
from .utils import TensorInfo, get_inputs_and_outputs, random_inputs_from_info

__all__ = [
    "run_vmfb",
    "profile_vmfb_inference_time",
    "VMFBInferenceRunner",
]


def run_vmfb(
    model_path: str | os.PathLike,
    inputs: Iterable[str],
    outputs: Iterable[str],
    device: str = "torq",
    n_threads: int | None = None,
    iree_binary: str | os.PathLike = None,
) -> float:
    """Run a VMFB model via ``iree-run-module`` and return wall-clock time in ms.

    Args:
        model_path: Path to the ``.vmfb`` file.
        inputs: Input descriptors forwarded as ``--input`` flags.
        outputs: Output descriptors forwarded as ``--output`` flags.
        device: IREE device URI.
        n_threads: Worker thread count (defaults to ``os.cpu_count()``).
        iree_binary: Path to ``iree-run-module`` binary, resolves from PATH if not provided.

    Returns:
        Elapsed wall-clock time in milliseconds.

    Raises:
        RuntimeError: If the ``iree-run-module`` subprocess exits with an error.
    """
    n_threads = n_threads if (isinstance(n_threads, int) and n_threads > 0) else os.cpu_count()
    cmd: list[str] = [
        str(iree_binary) or "iree-run-module",
        f"--device={device}",
        f"--task_topology_group_count={n_threads}",
        f"--task_topology_max_group_count={n_threads}",
        f"--module={model_path}"
    ]
    cmd.extend([f"--input={inp}" for inp in inputs])
    cmd.extend([f"--output={out}" for out in outputs])

    st = time.perf_counter_ns()
    result = subprocess.run(
        cmd,
        text=True,
        stdout=subprocess.DEVNULL,   # discard all stdout
        stderr=subprocess.PIPE       # capture stderr only
    )
    et = time.perf_counter_ns()

    if result.returncode != 0:
        raise RuntimeError(
            f"Failed to run VMFB model '{str(model_path)}':\n"
            + result.stderr.strip()
        )

    return (et - st) / 1e6


def profile_vmfb_inference_time(
    model_path: str | os.PathLike | VMFBInferenceRunner,
    inputs: Iterable[npt.NDArray] | None = None,
    *,
    n_iters: int = 5,
    do_warmup: bool = True,
    function: str = "main",
    device: str = "torq",
    n_threads: int | None = None,
    load_method: Literal["preload", "mmap"] = "preload",
    load_model_to_mem: bool = True,
    runtime_flags: Iterable[str] = None,
    device_io: bool = False,
):
    """Load or reuse a VMFB model and run inference ``n_iters`` times for profiling.

    Args:
        model_path: Path to the ``.vmfb`` file or an existing
            :class:`VMFBInferenceRunner`.
        inputs: Input arrays; generated randomly from model metadata when *None*.
        n_iters: Number of timed inference iterations.
        do_warmup: If True, run one untimed warmup pass first.
        function: Exported function name inside the module.
        device: IREE device URI.
        load_method: ``"preload"`` copies into memory; ``"mmap"`` memory-maps the file.
        n_threads: Worker thread count.
        load_model_to_mem: Load model into memory during initialization.
        runtime_flags: Extra IREE runtime flags.
        device_io: Pass inputs and outputs as :class:`~iree.runtime.DeviceArray` objects instead of NumPy arrays.

    Returns:
        Average wall-clock inference time in milliseconds.

    Raises:
        ValueError: If *inputs* is None and reflection metadata is unavailable.
    """
    if isinstance(model_path, VMFBInferenceRunner):
        runner = model_path
    else:
        runner = VMFBInferenceRunner(
            model_path,
            function=function,
            device_uri=device,
            n_threads=n_threads,
            load_method=load_method,
            load_model_to_mem=load_model_to_mem,
            runtime_flags=runtime_flags,
            device_outputs=device_io,
        )
    if not inputs:
        if runner.inputs_info is None:
            raise ValueError("Input tensor info unavailable from model reflection data; please provide inputs explicitly")
        inputs = random_inputs_from_info(runner.inputs_info)
    if device_io:
        inputs = list(inputs.values()) if isinstance(inputs, Mapping) else inputs
        inputs = [runner.allocate_device_array(inp) for inp in inputs]
    if do_warmup:
        runner.infer(inputs)
    total_time_ms: float = 0.0
    for _ in range(n_iters):
        runner.infer(inputs)
        total_time_ms += runner.infer_time_ms
    return total_time_ms / n_iters


class VMFBInferenceRunner(InferenceRunner):
    """InferenceRunner backed by the IREE runtime for ``.vmfb`` modules."""

    def __init__(
        self,
        model_path: str | os.PathLike,
        *,
        function: str = "main",
        device_uri: str = "torq",
        n_threads: int | None = None,
        load_method: Literal["preload", "mmap"] = "preload",
        load_model_to_mem: bool = True,
        runtime_flags: Iterable[str] | None = None,
        device_outputs: bool = False,
        torq_hw_type: str = "astra_machina",
    ):
        """InferenceRunner backed by the IREE runtime for ``.vmfb`` modules.

        Args:
            model_path: Path to the ``.vmfb`` file.
            function: Exported function name inside the module.
            device_uri: IREE device identifier.
            n_threads: Worker thread count.
            torq_hw_type: Torq HW backend for the ``torq`` device. Defaults to
                ``astra_machina`` (the SoC NPU); other backends such as ``sim``
                (x86 CModel simulator) or ``aws_fpga`` must be set explicitly.
            load_method: ``"preload"`` copies into memory; ``"mmap"`` memory-maps the file.
            load_model_to_mem: Load model into memory during initialization.
            runtime_flags: Extra IREE runtime flags.
            device_outputs: If True, :meth:`infer` returns on-device
                :class:`~iree.runtime.DeviceArray` objects instead of
                NumPy arrays.

        Raises:
            RuntimeError: If the IREE Runtime python API is not installed.
        """
        if not IREE_RT_AVAILABLE:
            raise RuntimeError("IREE Runtime python API not available in environment")

        super().__init__(model_path)
        self._device_outputs = device_outputs
        self._logger = logging.getLogger(__class__.__name__)
        self._function = function
        self._device_uri = device_uri
        self._load_method = load_method
        self._logger.debug("Using IREE runtime at '%s'", str(iree_rt.__file__))

        flags = set()
        if isinstance(n_threads, int) and n_threads > 0:
            flags.add(f"--task_topology_group_count={n_threads}")
            flags.add(f"--task_topology_max_group_count={n_threads}")
            self._logger.debug("Using %d threads for inference", n_threads)
        if device_uri == "torq":
            function = "main"
            flags.add(f"--torq_hw_type={torq_hw_type}")
        if runtime_flags:
            for flag in runtime_flags:
                flags.add(flag)
        
        if flags:
            iree_rt.flags.parse_flags(*flags)

        self._device = iree_rt.get_device(self._device_uri)
        self._invoker = None
        self._inputs_info = None
        self._outputs_info = None
        self._function_names: list[str] = []
        if load_model_to_mem:
            self._load_invoker()
        self._logger.info("Loaded VMFB model '%s'", str(self._model_path))

    @property
    def inputs_info(self) -> list[TensorInfo] | None:
        return self._inputs_info

    @property
    def outputs_info(self) -> list[TensorInfo] | None:
        return self._outputs_info

    @property
    def function_names(self) -> list[str]:
        return self._function_names

    @property
    def device(self):
        """The underlying IREE HAL device used by this runner."""
        if self._invoker is None:
            self._load_invoker()
        return self._device

    def _load_invoker(self):
        """Load the VMFB module and resolve the target function invoker.

        Raises:
            ValueError: If the requested function is not found in the module.
        """
        if self._load_method == "mmap":
            module = iree_rt.load_vm_flatbuffer_file(self._model_path, driver=self._device_uri)
            vm_module = module.vm_module
            self._logger.debug("'%s' loaded via mmap", str(self._model_path))
        else:
            instance = iree_rt.VmInstance()
            hal_module = iree_rt.create_hal_module(instance, self._device)
            f = open(self._model_path, "rb")
            self._mmap = mmap_mod.mmap(f.fileno(), 0, access=mmap_mod.ACCESS_READ)
            f.close()
            # Hint the kernel to start paging data in now, approximating preload behaviour.
            self._mmap.madvise(mmap_mod.MADV_WILLNEED)
            vm_module = iree_rt.VmModule.wrap_buffer(instance, self._mmap)
            _ctx = iree_rt.SystemContext(vm_modules=[hal_module, vm_module])
            module = _ctx.modules[vm_module.name]
            # Creating the context copied the code segments and constants to device memory.
            # Drop the pages of the mapping; the few that are read later are paged in again.
            self._mmap.madvise(mmap_mod.MADV_DONTNEED)
            self._logger.debug("'%s' preloaded via mmap + madvise", str(self._model_path))

        self._function_names = list(vm_module.function_names)
        if self._function not in self._function_names:
            valid_functions = ", ".join(repr(name) for name in self._function_names) or "<none>"
            raise ValueError(
                f"Function '{self._function}' not found in '{self._model_path}'. "
                f"Valid functions: {valid_functions}"
            )
        self._invoker = module[self._function]
        io_info = get_inputs_and_outputs(self._invoker, self._function)
        if io_info:
            self._inputs_info, self._outputs_info = io_info

    def _infer(self, inputs: Iterable[npt.NDArray | iree_rt.DeviceArray] | Mapping[str, npt.NDArray | iree_rt.DeviceArray]) -> list:
        """Run a single inference pass.

        *inputs* may contain NumPy arrays, :class:`~iree.runtime.DeviceArray`, or a mix of both.

        Returns DeviceArray outputs when ``device_outputs`` is set,
        otherwise transfers results to host and returns NumPy arrays.
        """
        if isinstance(inputs, Mapping):
            inputs = list(inputs.values())
        if self._invoker is None:
            self._load_invoker()
        result = self._invoker(*inputs)
        if isinstance(result, tuple):
            results = list(result)
        else:
            results = [result]
        if self._device_outputs:
            return results
        return [r.to_host() for r in results]

    def allocate_device_array(
        self,
        array: npt.NDArray,
    ) -> iree_rt.DeviceArray:
        """Allocate a device buffer and copy *array* into it.

        The returned :class:`~iree.runtime.DeviceArray` can be passed
        directly to :meth:`infer` without further copies.
        """
        return iree_rt.asdevicearray(
            self.device,
            array,
            implicit_host_transfer=True,
        )
