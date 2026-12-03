import ctypes
import logging
import os
from typing import (
    Dict,
    List,
    Optional,
    Tuple,
    Union,
)
from dataclasses import dataclass, field
from iree.compiler.ir import Context, Operation, Value, Location, Block, BlockArgument, Module, MemRefType, \
    FlatSymbolRefAttr
from collections import OrderedDict
from enum import Enum
from abc import ABC, abstractmethod
import re
import sys
import types
import torq.lab.profiling.location as loc_utils


logger = logging.getLogger("torq.lab.debug_info")

# Each time the MLIR Python bindings wrap an operation, they import the Python module of its
# dialect (iree.compiler.dialects.<dialect>). The Torq dialects have none, and a failed import is
# retried on every operation: on large dispatches this was most of the debug info load time.
# Registering empty modules makes the lookup succeed at once.
for _dialect in ("torq_hl", "torq_hw"):
    _module_name = f"iree.compiler.dialects.{_dialect}"
    sys.modules.setdefault(_module_name, types.ModuleType(_module_name))

_capsule_pointer = ctypes.pythonapi.PyCapsule_GetPointer
_capsule_pointer.restype = ctypes.c_void_p
_capsule_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_capsule_name = ctypes.pythonapi.PyCapsule_GetName
_capsule_name.restype = ctypes.c_char_p
_capsule_name.argtypes = [ctypes.py_object]


def _ir_key(ir_object):
    """
    Dict key for an MLIR operation or location: the address of its C++ object.

    The MLIR Python objects are bad dict keys. An operation hashes by its structure, so all ops
    with no operands and no attributes (such as torq_hw.dma_in_wait) get one hash value, and
    each dict access compares the key with all of them. Two Python objects of one location are
    equal but have different hash values, so a dict never finds the location again.
    The C++ address is the same for all Python objects of one IR object, and is different for
    different IR objects. Objects that are not MLIR objects (such as HalOperation) are their
    own key.
    """
    capsule = getattr(ir_object, "_CAPIPtr", None)
    if capsule is None:
        return ir_object
    return _capsule_pointer(capsule, _capsule_name(capsule))


def cycles_to_ns(cycles: int, frequency_mhz: int):
    """Convert cycles to nanoseconds given a clock frequency in MHz."""

    return int(cycles * 1000 / frequency_mhz)


def _safe_total_time_ns(start_time_ns: Optional[int], end_time_ns: Optional[int]) -> Optional[int]:
    """Compute total time in ns, returning None if either endpoint is None."""
    if start_time_ns is not None and end_time_ns is not None:
        return end_time_ns - start_time_ns
    return None


@dataclass
class EventData:
    """
    Represents a row in the runtime profiling log for a given event.

    The profiling log contains two events per action: one for the beginning of the action and one for the end.

    """

    action_id: int
    event: str
    timestamp_ns: int


@dataclass
class InvocationEventData:
    invocation_id: int
    dispatch_name: str
    event_data: List[EventData] = field(default_factory=list)


# The HAL calls that bound a run: the total duration of a run goes from the first to the last of
# them. The runtime also profiles other HAL calls (buffer allocation and release, command buffer
# creation, ...): those are kept only when they are inside this window, because they also happen
# while the model is loaded and when it is unloaded.
HAL_WINDOW_SCOPES = (
    "__HAL_QUEUE_EXECUTE__",
    "__HAL_COMMAND_BUFFER_DISPATCH__",
    "__HAL_COMMAND_BUFFER_COPY_BUFFER__",
)


def is_hal_detail_scope(dispatch_name: str) -> bool:
    """True for a profiled HAL call that doesn't bound the run (see HAL_WINDOW_SCOPES)."""
    return dispatch_name.startswith("__HAL") and dispatch_name not in HAL_WINDOW_SCOPES


def parse_profiling_log(profiling_file: str, time_scale: float = None) -> List[InvocationEventData]:
    """
    Parse the profiling log produced by the runtime (with --torq_profile_host) and return
    a list of InvocationEventData objects representing the events in the log.
    """

    # Imported lazily so this module (and ``python -m torq.lab.profiling.perfetto``)
    # stays importable without the [profile] extra.
    import pandas as pd

    profiling_data = pd.read_csv(profiling_file, sep=',')

    invocations = {}

    for _, row in profiling_data.iterrows():

        dispatch_name = str(row['dispatch_name']).strip()
        invocation_id = int(row['invocation_id'])

        invocation_data = invocations.get(invocation_id)

        if invocation_data is None:
            invocation_data = InvocationEventData(invocation_id=invocation_id, dispatch_name=dispatch_name)
            invocations[invocation_id] = invocation_data

        entry = EventData(
            action_id=int(row['action_id']),
            event=row['event'],
            timestamp_ns=int(row['timestamp_us'] * 1000 * (time_scale if time_scale is not None else 1)))

        invocation_data.event_data.append(entry)

    return invocations.values()


class ActionType(str, Enum):
    """
    Type of runtime action as present in runtime profiling log
    """
    ALLOC = "ALLOC"
    DEALLOC = "DEALLOC"
    NSS_START = "NSS_START"
    NSS_WAIT = "NSS_WAIT"
    HOST_START = "HOST_START"
    HOST_WAIT = "HOST_WAIT"
    HOST_COPY = "HOST_COPY"
    DISPATCH = "DISPATCH"
    INIT = "INIT"


@dataclass
class ActionProfilingData:
    """
    Profiling information for a given runtime action, this is derived from the original
    profiling log by matching the begin and end events for each action id.
    """
    action_id: int
    action_type: ActionType
    start_time_ns: int
    end_time_ns: int

    @property
    def total_time_ns(self) -> int:
        return self.end_time_ns - self.start_time_ns


def generate_action_profiling_data(raw_entries: List[EventData]) -> OrderedDict[int, ActionProfilingData]:
    """
    Generate ActionProfilingData objects for each action by matching the start and end events in the profiling log.
    """

    result = {}

    for entry in raw_entries:

        action_name, event_type = entry.event.rsplit("_", 1)

        action_entry = result.get(entry.action_id)

        if action_entry is None:

            action_entry = ActionProfilingData(
                action_id=entry.action_id,
                action_type=ActionType(action_name),
                start_time_ns=None,
                end_time_ns=None
            )

            result[entry.action_id] = action_entry

        if event_type == "BEGIN":
            action_entry.start_time_ns = entry.timestamp_ns
        elif event_type == "END":
            action_entry.end_time_ns = entry.timestamp_ns
        else:
            raise ValueError(f"Unknown event type {event_type} in profiling log")

    return result



class ActionDebugInfo:

    def __init__(self, dispatch: 'DispatchDebugInfo', operation: Operation):
        self.dispatch = dispatch
        self.operation = operation
        self.workunit = None

    @property
    def is_start_nss_action(self) -> bool:
        return self.operation.name == "torq_hl.start_program" and str(self.operation.operands[0].type) == "!torq_hl.invocation<nss>"

    @property
    def nss_program(self) -> Optional[Value]:
        if not self.is_start_nss_action:
            return None

        invocation = self.operation.operands[0]
        return invocation.owner.operands[0].owner

    @property
    def nss_invocation_args(self) -> Optional[List[Value]]:
        if not self.is_start_nss_action:
            return None

        args_offset = 1 + self.operation.attributes["operandSegmentSizes"][1]
        return self.operation.operands[args_offset:]

    @property
    def action_id(self) -> int:
        return self.operation.attributes["torq-action-id"].value

    @property
    def start_time_ns(self) -> Optional[int]:
        return self.dispatch.get_operation_start_time_ns(self.operation)

    @property
    def end_time_ns(self) -> Optional[int]:
        return self.dispatch.get_operation_end_time_ns(self.operation)

    @property
    def total_time_ns(self) -> Optional[int]:
        return _safe_total_time_ns(self.start_time_ns, self.end_time_ns)

    @property
    def location(self) -> Location:
        return self.operation.location


class Executor(Enum):
    HOST = "HOST"
    HOST_COPY = "HOST_COPY"
    NSS = "NSS"
    CSS = "CSS"
    SLICE = "SLICE"
    CDMA = "CDMA"
    DMA_IN = "DMA_IN"
    DMA_OUT = "DMA_OUT"
    NSS_CFG = "NSS_CFG"
    HAL = "HAL"


# Ops that only give a new view of the memref in operand 0
_MEMREF_VIEW_OPS = {"memref.subview", "memref.collapse_shape", "memref.expand_shape", "memref.cast",
                    "memref.reinterpret_cast", "memref.reshape", "torq_hl.reinterpret_cast"}

# Ops that give code or a descriptor that a DMA loads, and the label of that data
_CODE_SOURCE_LABELS = {
    "torq_hl.get_block": "nss code",
    "torq_hl.program_code": "code css",
    "torq_hl.create_invocation": "code invocation",
}

_SLICE_CODE_PREFIX = "__const_descriptor_slice_program_torq_hl."


def buffer_key(value: Value, dispatch):
    """
    Identify the buffer that a memref value points into. Views are followed to their source, and
    the block arguments of an NSS program are followed to the values that the program gets (see
    dispatch.nss_blocks_info). A global buffer is identified by its symbol name, because each
    memref.get_global op of the same symbol gives a different value. Other buffers are identified
    by their root value.
    """
    seen = set()
    while value not in seen:
        seen.add(value)
        if isinstance(value.owner, Block):
            block_info = dispatch.nss_blocks_info.get(value.owner)
            if block_info is None:
                break
            value = block_info.get_argument(value)
            continue
        operation = value.owner.operation
        if operation.name in _MEMREF_VIEW_OPS:
            value = operation.operands[0]
        elif operation.name == "memref.get_global":
            return str(operation.attributes["name"])
        else:
            break
    return value


def buffer_label(key) -> str:
    """
    Short name of the kind of data in a buffer (see buffer_key): "code <kernel>" for program code,
    "const", "intermediate", "nss code", or "external" for a buffer of the model inputs and outputs.
    """
    if isinstance(key, str):
        symbol = key.lstrip("@").strip('"')
        if symbol.startswith(_SLICE_CODE_PREFIX):
            # Drop the invocation indexes, e.g. "conv2d_3_3" -> "conv2d"
            return "code " + re.sub(r"(_[0-9]+)+$", "", symbol[len(_SLICE_CODE_PREFIX):])
        if symbol.startswith("__const"):
            return "const"
        if symbol.startswith("__intermediate"):
            return "intermediate"
        return symbol
    if isinstance(key.owner, Block) or key.owner.operation.name == "torq_hl.map_binding":
        return "external"
    return _CODE_SOURCE_LABELS.get(key.owner.operation.name, key.owner.operation.name)


def memref_bytes(value: Value) -> Optional[int]:
    """Size in bytes of a statically shaped memref value, or None."""
    return memref_type_bytes(value.type)


def memref_type_bytes(memref_type) -> Optional[int]:
    """Size in bytes of a statically shaped memref type, or None."""
    memref_type = MemRefType(memref_type)
    bit_width = getattr(memref_type.element_type, "width", None)
    if not memref_type.has_static_shape or bit_width is None:
        return None
    count = 1
    for dim in memref_type.shape:
        count *= dim
    return count * bit_width // 8


def format_bytes(size: int) -> str:
    """Format a byte count, e.g. "640 B" or "17.1 KiB"."""
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KiB"
    return f"{size / (1024 * 1024):.1f} MiB"


def _transfer_trace_name(label: str, size: Optional[int]) -> str:
    """Slice name of a data transfer: the kind of data, and its size unless it is program code."""
    if size is None or label.startswith("code ") or label == "nss code":
        return label
    return f"{label} {format_bytes(size)}"


def _optional_int_attr(operation: Operation, name: str) -> Optional[int]:
    if name in operation.attributes:
        return operation.attributes[name].value
    return None


def _dma_data_annotations(
    src: Value, dst: Value, src_address: Optional[int], dst_address: Optional[int]
) -> Dict[str, str]:
    """Detail-panel entries (source/dest memref type and address) for a DMA transfer."""
    result = {}

    size = memref_bytes(dst)
    if size is not None:
        result["bytes"] = size

    result["source"] = str(src.type)
    if src_address is not None:
        result["source address"] = hex(src_address)

    result["dest"] = str(dst.type)
    if dst_address is not None:
        result["dest address"] = hex(dst_address)

    return result


class WorkUnitDebugInfo(ABC):
    """
    A work unit is a unit of execution on a given executor (e.g. Slice / NSS CFG / Host )

    A work unit starts at a given start_time, is ready at a given ready_time and
    releases the executor at a given end_time.
    """

    def __init__(self, dispatch: 'DispatchDebugInfo', start_operation: Operation, end_operation: Operation):
        self.dispatch = dispatch
        self.start_operation = start_operation
        self.end_operation = end_operation

    # The trace code asks for the times of each work unit many times. The setters keep the dict
    # keys (see _ir_key) of the operations that hold the times, so that a query does not make
    # them again.

    @property
    def start_operation(self) -> Operation:
        return self._start_operation

    @start_operation.setter
    def start_operation(self, operation: Operation):
        self._start_operation = operation
        self._start_key = _ir_key(operation)
        self._start_time_key = _ir_key(self._timed_operation(operation))

    @property
    def end_operation(self) -> Operation:
        return self._end_operation

    @end_operation.setter
    def end_operation(self, operation: Operation):
        self._end_operation = operation
        self._end_time_key = _ir_key(self._timed_operation(operation))

    def _timed_operation(self, operation: Optional[Operation]) -> Optional[Operation]:
        """The operation that holds the start or end time of this work unit for operation."""
        return operation

    @property
    def executor_instance_id(self) -> int:
        return 0

    @property
    @abstractmethod
    def executor(self) -> Executor:
        pass

    @property
    def location(self) -> Location:
        return self.start_operation.location

    @property
    def trace_name(self) -> str:
        """
        Short slice name for the trace viewer. Work units of the same kind share
        this name, so the viewer gives them one color and groups them in its
        summary tables. The details go in annotations.
        """
        return self.pretty_name()

    @property
    def annotations(self) -> Dict[str, Union[str, int]]:
        """Key/value details shown in the profiler's slice detail panel."""
        return {"location": self.dispatch.debug_info.pretty_print_location(self.location)}

    @property
    def buffers_read(self) -> List:
        """Keys (see buffer_key) of the buffers that a data transfer reads."""
        return []

    @property
    def buffers_written(self) -> List:
        """Keys (see buffer_key) of the buffers that a data transfer writes."""
        return []

    @property
    def buffers_used(self) -> List:
        """Keys (see buffer_key) of the buffers that a compute unit uses (read or write is not known)."""
        return []

    @property
    def start_time_ns(self) -> Optional[int]:
        return self.dispatch.get_operation_start_time_ns(self._start_time_key)

    @property
    def end_time_ns(self) -> Optional[int]:
        return self.dispatch.get_operation_end_time_ns(self._end_time_key)

    @property
    def total_time_ns(self) -> Optional[int]:
        return _safe_total_time_ns(self.start_time_ns, self.end_time_ns)

    @property
    def ready_time_ns(self) -> Optional[int]:
        """
        Time at which the work unit has completed its execution, this may be earlier
        than the end_time in case the execution results are ready but need to be
        acknowledged by the caller to free the executor.
        """
        start_time = self.start_time_ns
        async_duration = self.dispatch.get_operation_async_duration_ns(self._start_key)

        if start_time is not None and async_duration is not None:
            return start_time + async_duration

        return None

    @classmethod
    def pretty_name(cls):
        if hasattr(cls, "_pretty_name"):
            return cls._pretty_name

        name = cls.__name__.replace("WorkUnitDebugInfo", "")
        cls._pretty_name = re.sub(r'([A-Z])', r' \1', name).strip()

        return cls._pretty_name

    @property
    def pretty_print(self):
        return self.pretty_name() + " | " + self.dispatch.debug_info.pretty_print_location(self.location)


class HostProgramWorkUnitDebugInfo(WorkUnitDebugInfo):

    @property
    def invocation(self) -> Value:
        return self.start_operation.operands[0]

    @property
    def executor(self) -> Executor:
        return Executor.HOST


class HostCopyWorkUnitDebugInfo(WorkUnitDebugInfo):

    @property
    def executor(self) -> Executor:
        return Executor.HOST_COPY


class HalWorkUnitDebugInfo(WorkUnitDebugInfo):

    @property
    def executor(self) -> Executor:
        return Executor.HAL


class NssProgramWorkUnitDebugInfo(WorkUnitDebugInfo):

    def __init__(self, dispatch, start_operation, end_operation):
        super().__init__(dispatch, start_operation, end_operation)
        self.slice_used = [False, False]
        self.dma_out_used = False
        self.dma_in_used = False
        self.cdma_used = False
        self.css_used = False
        self.related_workunits = set()
        self.start_action : Optional[ActionDebugInfo] = None
        self.end_action : Optional[ActionDebugInfo] = None

    @property
    def invocation(self) -> Value:
        return self.start_operation.operands[0]

    @property
    def executor(self) -> Executor:
        return Executor.NSS

    @property
    def related_slice_invocations_names(self) -> List[str]:
        invocation_names = []

        for related_workunit in self.related_workunits:
            if isinstance(related_workunit, SliceProgramWorkUnitDebugInfo):
                invocation_names.append(related_workunit.invocation_name)

        return invocation_names

    @property
    def program_name(self) -> str:
        invocation = self.start_operation.operands[0]
        return invocation.owner.attributes["name"].value

    @property
    def job_id(self) -> Optional[int]:
        invocation = self.start_operation.operands[0]
        return invocation.owner.operation.attributes["torq-job-id"].value

    @property
    def pretty_print(self):
        details = self.pretty_name() + " | " + self.program_name + " | " + self.dispatch.debug_info.pretty_print_location(self.location)

        invocation_names = self.related_slice_invocations_names

        if len(invocation_names) > 0:
            details += f"| Torq Kernels: [{', '.join(invocation_names)}]"

        details += f" | Job: {self.job_id}"
        details += f" | Start Action: {self.start_action.action_id if self.start_action else 'N/A'}"
        details += f" | Wait Action: {self.end_action.action_id if self.end_action else 'N/A'}"

        return details

    @property
    def trace_name(self) -> str:
        return self.program_name

    @property
    def annotations(self) -> Dict[str, Union[str, int]]:
        result = super().annotations
        result["job"] = self.job_id
        result["start action"] = self.start_action.action_id if self.start_action else "N/A"
        result["wait action"] = self.end_action.action_id if self.end_action else "N/A"
        invocation_names = self.related_slice_invocations_names
        if invocation_names:
            result["torq kernels"] = ", ".join(sorted(invocation_names))
        return result


class NssCfgWorkUnitDebugInfo(WorkUnitDebugInfo):

    def __init__(self, dispatch, task_op):
        super().__init__(dispatch, task_op, task_op)

    @property
    def executor(self) -> Executor:
        return Executor.NSS_CFG

    @property
    def task_id(self) -> int:
        return self.start_operation.attributes["torq-task-id"].value

    @property
    def pretty_print(self):
        return f"{self.pretty_name()} | Task: {self.task_id} | " + self.dispatch.debug_info.pretty_print_location(self.location)

    @property
    def trace_name(self) -> str:
        """What the task starts and waits for, e.g. "dma_in start+wait" or "slice 0 start"."""
        actions = OrderedDict()
        for op in self.start_operation.regions[0].blocks[0].operations:
            unit, _, action = op.name.removeprefix("torq_hw.").rpartition("_")
            if action not in ("start", "wait"):
                continue
            if "id" in op.attributes:
                unit = f"{unit} {op.attributes['id'].value}"
            actions.setdefault(unit, []).append(action)

        if not actions:
            return self.pretty_name()
        return ", ".join(f"{unit} {'+'.join(unit_actions)}" for unit, unit_actions in actions.items())

    @property
    def annotations(self) -> Dict[str, Union[str, int]]:
        result = super().annotations
        result["task"] = self.task_id
        return result


class NssManagedWorkUnitDebugInfo(WorkUnitDebugInfo):
    """
    Work units that are managed by the NSS are started and stopped
    by operations inside a torq_hw.nss_task operation so the
    start_time/end_time is found differently than other
    work units where the timing is directly on the start
    and end operations (e.g. host programs and host copies)
    """

    def _timed_operation(self, operation: Optional[Operation]) -> Optional[Operation]:
        return operation.parent if operation is not None else None


class CssProgramWorkUnitDebugInfo(NssManagedWorkUnitDebugInfo):

    @property
    def executor(self) -> Executor:
        return Executor.CSS


class SliceProgramWorkUnitDebugInfo(NssManagedWorkUnitDebugInfo):

    @property
    def executor_instance_id(self) -> int:
        return self.start_operation.attributes["id"].value

    @property
    def executor(self) -> Executor:
        return Executor.SLICE

    @property
    def buffers_used(self) -> List:
        # Operand 0 is the invocation, the other operands are the memrefs of the program
        return [buffer_key(value, self.dispatch) for value in self.start_operation.operands[1:]]

    @property
    def invocation_name(self) -> str:
        invocation = self.dispatch.resolve_argument(self.start_operation, 0)
        return invocation.owner.attributes["name"].value[len("slice_program_torq_hl.") :]

    @property
    def pretty_print(self):
        return f"{self.pretty_name()} | {self.invocation_name}"

    @property
    def trace_name(self) -> str:
        # Drop the invocation index (e.g. "conv2d_3" -> "conv2d") so all calls of a kernel share a name
        return re.sub(r'_[0-9]+$', '', self.invocation_name)

    @property
    def annotations(self) -> Dict[str, Union[str, int]]:
        result = super().annotations
        result["invocation"] = self.invocation_name
        program_address = _optional_int_attr(self.start_operation, "program_address")
        if program_address is not None:
            result["program address"] = hex(program_address)
        return result


class CdmaWorkUnitDebugInfo(NssManagedWorkUnitDebugInfo):

    # cdma_start operand order follows its op definition: (dest, src).
    def is_from_dtcm(self) -> bool:
        input_operand = self.start_operation.operands[1]
        return "mem_space = dtcm" in str(input_operand.type.memory_space)


    def is_from_itcm(self) -> bool:
        input_operand = self.start_operation.operands[1]
        return "mem_space = itcm" in str(input_operand.type.memory_space)


    def is_to_dtcm(self) -> bool:
        output_operand = self.start_operation.operands[0]
        return "mem_space = dtcm" in str(output_operand.type.memory_space)

    def is_to_itcm(self) -> bool:
        output_operand = self.start_operation.operands[0]
        return "mem_space = itcm" in str(output_operand.type.memory_space)

    @property
    def executor(self) -> Executor:
        return Executor.CDMA

    @property
    def trace_name(self) -> str:
        source = self.start_operation.operands[1]
        return _transfer_trace_name(buffer_label(buffer_key(source, self.dispatch)), memref_bytes(source))

    @property
    def buffers_read(self) -> List:
        return [buffer_key(self.start_operation.operands[1], self.dispatch)]

    @property
    def buffers_written(self) -> List:
        return [buffer_key(self.start_operation.operands[0], self.dispatch)]

    @property
    def annotations(self) -> Dict[str, Union[str, int]]:
        result = super().annotations
        op = self.start_operation
        if len(op.operands) < 2:
            return result
        result.update(_dma_data_annotations(
            src=op.operands[1], dst=op.operands[0],
            src_address=_optional_int_attr(op, "src_address"),
            dst_address=_optional_int_attr(op, "dest_address"),
        ))
        return result


class NdmaWorkUnitDebugInfo(NssManagedWorkUnitDebugInfo):
    """NDMA in/out work unit. The moved memrefs and addresses live on the sibling
    *_cfg op, not the *_start op, so annotations are read from there."""

    _cfg_op_name: Optional[str] = None
    # Operand of the cfg op that is outside LRAM, and the label of an external buffer there
    _outside_operand_index: int = 0
    _external_label: str = ""

    @property
    def cfg_op(self) -> Optional[Operation]:
        task = self.start_operation.parent
        if task is None:
            return None
        for op in task.regions[0].blocks[0].operations:
            if op.name == self._cfg_op_name:
                return op
        return None

    @property
    def trace_name(self) -> str:
        cfg = self.cfg_op
        if cfg is None:
            return self.pretty_name()
        outside = cfg.operands[self._outside_operand_index]
        label = buffer_label(buffer_key(outside, self.dispatch))
        if label == "external":
            label = self._external_label
        return _transfer_trace_name(label, memref_bytes(outside))

    @property
    def buffers_read(self) -> List:
        cfg = self.cfg_op
        return [buffer_key(cfg.operands[0], self.dispatch)] if cfg is not None else []

    @property
    def buffers_written(self) -> List:
        cfg = self.cfg_op
        return [buffer_key(cfg.operands[1], self.dispatch)] if cfg is not None else []

    @property
    def annotations(self) -> Dict[str, Union[str, int]]:
        result = super().annotations
        cfg = self.cfg_op
        if cfg is None:
            return result
        result.update(_dma_data_annotations(
            src=cfg.operands[0], dst=cfg.operands[1],
            src_address=_optional_int_attr(cfg, "read_address"),
            dst_address=_optional_int_attr(cfg, "write_address"),
        ))
        return result


class DmaInWorkUnitDebugInfo(NdmaWorkUnitDebugInfo):

    _cfg_op_name = "torq_hw.dma_in_cfg"
    _outside_operand_index = 0
    _external_label = "input"

    @property
    def executor(self) -> Executor:
        return Executor.DMA_IN


class DmaOutWorkUnitDebugInfo(NdmaWorkUnitDebugInfo):

    _cfg_op_name = "torq_hw.dma_out_cfg"
    _outside_operand_index = 1
    _external_label = "output"

    @property
    def executor(self) -> Executor:
        return Executor.DMA_OUT


@dataclass
class PendingWorkUnits:
    host_program: Optional[HostProgramWorkUnitDebugInfo] = None
    nss_program: Optional[NssProgramWorkUnitDebugInfo] = None
    slice_programs: List[Optional[SliceProgramWorkUnitDebugInfo]] = field(default_factory=lambda: [None, None])
    css_program: Optional[CssProgramWorkUnitDebugInfo] = None
    cdma: Optional[CdmaWorkUnitDebugInfo] = None
    dma_in: Optional[DmaInWorkUnitDebugInfo] = None
    dma_out: Optional[DmaOutWorkUnitDebugInfo] = None


class OriginalLocationDebugInfo:

    def __init__(self, dispatch: 'DispatchDebugInfo', location: loc_utils.FileLineColLocation):
        self.dispatch = dispatch
        self.location = location
        self.workunits : OrderedDict[WorkUnitDebugInfo] = OrderedDict()


class BlockDebugInfo:

    def __init__(self, dispatch: 'DispatchDebugInfo', block: Block, args: List[Value]):
        self.dispatch = dispatch
        self.block = block
        self.args = args

    def get_argument(self, value: Value) -> Value:
        try:
            arg = BlockArgument(value)
            arg_index = arg.arg_number

            return self.dispatch.nss_blocks_info[arg.owner].args[arg_index]
        except ValueError:
            return value


@dataclass
class TimeDebugInfo:
    """When this operation will start execution"""
    start_time_ns: Optional[int]

    """When this operation will end execution"""
    end_time_ns: Optional[int]

    """How much time the workunit triggered by this operation will take to complete from the start_time_ns timestamp"""
    async_duration_ns: Optional[int] = None


class BaseDispatchDebugInfo(ABC):
    """
    Shared state and time-computation logic for all dispatch-level debug info
    containers (MLIR dispatches, HAL dispatches, combined views).
    """

    def __init__(self):
        self.operation_times_ns: Dict = {}
        self.compile_operation_times_ns: Dict = {}
        self.actions: OrderedDict = OrderedDict()
        self.workunits: List[WorkUnitDebugInfo] = []
        self.original_locations: List = []

    def lram_dispatches(self) -> List['DispatchDebugInfo']:
        """The MLIR dispatches in this view that have LRAM buffer information."""
        return []

    # --- operation-level time queries ---

    # Each query takes an operation or its _ir_key: _ir_key gives a key back with no change

    def get_operation_start_time_ns(self, operation) -> Optional[int]:
        time_info = self.operation_times_ns.get(_ir_key(operation))
        return time_info.start_time_ns if time_info is not None else None

    def get_operation_end_time_ns(self, operation) -> Optional[int]:
        time_info = self.operation_times_ns.get(_ir_key(operation))
        return time_info.end_time_ns if time_info is not None else None

    def get_operation_async_duration_ns(self, operation) -> Optional[int]:
        time_info = self.operation_times_ns.get(_ir_key(operation))
        return time_info.async_duration_ns if time_info is not None else None

    # --- compile-time estimate queries ---

    def get_compile_time_info(self, operation) -> Optional['TimeDebugInfo']:
        return self.compile_operation_times_ns.get(_ir_key(operation))

    # --- aggregate time from workunits ---

    @property
    def start_time_ns(self):
        start_times = [wu.start_time_ns for wu in self.workunits if wu.start_time_ns is not None]
        return min(start_times) if start_times else None

    @property
    def end_time_ns(self):
        end_times = [wu.end_time_ns for wu in self.workunits if wu.end_time_ns is not None]
        return max(end_times) if end_times else None

    @property
    def total_time_ns(self):
        return _safe_total_time_ns(self.start_time_ns, self.end_time_ns)


class DispatchDebugInfo(BaseDispatchDebugInfo):
    def __init__(self, debug_info: 'DebugInfo', module: Operation):
        super().__init__()
        # ! IMPORTANT: we need to keep a reference to the module or it
        # will be garbage collected and all operations will lose their
        # parent and thus become invalid
        self.module = module

        self.debug_info = debug_info

        for op in module.body.operations:
            if op.operation.name == "func.func":
                self.dispatch = op
                break
        else:
            raise ValueError("Dispatch function not found in module")

        # maps (block, arg_num) where block is a block of an NSS program to the value
        # that is passed to it when the program is executed
        self.block_arg_to_value = {}
        self.actions = self._load_actions()
        self.nss_blocks_info = {}
        self._load_nss_blocks_info()
        self.workunits = self._load_host_workunits()
        self.original_locations = self._load_original_locations()

    def lram_dispatches(self) -> List['DispatchDebugInfo']:
        return [self]

    def lram_buffer_ranges(self) -> Dict[str, Tuple[int, int]]:
        """
        LRAM address range (start, end) of each global LRAM buffer, by buffer_key
        (the symbol name). Buffers without an LRAM address or a static size are left out.
        """
        ranges = {}
        for op in self.module.body.operations:
            operation = op.operation
            if operation.name != "memref.global" or "lram_address" not in operation.attributes:
                continue
            size = memref_type_bytes(operation.attributes["type"].value)
            if size is None:
                continue
            address = operation.attributes["lram_address"].value
            # Print the symbol the same way as the name attribute of memref.get_global (see buffer_key)
            symbol = FlatSymbolRefAttr.get(operation.attributes["sym_name"].value, context=operation.context)
            ranges[str(symbol)] = (address, address + size)
        return ranges

    def _load_actions(self) -> OrderedDict[int, ActionDebugInfo]:
        actions = []
        for region in self.dispatch.operation.regions:
            for block in region:
                for op in block.operations:
                    if "torq-action-id" in op.operation.attributes:
                        action = ActionDebugInfo(self, op)
                        actions.append(action)

        return OrderedDict([(x.action_id, x) for x in sorted(actions, key=lambda a: a.action_id)])


    def _load_nss_blocks_info(self):
        for action in self.actions.values():

            if not action.is_start_nss_action:
                continue

            program = action.nss_program

            block_info = BlockDebugInfo(self, program.regions[0].blocks[0], action.nss_invocation_args)
            self.nss_blocks_info[block_info.block] = block_info

            finished = False

            while not finished:
                for op in block_info.block.operations:
                    if op.name == "torq_hl.next":
                        next_block_args = []

                        for num_arg in range(len(op.operation.operands) - 1): # the last operand is the area where to execute from
                            next_block_args.append(block_info.get_argument(op.operation.operands[num_arg]))

                        block_info = BlockDebugInfo(self, op.successors[0], next_block_args)
                        self.nss_blocks_info[op.successors[0]] = block_info
                    elif op.name == "torq_hl.return":
                        finished = True
                        break


    def _load_host_workunits(self) -> List[WorkUnitDebugInfo]:

        workunits = []

        pending = PendingWorkUnits()

        for action in self.actions.values():
            if action.operation.name == "torq_hl.start_program":
                invocation = action.operation.operands[0]
                invocation_type = str(invocation.type)

                if invocation_type == "!torq_hl.invocation<host>":
                    workunit = HostProgramWorkUnitDebugInfo(self, action.operation, None)
                    pending.host_program = workunit
                elif invocation_type == "!torq_hl.invocation<nss>":
                    workunit = NssProgramWorkUnitDebugInfo(self, action.operation, None)
                    pending.nss_program = workunit

                    pending.nss_program.start_action = action
                    pending.nss_program.slice_used = [x is not None for x in pending.slice_programs]
                    pending.nss_program.dma_in_used = pending.dma_in is not None
                    pending.nss_program.dma_out_used = pending.dma_out is not None
                    pending.nss_program.cdma_used = pending.cdma is not None
                    pending.nss_program.css_used = pending.css_program is not None

                    self._load_nss_workunits(invocation, workunits, pending)
                else:
                    raise ValueError(f"Unknown invocation type {invocation_type} at action id {action.action_id}")

                action.workunit = workunit

                workunits.append(workunit)

            elif action.operation.name == "torq_hl.wait_program":

                invocation = action.operation.operands[0]
                invocation_type = str(invocation.type)

                if invocation_type == "!torq_hl.invocation<host>":
                    workunit = pending.host_program
                    pending.host_program = None
                    if workunit is None:
                        logger.warning(
                            "Skipping unmatched wait_program for host invocation at action id %s (location: %s)",
                            action.action_id,
                            action.operation.location,
                        )
                        # Keep analyzing remaining actions (including NSS/NPU tasks).
                        continue
                elif invocation_type == "!torq_hl.invocation<nss>":
                    workunit = pending.nss_program
                    pending.nss_program = None
                    if workunit is None:
                        raise ValueError(
                            f"Unmatched wait_program for nss invocation at action id {action.action_id} "
                            f"(location: {action.operation.location})"
                        )
                    workunit.end_action = action
                else:
                    raise ValueError(f"Unknown invocation type {invocation_type} at action id {action.action_id}")

                workunit.end_operation = action.operation
                action.workunit = workunit

            elif action.operation.name == "torq_hl.host_copy":
                workunit = HostCopyWorkUnitDebugInfo(self, action.operation, action.operation)
                action.workunit = workunit

                workunits.append(workunit)

            else:
                # skip all other operations (e.g. memrefs alloc/dealloc and subviews)
                continue

        return workunits

    def _get_task_operations_of_type(self, op, task_type):
        return [o for o in op.regions[0].blocks[0].operations if o.name == task_type]

    def _load_nss_workunits(self, invocation: Value, workunits, pending: PendingWorkUnits):

        nss_program = invocation.owner.operands[0].owner

        for block in nss_program.regions[0].blocks:
            for op in block.operations:

                if op.name == "torq_hw.nss_task":

                    workunits.append(NssCfgWorkUnitDebugInfo(self, op))

                    for slice_start in self._get_task_operations_of_type(op, "torq_hw.slice_start"):
                        workunit = SliceProgramWorkUnitDebugInfo(self, slice_start, None)
                        pending.slice_programs[workunit.executor_instance_id] = workunit
                        pending.nss_program.slice_used[workunit.executor_instance_id] = True
                        pending.nss_program.related_workunits.add(workunit)

                    for dma_in_start in self._get_task_operations_of_type(op, "torq_hw.dma_in_start"):
                        pending.dma_in = DmaInWorkUnitDebugInfo(self, dma_in_start, None)
                        pending.nss_program.dma_in_used = True
                        pending.nss_program.related_workunits.add(pending.dma_in)

                    for dma_out_start in self._get_task_operations_of_type(op, "torq_hw.dma_out_start"):
                        pending.dma_out = DmaOutWorkUnitDebugInfo(self, dma_out_start, None)
                        pending.nss_program.dma_out_used = True
                        pending.nss_program.related_workunits.add(pending.dma_out)

                    for cdma_start in self._get_task_operations_of_type(op, "torq_hw.cdma_start"):
                        pending.cdma = CdmaWorkUnitDebugInfo(self, cdma_start, None)
                        pending.nss_program.cdma_used = True
                        pending.nss_program.related_workunits.add(pending.cdma)

                    for css_start in self._get_task_operations_of_type(op, "torq_hw.css_start"):
                        pending.css_program = CssProgramWorkUnitDebugInfo(self, css_start, None)
                        pending.nss_program.css_used = True
                        pending.nss_program.related_workunits.add(pending.css_program)

                    for slice_wait in self._get_task_operations_of_type(op, "torq_hw.slice_wait"):
                        slice_id = slice_wait.attributes["id"].value
                        workunit = pending.slice_programs[slice_id]
                        pending.slice_programs[slice_id] = None
                        workunit.end_operation = slice_wait
                        workunits.append(workunit)
                        pending.nss_program.related_workunits.add(workunit)

                    for dma_in_end in self._get_task_operations_of_type(op, "torq_hw.dma_in_wait"):
                        workunit = pending.dma_in
                        pending.dma_in = None
                        workunit.end_operation = dma_in_end
                        workunits.append(workunit)
                        pending.nss_program.related_workunits.add(workunit)

                    for dma_out_end in self._get_task_operations_of_type(op, "torq_hw.dma_out_wait"):
                        workunit = pending.dma_out
                        pending.dma_out = None
                        workunit.end_operation = dma_out_end
                        workunits.append(workunit)
                        pending.nss_program.related_workunits.add(workunit)

                    for cdma_end in self._get_task_operations_of_type(op, "torq_hw.cdma_wait"):
                        workunit = pending.cdma
                        pending.cdma = None
                        workunit.end_operation = cdma_end
                        workunits.append(workunit)
                        pending.nss_program.related_workunits.add(workunit)

                    for css_end in self._get_task_operations_of_type(op, "torq_hw.css_wait"):
                        workunit = pending.css_program
                        pending.css_program = None
                        workunit.end_operation = css_end
                        workunits.append(workunit)
                        pending.nss_program.related_workunits.add(workunit)

                else:
                    # skip all other operations (e.g. memref allocs/deallocs and subviews and next operations)
                    continue


    def _load_original_locations(self) -> List[OriginalLocationDebugInfo]:
        original_locations_debug_info = {}

        for workunit in self.workunits:

            original_location = workunit.location

            for file_location in self.debug_info.file_locations(original_location):

                debug_info = original_locations_debug_info.get(file_location)

                if debug_info is None:
                    debug_info = OriginalLocationDebugInfo(self, file_location)
                    original_locations_debug_info[file_location] = debug_info

                debug_info.workunits[workunit] = None

        # return a list of original locations sorted by filename and then line and column number to ensure a deterministic order
        sorted_debug_info = sorted(original_locations_debug_info.values(), key=lambda d: (d.location.file, d.location.line, d.location.col))

        return sorted_debug_info


    def resolve_argument(self, operation: Operation, operand_index: int) -> Value:
        operand = operation.operands[operand_index]

        try:
            block_arg = BlockArgument(operand)
            block_info = self.nss_blocks_info[block_arg.owner]
            return block_info.get_argument(operand)
        except ValueError:
            return operand


    def load_runtime_events(self, events_data: List[EventData]):
        """
        Annotates the operations in the dispatch with the timing information from a profiling log
        that was created by running torq-run-module with the --torq_profile_host option
        """

        actions_profile = generate_action_profiling_data(events_data)

        # Annotate the action operations with the timing data from the profiling log
        for action_id, profile_data in actions_profile.items():

            # the action id may be -1 if the log inforamtion corresponds to DISPATCH_{BEGIN/END} event
            if action_id == -1:
                continue

            action = self.actions.get(action_id)
            self.operation_times_ns[_ir_key(action.operation)] = TimeDebugInfo(
                start_time_ns=profile_data.start_time_ns,
                end_time_ns=profile_data.end_time_ns,
            )


    @staticmethod
    def _read_time_debug_info(operation, frequency_mhz):
        start_time_ns = None
        if "torq-start-time-cycles" in operation.attributes:
            start_time_ns = cycles_to_ns(operation.attributes["torq-start-time-cycles"].value, frequency_mhz)

        end_time_ns = None
        if "torq-end-time-cycles" in operation.attributes:
            end_time_ns = cycles_to_ns(operation.attributes["torq-end-time-cycles"].value, frequency_mhz)

        async_duration_ns = None
        if "torq-async-duration-cycles" in operation.attributes:
            async_duration_ns = cycles_to_ns(operation.attributes["torq-async-duration-cycles"].value, frequency_mhz)

        return TimeDebugInfo(start_time_ns=start_time_ns, end_time_ns=end_time_ns, async_duration_ns=async_duration_ns)

    def _update_time_ns(self, operation: Operation, frequency_mhz: int):
        if operation is None:
            return
        self.operation_times_ns[_ir_key(operation)] = self._read_time_debug_info(operation, frequency_mhz)


    def infer_runtime_profile_from_cycles(self, frequency_mhz: int):

        for workunit in self.workunits:
            self._update_time_ns(workunit.start_operation, frequency_mhz)
            self._update_time_ns(workunit.end_operation, frequency_mhz)

    def load_compile_time_estimates(self, frequency_mhz: int):
        """Load compile-time cycle estimates from MLIR attributes into compile_operation_times_ns."""
        for workunit in self.workunits:
            operations = [workunit.start_operation, workunit.end_operation]

            # For NSS-managed workunits, timing comes from the parent nss_task op
            if isinstance(workunit, NssManagedWorkUnitDebugInfo):
                if workunit.start_operation is not None and hasattr(workunit.start_operation, 'parent'):
                    operations.append(workunit.start_operation.parent)
                if workunit.end_operation is not None and hasattr(workunit.end_operation, 'parent'):
                    operations.append(workunit.end_operation.parent)

            for operation in operations:
                key = _ir_key(operation)
                if operation is None or key in self.compile_operation_times_ns:
                    continue
                self.compile_operation_times_ns[key] = self._read_time_debug_info(operation, frequency_mhz)


@dataclass(frozen=True, eq=False)
class HalOperation:
    name: str
    location: str


class HalDebugInfo:
    def __init__(self, dispatch_name: str):
        self.dispatch_name = dispatch_name

    def pretty_print_location(self, loc):
        return str(loc)

    def get_original_operators(self, _location):
        return []


class HalActionDebugInfo:
    def __init__(self, dispatch, action_id: int, operation: HalOperation, start_time_ns: Optional[int], end_time_ns: Optional[int]):
        self.dispatch = dispatch
        self.action_id = action_id
        self.operation = operation
        self.workunit = None
        self._start_time_ns = start_time_ns
        self._end_time_ns = end_time_ns

    @property
    def start_time_ns(self) -> Optional[int]:
        return self._start_time_ns

    @property
    def end_time_ns(self) -> Optional[int]:
        return self._end_time_ns

    @property
    def total_time_ns(self) -> Optional[int]:
        return _safe_total_time_ns(self._start_time_ns, self._end_time_ns)

    @property
    def location(self):
        return self.operation.location


class HalDispatchDebugInfo(BaseDispatchDebugInfo):
    def __init__(self, dispatch_name: str = "__HAL"):
        super().__init__()
        self.dispatch_name = dispatch_name
        self.debug_info = HalDebugInfo(dispatch_name)
        self._next_action_index = 0

    @staticmethod
    def _parse_event_name(event_name: str) -> Tuple[str, Optional[str]]:
        if event_name.endswith("_BEGIN"):
            return event_name[:-6], "BEGIN"
        if event_name.endswith("_END"):
            return event_name[:-4], "END"
        return event_name, None

    @staticmethod
    def _pick_workunit_type(event_name: str):
        return HalWorkUnitDebugInfo

    def load_runtime_events(self, events_data: List[EventData]):
        self.actions = OrderedDict()
        self.workunits = []
        self.operation_times_ns = {}
        self._next_action_index = 0
        self.append_runtime_events(events_data, self.dispatch_name)

    def append_runtime_events(self, events_data: List[EventData], dispatch_name: Optional[str] = None):
        if dispatch_name is None:
            dispatch_name = self.dispatch_name

        parsed_events = []
        has_specific_events = False
        for event in events_data:
            event_name, event_type = self._parse_event_name(event.event)
            parsed_events.append((event_name, event_type, event))
            if event_name != "HAL_CALL":
                has_specific_events = True

        open_events: Dict[str, List[Tuple[int, int]]] = {}
        completed_actions: List[Tuple[int, int, str, int]] = []

        for event_name, event_type, event in parsed_events:
            stack = open_events.setdefault(event_name, [])

            if event_type == "BEGIN":
                stack.append((event.action_id, event.timestamp_ns))
                continue

            if event_type == "END":
                if stack:
                    start_action_id, start_time_ns = stack.pop()
                    completed_actions.append((start_time_ns, event.timestamp_ns, event_name, start_action_id))
                else:
                    completed_actions.append((event.timestamp_ns, event.timestamp_ns, event_name, event.action_id))
                continue

            completed_actions.append((event.timestamp_ns, event.timestamp_ns, event_name, event.action_id))

        for event_name, stack in open_events.items():
            for action_id, start_time_ns in stack:
                completed_actions.append((start_time_ns, start_time_ns, event_name, action_id))

        completed_actions.sort(key=lambda item: (item[0], item[3], item[2]))

        for start_time_ns, end_time_ns, event_name, action_id in completed_actions:
            if has_specific_events and event_name == "HAL_CALL":
                continue

            if end_time_ns < start_time_ns:
                start_time_ns, end_time_ns = end_time_ns, start_time_ns

            qualified_event_name = event_name if dispatch_name == self.dispatch_name else f"{dispatch_name}.{event_name}"

            operation = HalOperation(
                name=qualified_event_name,
                location=dispatch_name.strip("_") if event_name == "HAL_CALL" else event_name
            )

            self.operation_times_ns[_ir_key(operation)] = TimeDebugInfo(
                start_time_ns=start_time_ns,
                end_time_ns=end_time_ns,
            )

            action = HalActionDebugInfo(
                dispatch=self,
                action_id=action_id,
                operation=operation,
                start_time_ns=start_time_ns,
                end_time_ns=end_time_ns,
            )

            workunit_type = self._pick_workunit_type(event_name)
            workunit = workunit_type(self, operation, operation)
            action.workunit = workunit

            self.actions[(action_id, self._next_action_index)] = action
            self.workunits.append(workunit)
            self._next_action_index += 1


class CombinedDispatchDebugInfo(BaseDispatchDebugInfo):
    """
    Aggregates multiple dispatch debug info instances into one view so we can
    emit a single combined output file.
    """

    def __init__(self):
        super().__init__()
        self._next_action_index = 0
        self._dispatches: List[BaseDispatchDebugInfo] = []

    def lram_dispatches(self) -> List['DispatchDebugInfo']:
        return [part for dispatch in self._dispatches for part in dispatch.lram_dispatches()]

    def add_dispatch(self, dispatch_debug_info):
        self._dispatches.append(dispatch_debug_info)
        for action in dispatch_debug_info.actions.values():
            self.actions[self._next_action_index] = action
            self._next_action_index += 1

        self.workunits.extend(dispatch_debug_info.workunits)
        self.original_locations.extend(dispatch_debug_info.original_locations)
        self.compile_operation_times_ns.update(dispatch_debug_info.compile_operation_times_ns)


class DebugInfo:
    """
    Represents the debug information for a model stored in a directory, this can be generated during
    compilation by passing the --torq-debug-info flag to the compiler.
    """

    def __init__(self, debug_info_path: str):
        self.context = Context()
        self.path = debug_info_path
        self._dispatches = {}
        self._cached_input_files = {}
        # Many work units share one location: these caches are keyed by _ir_key(location)
        self._file_locations: Dict = {}
        self._pretty_locations: Dict = {}
        self._original_operators: Dict = {}

    def source_file(self, file: str) -> str:
        """
        The path of the input file of a location. A relative path is relative to the compile
        directory, the parent of the debug info directory: the tests compile their input as
        input.mlir there, so that the model does not depend on where the input was.
        """
        file = file.strip('"')
        if os.path.isabs(file):
            return file
        return os.path.join(os.path.dirname(os.path.abspath(self.path)), file)

    def get_dispatch(self, dispatch_name: str) -> DispatchDebugInfo:
        """
        Get the dispatch debug info for a given dispatch name
        """

        if dispatch_name in self._dispatches:
            return self._dispatches[dispatch_name]

        dispatch_file = f"{self.path}/{dispatch_name}.mlirb"

        if not os.path.exists(dispatch_file):
            raise ValueError(f"Dispatch debug info {dispatch_file} not found")

        with open(dispatch_file, 'rb') as mlir_file:
            mlir_content = mlir_file.read()

        module = Module.parse(mlir_content, context=self.context)

        self._dispatches[dispatch_name] = DispatchDebugInfo(self, module)

        return self._dispatches[dispatch_name]

    @property
    def dispatch_names(self):
        if not os.path.exists(self.path):
            # There is no debug info available, return an empty list
            return []
        mlirb_files = [f for f in os.listdir(self.path) if f.endswith(".mlirb")]
        return sorted([f[:-6] for f in mlirb_files])

    def file_locations(self, loc: Location) -> List[loc_utils.FileLineColLocation]:
        """All the file locations in a location."""
        key = _ir_key(loc)
        if key not in self._file_locations:
            self._file_locations[key] = loc_utils.extract_all_file_locations(str(loc))
        return self._file_locations[key]

    def pretty_print_location(self, loc: Location) -> str:
        key = _ir_key(loc)
        if key not in self._pretty_locations:
            self._pretty_locations[key] = self._make_pretty_location(loc)
        return self._pretty_locations[key]

    def _make_pretty_location(self, loc: Location) -> str:
        loc_str = str(loc)
        ploc = loc_utils.parse_location(loc_str)

        def pretty_print_parsed_location(ploc: loc_utils.LocationAST):

            if isinstance(ploc, loc_utils.CallsiteLocation):
                return pretty_print_parsed_location(ploc.callee)
            elif isinstance(ploc, loc_utils.FileLineColLocation):
                return f"@L{ploc.line}C{ploc.col}"
            elif isinstance(ploc, loc_utils.FusedLocation):
                return "+".join([pretty_print_parsed_location(l) for l in ploc.locations])
            elif isinstance(ploc, loc_utils.NameLocation):
                if ploc.child is not None:
                    return pretty_print_parsed_location(ploc.child)
                return ploc.name.strip('"')
            else:
                return loc_str

        return pretty_print_parsed_location(ploc)

    def _extract_operator(self, line_no: int, line: str):
        line = line.strip()

        if not line:
            return None

        # Remove result assignment (e.g., "%0 = ...")
        if "=" in line:
            lhs = line.split("=", 1)[0].strip()
            # Only split if the LHS looks like a result definition (starts with % or ()
            if lhs.startswith("%") or lhs.startswith("("):
                line = line.split("=", 1)[1].strip()

        # Handle torch.operator "..." pattern (covers ONNX and other operators)
        if line.startswith('torch.operator '):
            match = re.search(r'"([^"]+)"', line)
            if match:
                return match.group(1) + "@L" + str(line_no)

        # Handle TOSA operators (both quoted and unquoted forms)
        if line.startswith('"tosa.'):
            match = re.search(r'"([^"]+)"', line)
            if match:
                return match.group(1) + "@L" + str(line_no)

        elif line.startswith('tosa.'):
            # Return the first token (e.g., "tosa.conv2d")
            return line.split()[0] + "@L" + str(line_no)

        return None

    def get_original_operators(self, location: Location) -> List[str]:
        key = _ir_key(location)
        if key not in self._original_operators:
            self._original_operators[key] = self._find_original_operators(location)
        return list(self._original_operators[key])

    def _find_original_operators(self, location: Location) -> List[str]:

        operators = []

        for file_location in self.file_locations(location):

            lines = self._cached_input_files.get(file_location.file)

            if lines is None:
                with open(self.source_file(file_location.file), "r") as f:
                    lines = f.readlines()

                self._cached_input_files[file_location.file] = lines

            line = lines[int(file_location.line) - 1]  # line numbers are 1-based in the location

            operator = self._extract_operator(int(file_location.line), line)

            if operator is not None:
                operators.append(operator)

        return operators
