"""
This plugin provides helper functions and fixtures to facilitate testing
of the torq compiler and runtime.
"""

# this registers the hooks and fixtures defined in the modules listed below

pytest_plugins = [
    "torq.testing.versioned_fixtures",
    "torq.testing.cases",
    "torq.testing.numpy",
    "torq.testing.onnx",
    "torq.testing.torch",
    "torq.testing.comparison",
    "torq.testing.reporting",
    "torq.testing.running_tests",
    "torq.testing.step_timings",
    "torq.testing.steps",
    "torq.testing.ci_groups",
    "torq.testing.collection_timings",
    "torq.testing.issues",
    "torq.testing.xfail",
    "torq.testing.engines",
    "torq.testing.dtype_utils",
    "torq.testing.quantization",
]

# IMPORTANT: IREE must be imported BEFORE tensorflow to avoid LLVM symbol conflicts.
# TensorFlow loads its bundled LLVM with RTLD_GLOBAL, which makes its LLVM command-line
# options globally visible. If IREE's libIREECompiler.so (which also bundles LLVM) is
# loaded afterwards, duplicate option registration causes a fatal abort.
# By loading IREE first (with default RTLD_LOCAL), its LLVM symbols stay process-local
# and don't conflict with TensorFlow's subsequent RTLD_GLOBAL load.
from importlib import metadata
from importlib.util import find_spec
import os
import sys
from packaging.version import Version

# check if the iree package is available, if so add plugins that depend on it
try:
    import iree
    # Eagerly load the IREE compiler C extension (which links libIREECompiler.so containing
    # LLVM). This MUST happen before importing tensorflow, which loads its own LLVM with
    # RTLD_GLOBAL. Loading IREE first with the default RTLD_LOCAL keeps its LLVM symbols
    # process-local and avoids duplicate LLVM cl::Option registration aborts.
    from iree.compiler.ir import Context as _IREEContext  # noqa: F401
    pytest_plugins.append("torq.testing.iree")
    pytest_plugins.append("torq.testing.cmodel_comparison")
    pytest_plugins.append("torq.testing.sim_compile_only")
    pytest_plugins.append("torq.testing.torq_compile")

except ImportError:
    print("Warning: iree not available, skipping iree test support", file=sys.stderr)

# Add Torq Turbine (fork of iree-turbine) plugin only if it is installed.
try:
    turbine_available = find_spec("iree.turbine") is not None
except ImportError:
    turbine_available = False

if turbine_available:
    pytest_plugins.append("torq.testing.torch_turbine")
else:
    print("Warning: torq-turbine not available, skipping torch_turbine test support", file=sys.stderr)

# Add tensorflow plugins only if TensorFlow is installed, without importing it here.
if find_spec("tensorflow") is not None:
    pytest_plugins.append("torq.testing.tensorflow")
    pytest_plugins.append("torq.testing.tflite_layer_tests")
else:
    print("Warning: tensorflow not available", file=sys.stderr)


if find_spec("jax") is not None:
    pytest_plugins.append("torq.testing.jax")
else:
    print("Warning: jax not available, skipping jax test support", file=sys.stderr)
