"""
The compile of the test models: for Torq (torq_compiled_model_dir and its options) and for
LLVM-CPU, which gives the references (llvmcpu_compiled_model).

It is a module of its own, which doesn't import the code that runs the models (iree.py, the boards,
the emulator, the profiling of runs): the code a fixture imports is part of the version of its
results (see versioned_fixtures._get_code_salt), so a change in how the tests run the models
doesn't compile them again.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

from torq.lab.metrics import append_measurements, clear_measurements, measure_time

from .tools import _find_iree_tool, _run_with_group_kill
from .versioned_fixtures import (
    versioned_generated_directory_fixture,
    versioned_generated_file_fixture,
    versioned_unhashable_object_fixture,
)


@versioned_unhashable_object_fixture
def torq_compiler_options(request, base_torq_compiler_options, extra_torq_compile_option):    
    return base_torq_compiler_options + extra_torq_compile_option


def compute_uninitialized_segments_size(dump_data):

    # uninitialized segments may overlap, we need to compute the union of 
    # their areas to get the total size they occupy in memory
    segments = []

    for dispatch in dump_data['dispatches']:
        for segment in dispatch['segments']:
            if not segment['initialized']:
                segments.append((segment['address'], segment['size']))                

    # sorted by start address 
    sorted_areas = sorted(segments, key=lambda x: x[0])

    # merge the intervals that are overlapping or contiguous
    merged_areas = []
    current_start, current_end = None, None
    for start, size in sorted_areas:
        end = start + size
        if current_start is None:
            current_start, current_end = start, end
        elif start > current_end:
            merged_areas.append((current_start, current_end))
            current_start, current_end = start, end
        else:
            current_end = max(current_end, end)

    if current_start is not None:
        merged_areas.append((current_start, current_end))

    total_size = 0        

    # return the sum of the merged intervals
    for start, end in merged_areas:
        total_size += end - start

    return total_size


def compute_initialized_segments_size(dump_data):
    total_size = 0

    for dispatch in dump_data['dispatches']:
        for segment in dispatch['segments']:
            if segment['initialized']:
                total_size += segment['size']

    return total_size


def compute_model_stats(model_file, versioned_dir):
    model_stats = {}

    model_stats['model_size'] = model_file.stat().st_size

    tool_path = _find_iree_tool('TORQ_RUN_MODULE', 'torq-run-module')    
        
    dump_path = versioned_dir / 'vmfb_dump.json'

    subprocess.run([tool_path, model_file, '--dump_dispatches=' + str(dump_path), '--module=' + str(model_file)], check=True)

    with open(dump_path, 'r') as f:
        dump_data = json.load(f)

    model_stats['total_initialized_segments_size'] = compute_initialized_segments_size(dump_data)
    model_stats['total_uninitialized_segments_size'] = compute_uninitialized_segments_size(dump_data)    
    model_stats['total_segments_size'] = model_stats['total_initialized_segments_size'] + model_stats['total_uninitialized_segments_size']

    return model_stats


@versioned_generated_directory_fixture
def torq_compiled_model_dir(versioned_dir, torq_compiler_options, request, mlir_model_file, torq_compiler, chip_config,
                            torq_compiler_timeout, enable_debug_ir, enable_phases_dump, enable_affinities_dump,
                            torq_target_host_options, enable_profiling, affinities):
        
    clear_measurements(versioned_dir)

    model_file = versioned_dir / 'model.vmfb'

    target = chip_config.get("target", "SL2610")

    # compile the input under a fixed name in the compile directory (the compiler's working
    # directory): the vmfb embeds the input path, so the same input then gives the same vmfb
    # whatever the cache or checkout directory
    input_file = versioned_dir / 'input.mlir'
    input_file.unlink(missing_ok=True)
    try:
        os.link(mlir_model_file, input_file)
    except OSError:
        shutil.copyfile(mlir_model_file, input_file)

    cmds = [str(torq_compiler), input_file.name, '-o', str(model_file)]
    
    gdb_port = request.config.getoption('--debug-torq-compiler')

    if gdb_port > 0:
        cmds = ['gdbserver', 'localhost:' + str(gdb_port)] + cmds
        torq_compiler_timeout = None # disable timeout when debugging

    if target == "custom":
        dma_tp = chip_config.get("dma_theoretical_bytes_per_cycle", 8)
        dma_factor = chip_config.get("dma_factor", 1.0)
        cmds.append(f'--torq-hw={chip_config["hw_id"]}:{chip_config["lram_size"]}:{chip_config["slice_count"]}:'
                     f'{chip_config.get("css_features","")}:{chip_config.get("nss_features","")}:{dma_tp}:{dma_factor}:'
                     f'{chip_config.get("host_triple","native")}:{chip_config.get("host_cpu","host")}:{chip_config.get("host_cpu_features","host")}')
    else:
        cmds.append(f'--torq-hw={target}')

    if enable_debug_ir is not False:
        if enable_debug_ir is True:            
            dump_path = versioned_dir / 'ir'
        else:
            dump_path = Path(request.config.rootdir) / enable_debug_ir
        
        dump_path.mkdir(parents=True, exist_ok=True)
        cmds.extend(['--mlir-print-ir-after-all', f'--mlir-print-ir-tree-dir={dump_path}', '--mlir-elide-elementsattrs-if-larger=50'])

    if enable_affinities_dump:
        cmds.extend(["--torq-enable-annotate-tensor-affinities", f'--torq-dump-operation-affinities-path={versioned_dir}/affinities_dump.json'])

    if affinities:
        affinities_file = versioned_dir / 'affinities.json'

        with open(affinities_file, "w") as fp:
            json.dump(affinities, fp)

        cmds.extend(["--torq-enable-annotate-tensor-affinities", f'--torq-load-operation-affinities-path={affinities_file}'])

    if enable_phases_dump:
        cmds.append(f'--dump-compilation-phases-to={versioned_dir}/phases')

    cmds += torq_target_host_options

    cmds += torq_compiler_options

    # not a compiler option fixture, so it stays out of the cache key: verifying doesn't change the
    # vmfb, and sessions with and without it share their cached compiles
    if request.config.getoption("--torq-verify-ir"):
        cmds.append('--verify')
    
    compile_time_profiling_output_dir = request.config.getoption("--torq-compile-time-profiling-output-dir")

    # always write debug info
    debug_info_dir = versioned_dir / 'debug'
    cmds.append(f'--torq-debug-info={debug_info_dir}')

    # collect memory usage information

    compile_profile_csv = versioned_dir / 'compile_profile.csv'
    if enable_profiling:
        # Enable profiling pass to generate cycle-time attributes in MLIRB,
        # needed for combined compile+runtime trace
        cmds.append('--torq-enable-profiling')

        # --torq-dump-profiling only writes a CSV and does not affect the compiled module
        if compile_time_profiling_output_dir:
            cmds.append(f'--torq-dump-profiling={compile_profile_csv}')

    print("Compiling for TORQ with: " + " ".join(cmds))

    with measure_time(versioned_dir, 'compilation_time'):
        error_tail_lines = None if request.config.getoption("--no-output-capture") else 120
        _run_with_group_kill(cmds, cwd=str(versioned_dir), timeout=torq_compiler_timeout, error_tail_lines=error_tail_lines)

    # save the size of the model
    model_stats = compute_model_stats(model_file, versioned_dir)
    append_measurements(versioned_dir, model_stats)

    # Generate the Perfetto traces of the compile time profile if requested; torq_compiled_model
    # copies them and the CSV to the output directory, for each test
    if compile_time_profiling_output_dir:
        from torq.lab.profiling.perfetto import convert_to_perfetto

        temp_pb_dir = versioned_dir / 'profile_temp'
        shutil.rmtree(temp_pb_dir, ignore_errors=True)
        for old_profile in versioned_dir.glob('profile*.pb'):
            old_profile.unlink()
        measurements = convert_to_perfetto(str(debug_info_dir), str(temp_pb_dir), chip_config.get("npu_frequency_mhz"))

        append_measurements(versioned_dir, measurements)

        # profile.pb, then profile_1.pb, profile_2.pb...
        for idx, pb_file in enumerate(sorted(temp_pb_dir.glob('*.pb'))):
            shutil.move(str(pb_file), str(versioned_dir / (f'profile_{idx}.pb' if idx else 'profile.pb')))

        shutil.rmtree(temp_pb_dir)


# this fixture is assumed to always have the same version so we don't need
# to rebuild dependent fixtures when the compiler mtime or its path changes
@versioned_unhashable_object_fixture
def llvmcpu_compiler():
    """
    This fixture returns the path to the compiler binary.

    It is not invalidated when the compiler binary mtime changes.
    """

    return _find_iree_tool('IREE_COMPILE', 'iree-compile')


@versioned_generated_file_fixture("vmfb")
def llvmcpu_compiled_model(versioned_file, llvmcpu_compiler, request, mlir_model_file, llvmcpu_compiler_options,
                           host_target):
    # the CPU of host_target: x86-64-v3 on Linux x86-64, else the CPU of this host
    cmd = [str(llvmcpu_compiler),
           '--iree-hal-target-backends=llvm-cpu',
           f"--iree-llvmcpu-target-cpu={host_target['cpu_option']}",
           '--iree-hal-preprocess-executables-with=builtin.module(torq-attach-x86-cpu-objects)',
           str(mlir_model_file),
           *llvmcpu_compiler_options,
           '-o', str(versioned_file)]

    print("Compiling for LLVMCPU with: " + " ".join(cmd))

    subprocess.check_call(cmd)
