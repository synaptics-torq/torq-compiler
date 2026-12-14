import re
import subprocess
from pathlib import Path

import pytest

from torq.testing.iree import MODELS_DIR

# IR checks for torq-prefetch-inputs, the stream scheduler.

# Two slice programs. The second reads the first's buffer through a torq_hl.reinterpret_cast
# (the bufferized torq_hl.bitcast) and needs a 100000 B constant, which can load while the
# first program runs. The view sits between the first wait_program and the constant load, where
# a barrier would keep the load behind the wait.
VIEW_BETWEEN_PROGRAMS = """
#lram = #torq_hl<enc mem_space = lram>
func.func @f() {
  %w = "torq_hl.const"() <{value = dense<1> : tensor<100000xi8>}> : () -> memref<100000xi8>
  %big = memref.alloc() : memref<400000xi8, #lram>
  %p0 = torq_hl.program "p0" : !torq_hl.program<slice> {
  ^bb0(%arg0: memref<400000xi8, #lram>):
    torq_hw.slice_profiling
      memory : 0 bytes
      memory_info : ""
      max_cycle : 100
      ndl_cycles : dedr(0) dewr(0) debr(0) deqw(0) cedw(0) cedr(0) ceww(0) cewr(0) cepr(0) acbw(0) acbr(0) acpr(0)
    torq_hl.return
  }
  %inv0, %code0 = torq_hl.create_invocation "p0" program(%p0 : !torq_hl.program<slice>) on 0 : !torq_hl.invocation<slice>, memref<16xi8>
  %c0 = memref.alloc() : memref<16xi8, #lram>
  torq_hl.load %code0 : memref<16xi8> to %c0 : memref<16xi8, #lram> {element_size_bytes = 16 : i64, input_strides_bytes = array<i64>, shape = array<i64>, "torq-async-duration-cycles" = 1 : i64}
  torq_hl.start_program %inv0 : !torq_hl.invocation<slice> args(%big : memref<400000xi8, #lram>) code(%c0 : memref<16xi8, #lram>) {arg_accesses = [2 : i32]}
  torq_hl.wait_program %inv0 : !torq_hl.invocation<slice>
  %view = torq_hl.reinterpret_cast %big to offset: [0], sizes: [400000], strides: [1] : memref<400000xi8, #lram> to memref<400000xi8, #lram>
  %a = memref.alloc() : memref<100000xi8, #lram>
  torq_hl.load %w : memref<100000xi8> to %a : memref<100000xi8, #lram> {element_size_bytes = 100000 : i64, input_strides_bytes = array<i64>, shape = array<i64>, "torq-async-duration-cycles" = 30 : i64}
  %p1 = torq_hl.program "p1" : !torq_hl.program<slice> {
  ^bb0(%arg0: memref<400000xi8, #lram>, %arg1: memref<100000xi8, #lram>):
    torq_hw.slice_profiling
      memory : 0 bytes
      memory_info : ""
      max_cycle : 100
      ndl_cycles : dedr(0) dewr(0) debr(0) deqw(0) cedw(0) cedr(0) ceww(0) cewr(0) cepr(0) acbw(0) acbr(0) acpr(0)
    torq_hl.return
  }
  %inv1, %code1 = torq_hl.create_invocation "p1" program(%p1 : !torq_hl.program<slice>) on 0 : !torq_hl.invocation<slice>, memref<16xi8>
  %c1 = memref.alloc() : memref<16xi8, #lram>
  torq_hl.load %code1 : memref<16xi8> to %c1 : memref<16xi8, #lram> {element_size_bytes = 16 : i64, input_strides_bytes = array<i64>, shape = array<i64>, "torq-async-duration-cycles" = 1 : i64}
  torq_hl.start_program %inv1 : !torq_hl.invocation<slice> args(%view, %a : memref<400000xi8, #lram>, memref<100000xi8, #lram>) code(%c1 : memref<16xi8, #lram>) {arg_accesses = [3 : i32, 1 : i32]}
  torq_hl.wait_program %inv1 : !torq_hl.invocation<slice>
  return
}
"""


def run_prefetch_inputs(torq_compiler, tmp_path, mlir, hw, options=()):
    """Run torq-prefetch-inputs on mlir for the chip hw, with the extra iree-opt options, and
    return the output lines."""
    iree_opt = Path(torq_compiler.file_path).parent / "iree-opt"
    model = tmp_path / "model.mlir"
    model.write_text(mlir)
    proc = subprocess.run(
        [
            str(iree_opt),
            str(model),
            f"--torq-hw={hw}",
            "--pass-pipeline=builtin.module(func.func(torq-prefetch-inputs))",
            *options,
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.splitlines()


def first_line(lines, text):
    """The index of the first line that contains text."""
    return next(i for i, line in enumerate(lines) if text in line)


def load_of(name, size):
    """A load of the size-byte constant %w<name> to a new LRAM buffer %<name>."""
    return f"""
  %{name} = memref.alloc() : memref<{size}xi8, #lram>
  torq_hl.load %w{name} : memref<{size}xi8> to %{name} : memref<{size}xi8, #lram> {{element_size_bytes = {size} : i64, input_strides_bytes = array<i64>, shape = array<i64>, "torq-async-duration-cycles" = 100 : i64}}"""


def program_run_args(name, args, cycles, code_cycles=1, writes=()):
    """A slice program that reads the LRAM buffers args (name, size) for cycles cycles (and
    writes those named in writes), its code load, its start_program and its wait_program."""
    types = ", ".join(f"memref<{size}xi8, #lram>" for _, size in args)
    block_args = ", ".join(
        f"%arg{i}: memref<{size}xi8, #lram>" for i, (_, size) in enumerate(args))
    values = ", ".join(f"%{arg}" for arg, _ in args)
    accesses = ", ".join("2 : i32" if arg in writes else "1 : i32" for arg, _ in args)
    return f"""
  %{name} = torq_hl.program "{name}" : !torq_hl.program<slice> {{
  ^bb0({block_args}):
    torq_hw.slice_profiling
      memory : 0 bytes
      memory_info : ""
      max_cycle : {cycles}
      ndl_cycles : dedr(0) dewr(0) debr(0) deqw(0) cedw(0) cedr(0) ceww(0) cewr(0) cepr(0) acbw(0) acbr(0) acpr(0)
    torq_hl.return
  }}
  %inv_{name}, %code_{name} = torq_hl.create_invocation "{name}" program(%{name} : !torq_hl.program<slice>) on 0 : !torq_hl.invocation<slice>, memref<16xi8>
  %c_{name} = memref.alloc() : memref<16xi8, #lram>
  torq_hl.load %code_{name} : memref<16xi8> to %c_{name} : memref<16xi8, #lram> {{element_size_bytes = 16 : i64, input_strides_bytes = array<i64>, shape = array<i64>, "torq-async-duration-cycles" = {code_cycles} : i64}}
  torq_hl.start_program %inv_{name} : !torq_hl.invocation<slice> args({values} : {types}) code(%c_{name} : memref<16xi8, #lram>) {{arg_accesses = [{accesses}]}}
  torq_hl.wait_program %inv_{name} : !torq_hl.invocation<slice>"""


def program_start(name, arg, size, cycles, slice_id):
    """Like program_run_args for the size-byte LRAM buffer %<arg> on the slice slice_id, but
    without the wait_program (see program_wait)."""
    run = program_run_args(name, [(arg, size)], cycles).replace(" on 0 :", f" on {slice_id} :")
    return run[: run.rindex("\n  torq_hl.wait_program")]


def check_one_program_per_slice(lines, programs):
    """Check that no slice starts a program before the wait of the program it runs. programs is
    the number of create_invocation ops in lines."""
    slice_of = {}
    for line in lines:
        m = re.search(r"(%\w+), %\w+ = torq_hl.create_invocation .* on (\d+) :", line)
        if m:
            slice_of[m.group(1)] = m.group(2)
    assert len(slice_of) == programs, slice_of
    running = {}
    for line in lines:
        m = re.search(r"torq_hl\.(start|wait)_program (%\w+)", line)
        if not m:
            continue
        kind, inv = m.groups()
        if kind == "start":
            assert slice_of[inv] not in running, \
                f"{inv} starts on slice {slice_of[inv]} while {running.get(slice_of[inv])} runs"
            running[slice_of[inv]] = inv
        else:
            del running[slice_of[inv]]


def wait_line(lines, name):
    """The index of the wait_program of the program name in lines."""
    inv = next(re.search(r"(%\w+), %\w+ = torq_hl.create_invocation", line).group(1)
               for line in lines if f'create_invocation "{name}"' in line)
    return first_line(lines, f"torq_hl.wait_program {inv} ")


def program_wait(name):
    """The wait_program of the program name of program_start."""
    return f"\n  torq_hl.wait_program %inv_{name} : !torq_hl.invocation<slice>"


def program_run(name, arg, size, cycles, code_cycles=1):
    """A slice program that reads the size-byte LRAM buffer %<arg> for cycles cycles, its
    code load, its start_program and its wait_program."""
    return program_run_args(name, [(arg, size)], cycles, code_cycles=code_cycles)


def reload_of(name, size):
    """A second load of the size-byte constant %w<name> to the LRAM buffer %<name>."""
    return f"""
  torq_hl.load %w{name} : memref<{size}xi8> to %{name} : memref<{size}xi8, #lram> {{element_size_bytes = {size} : i64, input_strides_bytes = array<i64>, shape = array<i64>, "torq-async-duration-cycles" = 100 : i64}}"""


def func_of(consts, body):
    """A function with the constants (name, size) and the body."""
    decls = "".join(
        f'\n  %w{name} = "torq_hl.const"() <{{value = dense<1> : tensor<{size}xi8>}}> : () -> memref<{size}xi8>'
        for name, size in consts)
    return f"#lram = #torq_hl<enc mem_space = lram>\nfunc.func @f() {{{decls}{body}\n  return\n}}\n"


@pytest.mark.ci
def test_constant_load_moves_over_a_view(torq_compiler, tmp_path):
    """The constant load moves in front of the first wait_program: the view between them is
    not a barrier."""
    lines = run_prefetch_inputs(torq_compiler, tmp_path, VIEW_BETWEEN_PROGRAMS, "SL2610")
    load = first_line(lines, "memref<100000xi8> to")
    wait = first_line(lines, "torq_hl.wait_program")
    assert load < wait, "the constant load did not move in front of the first wait_program"


# Two independent slice programs of 1000 cycles each, both first placed on slice 0.
def _program(name, size):
    return f"""
  %buf_{name} = memref.alloc() : memref<{size}xi8, #lram>
  %prog_{name} = torq_hl.program "{name}" : !torq_hl.program<slice> {{
  ^bb0(%arg0: memref<{size}xi8, #lram>):
    torq_hw.slice_profiling
      memory : 0 bytes
      memory_info : ""
      max_cycle : 1000
      ndl_cycles : dedr(0) dewr(0) debr(0) deqw(0) cedw(0) cedr(0) ceww(0) cewr(0) cepr(0) acbw(0) acbr(0) acpr(0)
    torq_hl.return
  }}
  %inv_{name}, %code_{name} = torq_hl.create_invocation "{name}" program(%prog_{name} : !torq_hl.program<slice>) on 0 : !torq_hl.invocation<slice>, memref<16xi8>
  %c_{name} = memref.alloc() : memref<16xi8, #lram>
  torq_hl.load %code_{name} : memref<16xi8> to %c_{name} : memref<16xi8, #lram> {{element_size_bytes = 16 : i64, input_strides_bytes = array<i64>, shape = array<i64>, "torq-async-duration-cycles" = 1 : i64}}
  torq_hl.start_program %inv_{name} : !torq_hl.invocation<slice> args(%buf_{name} : memref<{size}xi8, #lram>) code(%c_{name} : memref<16xi8, #lram>) {{arg_accesses = [2 : i32]}}
  torq_hl.wait_program %inv_{name} : !torq_hl.invocation<slice>"""


INDEPENDENT_PROGRAMS = f"""
#lram = #torq_hl<enc mem_space = lram>
func.func @f() {{{_program("p0", 1024)}{_program("p1", 2048)}
  return
}}
"""


@pytest.mark.ci
@pytest.mark.parametrize("hw, slices", [("SL2610", {0, 1}), ("SR200", {0})])
def test_programs_run_on_the_slices_of_the_target(torq_compiler, tmp_path, hw, slices):
    """Independent programs run on both slices at once on SL2610, and all on slice 0 on SR200,
    which has one slice (synaptics-torq/torq-compiler-dev#2863: a program on slice 1 hung it)."""
    iree_opt = Path(torq_compiler.file_path).parent / "iree-opt"
    model = tmp_path / "model.mlir"
    model.write_text(INDEPENDENT_PROGRAMS)
    proc = subprocess.run(
        [
            str(iree_opt),
            str(model),
            f"--torq-hw={hw}",
            "--pass-pipeline=builtin.module(func.func(torq-prefetch-inputs))",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    used = {int(s) for s in re.findall(r"!torq_hl\.program<slice>\) on (\d+)", proc.stdout)}
    assert used == slices, proc.stdout


@pytest.mark.ci
def test_function_without_cost_model_gets_the_constant_load_moves(torq_compiler, tmp_path):
    """Without slice_profiling annotations the pass does not schedule the function, but it
    applies the torq-prefetch-constant-loads moves itself: the constant load moves in front
    of the first wait_program."""
    mlir = re.sub(r"\n    torq_hw\.slice_profiling(\n      .*)+", "", VIEW_BETWEEN_PROGRAMS)
    assert "slice_profiling" not in mlir
    lines = run_prefetch_inputs(torq_compiler, tmp_path, mlir, "SL2610")
    load = first_line(lines, "memref<100000xi8> to")
    wait = first_line(lines, "torq_hl.wait_program")
    assert load < wait, "the constant load did not move in front of the first wait_program"


@pytest.mark.ci
def test_pass_0_drops_schedule_that_does_not_beat_constant_load_moves(torq_compiler, tmp_path):
    """The list schedule moves both the weight load and the 0-cycle code load of p1 in front
    of wait p0. It places without swaps and beats the unmoved input prediction (2101 < 2201),
    but ties the input order with the constant-load moves (2101 == 2101), so pass 0 drops it
    and keeps the constant-load moves (weight load before wait p0, code load after)."""
    mlir = func_of(
        [("a", 1000), ("b", 2000)],
        load_of("a", 1000) + program_run("p0", "a", 1000, 1000) +
        load_of("b", 2000) + program_run("p1", "b", 2000, 1000, code_cycles=0),
    )
    lines = run_prefetch_inputs(torq_compiler, tmp_path, mlir, "SR200")
    wait = first_line(lines, "torq_hl.wait_program")
    load_b = first_line(lines, "memref<2000xi8> to")
    code_loads = [i for i, line in enumerate(lines) if "memref<16xi8> to" in line]
    assert len(code_loads) == 2
    assert load_b < wait, "the constant-load move was not kept"
    assert wait < code_loads[1], "pass 0 kept a schedule that did not beat the constant-load moves"


@pytest.mark.ci
def test_keeps_constant_load_moves_when_no_schedule_wins(torq_compiler, tmp_path):
    """With 2 programs and a cost model, a StreamGraph barrier between wait p0 and load b
    keeps every list schedule at the input prediction, so no schedule wins. The pass then
    keeps the input order with the constant-load moves."""
    barrier = "\n  %z = arith.constant 0 : i32\n  %b_op = arith.addi %z, %z : i32"
    mlir = func_of(
        [("a", 1000), ("b", 2000)],
        load_of("a", 1000) + program_run("p0", "a", 1000, 1000) + barrier +
        load_of("b", 2000) + program_run("p1", "b", 2000, 1000),
    )
    lines = run_prefetch_inputs(torq_compiler, tmp_path, mlir, "SR200")
    wait = first_line(lines, "torq_hl.wait_program")
    load_b = first_line(lines, "memref<2000xi8> to")
    code_loads = [i for i, line in enumerate(lines) if "memref<16xi8> to" in line]
    assert len(code_loads) == 2
    assert load_b < wait, "the constant-load move was not kept when no schedule won"
    assert wait < code_loads[1], "the code load moved across the barrier"


@pytest.mark.ci
def test_weight_loads_follow_program_order(torq_compiler, tmp_path):
    """While p0 runs, the DMA loads the weights of p1 before those of p2, although the input
    order has the load for p2 first."""
    mlir = func_of(
        [("a", 1000), ("b", 2000), ("c", 3000)],
        load_of("a", 1000) + program_run("p0", "a", 1000, 1000) +
        load_of("c", 3000) + load_of("b", 2000) +
        program_run("p1", "b", 2000, 100) + program_run("p2", "c", 3000, 100),
    )
    lines = run_prefetch_inputs(torq_compiler, tmp_path, mlir, "SR200")
    load_p1 = first_line(lines, "memref<2000xi8> to")
    load_p2 = first_line(lines, "memref<3000xi8> to")
    assert load_p1 < first_line(lines, "torq_hl.wait_program"), "the schedule was not applied"
    assert load_p1 < load_p2, "the weights of p2 loaded before the weights of p1"


@pytest.mark.ci
def test_next_weights_load_first_among_many_ready_loads(torq_compiler, tmp_path):
    """With 40 ready weight loads in the reverse order of use, the weights of p1 load first,
    although more than 32 loads come before them in the input order."""
    count = 40
    sizes = {k: 1100 + k for k in range(1, count + 1)}
    loads = "".join(load_of(f"w{k}", sizes[k]) for k in range(count, 0, -1))
    programs = "".join(program_run(f"p{k}", f"w{k}", sizes[k], 10) for k in range(1, count + 1))
    mlir = func_of(
        [("a", 1000)] + [(f"w{k}", sizes[k]) for k in range(1, count + 1)],
        load_of("a", 1000) + program_run("p0", "a", 1000, 20000) + loads + programs,
    )
    lines = run_prefetch_inputs(torq_compiler, tmp_path, mlir, "SR200")
    weight_loads = [i for i, line in enumerate(lines) if "torq_hl.load" in line and
                    any(f"memref<{size}xi8> to" in line for size in sizes.values())]
    first = lines[weight_loads[0]]
    assert weight_loads[0] < first_line(lines, "torq_hl.wait_program"), "the schedule was not applied"
    assert f"memref<{sizes[1]}xi8> to" in first, f"the first weight load is {first.strip()}"


@pytest.mark.ci
def test_second_load_of_a_buffer_follows_its_next_program(torq_compiler, tmp_path):
    """p0 reads the buffers a and b. Each one is then loaded again: a for p2 and b for p1.
    The second load of b comes first, although the input order has the second load of a
    first: a load has the priority of the next program that uses its buffer."""
    mlir = func_of(
        [("a", 1000), ("b", 2000)],
        load_of("a", 1000) + load_of("b", 2000) +
        program_run_args("p0", [("a", 1000), ("b", 2000)], 1000) +
        reload_of("a", 1000) + reload_of("b", 2000) +
        program_run("p1", "b", 2000, 100) + program_run("p2", "a", 1000, 100),
    )
    lines = run_prefetch_inputs(torq_compiler, tmp_path, mlir, "SR200")
    loads_a = [i for i, line in enumerate(lines) if "memref<1000xi8> to" in line]
    loads_b = [i for i, line in enumerate(lines) if "memref<2000xi8> to" in line]
    assert len(loads_a) == 2 and len(loads_b) == 2, "a load is missing"
    assert loads_b[1] < loads_a[1], "the second load of a came before the second load of b"


@pytest.mark.ci
def test_program_over_the_cap_starts_on_the_free_slice(torq_compiler, tmp_path):
    """Programs a and s run at the same time (slices 0 and 1), but together they are over the
    scheduler's cap. The op x between them and the wait of a is a barrier: it waits for the
    start of s, so the wait of a cannot go first. Then s must start on the free slice, else
    the scheduler takes slice 1 as free and starts u there while s still runs."""
    mlir = func_of(
        [],
        "\n  %one = arith.constant 1 : i32" +
        "".join(
            f"\n  %{b} = memref.alloc() : memref<{size}xi8, #lram>"
            for b, size in [("a", 100000), ("s", 100000), ("t", 1000), ("u", 1000)]
        ) +
        program_start("pa", "a", 100000, 10000, 0) + program_start("ps", "s", 100000, 20000, 1) +
        "\n  %x = arith.addi %one, %one : i32" +
        program_wait("pa") + program_start("pt", "t", 1000, 5000, 0) +
        program_wait("ps") + program_start("pu", "u", 1000, 5000, 1) +
        program_wait("pt") + program_wait("pu"),
    )
    lines = run_prefetch_inputs(
        torq_compiler, tmp_path, mlir, "SL2610", ["--torq-list-cap-percent=30"]
    )
    check_one_program_per_slice(lines, 4)


@pytest.mark.ci
def test_program_over_the_cap_with_both_slices_busy(torq_compiler, tmp_path):
    """r reads the output of o, so it is ready only after the wait of o. While o runs, p goes
    to slice 1. After the wait of o, r does not fit next to p, so q takes slice 0. Both slices
    are busy, the waits of p and q are behind the barrier x (which needs the start of r) and no
    transfer is ready: r must not start on a busy slice. The pass then keeps the input order."""
    o = program_start("po", "oo", 1000, 20000, 0).replace(
        "arg_accesses = [1 : i32]", "arg_accesses = [2 : i32]")  # o writes oo
    mlir = func_of(
        [],
        "\n  %one = arith.constant 1 : i32" +
        "".join(
            f"\n  %{b} = memref.alloc() : memref<{size}xi8, #lram>"
            for b, size in [("oo", 1000), ("r", 100000), ("p", 80000), ("q", 1000)]
        ) +
        o + program_wait("po") +
        program_run_args("pr", [("r", 100000), ("oo", 1000)], 1000) +
        program_start("pp", "p", 80000, 50000, 0) + program_start("pq", "q", 1000, 50000, 1) +
        "\n  %x = arith.addi %one, %one : i32" +
        program_wait("pp") + program_wait("pq"),
    )
    lines = run_prefetch_inputs(
        torq_compiler, tmp_path, mlir, "SL2610", ["--torq-list-cap-percent=30"]
    )
    check_one_program_per_slice(lines, 4)


# Four programs in a row on SR200 (LRAM 256 KB). pk reads the weights wk and the output ak-1 of
# the program before it, and writes ak; a3 is 104 KB. Each weight load fits next to the program
# that runs, but w3 loaded while p2 runs splits the free LRAM so that a3 then finds no range in
# one piece: the allocator has to swap.
_BLOCK = 26000
_WEIGHTS = {1: 2 * _BLOCK + 8, 2: _BLOCK + 16, 3: 2 * _BLOCK + 24, 4: 2 * _BLOCK + 32}
_OUTPUTS = {1: 2 * _BLOCK, 2: 2 * _BLOCK, 3: 4 * _BLOCK, 4: 2 * _BLOCK}


def _four_programs():
    body = "".join(f"\n  %a{k} = memref.alloc() : memref<{size}xi8, #lram>"
                   for k, size in _OUTPUTS.items())
    for k in range(1, 5):
        args = [(f"w{k}", _WEIGHTS[k])] + ([(f"a{k - 1}", _OUTPUTS[k - 1])] if k > 1 else [])
        body += load_of(f"w{k}", _WEIGHTS[k]) + program_run_args(
            f"p{k}", args + [(f"a{k}", _OUTPUTS[k])], 3000, writes=[f"a{k}"])
    return func_of([(f"w{k}", size) for k, size in _WEIGHTS.items()], body)


@pytest.mark.ci
def test_early_load_waits_when_it_would_split_lram(torq_compiler, tmp_path):
    """Every schedule that loads w3 while p2 runs needs swaps, so without the safe-prefetch test
    the pass keeps the input order. With it, the scheduler loads w3 after p2 and still loads w2
    while p1 runs: that schedule places without swaps and is kept."""
    mlir = _four_programs()
    lines = run_prefetch_inputs(torq_compiler, tmp_path, mlir, "SR200")
    load_w2 = first_line(lines, f"memref<{_WEIGHTS[2]}xi8> to")
    load_w3 = first_line(lines, f"memref<{_WEIGHTS[3]}xi8> to")
    assert load_w2 < wait_line(lines, "p1"), "w2 is not loaded while p1 runs"
    assert load_w3 > wait_line(lines, "p2"), "w3 is loaded while p2 runs"

    lines = run_prefetch_inputs(
        torq_compiler, tmp_path, mlir, "SR200", ["--torq-list-safe-prefetch=false"]
    )
    assert first_line(lines, f"memref<{_WEIGHTS[2]}xi8> to") > wait_line(lines, "p1"), \
        "without the safe-prefetch test, a schedule that needs swaps was kept"


@pytest.mark.ci
@pytest.mark.parametrize("slices", [0, 3])
def test_custom_hw_rejects_an_unsupported_slice_count(torq_compiler, tmp_path, slices):
    """The scheduler uses the slice count of the target, and the code generation has state
    for one or two slices: a custom --torq-hw with another count is an error."""
    iree_opt = Path(torq_compiler.file_path).parent / "iree-opt"
    model = tmp_path / "model.mlir"
    model.write_text(VIEW_BETWEEN_PROGRAMS)
    proc = subprocess.run(
        [str(iree_opt), str(model), f"--torq-hw=0:512:{slices}:coral_v2:nss_v2",
         "--pass-pipeline=builtin.module(func.func(torq-prefetch-inputs))"],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "Slice count must be 1 or 2" in proc.stderr, proc.stderr


@pytest.mark.ci
@pytest.mark.parametrize(
    "options,runs", [([], True), (["--torq-disable-slices", "--torq-disable-css"], False)]
)
def test_pass_runs_only_in_the_real_pipeline(torq_compiler, tmp_path, options, runs):
    """torq-prefetch-inputs prices each order with the allocation tail of the real pipeline.
    The pipeline without tile-and-fuse (here --torq-disable-slices and --torq-disable-css)
    has no such tail, so the pass does not run there. torq-prefetch-constant-loads does not
    run with stream-schedule: torq-prefetch-inputs applies its moves itself."""
    proc = subprocess.run(
        [str(torq_compiler.file_path),
         str(MODELS_DIR / "tosa_ops_host_css" / "softmax-1x1000xi8.mlir"),
         "-o", str(tmp_path / "out.vmfb"), "--iree-hal-target-backends=torq",
         "--torq-target-host-triple=native", "--torq-hw=SL2610", *options,
         "--mlir-print-ir-after=torq-prefetch-inputs",
         "--mlir-print-ir-after=torq-prefetch-constant-loads"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert ("IR Dump After PrefetchInputs" in proc.stderr) == runs
    assert "IR Dump After PrefetchConstantLoads" not in proc.stderr
