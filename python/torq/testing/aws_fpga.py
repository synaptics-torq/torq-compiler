from filelock import FileLock
import subprocess
from contextlib import contextmanager
from torq.lab.pipeline.remote import SSHCommandRunner
import argparse
import math
from .utils import get_chip_config

def load_bitstream(agfi, bandwidth, force=False, runner: SSHCommandRunner | None = None):

    print(f"Loading FPGA bitstream {agfi} with bandwidth {bandwidth}...")
    
    def run(cmd):
        if runner:
            return runner.run_cmd(cmd)
        else:
            return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout

    if not force:
        # find the currently loaded AGFI
        result = run(["fpga-describe-local-image", "-S", "0"])
        if agfi in result:
            print("Bitstream already loaded.")
            return

    # load the bitstream
    run(["fpga-load-local-image", "-S", "0", "-I", agfi])

    # setup clocks
    run(["fpga-load-clkgen-recipe", "-S", "0", "-b", str(bandwidth)])

    # display current status
    clk_status = run(["fpga-describe-clkgen", "-S", "0"])

    lines = clk_status.splitlines()
    rate = None

    for i, line in enumerate(lines):
        if "Clock Group B Frequency" in line:
            for j in range(i + 1, len(lines)):
                if "clk_extra_b1" in lines[j]:
                    if j + 2 < len(lines):
                        values_line = lines[j + 2]
                        values = [v.strip() for v in values_line.strip('|').split('|')]
                        if len(values) > 1:
                            rate = values[1]
                    break
            break

    print(f"Configured clock at {rate} MHz")


@contextmanager
def FpgaSession(fpga_configuration):

    with FileLock("/tmp/fpga.lock"):
        try:
            load_bitstream(fpga_configuration["agfi"], fpga_configuration["bandwidth"])
            yield None
        except:
            load_bitstream(fpga_configuration["agfi"], fpga_configuration["bandwidth"], force=True)
            raise
        finally:
            pass

@contextmanager
def RemoteFpgaSession(fpga_configuration, remote_address, remote_port):

    with FileLock("/tmp/fpga.lock"):
        runner = SSHCommandRunner(remote_address, timeout=10*60, port=remote_port)
        try:
            load_bitstream(fpga_configuration["agfi"], fpga_configuration["bandwidth"], force=False, runner=runner)
            yield None
        except:
            load_bitstream(fpga_configuration["agfi"], fpga_configuration["bandwidth"], force=True, runner=runner)
            raise
        finally:
            pass

def main():
    parser = argparse.ArgumentParser(description="Configure AWS FPGA testing for a specific chip")

    commands = parser.add_subparsers(dest="command", required=True)
    load = commands.add_parser("load", help="Load the chip's FPGA bitstream and configure its clock")
    load.add_argument("--chip-name", required=True)
    load.add_argument("--force", action="store_true")
    timescale = commands.add_parser("get-timescale", help="Print the FPGA-to-target timing multiplier")
    timescale.add_argument("--chip-name", required=True)

    args = parser.parse_args()

    chip_config = get_chip_config(args.chip_name)
    try:
        fpga_configuration = chip_config["aws_fpga"]
        if args.command == "load":
            agfi, bandwidth = fpga_configuration["agfi"], fpga_configuration["bandwidth"]
        else:
            fpga_mhz = fpga_configuration["frequency_mhz"]
            npu_mhz = chip_config["npu_frequency_mhz"]
            for value in (fpga_mhz, npu_mhz):
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ValueError("clock frequencies must be positive finite numbers")
            scale = fpga_mhz / npu_mhz
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError("time scale must be positive and finite")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        parser.error(f"Invalid AWS FPGA configuration for {args.chip_name}: {exc}")

    if args.command == "load":
        load_bitstream(agfi, bandwidth, force=args.force)
    else:
        print(scale)


if __name__ == "__main__":
    main()