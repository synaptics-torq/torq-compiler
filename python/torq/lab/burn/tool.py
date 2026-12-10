"""Programmatic API for flashing configured SYNA boards."""
import argparse
from enum import IntEnum
import os
import time
import warnings
from pathlib import Path
import sys

from .device_flash import (
    BOARD_BUILD_VERSION_FILENAME,
    parse_image_url,
    generate_platform_info,
    prepare_tftp_image,
    resolve_section_values,
    resolve_sections,
    resolve_tftp_path,
    resolve_values,
)
from .netbooter import NetBooter, PduType, _validate_duration


class RunnerStatus(IntEnum):
    CONFIG_ERROR = 11
    NO_BOARD_RESPONSE = 12


def netbooter_ac_cycle(
    netbooter_ip,
    outlet,
    delay=0,
    *,
    power_off_delay=20,
    power_on_delay=20,
    env_script=None,
    username: str | None = None,
    password: str | None = None,
    pdu_type: PduType = "auto",
    http_timeout: float = 10,
):
    """Power cycle a device via NetBooter PDU.

    Args:
        netbooter_ip: NetBooter IP address
        outlet: NetBooter outlet number
        delay: Additional delay in seconds after power-on (default: 0)
        power_off_delay: Seconds to wait after powering off (default: 20)
        power_on_delay: Seconds to wait after powering on (default: 20)
        env_script: Deprecated; HTTP power control does not source shell scripts
        username: PDU username (or NETBOOTER_USERNAME)
        password: PDU password (or NETBOOTER_PASSWORD)
        pdu_type: auto, netbooter, toppdu, ip9258 or apc
        http_timeout: Timeout in seconds for each PDU HTTP request
    """
    if not netbooter_ip or not outlet:
        raise ValueError('netbooter_ip and outlet are required')
    _validate_duration("delay", delay, allow_zero=True)
    _validate_duration("power_off_delay", power_off_delay, allow_zero=True)
    _validate_duration("power_on_delay", power_on_delay, allow_zero=True)
    if env_script is not None:
        warnings.warn(
            "netbooter_ac_cycle no longer sources env_script; configure PDU "
            "credentials through arguments or NETBOOTER_USERNAME/NETBOOTER_PASSWORD",
            DeprecationWarning,
            stacklevel=2,
        )
    with NetBooter(
        str(netbooter_ip), username, password,
        pdu_type=pdu_type, timeout=http_timeout,
    ) as pdu:
        pdu.set_power(outlet, False)
        time.sleep(power_off_delay)
        pdu.set_power(outlet, True)
        time.sleep(power_on_delay)
    if delay > 0:
        time.sleep(delay)


def _adb_device_is_online(output, serial):
    return any(
        len(fields := line.split()) >= 2
        and fields[0] == serial
        and fields[1] == "device"
        for line in output.splitlines()
    )


def netbooter_ac_cycle_and_wait_for_adb(
    netbooter_ip,
    outlet,
    adb_serial,
    *,
    power_off_delay=5,
    initial_boot_wait=15,
    adb_timeout=45,
    adb_poll_interval=5,
    adb_check_timeout=5,
    env_script=None,
    username: str | None = None,
    password: str | None = None,
    pdu_type: PduType = "auto",
    http_timeout: float = 10,
):
    """Power-cycle a DUT and wait until its specific ADB serial is online.

    The ADB timeout starts after the NetBooter power-on command completes and
    includes the initial boot wait. Nonzero ADB checks and missing/offline
    devices are retried until timeout.
    ADB command launch failures and command timeouts are propagated immediately.
    PDU control uses native HTTP with username/password arguments (or
    NETBOOTER_USERNAME/NETBOOTER_PASSWORD); env_script configures only ADB.
    """
    if not adb_serial or not adb_serial.strip():
        raise ValueError("adb_serial is required")
    adb_serial = adb_serial.strip()
    _validate_duration("power_off_delay", power_off_delay, allow_zero=True)
    _validate_duration("initial_boot_wait", initial_boot_wait, allow_zero=True)
    _validate_duration("adb_timeout", adb_timeout, allow_zero=False)
    _validate_duration("adb_poll_interval", adb_poll_interval, allow_zero=False)
    _validate_duration("adb_check_timeout", adb_check_timeout, allow_zero=False)
    if initial_boot_wait >= adb_timeout:
        raise ValueError("initial_boot_wait must be less than adb_timeout")

    from torq.lab.pipeline.remote import ADBCommandRunner

    netbooter_ac_cycle(
        netbooter_ip,
        outlet,
        power_off_delay=power_off_delay,
        power_on_delay=0,
        username=username,
        password=password,
        pdu_type=pdu_type,
        http_timeout=http_timeout,
    )
    deadline = time.monotonic() + adb_timeout
    time.sleep(initial_boot_wait)

    attempts = 0
    last_error = "ADB device was not listed"
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        attempts += 1
        result = ADBCommandRunner.list_devices(
            timeout=min(adb_check_timeout, remaining),
            env_script=env_script,
        )
        if result.returncode != 0:
            last_error = (
                f"adb devices exited with code {result.returncode}: "
                f"{result.stderr.strip() or result.stdout.strip()}"
            )
        elif _adb_device_is_online(result.stdout, adb_serial):
            return result
        else:
            last_error = (
                f"ADB serial {adb_serial!r} is not online; "
                f"devices output: {result.stdout.strip()}"
            )

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(adb_poll_interval, remaining))

    raise TimeoutError(
        f"ADB device {adb_serial!r} did not become online within "
        f"{adb_timeout}s after power-on ({attempts} checks); last result: "
        f"{last_error}"
    )


def _environment_flag(name, default=False):
    """Parse environment variable as boolean flag.
    Supports: 'true', 'True', 'TRUE', '1' as True
    Otherwise returns the default value.
    """
    value = os.environ.get(name, '').strip().lower()
    if value in {'1', 'true'}:
        return True
    elif value in {'0', 'false'}:
        return False
    else:
        return default


class BurnTool:
    """Flash one or more boards using the SYNA U-Boot TFTP flow."""

    def __init__(
        self,
        config=None,
        build_version=None,
        profile=None,
        image_url=None,
        board=None,
        section=None,
        force_flash=None,
        use_pdu_ac=None,
        image_base_url=None,
        output_dir=None,
        tftp_root=None,
    ):
        self.config = Path(
            config or os.environ.get('CONFIG_PATH') or Path.home() / 'cases' / 'env_config.ini'
        )
        self.build_version = build_version or os.environ.get('BUILD_VERSION')
        self.profile = (
            profile
            or os.environ.get('PROFILE')
            or 'sl2619_oobe_scarthgap'
        )
        self.image_url = image_url or os.environ.get('IMAGE_URL')
        self.board = board if board is not None else os.environ.get('BOARD') or None
        self.section = section if section is not None else os.environ.get('SECTION') or None
        self.force_flash = _environment_flag('FORCE_FLASH') or force_flash
        self.use_pdu_ac = _environment_flag('USE_PDU_AC', default=True) if use_pdu_ac is None else use_pdu_ac
        self.image_base_url = image_base_url or os.environ.get('IMAGE_BASE_URL')
        self.output_dir = Path(
            output_dir or os.environ.get('OUTPUT_DIR') or Path.cwd()
        ).expanduser().resolve()
        self.tftp_root = tftp_root or os.environ.get('TFTP_ROOT')

    def _has_no_serial_output(self, output_log):
        if not output_log.is_file():
            return False
        output = output_log.read_text(encoding='utf-8', errors='replace')
        return (
            "No recognized boot prompt; serial output: ''" in output
            and 'Serial has no output' in output
        )

    def run(self) -> int:
        """Run the flash flow and return its process exit code."""
        if not self.config.is_file():
            print(f'Board configuration file not found: {self.config}', file=sys.stderr)
            return int(RunnerStatus.CONFIG_ERROR)
        if not self.image_url and not self.image_base_url:
            if self.build_version and self.profile:
                print('Repository variable "ASTRA_SDK_BASE_URL" is not set', file=sys.stderr)
            else:
                print('--image-url was not given', file=sys.stderr)
            return int(RunnerStatus.CONFIG_ERROR)
        try:
            from .device_session import BurnSession

            requested_board = None if self.section else self.board
            sections = resolve_sections(self.config, self.section, requested_board)
            if not self.build_version or not self.profile:
                config_args = argparse.Namespace(
                    config=self.config,
                    section=sections[0],
                    build_version=self.build_version,
                    profile=self.profile,
                )
                values = resolve_values(
                    config_args,
                    config_keys=('build_version', 'profile'),
                )
                self.build_version = values.get('BUILD_VERSION')
                self.profile = values.get('PROFILE')

            image_build_version, image_profile = parse_image_url(self.image_url)
            build_version = image_build_version or self.build_version
            profile = image_profile or self.profile
            tftppath = resolve_tftp_path(
                self.image_url,
                build_version=build_version,
                profile=profile,
                update_environment=False,
            )
        except ImportError as error:
            print(
                "Burning requires pyserial. Install torq-compiler with the 'burn' extra.",
                file=sys.stderr,
            )
            print(str(error), file=sys.stderr)
            return int(RunnerStatus.CONFIG_ERROR)
        except ValueError as error:
            print(f'SYNA_Uboot: {error}', file=sys.stderr)
            return int(RunnerStatus.CONFIG_ERROR)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        log_folder = self.output_dir / 'log'
        platform_info_json = self.output_dir / 'platforminfo.json'
        automatic_board_selection = not self.board and not self.section
        platform_sections = sections
        overall_status = 0
        board_versions = {}
        run_args = argparse.Namespace(
            config=self.config,
            section=self.section,
            board=requested_board,
            image_url=self.image_url,
        )

        for section in sections:
            print(f'Starting actual flash for {section}', flush=True)
            environment = resolve_section_values(
                run_args,
                section,
                case_name='SYNA_Uboot',
                required_keys=('serial_port', 'netbooter_ip', 'outlet'),
            )
            if environment is None:
                return int(RunnerStatus.CONFIG_ERROR)

            section_log_folder = log_folder / section
            output_log_path = self.output_dir / f'upgrade-syna.{section}.log'
            session = None
            status = 0
            try:
                session = BurnSession(
                    serial_port=environment['SERIAL_PORT'],
                    netbooter_ip=environment['NETBOOTER_IP'],
                    outlet=environment['OUTLET'],
                    build_version=build_version,
                    force_flash=self.force_flash,
                    use_pdu_ac=self.use_pdu_ac,
                    log_folder=section_log_folder,
                    section=section,
                    output_log=output_log_path,
                )
                session.run(
                    tftppath,
                    image_preparer=lambda: prepare_tftp_image(
                        self.image_url,
                        build_version=build_version,
                        profile=profile,
                        image_base_url=self.image_base_url,
                        tftp_root=self.tftp_root,
                        update_environment=False,
                    ),
                )
            except Exception as error:
                print(f'SYNA_Uboot [{section}]: {error}', file=sys.stderr)
                status = (
                    RunnerStatus.NO_BOARD_RESPONSE
                    if self._has_no_serial_output(output_log_path)
                    else 1
                )
            finally:
                if session is not None:
                    session.close()

            if status == RunnerStatus.NO_BOARD_RESPONSE:
                if automatic_board_selection:
                    overall_status = 1
                    print(
                        f'No serial response from {section}; trying the next board',
                        flush=True,
                    )
                    continue
                status = 1

            if status == 0:
                board_version_file = section_log_folder / BOARD_BUILD_VERSION_FILENAME
                if board_version_file.is_file():
                    board_versions[section] = board_version_file.read_text(
                        encoding='utf-8'
                    ).strip()
                    board_version_file.unlink()
            else:
                overall_status = 1
                if automatic_board_selection:
                    return int(status)
                continue

            if automatic_board_selection:
                overall_status = 0
                platform_sections = [section]
                break

        if overall_status == 0:
            try:
                generate_platform_info(
                    run_args,
                    output_path=platform_info_json,
                    sections=platform_sections,
                    tftppath=tftppath,
                    board_versions=board_versions,
                    build_version=build_version,
                    profile=profile,
                )
            except ValueError as error:
                print(f'SYNA_Uboot: {error}', file=sys.stderr)
                return int(RunnerStatus.CONFIG_ERROR)
        return overall_status
