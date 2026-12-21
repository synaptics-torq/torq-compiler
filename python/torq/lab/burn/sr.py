"""Burn SR boards through the pool hosts listed in an SR board pool file."""

import math
import shutil
import sys
from pathlib import Path
from typing import NamedTuple
from uuid import uuid4

from torq.lab import LabError
from torq.lab.boards import SrBoardsControl, load_sr_pool_file
from torq.lab.pipeline.remote import _HOST_FILES, RemoteCommandError, _digest

_IMAGE_NAME = "zephyr.bin"


class _StagedImage(NamedTuple):
    """A Zephyr image staged in a per-burn SR workspace on a pool host."""

    workspace_name: str
    path: str


def burn_board(args):
    """Burn one board by ID, or every connected board when the ID is ``all``."""
    if not math.isfinite(args.timeout) or not 1 <= args.timeout <= 3600:
        raise LabError("SR burn timeout must be between 1 and 3600 seconds")
    if args.zephyr_image and not Path(args.zephyr_image).is_file():
        raise LabError(f"--zephyr-image is not a file: {args.zephyr_image}")
    for name in ("astra_version", "profile", "image_base_url", "image_url"):
        if getattr(args, name, None):
            raise LabError(f"--{name.replace('_', '-')} is not supported with SR burn")
    with _sr_control_for_burn(args) as controller:
        if not args.sr_board_id:
            args.sr_board_id = _pinned_board_id(controller)
        if not args.sr_board_id:
            raise LabError("SR burn requires --sr-board-id, or a control file with an acquired board; use boards list to find it")
        inventories = controller.list_inventory()
        errors = [inventory["error"] for inventory in inventories if "error" in inventory]
        if args.sr_board_id.lower() == "all":
            controller.release_reservation()
            _burn_all(controller, inventories, errors, args)
            return 0
        matches = []
        for index, inventory in enumerate(inventories):
            if "error" in inventory:
                continue
            for board in inventory["boards"]:
                if board["board_id"] == args.sr_board_id and _is_connected(board):
                    matches.append(index)
        if len(matches) != 1:
            detail = "; ".join(errors)
            raise LabError("SR board ID must identify exactly one connected board" + (f": {detail}" if detail else ""))
        # a pinned board is burned under its own lease, so no other job can take it in between
        lease = _pinned_lease(controller, args.sr_board_id)
        _burn_on_host(controller, matches[0], args.sr_board_id, args, lease=lease)
    return 0


def _pinned_board_id(controller):
    """The board held by the control file's explicit reservation, or None."""
    document = controller._read_document()
    if document.get("status") != "active":
        return None
    return document["reservation"]["lease"]["board"]["board_id"]


def _pinned_lease(controller, board_id):
    """The lease of the control file's reservation when it holds *board_id*, or None."""
    if _pinned_board_id(controller) != board_id:
        return None
    return controller._read_document()["reservation"]["lease"]


def _sr_control_for_burn(args):
    """Open the SR control file, creating it from --sr-board-pool when it does not exist yet."""
    if not Path(args.board_lease).exists():
        if not args.sr_board_pool:
            raise LabError(f"SR control file {args.board_lease} does not exist; pass --sr-board-pool to create it")
        pool = load_sr_pool_file(args.sr_board_pool)
        SrBoardsControl(args.board_lease, pool=pool).create_pending_control_file()
    return SrBoardsControl(args.board_lease)


def _is_connected(board):
    state = board.get("state")
    if not isinstance(state, str):
        raise LabError(f"SR board {board.get('board_id')} inventory is missing a valid state")
    return state != "disconnected"


def _burn_on_host(controller, index, board_id, args, lease=None):
    settings = controller.hosts[index].sr
    payload = {
        "profile": controller.config["profile"], "board_id": board_id,
        "jtag_cfg": settings.jtag_cfg, "timeout": args.timeout,
        # the host only publishes readiness when a torq> shell already responds, so an explicit image must force the flash
        "force": bool(args.force_flash or args.zephyr_image),
    }
    if lease is not None:
        payload["lease"] = lease
    staged = None
    if args.zephyr_image:
        staged = _stage_zephyr_image(controller, index, args.zephyr_image)
        payload["zephyr_image"] = staged.path
    try:
        result = controller.call(index, "burn", payload, timeout=args.timeout + 10)
    finally:
        if staged is not None:
            _remove_workspace(controller, index, staged.workspace_name)
    if not isinstance(result, dict) or result.get("ready") is not True or result.get("board_id") != board_id:
        raise LabError(f"SR burn did not confirm APBL and Zephyr readiness for {board_id}")
    # a host that ignores zephyr_image would flash its own image; fail instead of reporting success
    if staged is not None and result.get("zephyr_image") != staged.path:
        raise LabError(f"SR burn did not confirm the requested Zephyr image for {board_id}")
    print(f"SR burn: ready; board: {board_id}")


def _host_files(controller, index, *args):
    # the script goes on stdin so the logged command stays short
    settings = controller.hosts[index].sr
    controller.transport(index).run_cmd(
        [settings.python, "-", *args], timeout=60, input_text=_HOST_FILES,
    )


def _stage_zephyr_image(controller, index, local_path):
    """Copy the Zephyr image into a fresh SR workspace, like the model and inputs of a run.

    The caller removes the workspace once the burn finishes.
    """
    settings = controller.hosts[index].sr
    name = f"sr-{uuid4().hex}"
    workspace = f"{settings.workspace_root}/{name}"
    remote_path = f"{workspace}/{_IMAGE_NAME}"
    size, digest = Path(local_path).stat().st_size, _digest(Path(local_path))
    try:
        _host_files(controller, index, "create", settings.workspace_root, name)
        if settings.host_transport == "local":
            shutil.copyfile(local_path, remote_path)
        else:
            controller.transport(index).copy_files(str(local_path), remote_path, board_dst=True)
        _host_files(controller, index, "check", workspace, _IMAGE_NAME, str(size), str(size), digest)
    except (OSError, LabError, RemoteCommandError) as exc:
        _remove_workspace(controller, index, name)
        raise LabError(f"Cannot stage Zephyr image on {controller.hosts[index].address}: {exc}") from exc
    return _StagedImage(name, remote_path)


def _remove_workspace(controller, index, name):
    try:
        _host_files(controller, index, "remove", controller.hosts[index].sr.workspace_root, name)
    except (OSError, LabError, RemoteCommandError) as exc:
        print(f"Could not remove SR burn workspace {name}: {exc}", file=sys.stderr)


def _burn_all(controller, inventories, errors, args):
    """Burn every connected board in the pool, one at a time."""
    targets = [
        (index, board["board_id"])
        for index, inventory in enumerate(inventories) if "error" not in inventory
        for board in inventory["boards"] if _is_connected(board)
    ]
    if not targets and not errors:
        raise LabError("SR burn found no connected boards in the pool")
    failed = list(errors)
    for error in errors:
        print(f"SR burn failed for a host: {error}", file=sys.stderr)
    for index, board_id in targets:
        try:
            _burn_on_host(controller, index, board_id, args)
        except LabError as exc:
            print(f"SR burn failed: {board_id}: {exc}", file=sys.stderr)
            failed.append(board_id)
    if failed:
        raise LabError(f"SR burn did not complete for {len(failed)} board(s) or host(s): {'; '.join(failed)}")
