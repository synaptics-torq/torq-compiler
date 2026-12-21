# Copyright 2026 Synaptics Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import json
import time

import pytest

from torq.lab import LabError
from torq.lab import boards as pool
from torq.lab.burn import sr as burn_sr
from torq.lab.cli.commands import main
from torq.lab.pipeline.remote import RemoteCommandError, SrPoolError, validate_sr_pool


@pytest.fixture
def config():
    return {
        "schema_version": 1,
        "hosts": [{
            "address": "host-a",
            "sr": {
                "host_transport": "ssh", "assets_root": "/opt/torq-cli",
                "torq_cli": "/opt/torq-cli-venv/bin/torq-cli",
                "python": "/opt/venv/bin/python",
                "jtag_cfg": "ftdi_jtag_m85.cfg",
                "workspace_root": "/var/tmp/models",
            },
        }],
    }


def reservation(board_id="board-a", host_index=0):
    return {
        "host_index": host_index,
        "lease": {
            "token": "private-token-" + board_id, "ttl": 900, "expires_at": time.time() + 900,
            "board": {
                "board_id": board_id, "host_id": "host-a", "incarnation": "usb-epoch",
                "console_path": "/dev/ttyUSB3", "usb_location": "1-4.2",
            },
        },
    }


def write_pool(tmp_path, config):
    path = tmp_path / "pool.json"
    path.write_text(json.dumps(config))
    return path


def write_control(tmp_path, config):
    """A control file as left by `boards acquire`: it records the pool for later commands."""
    path = tmp_path / "control.json"
    path.write_text(json.dumps({"schema_version": 1, "backend": "sr-cli", "pool": config, "status": "ready"}))
    return path


def test_pool_rejects_duplicate_endpoints(config):
    config["hosts"].append(config["hosts"][0])
    with pytest.raises(LabError, match="duplicate host endpoint"):
        validate_sr_pool(config)


def test_list_reports_unreachable_host_without_raising(config, monkeypatch):
    config["hosts"].append({**config["hosts"][0], "address": "host-b"})
    board = reservation()["lease"]["board"]

    def call(self, index, action, payload, **kwargs):
        if index == 0:
            raise LabError("host unreachable")
        return [{**board, "state": "new"}]

    monkeypatch.setattr(pool.SrBoardsControl, "call", call)
    inventory = pool.SrBoardsControl(pool=config).list_inventory()
    assert "host unreachable" in inventory[0]["error"]
    assert [board["board_id"] for board in inventory[1]["boards"]] == ["board-a"]


def test_burn_requires_board_id_and_routes_exact_host(config, tmp_path, monkeypatch, capsys):
    path = write_control(tmp_path, config)
    assert main(["burn", "--board-lease", str(path)]) == 1
    calls = []

    def call(self, index, action, payload, **kwargs):
        calls.append((index, action, payload))
        if action == "discover":
            return [{**reservation()["lease"]["board"], "state": "new"}]
        return {"ready": True, "board_id": "board-a"}

    monkeypatch.setattr(pool.SrBoardsControl, "call", call)
    assert main(["burn", "--board-lease", str(path), "--sr-board-id", "board-a"]) == 0
    assert calls[-1][1] == "burn"
    assert calls[-1][2]["board_id"] == "board-a"
    assert "SR burn: ready" in capsys.readouterr().out


def test_acquire_asks_the_host_for_a_provisioning_lease_only_on_request(config, monkeypatch):
    payloads = []

    def call(self, index, action, payload, **kwargs):
        payloads.append(payload)
        return reservation()["lease"]

    monkeypatch.setattr(pool.SrBoardsControl, "call", call)
    control = pool.SrBoardsControl(pool=config)
    control.acquire()
    control.acquire(provisioning=True)
    assert ["provisioning" in payload for payload in payloads] == [False, True]


def test_burn_all_continues_after_failure_and_exits_nonzero(config, tmp_path, monkeypatch):
    path = write_control(tmp_path, config)
    base = reservation()["lease"]["board"]
    inventory = [
        {**base, "board_id": "board-a", "state": "new"},
        {**base, "board_id": "board-b", "state": "new"},
        {**base, "board_id": "board-c", "state": "disconnected"},
    ]
    burned = []

    def call(self, index, action, payload, **kwargs):
        if action == "discover":
            return inventory
        burned.append(payload["board_id"])
        if payload["board_id"] == "board-b":
            raise SrPoolError("burn_failed", "flash failed")
        return {"ready": True, "board_id": payload["board_id"]}

    monkeypatch.setattr(pool.SrBoardsControl, "call", call)
    assert main(["burn", "--board-lease", str(path), "--sr-board-id", "all"]) == 1
    assert burned == ["board-a", "board-b"]


def test_burn_rejects_board_without_inventory_state(config, tmp_path, monkeypatch, caplog):
    path = write_control(tmp_path, config)
    board = reservation()["lease"]["board"]
    monkeypatch.setattr(pool.SrBoardsControl, "call", lambda self, *args, **kwargs: [board])

    assert main(["burn", "--board-lease", str(path), "--sr-board-id", "board-a"]) == 1
    assert "missing a valid state" in caplog.text


def test_burn_force_flash_is_sent_to_host(config, tmp_path, monkeypatch):
    path = write_control(tmp_path, config)
    payloads = []

    def call(self, index, action, payload, **kwargs):
        if action == "discover":
            return [{**reservation()["lease"]["board"], "state": "new"}]
        payloads.append(payload)
        return {"ready": True, "board_id": "board-a"}

    monkeypatch.setattr(pool.SrBoardsControl, "call", call)
    base = ["burn", "--board-lease", str(path), "--sr-board-id", "board-a"]
    assert main(base + ["--force-flash"]) == 0
    assert main(base) == 0
    assert [p["force"] for p in payloads] == [True, False]


def test_burn_creates_missing_control_file_from_pool(config, tmp_path, monkeypatch):
    pool_file = tmp_path / "pool.json"
    pool_file.write_text(json.dumps(config))
    path = tmp_path / "control.json"

    def call(self, index, action, payload, **kwargs):
        if action == "discover":
            return [{**reservation()["lease"]["board"], "state": "new"}]
        return {"ready": True, "board_id": "board-a"}

    monkeypatch.setattr(pool.SrBoardsControl, "call", call)
    argv = ["burn", "--board-lease", str(path), "--sr-board-pool", str(pool_file), "--sr-board-id", "board-a"]
    assert main(argv) == 0
    assert json.loads(path.read_text())["status"] == "pending"


def test_burn_missing_control_file_needs_pool(tmp_path):
    argv = ["burn", "--board-lease", str(tmp_path / "missing.json"), "--sr-board-id", "board-a"]
    assert main(argv) == 1


def test_burn_zephyr_image_is_staged_and_must_be_echoed(config, tmp_path, monkeypatch, caplog):
    path = write_control(tmp_path, config)
    image = tmp_path / "zephyr.bin"
    image.write_bytes(b"image")
    payloads = []
    echoed = {}

    def call(self, index, action, payload, **kwargs):
        if action == "discover":
            return [{**reservation()["lease"]["board"], "state": "new"}]
        payloads.append(payload)
        return {"ready": True, "board_id": "board-a", "zephyr_image": echoed.get("path")}

    monkeypatch.setattr(pool.SrBoardsControl, "call", call)
    removed = []
    monkeypatch.setattr(
        burn_sr, "_stage_zephyr_image",
        lambda controller, index, local: burn_sr._StagedImage("sr-abc", "/ws/sr-abc/zephyr.bin"),
    )
    monkeypatch.setattr(burn_sr, "_remove_workspace", lambda controller, index, name: removed.append(name))
    base = ["burn", "--board-lease", str(path), "--sr-board-id", "board-a", "--zephyr-image", str(image)]

    echoed["path"] = "/ws/sr-abc/zephyr.bin"
    assert main(base) == 0
    assert payloads[-1]["zephyr_image"] == "/ws/sr-abc/zephyr.bin"
    assert removed == ["sr-abc"]

    echoed["path"] = None
    assert main(base) == 1
    assert "requested Zephyr image" in caplog.text
    assert removed == ["sr-abc", "sr-abc"]


def test_burn_uses_the_pinned_lease_without_releasing_the_board(config, tmp_path, monkeypatch):
    path = write_control(tmp_path, config)
    document = json.loads(path.read_text())
    document.update(status="active", reservation=reservation("board-a"))
    path.write_text(json.dumps(document))
    payloads = []

    def call(self, index, action, payload, **kwargs):
        if action == "discover":
            return [
                {**reservation("board-a")["lease"]["board"], "state": "available"},
                {**reservation("board-b")["lease"]["board"], "state": "available"},
            ]
        payloads.append(payload)
        return {"ready": True, "board_id": payload["board_id"]}

    monkeypatch.setattr(pool.SrBoardsControl, "call", call)
    monkeypatch.setattr(pool.SrBoardsControl, "release", lambda *args: pytest.fail("released"))
    monkeypatch.setattr(pool.SrBoardsControl, "acquire", lambda *args, **kwargs: pytest.fail("acquired"))
    base = ["burn", "--board-lease", str(path)]

    assert main(base + ["--sr-board-id", "board-b"]) == 0
    assert "lease" not in payloads[-1]
    assert main(base + ["--sr-board-id", "board-a"]) == 0
    assert payloads[-1]["lease"]["token"] == reservation("board-a")["lease"]["token"]
    saved = json.loads(path.read_text())
    assert saved["status"] == "active"
    assert saved["reservation"]["lease"]["board"]["board_id"] == "board-a"


def test_release_of_expired_lease_clears_local_reservation(config, tmp_path, monkeypatch):
    path = write_control(tmp_path, config)
    document = json.loads(path.read_text())
    document.update(status="active", reservation=reservation("board-a"))
    path.write_text(json.dumps(document))

    def release(self, res):
        raise SrPoolError("invalid_lease", "Lease expired, revoked or replaced")

    monkeypatch.setattr(pool.SrBoardsControl, "release", release)
    main(["boards", "release", "--control-file", str(path)])
    assert not path.exists()


def test_burn_forces_the_flash_of_an_explicit_image_on_the_pinned_board(config, tmp_path, monkeypatch):
    path = write_control(tmp_path, config)
    document = json.loads(path.read_text())
    document.update(status="active", reservation=reservation("board-a"))
    path.write_text(json.dumps(document))
    image = tmp_path / "zephyr.bin"
    image.write_bytes(b"image")
    payloads = []

    def call(self, index, action, payload, **kwargs):
        if action == "discover":
            return [{**reservation()["lease"]["board"], "state": "new"}]
        payloads.append(payload)
        return {"ready": True, "board_id": "board-a", "zephyr_image": "/ws/zephyr.bin"}

    monkeypatch.setattr(pool.SrBoardsControl, "call", call)
    monkeypatch.setattr(burn_sr, "_stage_zephyr_image", lambda c, i, local: burn_sr._StagedImage("ws", "/ws/zephyr.bin"))
    monkeypatch.setattr(burn_sr, "_remove_workspace", lambda *args: None)

    assert main(["burn", "--board-lease", str(path), "--zephyr-image", str(image)]) == 0
    assert payloads[-1]["board_id"] == "board-a" and payloads[-1]["force"] is True


def test_burn_zephyr_image_must_exist_and_needs_sr_lease(config, tmp_path):
    path = write_control(tmp_path, config)
    base = ["burn", "--board-lease", str(path), "--sr-board-id", "board-a"]
    assert main(base + ["--zephyr-image", str(tmp_path / "missing.bin")]) == 1
    assert main(["burn", "--zephyr-image", "zephyr.bin"]) == 1


def test_host_error_keeps_json_separate_from_ssh_stderr(config, monkeypatch):
    response = json.dumps({
        "schema_version": 1, "status": "error",
        "code": "board_disconnected", "message": "USB removed",
    })

    class Runner:
        def run_cmd(self, *args, **kwargs):
            raise RemoteCommandError("ssh helper", response + "\nSSH warning", stdout=response)

    monkeypatch.setattr(pool.SrBoardsControl, "transport", lambda self, index: Runner())
    with pytest.raises(SrPoolError) as error:
        pool.SrBoardsControl(pool=config).call(0, "renew", {"lease": reservation()["lease"]})
    assert error.value.code == "board_disconnected"


def test_transport_is_reused_and_closed(config, monkeypatch):
    instances = []

    class Host:
        def __init__(self):
            instances.append(self)
            self.closed = False

        def run_cmd(self, *args, **kwargs):
            return '{"schema_version":1,"status":"ok","data":[]}'

        def close(self):
            self.closed = True

    monkeypatch.setattr(pool, "_make_sr_runner", lambda target, timeout: Host())
    with pool.SrBoardsControl(pool=config) as controller:
        controller.list_inventory()
        controller.list_inventory()
    assert len(instances) == 1
    assert instances[0].closed


def test_setup_for_ci_requires_ready_board_and_stores_pool(config, tmp_path, monkeypatch, capsys):
    pool_file = write_pool(tmp_path, config)
    control_file = tmp_path / "bench-control.json"
    board = reservation()["lease"]["board"]
    monkeypatch.setattr(
        pool.SrBoardsControl, "call",
        lambda self, *args, **kwargs: [{**board, "state": "available"}],
    )
    main([
        "boards", "setup-for-ci", "--backend", "sr-cli",
        "--sr-board-pool", str(pool_file), "--control-file", str(control_file),
    ])
    document = json.loads(control_file.read_text())
    assert document["backend"] == "sr-cli"
    assert document["pool"] == validate_sr_pool(config)
    assert document["status"] == "ready"
    assert "1 board(s) available" in capsys.readouterr().out

    monkeypatch.setattr(
        pool.SrBoardsControl, "call",
        lambda self, *args, **kwargs: [{**board, "state": "new"}],
    )
    with pytest.raises(LabError, match="No ready SR board"):
        main([
            "boards", "setup-for-ci", "--backend", "sr-cli",
            "--sr-board-pool", str(pool_file), "--control-file", str(control_file),
        ])


def test_acquire_uses_other_host_after_failure(config, monkeypatch):
    config["hosts"].append({**config["hosts"][0], "address": "host-b"})
    controller = pool.SrBoardsControl(pool=config)
    controller.owner = "0"
    calls = []

    def call(index, action, payload, **kwargs):
        calls.append((index, kwargs["timeout"]))
        if index == 0:
            raise LabError("host unreachable")
        return reservation("board-b", 1)["lease"]

    monkeypatch.setattr(controller, "call", call)
    result = controller.acquire()
    assert result["host_index"] == 1
    assert calls[0][1] <= 1


def test_zero_acquire_timeout_probes_each_host_once(config, monkeypatch):
    config["hosts"].append({**config["hosts"][0], "address": "host-b"})
    controller = pool.SrBoardsControl(pool=config, acquire_timeout=0)
    calls = []

    def call(index, action, payload, *, timeout):
        calls.append((index, action, timeout))
        return None

    monkeypatch.setattr(controller, "call", call)
    with pytest.raises(LabError, match="No free SR board"):
        controller.acquire()
    assert sorted(index for index, _, _ in calls) == [0, 1]
    assert all(action == "acquire" for _, action, _ in calls)


def test_renew_cannot_replace_board_or_owner(config, monkeypatch):
    controller = pool.SrBoardsControl(pool=config)
    original = reservation()
    monkeypatch.setattr(controller, "call", lambda *args, **kwargs: reservation("board-b")["lease"])
    with pytest.raises(LabError, match="changed board ownership"):
        controller.renew(original)
    assert original["lease"]["board"]["board_id"] == "board-a"


def test_explicit_acquire_renew_release_via_control_file(config, tmp_path, monkeypatch):
    pool_file, control_file = write_pool(tmp_path, config), tmp_path / "lease.json"
    calls = []
    monkeypatch.setattr(pool.SrBoardsControl, "acquire", lambda *args, **kwargs: reservation())
    monkeypatch.setattr(pool.SrBoardsControl, "renew", lambda *args: calls.append("renew"))
    monkeypatch.setattr(pool.SrBoardsControl, "release", lambda *args: calls.append("release"))
    main([
        "boards", "acquire", "--backend", "sr-cli", "--sr-board-pool", str(pool_file),
        "--control-file", str(control_file),
    ])
    assert json.loads(control_file.read_text())["status"] == "active"
    for command in ("renew", "release"):
        main(["boards", command, "--control-file", str(control_file)])
    assert calls == ["renew", "release"]
    assert not control_file.exists()


def test_acquire_preserves_existing_sl_control_file(config, tmp_path, monkeypatch):
    pool_file, control_file = write_pool(tmp_path, config), tmp_path / "control.json"
    original = '{"backend": "jenkins", "board_ips": ["board"]}'
    control_file.write_text(original)
    monkeypatch.setattr(pool.SrBoardsControl, "acquire", lambda *args, **kwargs: pytest.fail("acquired"))
    with pytest.raises(LabError, match="does not contain an SR board selection"):
        main([
            "boards", "acquire", "--backend=sr-cli", "--sr-board-pool", str(pool_file),
            "--control-file", str(control_file),
        ])
    assert control_file.read_text() == original


def test_board_leases_per_use_and_releases_after_failure(config, monkeypatch):
    released = []
    monkeypatch.setattr(pool.SrBoardsControl, "acquire", lambda self, **kwargs: reservation())
    monkeypatch.setattr(
        pool.SrBoardsControl, "release",
        lambda self, value: released.append(value["lease"]["board"]["board_id"]),
    )
    monkeypatch.setattr(pool.SrBoardsControl, "transport", lambda self, index: "runner")

    with pool.SrBoardsControl(pool=config) as controller:
        with pytest.raises(SrPoolError):
            with controller.board() as (remote_target, lease, runner):
                assert remote_target.address == "host-a"
                assert runner == "runner"
                assert lease["board"]["board_id"] == "board-a"
                raise SrPoolError("board_disconnected", "USB removed")
    assert released == ["board-a"]


def test_board_with_explicit_reservation_neither_acquires_nor_releases(config, tmp_path, monkeypatch):
    lease_file = tmp_path / "lease.json"
    pool._save(lease_file, {
        "schema_version": 1, "backend": "sr-cli", "pool": validate_sr_pool(config),
        "status": "active", "reservation": reservation("board-b"),
    })
    monkeypatch.setattr(pool.SrBoardsControl, "acquire", lambda *args, **kwargs: pytest.fail("acquired"))
    monkeypatch.setattr(pool.SrBoardsControl, "release", lambda *args: pytest.fail("released"))
    monkeypatch.setattr(pool.SrBoardsControl, "transport", lambda self, index: "runner")
    renewals = []
    monkeypatch.setattr(pool.SrBoardsControl, "renew_reservation", lambda self, wait=False: renewals.append(wait))

    with pool.SrBoardsControl(str(lease_file)) as controller:
        with controller.board() as (remote_target, lease, runner):
            assert lease["board"]["board_id"] == "board-b"
    assert renewals == [True]
    assert pool.load_sr_lease_target(lease_file).address == "host-a"


def test_lease_target_requires_active_reservation(config, tmp_path):
    lease_file = tmp_path / "lease.json"
    pool._save(lease_file, {
        "schema_version": 1, "backend": "sr-cli", "pool": validate_sr_pool(config),
        "status": "released", "reservation": None,
    })
    with pytest.raises(LabError, match="not active"):
        pool.load_sr_lease_target(lease_file)
