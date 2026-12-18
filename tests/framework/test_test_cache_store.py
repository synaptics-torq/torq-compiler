# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests of the shared store of test results (torq.testing.remote_cache): a store only creates the
entries it doesn't have, and a session that computed an entry another session stored first goes on
with the stored one."""

import subprocess
import sys
import time

import pytest

from torq.testing import remote_cache
from torq.testing.remote_cache import FROM_REMOTE_CACHE_MARKER, EntryExists, LocalStore, RemoteCache, S3Store

pytestmark = pytest.mark.ci

pytest_plugins = ["pytester"]


def _result(path, content, is_dir):
    """A result in path, a file or a directory with one file, with content."""
    if is_dir:
        path.mkdir()
        (path / "out.txt").write_text(content)
    else:
        path.write_text(content)
    return path


def _content(path, is_dir):
    return (path / "out.txt").read_text() if is_dir else path.read_text()


def test_local_put_does_not_replace_an_entry(tmp_path):
    store = LocalStore(tmp_path / "store")
    store.put("f/v.tar.gz", _result(tmp_path / "a", "a", False))
    with pytest.raises(EntryExists):
        store.put("f/v.tar.gz", _result(tmp_path / "b", "b", False))
    assert (tmp_path / "store/f/v.tar.gz").read_text() == "a"
    assert [p.name for p in (tmp_path / "store/f").iterdir()] == ["v.tar.gz"]


@pytest.mark.parametrize("is_dir", [False, True], ids=["file", "dir"])
@pytest.mark.parametrize("stored_since_check", [False, True], ids=["stored_before", "stored_since_check"])
def test_entry_stored_first_is_used(tmp_path, is_dir, stored_since_check):
    cache = RemoteCache([], str(tmp_path / "store"))
    assert not cache.store("f", "v", _result(tmp_path / "a", "a", is_dir), is_dir)

    other = RemoteCache([], str(tmp_path / "store"))
    if stored_since_check:
        # the other session stores the entry between the check and the write of this one
        other.write_store.exists = lambda key: False
    mine = _result(tmp_path / "b", "b", is_dir)
    assert other.store("f", "v", mine, is_dir)
    assert _content(mine, is_dir) == "a"
    assert not is_dir or (mine / FROM_REMOTE_CACHE_MARKER).exists()
    assert other.write_store is not None


@pytest.mark.parametrize("computed_in, fetched_in, elsewhere", [
    ("1", "1", False),  # another job of the same CI run computed it: its times are reported
    ("1", "2", True),
    (None, "1", True),  # computed outside CI
    ("1", None, True),  # fetched outside CI
])
def test_times_measured_elsewhere(tmp_path, monkeypatch, computed_in, fetched_in, elsewhere):
    def run(run_id):
        if run_id:
            monkeypatch.setenv("GITHUB_RUN_ID", run_id)
        else:
            monkeypatch.delenv("GITHUB_RUN_ID", raising=False)

    run(computed_in)
    computed = _result(tmp_path / "a", "a", True)
    RemoteCache([], str(tmp_path / "store")).store("f", "v", computed, True)
    assert not remote_cache.measured_elsewhere(computed)

    run(fetched_in)
    fetched = tmp_path / "b"
    fetched.mkdir()
    assert RemoteCache([str(tmp_path / "store")], None).fetch("f", "v", fetched, True)
    assert remote_cache.measured_elsewhere(fetched) == elsewhere


def test_own_result_kept_without_use_stored(tmp_path):
    cache = RemoteCache([], str(tmp_path / "store"))
    cache.store("f", "v", _result(tmp_path / "a", "a", False), False)
    mine = _result(tmp_path / "b", "b", False)
    assert not cache.store("f", "v", mine, False, use_stored=False)
    assert mine.read_text() == "b"


def _failing_store(tmp_path, transient, failures):
    """A cache whose store has the entry f/v, and fails its first failures gets with an error that
    is transient or not."""
    cache = RemoteCache([], str(tmp_path / "store"))
    cache.store("f", "v", _result(tmp_path / "a", "a", False), False)
    store = cache.write_store
    store.is_transient = lambda error: transient
    get = store.get
    calls = []

    def failing_get(key, dest):
        calls.append(key)
        if len(calls) <= failures:
            raise OSError("connection reset")
        return get(key, dest)

    store.get = failing_get
    return cache, store


def test_transient_error_fails_one_request(tmp_path):
    cache, store = _failing_store(tmp_path, transient=True, failures=1)
    with pytest.warns(UserWarning, match="the store stays on"):
        assert not cache.fetch("f", "v", tmp_path / "b", False)
    assert cache.read_stores == [store] and cache.write_store is store
    assert cache.fetch("f", "v", tmp_path / "b", False)
    assert (tmp_path / "b").read_text() == "a"
    assert store.failures_in_a_row == 0


@pytest.mark.parametrize("transient, disabled_after", [(True, remote_cache._MAX_TRANSIENT_FAILURES), (False, 1)])
def test_store_disabled(tmp_path, transient, disabled_after):
    cache, store = _failing_store(tmp_path, transient, failures=100)
    with pytest.warns(UserWarning):
        for _ in range(disabled_after - 1):
            assert not cache.fetch("f", "v", tmp_path / "b", False)
        assert cache.read_stores == [store]
        assert not cache.fetch("f", "v", tmp_path / "b", False)
    assert cache.read_stores == [] and cache.write_store is None


def _s3_errors():
    from botocore.exceptions import ClientError, EndpointConnectionError, ReadTimeoutError, SSLError

    def client_error(code, status):
        return ClientError({"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}, "GetObject")

    url = "https://bucket.s3.amazonaws.com/key"
    return [
        (SSLError(endpoint_url=url, error="EOF occurred in violation of protocol"), True),
        (EndpointConnectionError(endpoint_url=url), True),
        (ReadTimeoutError(endpoint_url=url), True),
        (client_error("ServiceUnavailable", 503), True),
        (client_error("SlowDown", 503), True),
        (client_error("AccessDenied", 403), False),
        (ValueError("not an S3 error"), False),
    ]


def test_s3_transient_errors():
    pytest.importorskip("botocore")
    for error, transient in _s3_errors():
        assert S3Store.is_transient(error) == transient, error


class _FakeS3:
    """Answers each put_object with the next error code of codes (None: written)."""

    def __init__(self, codes):
        self.codes = list(codes)
        self.calls = []

    def put_object(self, **kwargs):
        from botocore.exceptions import ClientError
        self.calls.append(kwargs)
        code = self.codes.pop(0)
        if code:
            raise ClientError({"Error": {"Code": code}}, "PutObject")


@pytest.mark.parametrize("codes, outcome", [
    ([None], "written"),
    (["PreconditionFailed"], "exists"),
    (["ConditionalRequestConflict", None], "written"),  # another write in progress: tried again
    (["AccessDenied"], "error"),
])
def test_s3_put_only_creates(tmp_path, monkeypatch, codes, outcome):
    botocore = pytest.importorskip("botocore")
    monkeypatch.setattr(remote_cache.time, "sleep", lambda seconds: None)
    store = S3Store.__new__(S3Store)  # without boto3's client
    store.bucket, store.prefix, store.name = "bucket", "prefix", "s3://bucket/prefix"
    store.s3 = _FakeS3(codes)
    src = _result(tmp_path / "a", "a", False)

    if outcome == "written":
        store.put("f/v.tar.gz", src)
    else:
        with pytest.raises(EntryExists if outcome == "exists" else botocore.exceptions.ClientError):
            store.put("f/v.tar.gz", src)
    assert len(store.s3.calls) == len(codes)
    assert all(call["Key"] == "prefix/f/v.tar.gz" and call["IfNoneMatch"] == "*" for call in store.s3.calls)


_TEST_FILE = """
import os
import time
from pathlib import Path

from torq.testing.versioned_fixtures import (versioned_cached_data_fixture,
                                             versioned_generated_directory_fixture,
                                             versioned_generated_file_fixture)


def _compute(name):
    # called after a miss in the store; the late session waits there until the other one has
    # stored the result, and finds it when it stores its own
    late = os.environ.get("LATE_STORE")
    if late:
        Path(os.environ["LATE_STARTED"]).touch()
        deadline = time.monotonic() + 60
        while not list((Path(late) / name).glob("*.tar.gz")):
            assert time.monotonic() < deadline, f"{name} was never stored"
            time.sleep(0.1)
    return os.environ["CONTENT"]


@versioned_generated_file_fixture("txt")
def made_file(request, versioned_file):
    versioned_file.write_text(_compute("made_file"))


@versioned_generated_directory_fixture
def made_dir(request, versioned_dir):
    (versioned_dir / "out.txt").write_text(_compute("made_dir"))


@versioned_cached_data_fixture
def made_data(request):
    return _compute("made_data")


def test_file(made_file):
    assert made_file.file_path.read_text() == os.environ["EXPECTED"]


def test_dir(made_dir):
    assert (made_dir.dir_path / "out.txt").read_text() == os.environ["EXPECTED"]


def test_data(made_data):
    assert made_data.data == os.environ["EXPECTED"]
"""


@pytest.mark.parametrize("kind", ["file", "dir", "data"])
def test_sessions_computing_the_same_result(pytester, tmp_path, monkeypatch, kind):
    """Two sessions compute the same result at the same time: the one that stores it last goes on
    with the stored result."""
    for name in ("TORQ_REMOTE_CACHE_READ", "TORQ_REMOTE_CACHE_WRITE", "TORQ_TEST_CACHE_REQUIRE"):
        monkeypatch.delenv(name, raising=False)
    pytester.makepyfile(test_race=_TEST_FILE)
    store = tmp_path / "store"
    started = tmp_path / "late_started"

    def args(session):
        # a local cache of its own for each session, as in a CI job
        return ["-p", "torq.testing.versioned_fixtures", "-o", f"cache_dir={tmp_path / session}",
                f"--remote-cache-write={store}", "-k", f"test_{kind}"]

    monkeypatch.setenv("CONTENT", "late")
    monkeypatch.setenv("EXPECTED", "first")
    monkeypatch.setenv("LATE_STORE", str(store))
    monkeypatch.setenv("LATE_STARTED", str(started))
    with open(tmp_path / "late.log", "w") as log:
        late = pytester.popen([sys.executable, "-m", "pytest", *args("late_cache")], stdout=log,
                              stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 60
        while not started.exists():
            assert late.poll() is None, (tmp_path / "late.log").read_text()
            assert time.monotonic() < deadline, "the late session didn't start computing"
            time.sleep(0.1)

        monkeypatch.setenv("CONTENT", "first")
        monkeypatch.delenv("LATE_STORE")
        pytester.runpytest_subprocess(*args("first_cache")).assert_outcomes(passed=1)

        assert late.wait(timeout=120) == 0, (tmp_path / "late.log").read_text()
    finally:
        if late.poll() is None:
            late.kill()
