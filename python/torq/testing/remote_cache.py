"""
A store of cached fixture results shared across test sessions (see versioned_fixtures).

A session reads entries from the stores of --remote-cache-read, searched in order, and writes the
entries it computes to the store of --remote-cache-write (which it also reads first). A store is
a local directory or an S3 prefix (s3://bucket/prefix). Each entry is one archive,
<fixture name>/<version>.tar.gz, written once and never changed: its version is the hash of what
it depends on.

Two sessions can compute the same entry at the same time, e.g. the C model jobs of two chips,
which make the same models and MLIR. A store only creates an entry it doesn't have, so the first
session to write it wins, and the other one then goes on with the stored entry instead of its own
result. A result can differ between machines (a TFLite model quantized with float calibration),
and some results are versioned by the content of another (a compile by its MLIR, see
mlir_model_file): a session that kept its own MLIR would store a compile that the sessions
fetching the stored MLIR never find.

Entries are only written for results that were computed successfully. A directory with a
.no_remote_cache file (e.g. the results of a run on a board) is not written. A directory fetched
from a store gets a .from_remote_cache file, so that the times measured when it was computed, on
another machine, are not reported again (see measured_elsewhere): unless another job of the same
CI run computed it, e.g. the compile job of a test whose simulate job reports the compile time.
A transient error of a store (a connection, a timeout or a server error, after the client's
retries) fails that one request, with a warning: the entry is then missing, which only fails the
test that needs it in the simulate step (--torq-step). After _MAX_TRANSIENT_FAILURES in a row, or
on any other error, the store is disabled for the rest of the process, with a warning: the tests
then compute what they need.
"""

import io
import logging
import os
import shutil
import tarfile
import tempfile
import time
import warnings
from pathlib import Path

logger = logging.getLogger("versioned_fixtures")

# files of a directory entry that are never stored: the compiler's IR dumps, which are large and
# not needed to reuse a compile, and the markers of the local cache
_EXCLUDED_DIR_ENTRIES = {"phases", "ir", "valid"}

NO_REMOTE_CACHE_MARKER = ".no_remote_cache"
FROM_REMOTE_CACHE_MARKER = ".from_remote_cache"

# in the archive of a directory computed in a CI run: the id of the run (GITHUB_RUN_ID)
COMPUTED_IN_RUN_FILE = ".computed_in_run"

# the requests that fail in a row with a transient error before the store is disabled: the
# network or the store is then down, and each request would wait through the retries again
_MAX_TRANSIENT_FAILURES = 5

# the attempts of an S3 request, with exponential backoff (about 30 s in all): botocore's default
# of 5 in "legacy" mode let an SSL error through on an overloaded runner
_S3_ATTEMPTS = 6


def measured_elsewhere(dir_path):
    """True for a directory fetched from a store that was computed outside this CI run: the times
    measured when it was computed are not this session's to report."""
    dir_path = Path(dir_path)
    if not (dir_path / FROM_REMOTE_CACHE_MARKER).exists():
        return False
    run_id = os.environ.get("GITHUB_RUN_ID")
    stamp = dir_path / COMPUTED_IN_RUN_FILE
    return not (run_id and stamp.exists() and stamp.read_text() == run_id)


class EntryExists(Exception):
    """Raised by the put of a store that has the entry already."""


class LocalStore:
    def __init__(self, root):
        self.root = Path(root)
        self.name = str(root)
        self.failures_in_a_row = 0

    @staticmethod
    def is_transient(error):
        return False

    def exists(self, key):
        return (self.root / key).exists()

    def get(self, key, dest):
        path = self.root / key
        if not path.exists():
            return False
        shutil.copyfile(path, dest)
        return True

    def put(self, key, src):
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        shutil.copyfile(src, tmp)
        try:
            # unlike a rename, a link doesn't replace an existing entry
            os.link(tmp, path)
        except FileExistsError:
            raise EntryExists(key) from None
        finally:
            tmp.unlink()


class S3Store:
    def __init__(self, url):
        import boto3
        from botocore.config import Config
        bucket, _, prefix = url[len("s3://"):].partition("/")
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.name = url
        self.failures_in_a_row = 0
        self.s3 = boto3.client("s3", config=Config(retries={"mode": "standard", "max_attempts": _S3_ATTEMPTS}))

    @staticmethod
    def is_transient(error):
        """True for an error that the same request may not get again: a connection error (e.g.
        an SSL handshake cut short), a timeout, or a server error."""
        import boto3
        import botocore
        if isinstance(error, (botocore.exceptions.ConnectionError, botocore.exceptions.HTTPClientError,
                              boto3.exceptions.RetriesExceededError)):
            return True
        if isinstance(error, botocore.exceptions.ClientError):
            status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
            code = error.response.get("Error", {}).get("Code")
            return status >= 500 or code in ("SlowDown", "RequestTimeout", "InternalError")
        return False

    def _key(self, key):
        return f"{self.prefix}/{key}" if self.prefix else key

    def _missing(self, error):
        # needs s3:ListBucket: without it, S3 answers 403 for a missing key, which disables the store
        return error.response.get("Error", {}).get("Code") in ("404", "NoSuchKey")

    def exists(self, key):
        import botocore
        try:
            self.s3.head_object(Bucket=self.bucket, Key=self._key(key))
            return True
        except botocore.exceptions.ClientError as e:
            if self._missing(e):
                return False
            raise

    def get(self, key, dest):
        import botocore
        try:
            self.s3.download_file(self.bucket, self._key(key), str(dest))
            return True
        except botocore.exceptions.ClientError as e:
            if self._missing(e):
                return False
            raise

    def put(self, key, src):
        import botocore
        # a conditional write, which only creates the key. One request, so an entry is at most 5 GB:
        # the multipart upload_file doesn't take IfNoneMatch.
        for attempt in range(3):
            try:
                with open(src, "rb") as f:
                    self.s3.put_object(Bucket=self.bucket, Key=self._key(key), Body=f, IfNoneMatch="*")
                return
            except botocore.exceptions.ClientError as e:
                code = e.response.get("Error", {}).get("Code")
                if code == "PreconditionFailed":
                    raise EntryExists(key) from None
                # another write of the key is in progress: S3 asks to try again
                if code != "ConditionalRequestConflict" or attempt == 2:
                    raise
                time.sleep(1)


def _write_archive(archive, src, is_dir):
    """Writes the entry of src (a file, or the contents of a directory) to the archive."""
    with tarfile.open(archive, "w:gz", compresslevel=1) as tar:
        if is_dir:
            for item in sorted(src.iterdir()):
                if (item.name not in _EXCLUDED_DIR_ENTRIES and item.name != COMPUTED_IN_RUN_FILE
                        and not item.name.endswith(".lock")):
                    tar.add(item, arcname=item.name)
            if run_id := os.environ.get("GITHUB_RUN_ID"):
                info = tarfile.TarInfo(COMPUTED_IN_RUN_FILE)
                info.size = len(run_id.encode())
                tar.addfile(info, io.BytesIO(run_id.encode()))
        else:
            tar.add(src, arcname="file")


def _open_store(url):
    if url.startswith("s3://"):
        return S3Store(url)
    return LocalStore(url[len("file://"):] if url.startswith("file://") else url)


def _try_open_store(url):
    try:
        return _open_store(url)
    except Exception as e:  # e.g. boto3 not installed
        warnings.warn(f"remote test cache {url} disabled: {e}")
        return None


class RemoteCache:
    def __init__(self, read_urls, write_url):
        self.write_store = _try_open_store(write_url) if write_url else None
        read_stores = [_try_open_store(u) for u in read_urls if u and u != write_url]
        self.read_stores = ([self.write_store] if self.write_store else []) + [s for s in read_stores if s]

    def _disable(self, store, error):
        warnings.warn(f"remote test cache {store.name} disabled: {error}")
        self.read_stores = [s for s in self.read_stores if s is not store]
        if self.write_store is store:
            self.write_store = None

    def _failed(self, store, error):
        """A request of store failed: a transient error fails only that request, unless the store
        had _MAX_TRANSIENT_FAILURES in a row; any other error disables the store."""
        if store.is_transient(error):
            store.failures_in_a_row += 1
            if store.failures_in_a_row < _MAX_TRANSIENT_FAILURES:
                warnings.warn(f"remote test cache {store.name}: request failed, the store stays on: {error}")
                return
        self._disable(store, error)

    @staticmethod
    def _get(store, key, dest, is_dir):
        """Puts the entry of store in dest (a file, or the contents of a directory); False if the
        store doesn't have it."""
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            archive = Path(tmp) / "entry.tar.gz"
            if not store.get(key, archive):
                return False
            # created first: the archive of an empty directory has no members
            extracted = Path(tmp) / "entry"
            extracted.mkdir()
            with tarfile.open(archive) as tar:
                tar.extractall(extracted, filter="data")
            if is_dir:
                # what a compute that failed left there (e.g. debug/ of a compile that timed out)
                # would stop the entries from being moved in
                for item in dest.iterdir():
                    if item.is_dir() and not item.is_symlink():
                        shutil.rmtree(item)
                    else:
                        item.unlink()
                for item in extracted.iterdir():
                    os.replace(item, dest / item.name)
                (dest / FROM_REMOTE_CACHE_MARKER).touch()
            else:
                os.replace(extracted / "file", dest)
        return True

    def fetch(self, fixture_name, version, dest, is_dir):
        """Puts the entry in dest (a file, or the contents of a directory); False if no store has it."""
        key = f"{fixture_name}/{version}.tar.gz"
        for store in list(self.read_stores):
            try:
                found = self._get(store, key, dest, is_dir)
            except Exception as e:
                self._failed(store, e)
                continue
            store.failures_in_a_row = 0
            if found:
                logger.debug(f"[remote cache hit] {key} from {store.name}")
                return True
        return False

    def store(self, fixture_name, version, src, is_dir, use_stored=True):
        """
        Writes the entry in src to the write store, unless it is there already. If another session
        wrote it first, and use_stored is set, replaces src with the stored entry and returns True,
        so that this session goes on with the same result as the others.
        """
        store = self.write_store
        if store is None or (is_dir and (src / NO_REMOTE_CACHE_MARKER).exists()):
            return False
        key = f"{fixture_name}/{version}.tar.gz"
        try:
            used_stored = self._store(store, key, src, is_dir, use_stored)
        except Exception as e:
            self._failed(store, e)
            return False
        store.failures_in_a_row = 0
        return used_stored

    def _store(self, store, key, src, is_dir, use_stored):
        """store() in a store that is on: raises the store's errors."""
        if not store.exists(key):
            try:
                with tempfile.TemporaryDirectory(dir=src.parent) as tmp:
                    archive = Path(tmp) / "entry.tar.gz"
                    _write_archive(archive, src, is_dir)
                    store.put(key, archive)
                logger.debug(f"[remote cache store] {key} to {store.name}")
                return False
            except EntryExists:
                pass  # written by another session since the check
        # the stored entry, unless it expired since the check: this session then keeps its own
        if use_stored and self._get(store, key, src, is_dir):
            logger.debug(f"[remote cache] {key}: computed by another session first, its entry is used")
            return True
        return False
