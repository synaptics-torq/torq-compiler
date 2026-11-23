#!/usr/bin/env python3

import argparse
import subprocess
import sys
import time
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
import json
import os
import re
import zipfile
import stat
from pathlib import Path
from shutil import copyfileobj
from fnmatch import fnmatch


DEFAULT_REPO = "synaptics-torq/torq-compiler"
REPO_PATTERN = re.compile(r"[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+")


def default_repo(directory):
    try:
        repo = find_repo(directory=directory)
    except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError):
        return DEFAULT_REPO
    return repo if REPO_PATTERN.fullmatch(repo) else DEFAULT_REPO


def archive_from_bundle(source, staging, pattern):
    """Unwrap a single matching tar archive from a workflow artifact ZIP."""
    if source.suffix.lower() != ".zip":
        return source
    with zipfile.ZipFile(source) as bundle:
        matches = [
            member for member in bundle.infolist()
            if not member.is_dir() and fnmatch(Path(member.filename).name, pattern)
        ]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one {pattern} in {source}, found {len(matches)}")
        archive = staging / Path(matches[0].filename).name
        with bundle.open(matches[0]) as stream, archive.open("wb") as target:
            copyfileobj(stream, target)
        return archive


def find_repo(*, directory=None):
    """
    Find the GitHub owner/name for a directory, or use the legacy CLI defaults.
    """

    if directory is None and os.environ.get("GITHUB_REPOSITORY", "") != "":
        print("Using repository from environment variable GITHUB_REPOSITORY")
        return os.environ.get("GITHUB_REPOSITORY")

    scope = ["--local"] if directory is not None else []
    remote_url = subprocess.check_output(
        ["git", "config", *scope, "--get", "remote.origin.url"],
        cwd=directory,
        stderr=subprocess.DEVNULL if directory is not None else None,
        text=True,
    ).strip()

    if remote_url.startswith("git@"):
        host, sep, path = remote_url.partition(":")
        if host != "git@github.com" or not sep:
            raise RuntimeError(f"Unsupported git remote (expected GitHub): {remote_url}")
    elif "://" in remote_url:

        parsed = urlparse(remote_url)
        if parsed.hostname != "github.com":
            raise RuntimeError(f"Unsupported git remote host: {parsed.hostname}")
        path = parsed.path.lstrip("/")
    else:
        raise RuntimeError(f"Unrecognized git remote format: {remote_url}")

    path = path.rstrip("/")
    if path.endswith(".git"):
        path = path[:-4]

    parts = path.split("/")
    if len(parts) != 2 or not all(parts):
        raise RuntimeError(f"Could not parse GitHub owner/repo from remote: {remote_url}")

    return f"{parts[0]}/{parts[1]}"


def _http_get(url, headers=None):
    """
    Perform an HTTP GET and return status code and response body bytes.
    """
    request = Request(url, headers=headers or {}, method="GET")
    try:
        with urlopen(request) as response:
            return response.status, response.read()
    except HTTPError as e:
        return e.code, e.read()
    except URLError as e:
        raise RuntimeError(f"Failed to reach {url}: {e.reason}")


def _github_get(url, token=None, accept=None):
    """
    Perform a GitHub API GET and return status code and response body bytes.
    """
    headers = {"User-Agent": "download_tflite_binaries.py"}
    if token:
        headers["Authorization"] = f"token {token}"
    if accept:
        headers["Accept"] = accept
    return _http_get(url, headers=headers)


def _authenticated_token():
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        return token
    try:
        token = subprocess.check_output(
            ["gh", "auth", "token", "--hostname", "github.com"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("Set GITHUB_TOKEN or authenticate with `gh auth login`") from exc
    if not token:
        raise RuntimeError("Set GITHUB_TOKEN or authenticate with `gh auth login`")
    return token


def get_token(repo):
    """Use anonymous release access when available, otherwise discover a token."""
    status_code, _ = _github_get(f"https://api.github.com/repos/{repo}/releases")
    return None if status_code == 200 else _authenticated_token()


def get_artifact_url(repo, token, release_version, artifact_name, glob=False):
    """
    Get the download URL for the artifact for the given release version and artifact name.
    """

    status_code, body = _github_get(
        f"https://api.github.com/repos/{repo}/releases/tags/{release_version}",
        token=token,
    )
    if status_code != 200:
        raise RuntimeError(
            f"Failed to get release information for {release_version} from {repo}: "
            f"{status_code} {body.decode('utf-8', errors='replace')}"
        )

    release_info = json.loads(body.decode("utf-8"))

    for asset in release_info.get("assets", []):

        if glob:            
            match = fnmatch(asset["name"], artifact_name)
        else:
            match = asset["name"] == artifact_name

        if match:
            if token:
                # return the API url for the asset, which requires authentication, instead of the browser download URL, 
                # which does not work with token authentication
                return asset["name"], f"https://api.github.com/repos/{repo}/releases/assets/{asset['id']}"
            else:
                # return the browser download URL if no token is needed, since it is simpler and does not require authentication
                return asset["name"], asset["browser_download_url"]

    raise RuntimeError(f"Could not find artifact {artifact_name} in release {release_version} of {repo}")


def extract_artifact(url, token, output_dir):
    """
    Download the artifact from the given URL and extract it to the output directory.
    """

    status_code, body = _github_get(url, token=token, accept="application/octet-stream")
    if status_code != 200:
        raise RuntimeError(
            f"Failed to download artifact from {url}: "
            f"{status_code} {body.decode('utf-8', errors='replace')}"
        )

    os.makedirs(output_dir, exist_ok=True)

    # save the zip file to the output directory
    artifact_path = os.path.join(output_dir, "artifact.zip")
    with open(artifact_path, "wb") as f:
        f.write(body)    

    with zipfile.ZipFile(artifact_path, "r") as zip_ref:
        for member in zip_ref.infolist():
            extracted_path = zip_ref.extract(member, path=output_dir)

            # preserve UNIX mode bits (including executable permissions) when present.
            mode = member.external_attr >> 16
            if mode and not stat.S_ISLNK(mode):
                os.chmod(extracted_path, mode)

    os.remove(artifact_path)


def _copy_with_progress(response, output, artifact_name):
    length = response.headers.get("Content-Length", "")
    total = int(length) if length.isascii() and length.isdecimal() else 0
    downloaded = 0

    def show_progress():
        mib = 1024 * 1024
        progress = f"{downloaded / mib:.1f} MiB"
        if total:
            percentage = min(100, downloaded * 100 // total)
            progress += f" / {total / mib:.1f} MiB ({percentage:3d}%)"
        print(f"\rDownloading {artifact_name}: {progress}", end="", file=sys.stderr, flush=True)

    show_progress()
    next_update = time.monotonic() + 0.2
    try:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
            downloaded += len(chunk)
            now = time.monotonic()
            if now >= next_update:
                show_progress()
                next_update = now + 0.2
        show_progress()
    finally:
        print(file=sys.stderr, flush=True)


def save_artifact(url, token, output_dir, artifact_name, *, accept="application/octet-stream"):
    """
    Download the artifact from the given URL to the output directory.
    """

    headers = {"User-Agent": "torq-artifact-downloader", "Accept": accept}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / artifact_name
    request = Request(url, headers=headers)
    if token:
        # GitHub redirects artifact downloads to a signed URL on another host.
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        with urlopen(request) as response, path.open("wb") as output:
            if sys.stderr.isatty():
                _copy_with_progress(response, output, artifact_name)
            else:
                copyfileobj(response, output)
    except URLError as exc:
        raise RuntimeError(f"Failed to download artifact from {url}: {exc}") from exc
    return path


def download_run_artifact(repo, run_id, artifact_name, output_dir):
    """Download a named workflow-run artifact ZIP to output_dir."""
    token = _authenticated_token()

    actions_url = f"https://api.github.com/repos/{repo}/actions"
    query = urlencode({"name": artifact_name})
    status, body = _github_get(
        f"{actions_url}/runs/{run_id}/artifacts?{query}",
        token=token,
        accept="application/vnd.github+json",
    )
    if status != 200:
        raise RuntimeError(
            f"Failed to list artifacts for {repo} run {run_id} (HTTP {status}): "
            f"{body.decode('utf-8', errors='replace')}"
        )

    artifacts = [asset for asset in json.loads(body)["artifacts"] if asset["name"] == artifact_name]
    if len(artifacts) != 1:
        raise RuntimeError(f"Expected one '{artifact_name}' artifact in {repo} run {run_id}, found {len(artifacts)}")
    if artifacts[0]["expired"]:
        raise RuntimeError(f"Artifact '{artifact_name}' in {repo} run {run_id} has expired")

    artifact_id = artifacts[0]["id"]
    return save_artifact(
        f"{actions_url}/artifacts/{artifact_id}/zip",
        token, output_dir, f"{artifact_name}.zip",
        accept="application/vnd.github+json",
    )


def main():

    argparser = argparse.ArgumentParser(description="Download the latest artifact built by GitHub Actions.")

    argparser.add_argument("--repo", type=str, default=None, help="The name of the repository to download the artifact from. If not specified, it will be inferred from the location of this script.")
    argparser.add_argument("--release-version", type=str, default="snapshot", help="The name of the release to download the artifact from. Defaults to 'snapshot' which is a special release that is updated on each commit to main. Can also specify a specific release tag (e.g. 'v2.20.0').")
    argparser.add_argument("artifact_name", type=str, help="The name of the artifact to download.")
    argparser.add_argument("--glob", action="store_true", help="Whether to treat the artifact name as a glob pattern. If set, the first matching artifact will be downloaded.")
    argparser.add_argument("--extract", action="store_true", help="Whether to extract the artifact if it is a zip file. If not set, the artifact will be saved as-is to the output directory.")
    argparser.add_argument("--output-dir", type=str, required=True, help="Directory to download and extract the artifact to.")

    args = argparser.parse_args()
    
    # find the name of the repo that stores this script
    if args.repo is None:
        remote_repo = find_repo()
    else:
        remote_repo = args.repo

    print(f"Downloading artifact from repository {remote_repo}")

    # get a GitHub token with permissions to read releases from the repo if this is not a public repo
    token = get_token(remote_repo)

    if not token:
        print("Repository is public, no token needed")
    else:
        print("Private repository, using GitHub token for authentication")
    
    # get the relase aritfact url
    artifact_name, artifact_url = get_artifact_url(remote_repo, token, args.release_version, args.artifact_name, glob=args.glob)

    print("Downloading artifact from URL: ", artifact_url)

    if args.extract:
        # download the artifact and extract it 
        extract_artifact(artifact_url, token, args.output_dir)
    else:
        # download the artifact and save it as-is
        save_artifact(artifact_url, token, args.output_dir, artifact_name)


if __name__ == "__main__":
    main()