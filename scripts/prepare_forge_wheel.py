"""Give a cached Forge wheel an optional new version and its standard filename."""

import argparse
from email.parser import BytesParser
from pathlib import Path
import re
import zipfile
from collections.abc import Iterable

from packaging.utils import canonicalize_name
from packaging.version import Version
from wheel.wheelfile import WheelFile


def _wheel_dependency_versions(dependency_wheels: Iterable[Path]) -> dict[str, str]:
    versions = {}
    for wheel in dependency_wheels:
        with zipfile.ZipFile(wheel) as archive:
            metadata_paths = [
                name for name in archive.namelist()
                if name.endswith(".dist-info/METADATA")
            ]
            if len(metadata_paths) != 1:
                raise ValueError(f"Expected one wheel METADATA file in {wheel}")
            metadata = BytesParser().parsebytes(archive.read(metadata_paths[0]))
            name = metadata["Name"]
            wheel_version = metadata["Version"]
            if name and wheel_version:
                name = canonicalize_name(name)
                normalized_version = Version(wheel_version)
                previous = versions.get(name)
                if previous is not None and Version(previous) != normalized_version:
                    raise ValueError(
                        f"Conflicting versions for dependency {name}: "
                        f"{previous} and {normalized_version}"
                    )
                versions[name] = str(normalized_version)
    return versions


def prepare_wheel(
    source: Path,
    destination: Path,
    version: str | None = None,
    dependency_wheels: Iterable[Path] = (),
) -> Path:
    with zipfile.ZipFile(source) as archive:
        metadata_paths = [
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        ]
        if len(metadata_paths) != 1:
            raise ValueError(f"Expected one wheel METADATA file in {source}")
        metadata_path = metadata_paths[0]
        metadata_bytes = archive.read(metadata_path)
        metadata = BytesParser().parsebytes(metadata_bytes)
        name = metadata["Name"]
        version = str(Version(version or metadata["Version"]))
        if not name:
            raise ValueError(f"Missing distribution name in {source}")
        distribution = canonicalize_name(name).replace("-", "_")
        old_prefix = metadata_path.removesuffix(".dist-info/METADATA")
        new_prefix = f"{distribution}-{version}"
        wheel_metadata = BytesParser().parsebytes(
            archive.read(f"{old_prefix}.dist-info/WHEEL")
        )
        tags = wheel_metadata.get_all("Tag", [])
        if not tags:
            raise ValueError(f"Missing wheel tags in {source}")
        tag_parts = [tag.split("-") for tag in tags]
        if any(len(parts) != 3 for parts in tag_parts):
            raise ValueError(f"Invalid wheel tags in {source}")
        tag = "-".join(
            ".".join(sorted({parts[index] for parts in tag_parts}))
            for index in range(3)
        )
        build = wheel_metadata.get("Build")
        build_tag = f"-{build}" if build else ""
        destination.mkdir(parents=True, exist_ok=True)
        output = destination / f"{new_prefix}{build_tag}-{tag}.whl"
        metadata_bytes, count = re.subn(
            rb"^Version: [^\r\n]+",
            f"Version: {version}".encode(),
            metadata_bytes,
            flags=re.MULTILINE,
        )
        if count != 1:
            raise ValueError(f"Expected one Version field in {source}")
        dependency_versions = _wheel_dependency_versions(dependency_wheels)
        metadata_bytes, count = re.subn(
            rb"^Requires-Dist:\s+([A-Za-z0-9_.-]+)((?:\[[^\]]+\])?)"
            rb"\s*==([^\s;,]+)(.*)$",
            lambda match: _replace_torq_dependency_pin(
                match, version, dependency_versions
            ),
            metadata_bytes,
            flags=re.MULTILINE,
        )
        with WheelFile(output, "w") as wheel:
            for info in archive.infolist():
                if info.filename == f"{old_prefix}.dist-info/RECORD":
                    continue
                data = (
                    metadata_bytes
                    if info.filename == metadata_path
                    else archive.read(info.filename)
                )
                for suffix in (".dist-info/", ".data/"):
                    prefix = old_prefix + suffix
                    if info.filename.startswith(prefix):
                        info.filename = new_prefix + suffix + info.filename[len(prefix):]
                        break
                wheel.writestr(info, data)
    return output


def _replace_torq_dependency_pin(
    match: re.Match[bytes],
    version: str,
    dependency_versions: dict[str, str],
) -> bytes:
    name = canonicalize_name(match.group(1).decode())
    if not name.startswith("torq-"):
        return match.group(0)
    old_version = match.group(3).decode()
    expected_old_version = dependency_versions.get(name)
    if expected_old_version is None:
        raise ValueError(
            f"Cannot verify pinned dependency {name}=={old_version}: "
            "the dependency wheel is missing"
        )
    if Version(old_version) != Version(expected_old_version):
        raise ValueError(
            f"Expected {name} pin to use {expected_old_version}, "
            f"but found {name}=={old_version}"
        )
    prefix = b"Requires-Dist: " + match.group(1) + match.group(2)
    return prefix + b"==" + version.encode() + match.group(4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("version", nargs="?")
    parser.add_argument(
        "--dependency-wheel",
        action="append",
        type=Path,
        default=[],
        help="Source dependency wheel used to verify torq-* Requires-Dist pins",
    )
    args = parser.parse_args()
    print(
        prepare_wheel(
            args.source,
            args.destination,
            args.version,
            args.dependency_wheel,
        )
    )
