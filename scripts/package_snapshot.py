#!/usr/bin/env python3
"""Create a deterministic, verified source snapshot of an exact Git commit.

This tool does not approve a license, tag a stable release, publish an artifact,
bundle model files from target directories, or claim binary reproducibility.
"""
import argparse
import gzip
import hashlib
import io
import json
import os
import pathlib
import re
import subprocess
import tarfile
import tomllib


def git(root, *arguments):
    environment = os.environ.copy()
    environment.update(GIT_OPTIONAL_LOCKS="0", GIT_ATTR_NOSYSTEM="1")
    return subprocess.check_output(
        ["git", "-c", "tar.umask=0022", "-c", "core.attributesFile=/dev/null", *arguments],
        cwd=root, env=environment)


def verify_archive(data, prefix, entries):
    """Verify exact tracked membership, file kinds and Git object identities."""
    observed = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        for member in archive.getmembers():
            if member.isdir():
                continue
            if not member.name.startswith(prefix):
                raise ValueError("archive member outside expected prefix")
            name = member.name[len(prefix):]
            path = pathlib.PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or name in observed:
                raise ValueError("unsafe or duplicate source path")
            if name not in entries:
                raise ValueError("unexpected archive member")
            mode, expected = entries[name]
            if mode in ("100644", "100755") and member.isfile():
                payload = archive.extractfile(member).read()
                if bool(member.mode & 0o111) != (mode == "100755"):
                    raise ValueError("executable mode changed")
            elif mode == "120000" and member.issym():
                payload = member.linkname.encode()
            else:
                raise ValueError("unsupported or changed Git object kind")
            # Git SHA-1 repository objects hash a type/length prefix and content.
            digest = hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()
            if digest != expected:
                raise ValueError("archive content differs from tracked Git blob: " + name)
            observed[name] = payload
    if observed.keys() != entries.keys():
        raise ValueError("archive omits tracked files (including export-ignore/submodule changes)")
    return observed


def source_sha(files):
    selected = [name for name in files if
                (name.startswith("crates/") and pathlib.PurePosixPath(name).suffix in (".rs", ".toml"))
                or name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml", ".cargo/config.toml", ".cargo/config")]
    digest = hashlib.sha256()
    # Match Rust Path / Python Path component ordering used by build.rs and the
    # qualification helpers (not raw string order at file/directory prefixes).
    for name in sorted(selected, key=pathlib.PurePosixPath):
        for value in (name.encode(), files[name]):
            digest.update(len(value).to_bytes(8, "little"))
            digest.update(value)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", help="Full 40-character commit SHA; default HEAD")
    parser.add_argument("--output-directory", type=pathlib.Path, required=True)
    args = parser.parse_args()
    root = pathlib.Path(__file__).resolve().parents[1]
    revision = args.revision or git(root, "rev-parse", "HEAD").decode().strip()
    if not re.fullmatch("[0-9a-f]{40}", revision):
        parser.error("an exact lowercase 40-character commit SHA is required")
    if git(root, "cat-file", "-t", revision).strip() != b"commit":
        parser.error("revision must name a commit, not a tag/tree/blob")
    entries = {}
    for record in git(root, "ls-tree", "-rz", "--full-tree", revision).split(b"\0"):
        if not record:
            continue
        metadata, name = record.split(b"\t", 1)
        mode, kind, digest = metadata.decode().split()
        if kind != "blob":
            raise ValueError("submodule archives require separate explicit packaging")
        entries[name.decode()] = (mode, digest)
    prefix = "JXAI2-" + revision + "/"
    tar = git(root, "archive", "--format=tar", "--prefix=" + prefix, revision)
    files = verify_archive(tar, prefix, entries)
    cargo = tomllib.loads(files["Cargo.toml"].decode())
    toolchain = tomllib.loads(files["rust-toolchain.toml"].decode())
    data = gzip.compress(tar, mtime=0)
    name = "JXAI2-" + revision + "-source.tar.gz"
    manifest = dict(schema_version=1, artifact_kind="source snapshot; not stable release approval",
                    commit=revision, commit_unix_timestamp=int(git(root, "show", "-s", "--format=%ct", revision)),
                    workspace_version=cargo["workspace"]["package"]["version"],
                    publishing_enabled=cargo["workspace"]["package"].get("publish", True),
                    repository_license=cargo["workspace"]["package"].get("license"),
                    rust_toolchain=toolchain, rust_source_sha256=source_sha(files),
                    git_version=git(root, "--version").decode().strip(),
                    packager_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
                    archive=name, archive_bytes=len(data), archive_sha256=hashlib.sha256(data).hexdigest(),
                    tar_sha256=hashlib.sha256(tar).hexdigest(), tracked_files=len(files),
                    verification="Exact tracked membership, Git blob identities, regular/symlink kinds and executable bits verified without extracting files.",
                    scope=__doc__.strip())
    # Never replace a previous archive/evidence directory.
    args.output_directory.mkdir(parents=True, exist_ok=False)
    (args.output_directory / name).write_bytes(data)
    (args.output_directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (args.output_directory / "SHA256SUMS").write_text(manifest["archive_sha256"] + "  " + name + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
