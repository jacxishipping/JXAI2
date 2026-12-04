"""Produce reviewable Rust source API snapshots using pinned Rustdoc tooling."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from track_performance import source_sha

ROOT = Path(__file__).resolve().parents[1]
TOOLCHAIN = "nightly-2025-03-01"
RENDERER = "0.44.2"
TARGETS = ("x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu")
IDENTITY_FIELDS = ("sha256", "file_len", "architecture", "tokenizer_profile",
                   "matrix_formats", "activation_dtype", "normalization_dtype",
                   "dimensions", "bos_token", "eos_token", "attention_policy",
                   "policy_authority")


def checkpoint_identities(catalogue):
    names = [checkpoint["id"] for checkpoint in catalogue["checkpoints"]]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate checkpoint ID")
    result = {}
    for checkpoint in catalogue["checkpoints"]:
        name = checkpoint["id"]
        result[name] = {key: checkpoint[key] for key in IDENTITY_FIELDS}
    return result


def compare_identities(old, new):
    changed = sorted(key for key, value in old.items() if new.get(key) != value)
    if not old or changed:
        raise ValueError(f"Immutable checkpoint identity changed/removed: {changed}")


def run(command, env, log=None):
    result = subprocess.run(command, cwd=ROOT, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if log is not None:
        log.write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f"{command!r} failed:\n{result.stderr[-6000:]}")
    return result.stdout


def compare(expected, actual):
    """Fail on additions/removals as well as changed signatures."""
    def files(root):
        return {str(path.relative_to(root)): path.read_bytes()
                for path in root.rglob("*.txt")}
    old, new = files(expected), files(actual)
    changed = sorted(key for key in old.keys() | new.keys()
                     if old.get(key) != new.get(key))
    if not old or changed:
        raise ValueError(f"Public API review required: {changed or ['empty baseline']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    source_before = source_sha(ROOT)
    env = dict(os.environ, RUSTUP_TOOLCHAIN=TOOLCHAIN,
               CARGO_INCREMENTAL="0", CARGO_PROFILE_DEV_DEBUG="0")
    for name in ("RUSTFLAGS", "RUSTDOCFLAGS", "CARGO_ENCODED_RUSTFLAGS",
                 "CARGO_ENCODED_RUSTDOCFLAGS"):
        if env.get(name):
            raise ValueError(f"Unset {name} before producing the API baseline")
    renderer = str(args.renderer.resolve())
    version = run([renderer, "public-api", "--version"], env).strip()
    if version != f"cargo-public-api {RENDERER}":
        raise ValueError(f"Wrong renderer: {version}")
    compiler = run(["rustc", "--version", "--verbose"], env)
    metadata = json.loads(run(["cargo", "metadata", "--no-deps", "--locked",
                               "--format-version", "1"], env))
    packages = sorted((p for p in metadata["packages"]
                       if p["id"] in metadata["workspace_members"]),
                      key=lambda p: p["name"])
    out = args.output_directory.resolve()
    out.mkdir(parents=True, exist_ok=False)
    build = Path(env.get("CARGO_TARGET_DIR", ROOT / "target/api-snapshot-build")).resolve()
    env["CARGO_TARGET_DIR"] = str(build)
    records = []
    for target in TARGETS:
        (out / target).mkdir()
        for package in packages:
            libraries = [t for t in package["targets"] if "lib" in t["kind"]]
            if len(libraries) != 1:
                raise ValueError(f"Expected one public library: {package['name']}")
            name = package["name"]
            command = ["cargo", "rustdoc", "--locked", "--lib", "--package", name,
                       "--target", target, "--", "-Z", "unstable-options",
                       "--output-format", "json"]
            run(command, env, out / target / f"{name}.build.log")
            raw = build / target / "doc" / f"{libraries[0]['name']}.json"
            text = run([renderer, "public-api", "--rustdoc-json", str(raw),
                        "--omit", "blanket-impls", "--color", "never"], env)
            if not text.startswith("pub mod "):
                raise ValueError(f"Missing public crate root: {name}")
            snapshot = out / target / f"{name}.txt"
            snapshot.write_text(text)
            records.append({"package": name, "version": package["version"],
                            "target": target, "command": command,
                            "rustdoc_json_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
                            "snapshot_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest()})
            print(f"{target}: {name}", flush=True)
    identities = checkpoint_identities(json.loads((ROOT / "docs/compatibility.json").read_text()))
    (out / "checkpoint-identities.json").write_text(json.dumps(identities, indent=2, sort_keys=True) + "\n")
    if source_sha(ROOT) != source_before:
        raise ValueError("Rust sources changed during API generation")
    report = {"schema_version": 1, "toolchain": TOOLCHAIN, "compiler": compiler,
              "renderer": version, "omitted": ["blanket-impls"],
              "rust_source_sha256": source_before,
              "records": records,
              "scope": "Default-feature public Rust source API; auto traits and derived impls retained. Semantic contracts require separate review."}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.check:
        compare(args.check, out)
        compare_identities(json.loads((args.check / "checkpoint-identities.json").read_text()),
                           identities)


if __name__ == "__main__":
    main()
