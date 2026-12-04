#!/usr/bin/env python3
"""Run static GNU workspace tests in a hardware-accelerated no-AVX Linux guest.

KVM is mandatory: no TCG/software fallback and no performance claim. Native
instructions run under a Westmere CPU profile; a child must actually SIGILL on
AVX. This is a qualified virtual CPU/OS configuration, not a bare-metal CPU test.
"""
import argparse
import gzip
import hashlib
import io
import json
import os
import pathlib
import re
import shlex
import shutil
import socket
import stat
import subprocess
import tarfile
import tempfile
import time

from qualify_quantized_llama import source_sha256

TARGET = "x86_64-unknown-linux-gnu"
FLAGS = "-Ctarget-feature=+crt-static"


def sha(path):
    with pathlib.Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def cpio_entry(output, name, mode, size, inode, payload=None, device=(0, 0)):
    """Write one Linux newc entry, including special files without host mknod."""
    name = name.encode() + b"\0"
    fields = [inode, mode, 0, 0, 1, 0, size, 0, 0, *device, len(name), 0]
    output.write(b"070701" + b"".join(f"{value:08x}".encode() for value in fields))
    output.write(name)
    output.write(b"\0" * (-(110 + len(name)) % 4))
    if payload is not None:
        shutil.copyfileobj(payload, output)
    output.write(b"\0" * (-size % 4))


def initramfs(directory, destination):
    with destination.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as output:
        inode = 1
        for path in sorted(directory.rglob("*")):
            name = path.relative_to(directory).as_posix()
            mode = path.lstat().st_mode
            if path.is_symlink():
                data = os.readlink(path).encode()
                cpio_entry(output, name, mode, len(data), inode, io.BytesIO(data))
            elif path.is_dir():
                cpio_entry(output, name, mode, 0, inode)
            elif path.is_file():
                with path.open("rb") as data:
                    cpio_entry(output, name, mode, path.stat().st_size, inode, data)
            else:
                raise ValueError("unexpected staged file kind")
            inode += 1
        cpio_entry(output, "dev/console", stat.S_IFCHR | 0o600, 0, inode, device=(5, 1))
        cpio_entry(output, "dev/null", stat.S_IFCHR | 0o666, 0, inode + 1, device=(1, 3))
        cpio_entry(output, "TRAILER!!!", 0, 0, inode + 2)


def marker_json(log, name):
    begin, end = "JXAI2_" + name + "_BEGIN", "JXAI2_" + name + "_END"
    require(log.count(begin) == log.count(end) == 1, "missing/duplicate " + name + " observation")
    return json.loads(log.split(begin, 1)[1].split(end, 1)[0].strip())


def validate_guest(log, expected_tests):
    require("JXAI2_BASELINE_ALL_PASSED" in log and "JXAI2_BASELINE_FAILURE" not in log,
            "guest did not complete every requested command")
    require(log.count("JXAI2_TEST_PASSED ") == expected_tests, "missing test executables")
    probe = marker_json(log, "ISA")
    require(probe == dict(avx=False, fma=False, avx2=False, avx512f=False, avx_child_sigill=True),
            "guest does not enforce the baseline ISA")
    hardware = marker_json(log, "HARDWARE")
    require(hardware["architecture"] == "x86_64" and hardware["os"] == "linux", "wrong guest platform")
    features = {f["name"]: f for f in hardware["features"]}
    for feature in ("avx", "avx2", "avx512f", "fma"):
        require(feature in features and features[feature]["process_usable"] is False,
                "advanced instruction remains usable: " + feature)
    kernels = marker_json(log, "KERNELS")
    require(kernels["execution"]["selected"]["id"] == "scalar.f32.dot"
            and kernels["scalar_value"] == 14., "automatic dispatch did not execute the scalar result")
    require(all(not c["eligible"] for c in kernels["execution"]["candidates"]
                if c["id"].startswith("avx2.")), "AVX2 candidate was eligible")
    results = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored", log)
    require(len(results) == expected_tests and "test result: FAILED" not in log, "test summaries incomplete")
    passed, failed, ignored = [sum(int(r[i]) for r in results) for i in range(3)]
    require(passed >= 300 and failed == 0 and ignored <= 9, "unexpected test coverage/failure/ignore counts")
    return dict(passed=passed, failed=failed, ignored=ignored, isa_probe=probe,
                hardware=hardware, kernel_inspection=kernels)


def prepare(args, root):
    clean = lambda: not subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip()
    require(clean(), "prepare from a clean committed source snapshot")
    fingerprint = source_sha256()
    inputs = {name: sha(root / name) for name in ("scripts/qualify_baseline_kvm.py", "scripts/baseline_isa_probe.c")}
    work = args.work_directory.resolve()
    work.mkdir(parents=True, exist_ok=False)
    stage = work / "initrd"
    for name in ("bin", "dev", "proc", "sys", "tmp", "models"):
        (stage / name).mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.busybox, stage / "bin/busybox")
    for name in ("sh", "mount", "mkdir", "chmod", "sync", "poweroff"):
        (stage / "bin" / name).symlink_to("busybox")
    archive = subprocess.check_output(["git", "archive", "--format=tar", "HEAD"], cwd=root)
    source = stage / root.relative_to("/")
    source.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(source, filter="data")
    catalogue = json.loads((root / "docs/compatibility.json").read_text())
    entry = next(e for e in catalogue["checkpoints"] if e["id"] == "stories260k-f32")
    require(sha(args.model) == entry["sha256"] and args.model.stat().st_size == entry["file_len"],
            "exact FP32 model identity required")
    shutil.copy2(args.model, stage / "models/stories260K.gguf")
    environment = os.environ.copy()
    environment.update(RUSTFLAGS=FLAGS, CARGO_PROFILE_DEV_DEBUG="0", CARGO_TARGET_DIR=str(work / "build"))
    commands = [
        ["cargo", "test", "--workspace", "--no-run", "--message-format=json", "--target", TARGET, "--locked"],
        ["cargo", "build", "--message-format=json", "--target", TARGET, "--locked", "-p", "rci-hardware", "--example", "inspect-hardware"],
        ["cargo", "build", "--message-format=json", "--target", TARGET, "--locked", "-p", "rci-kernels", "--example", "inspect-kernels"],
    ]
    executables = {}
    for index, command in enumerate(commands):
        stdout, stderr = args.output_directory / f"build-{index}.jsonl", args.output_directory / f"build-{index}.log"
        with stdout.open("w") as output, stderr.open("w") as errors:
            subprocess.run(command, cwd=root, env=environment, stdout=output, stderr=errors, check=True)
        for line in stdout.read_text().splitlines():
            record = json.loads(line)
            if record.get("reason") == "compiler-artifact" and record.get("executable"):
                name, kinds = record["target"]["name"], record["target"]["kind"]
                if not (record["profile"]["test"] or (name == "rci-bench" and "bin" in kinds)
                        or (name in ("inspect-hardware", "inspect-kernels") and "example" in kinds)):
                    continue
                path = pathlib.Path(record["executable"])
                executables[str(path)] = dict(name=record["target"]["name"], test=record["profile"]["test"],
                                              sha256=sha(path), kinds=record["target"]["kind"])
    tests, trained, inspectors = [], None, {}
    for filename, metadata in sorted(executables.items()):
        path = pathlib.Path(filename)
        headers = subprocess.check_output(["readelf", "-l", str(path)], text=True)
        require("INTERP" not in headers, "guest executable has a dynamic interpreter: " + filename)
        target = stage / path.relative_to("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        require(sha(target) == metadata["sha256"], "executable changed while staging")
        if metadata["test"]:
            tests.append(filename)
            if metadata["name"] == "llama_checkpoint":
                trained = filename
        elif metadata["name"] in ("inspect-hardware", "inspect-kernels"):
            inspectors[metadata["name"]] = filename
    require(len(tests) >= 40 and trained is not None and len(inspectors) == 2, "incomplete compiled test matrix")
    probe = stage / "bin/isa-probe"
    subprocess.run(["cc", "-static", "-O2", "-march=x86-64", "-mno-avx", str(root / "scripts/baseline_isa_probe.c"), "-o", str(probe)], check=True)
    init = ["#!/bin/sh", "export PATH=/bin", "export HOME=/tmp TMPDIR=/tmp PROPTEST_DISABLE_FAILURE_PERSISTENCE=1",
            "ulimit -c 0", 'fail() { echo "JXAI2_BASELINE_FAILURE $*"; sync; poweroff -f; exit 1; }',
            "mount -t proc proc /proc || fail proc", "mount -t sysfs sysfs /sys || fail sysfs",
            "mount -t devtmpfs devtmpfs /dev || fail devtmpfs", "chmod 1777 /tmp || fail tmp"]
    for name, command in (("ISA", "/bin/isa-probe"), ("HARDWARE", inspectors["inspect-hardware"]),
                          ("KERNELS", inspectors["inspect-kernels"])):
        init += ["echo JXAI2_" + name + "_BEGIN", shlex.quote(command) + " || fail " + name,
                 "echo JXAI2_" + name + "_END"]
    for index, filename in enumerate(tests):
        init += [shlex.quote(filename) + " --test-threads=1 || fail test-" + str(index),
                 "echo JXAI2_TEST_PASSED " + str(index)]
    init += ["export RCI_STORIES260K=/models/stories260K.gguf",
             shlex.quote(trained) + " --ignored --test-threads=1 || fail trained-FP32",
             "echo JXAI2_TEST_PASSED trained-FP32", "echo JXAI2_BASELINE_ALL_PASSED", "sync", "poweroff -f"]
    (stage / "init").write_text("\n".join(init) + "\n")
    (stage / "init").chmod(0o755)
    image = work / "initrd.cpio.gz"
    initramfs(stage, image)
    require(clean() and source_sha256() == fingerprint
            and inputs == {name: sha(root / name) for name in inputs}, "qualification inputs changed during preparation")
    prepared = dict(schema_version=1, git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                    target=TARGET, rust_source_sha256=fingerprint, qualification_inputs_sha256=inputs,
                    rustflags=FLAGS, profile_overrides={"CARGO_PROFILE_DEV_DEBUG": "0"},
                    build_commands=commands, executables=executables,
                    expected_test_executables=len(tests) + 1, model_sha256=entry["sha256"],
                    kernel=str(args.kernel.resolve()), kernel_sha256=sha(args.kernel),
                    initrd=str(image), initrd_sha256=sha(image), source_archive_sha256=hashlib.sha256(archive).hexdigest(),
                    rustc=subprocess.check_output(["rustc", "-Vv"], text=True).strip(),
                    preparation_script_sha256=sha(pathlib.Path(__file__)), probe_source_sha256=sha(root / "scripts/baseline_isa_probe.c"))
    (work / "prepared.json").write_text(json.dumps(prepared, indent=2) + "\n")
    return prepared


def boot(prepared, output):
    driver_hash = sha(pathlib.Path(__file__))
    require(os.access("/dev/kvm", os.R_OK | os.W_OK), "read/write /dev/kvm is required; no software fallback")
    require(sha(prepared["kernel"]) == prepared["kernel_sha256"]
            and sha(prepared["initrd"]) == prepared["initrd_sha256"], "prepared kernel/initrd changed")
    with tempfile.TemporaryDirectory(prefix="rci-kvm-") as temporary:
        sockpath = str(pathlib.Path(temporary) / "qmp.sock")
        command = ["qemu-system-x86_64", "-accel", "kvm", "-cpu", "Westmere", "-m", "2048", "-smp", "2",
                   "-kernel", prepared["kernel"], "-initrd", prepared["initrd"],
                   "-append", "console=ttyS0 rdinit=/init panic=-1 quiet", "-display", "none",
                   "-serial", "stdio", "-monitor", "none", "-no-reboot", "-nic", "none",
                   "-qmp", "unix:" + sockpath + ",server=on,wait=off", "-S"]
        logpath = output / "guest-console.log"
        with logpath.open("w") as log:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                    connection.settimeout(10)
                    deadline = time.monotonic() + 10
                    while True:
                        try:
                            connection.connect(sockpath)
                            break
                        except (FileNotFoundError, ConnectionRefusedError):
                            require(process.poll() is None and time.monotonic() < deadline, "QEMU did not start KVM/QMP")
                            time.sleep(.1)
                    stream = connection.makefile("rwb")
                    require("QMP" in json.loads(stream.readline()), "missing QMP greeting")
                    def execute(name):
                        stream.write(json.dumps({"execute": name}).encode() + b"\r\n")
                        stream.flush()
                        while True:
                            reply = json.loads(stream.readline())
                            if "error" in reply:
                                raise ValueError(reply["error"])
                            if "return" in reply:
                                return reply["return"]
                    execute("qmp_capabilities")
                    kvm = execute("query-kvm")
                    require(kvm.get("enabled") is True and kvm.get("present") is True, "KVM is not actually active")
                    execute("cont")
                    code = process.wait(timeout=600)
                require(code == 0, "QEMU exited unsuccessfully")
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
    report = validate_guest(logpath.read_text(errors="replace"), prepared["expected_test_executables"])
    require(sha(prepared["kernel"]) == prepared["kernel_sha256"]
            and sha(prepared["initrd"]) == prepared["initrd_sha256"]
            and sha(pathlib.Path(__file__)) == driver_hash, "boot inputs/driver changed during qualification")
    report.update(schema_version=1, prepared=prepared, invocation=command, kvm=kvm,
                  qemu_version=subprocess.check_output(["qemu-system-x86_64", "--version"], text=True).strip(),
                  console_log_sha256=sha(logpath), driver_sha256=driver_hash, scope=__doc__.strip())
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PASS KVM baseline:", report["passed"], "tests;", report["ignored"], "large-file tests ignored in default harnesses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=pathlib.Path, help="Reuse immutable prepared artifacts after an independent boot-stage failure")
    for name in ("kernel", "busybox", "model", "work-directory"):
        parser.add_argument("--" + name, type=pathlib.Path)
    parser.add_argument("--output-directory", type=pathlib.Path, required=True)
    args = parser.parse_args()
    if not args.prepared and not all((args.kernel, args.busybox, args.model, args.work_directory)):
        parser.error("kernel, busybox, model and work-directory are required without --prepared")
    args.output_directory = args.output_directory.resolve()
    args.output_directory.mkdir(parents=True, exist_ok=False)
    root = pathlib.Path(__file__).resolve().parents[1]
    prepared = json.loads(args.prepared.read_text()) if args.prepared else prepare(args, root)
    (args.output_directory / "prepared.json").write_text(json.dumps(prepared, indent=2) + "\n")
    boot(prepared, args.output_directory)


if __name__ == "__main__":
    main()
