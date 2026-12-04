#!/usr/bin/env python3
"""Compare two packed-GEMM binaries on one host; retain every raw invocation.

Exit 1 requests investigation of a repeatable >5% slowdown. Noise is explicitly
inconclusive, not a passing speed claim. Invalid evidence is always an error.
"""
import argparse
import hashlib
import json
import math
import pathlib
import statistics
import subprocess
from datetime import datetime, timezone


MODES = ("baseline_simd_ns", "packed_simd_ns", "automatic_registry_ns")
SHAPES = ((1, 64, 64), (3, 64, 16), (4, 64, 16), (4, 64, 64),
          (7, 64, 64), (8, 63, 64), (8, 64, 16), (8, 64, 64),
          (16, 64, 64), (32, 64, 172), (64, 172, 64), (128, 64, 512),
          (31, 65, 33), (64, 128, 64), (64, 512, 512))
ROUNDS = 4
THRESHOLD = 0.05


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_sha(root):
    files = [p for p in (root / "crates").rglob("*")
             if p.is_file() and p.suffix in (".rs", ".toml")]
    files += [root / p for p in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml",
                                ".cargo/config.toml", ".cargo/config") if (root / p).is_file()]
    digest = hashlib.sha256()
    for path in sorted(files):
        name, data = path.relative_to(root).as_posix().encode(), path.read_bytes()
        for part in (name, data):
            digest.update(len(part).to_bytes(8, "little"))
            digest.update(part)
    return digest.hexdigest()


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def identity(report):
    """Fields that must agree across *all* baseline/candidate invocations."""
    build, hardware, env = report["build"], report["hardware"], report["environment"]
    require(build["profile"] == "release" and build["debug_assertions"] is False,
            "release build without debug assertions required")
    require(hardware["architecture"] in ("x86_64", "aarch64"), "unsupported CPU")
    cpu_details = env["cpu_identity_details"] or {}
    require((bool(hardware["model"]) or bool(cpu_details.get("CPU part")))
            and bool(env["cpu_affinity_list"]),
            "CPU identity and affinity must be observable")
    return {
        "build": {k: build[k] for k in ("rustc_verbose", "target", "profile", "opt_level",
                  "encoded_rustflags", "debug_information", "profile_environment_overrides")},
        "hardware": {k: hardware[k] for k in ("architecture", "model", "vendor", "os",
                     "kernel_release", "features", "caches", "online_logical_cpus",
                     "online_physical_cores", "available_parallelism", "numa_nodes")},
        "environment": {k: env[k] for k in ("cpu_affinity_list", "cpu_identity_details",
                         "linux_distribution", "governor_cpu0")},
        "measurement": {k: report[k] for k in ("schema_version", "scope", "stack_payload_scope",
                        "mode_order", "warmup_runs_per_mode", "measured_runs_per_mode")},
    }


def validate(report):
    require(report["schema_version"] == 1, "unsupported benchmark schema")
    require(report["warmup_runs_per_mode"] == 10 and report["measured_runs_per_mode"] == 50,
            "expected ten warmups and fifty samples per mode")
    require(report["mode_order"] == ["original_simd", "packed_simd", "automatic_registry"],
            "unexpected mode order")
    require([tuple(c["dimensions"]) for c in report["cases"]] == list(SHAPES),
            "missing, duplicate, reordered or unexpected workload")
    for case in report["cases"]:
        require(len(case["input_sha256"]) == 64, "missing input hash")
        require(type(case["verified_output_checksum"]) in (int, float)
                and math.isfinite(case["verified_output_checksum"]), "nonfinite checksum")
        for i, mode in enumerate(MODES):
            values = case[mode]
            require(len(values) == 50 and all(positive(x) for x in values), "invalid samples")
            require(statistics.median(values) == case["median_ns"][i], "median differs from raw data")
        selection = case["selection"]
        selected = selection["selected"]
        require(selection["workload"]["dimensions"] == case["dimensions"], "dispatch shape mismatch")
        require(any(c["id"] == selected["id"] and c["eligible"]
                    for c in selection["candidates"]), "selected kernel is ineligible")
        usable = {f["name"] for f in report["hardware"]["features"] if f["process_usable"]}
        require(set(selected["required_features"]) <= usable, "selected ISA is unavailable")
    return identity(report)


def compare(baseline, candidate):
    require(len(baseline) == ROUNDS and len(candidate) == ROUNDS, "four rounds per revision required")
    reports = baseline + candidate
    reference = validate(reports[0])
    for report in reports[1:]:
        require(validate(report) == reference, "incompatible host, build or timing scopes")
    for group in (baseline, candidate):
        first = group[0]["build"]
        require(all(r["build"] == first for r in group), "revision/build changed within measurement")
    results = []
    for index, shape in enumerate(SHAPES):
        rows = [r["cases"][index] for r in reports]
        require(len({r["input_sha256"] for r in rows}) == 1, "input hash changed")
        require(len({r["verified_output_checksum"] for r in rows}) == 1, "output checksum changed")
        for group in (baseline, candidate):
            require(len({r["cases"][index]["selection"]["selected"]["id"] for r in group}) == 1,
                    "dispatch changed within revision")
        for mode in MODES:
            a = [statistics.median(r["cases"][index][mode]) for r in baseline]
            b = [statistics.median(r["cases"][index][mode]) for r in candidate]
            ratio = statistics.median(b) / statistics.median(a)
            paired = [y / x for x, y in zip(a, b)]
            spreads = [(max(v) - min(v)) / statistics.median(v) for v in (a, b)]
            mads = []
            for row in rows:
                values = row[mode]
                median = statistics.median(values)
                mads.append(statistics.median(abs(x - median) for x in values) / median)
            noisy = max(spreads + mads) > THRESHOLD
            if noisy:
                status = "inconclusive_noise"
            elif ratio > 1 + THRESHOLD:
                status = "investigate_regression" if min(paired) > 1 + THRESHOLD else "inconclusive_rounds"
            else:
                status = "no_regression_observed"
            results.append(dict(dimensions=shape, mode=mode, status=status,
                                baseline_round_medians_ns=a, candidate_round_medians_ns=b,
                                candidate_over_baseline=ratio, paired_round_ratios=paired,
                                between_round_relative_ranges=spreads,
                                within_round_relative_mads=mads,
                                baseline_kernel=rows[0]["selection"]["selected"]["id"],
                                candidate_kernel=rows[ROUNDS]["selection"]["selected"]["id"]))
    statuses = {r["status"] for r in results}
    status = ("investigate_regression" if "investigate_regression" in statuses else
              "inconclusive" if any(s.startswith("inconclusive") for s in statuses) else
              "no_regression_observed")
    return dict(schema_version=1, status=status, threshold_fraction=THRESHOLD,
                comparable_identity=reference, baseline_build=baseline[0]["build"],
                candidate_build=candidate[0]["build"], cases=results,
                limitations="Descriptive same-host screening of 15 FP32 GEMM shapes and three entry scopes. "
                "Four process rounds per revision, 50 samples each; round medians are not independent "
                "hardware replications. No statistical significance, stable frequency, isolation, "
                "end-to-end/model/quantized-kernel coverage or universal speed claim. Inconclusive is not a pass.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline-binary", "candidate-binary", "baseline-root", "candidate-root", "output-directory"):
        parser.add_argument("--" + name, type=pathlib.Path, required=True)
    args = parser.parse_args()
    directory = args.output_directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    require(not any(directory.iterdir()), "output directory must be empty; preserve earlier evidence")
    roots = [args.baseline_root.resolve(), args.candidate_root.resolve()]
    binaries = [args.baseline_binary.resolve(), args.candidate_binary.resolve()]
    before = [(source_sha(root), sha(binary)) for root, binary in zip(roots, binaries)]
    reports = [[], []]
    order = []
    for round_index in range(ROUNDS):
        for side in ((0, 1) if round_index % 2 == 0 else (1, 0)):
            name = ("baseline", "candidate")[side]
            path = directory / f"{name}-{round_index}.json"
            with path.open("w") as output, path.with_suffix(".stderr").open("w") as errors:
                subprocess.run([str(binaries[side])], cwd=roots[side], stdout=output,
                               stderr=errors, check=True, timeout=120)
            report = json.loads(path.read_text())
            validate(report)
            require(report["build"]["source_sha256"] == before[side][0], "stale binary source fingerprint")
            reports[side].append(report)
            order.append(dict(side=name, round=round_index, path=path.name, sha256=sha(path)))
            print(f"measured {name} round {round_index + 1}/{ROUNDS}", flush=True)
    require(before == [(source_sha(r), sha(b)) for r, b in zip(roots, binaries)],
            "source or binary changed during measurement")
    result = compare(*reports)
    result.update(measured_at_utc=datetime.now(timezone.utc).isoformat(), invocations=order,
                  script_sha256=sha(pathlib.Path(__file__)),
                  baseline_binary_sha256=before[0][1], candidate_binary_sha256=before[1][1])
    (directory / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["status"], flush=True)
    raise SystemExit(1 if result["status"] == "investigate_regression" else 0)


if __name__ == "__main__":
    main()
