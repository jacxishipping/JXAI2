#!/usr/bin/env python3
"""Compare the local Rust GGUF example against a running pinned llama.cpp server.

No downloads, builds or server lifecycle changes are performed by this script.
Inputs are trusted local model/binary artifacts, and a loopback HTTP endpoint.
"""
import argparse
import hashlib
import json
import math
import pathlib
import platform
import subprocess
import urllib.request
from datetime import datetime, timezone

MODEL_SHA256 = "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d"
REFERENCE_REVISION = "59b716523f1ba73be12a9f0f51eb4c072b7fa523"
MODEL_REVISION = "499bc8821c6b12b4e53c5bffcb21ec206f212d81"

def command(*args):
    return subprocess.check_output(args, text=True).strip()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=pathlib.Path, required=True)
    parser.add_argument("--rust-example", type=pathlib.Path, required=True)
    parser.add_argument("--reference-source", type=pathlib.Path, required=True)
    parser.add_argument("--reference-url", default="http://127.0.0.1:18080")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    if not args.reference_url.startswith("http://127.0.0.1:"):
        parser.error("reference endpoint must be loopback HTTP")
    with args.model.open("rb") as model_file:
        model_hash = hashlib.file_digest(model_file, "sha256").hexdigest()
    if model_hash != MODEL_SHA256:
        parser.error("model hash differs from pinned stories260K FP32 artifact")
    revision = command("git", "-C", str(args.reference_source), "rev-parse", "HEAD")
    if revision != REFERENCE_REVISION:
        parser.error("reference source revision differs from qualification pin")
    if command("git", "-C", str(args.reference_source), "status", "--porcelain"):
        parser.error("reference source must be clean")
    with urllib.request.urlopen(args.reference_url + "/props", timeout=30) as response:
        properties = json.load(response)
    build_info = properties.get("build_info", "")
    if REFERENCE_REVISION[:7] not in build_info:
        parser.error("running reference server build differs from source pin")
    if pathlib.Path(properties.get("model_path", "")).resolve() != args.model.resolve():
        parser.error("reference server model path differs from the pinned artifact")
    if properties.get("default_generation_settings", {}).get("n_ctx") != 256:
        parser.error("reference server must use one slot with context 256")
    records = []
    for prompt in [[1], [1, 403, 407], [1, 261, 376, 298]]:
        output = command(str(args.rust_example.resolve()), str(args.model),
                         ",".join(map(str, prompt)), "16", "256", "256")
        fields = dict(line.split(": ", 1) for line in output.splitlines())
        logits = json.loads(fields["prefill_last_logits"])
        tokens = json.loads(fields["generated_ids"])
        body = dict(prompt=prompt, n_predict=16, temperature=-1, seed=0,
                    repeat_penalty=1, top_k=0, top_p=1, min_p=0,
                    return_tokens=True, n_probs=512, cache_prompt=False,
                    post_sampling_probs=False)
        request = urllib.request.Request(args.reference_url + "/completion",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as response:
            reference = json.load(response)
        expected = reference["tokens"]
        if tokens != expected:
            raise AssertionError(f"greedy mismatch for {prompt}: {tokens} != {expected}")
        probabilities = reference.get("completion_probabilities", reference.get("probs"))
        top = probabilities[0]["top_logprobs"]
        if len(logits) != 512 or len(top) != 512:
            raise AssertionError("qualification requires all 512 first-token probabilities")
        maximum = max(logits)
        exp = [math.exp(x - maximum) for x in logits]
        total = sum(exp)
        errors = [abs(exp[item["id"]] / total - math.exp(item["logprob"])) for item in top]
        maximum_error = max(errors)
        if maximum_error > 2e-5:
            raise AssertionError(f"prefill probability error {maximum_error} exceeds 2e-5")
        records.append(dict(prompt=prompt, generated_ids=tokens,
                            reference_ids=expected, max_prefill_probability_abs_error=maximum_error,
                            rust_stop=fields["stop"], reference_stop=reference.get("stop_type")))
    report = dict(schema_version=1, measured_at_utc=datetime.now(timezone.utc).isoformat(),
                  model="ggml-org/models/tinyllamas/stories260K.gguf",
                  model_revision=MODEL_REVISION, model_sha256=model_hash,
                  model_url=f"https://huggingface.co/ggml-org/models/resolve/{MODEL_REVISION}/tinyllamas/stories260K.gguf",
                  reference_revision=revision, reference_build_info=build_info, reference_url=args.reference_url,
                  reference_configuration="CPU, threads=1, threads-batch=1, parallel=1, ctx-size=256, cache-type-k=f32, cache-type-v=f32, flash-attn=off",
                  rust_git_commit=command("git", "rev-parse", "HEAD"),
                  rust_git_dirty=bool(command("git", "status", "--porcelain")),
                  rust_binary_sha256=hashlib.sha256(args.rust_example.read_bytes()).hexdigest(),
                  platform=platform.platform(), context=256, max_new_tokens=16,
                  probability_absolute_tolerance=2e-5, records=records,
                  scope="Token-ID FP32 inference only; no tokenizer, throughput or broad model qualification")
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: {len(records)} prompts; exact greedy IDs; prefill probabilities <= 2e-5")

if __name__ == "__main__":
    main()
