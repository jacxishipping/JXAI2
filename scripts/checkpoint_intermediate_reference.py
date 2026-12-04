#!/usr/bin/env python3
"""Generate two independent selected intermediate tensors per exact checkpoint.

Uses the pinned upstream GGUF reader/dequantizer and NumPy FP64 RMS mathematics.
No Rust execution, model download, full decoder or full-model FP32 expansion.
Raw reference arrays stay in local/CI evidence, not the repository source.
"""
import argparse
import hashlib
import importlib
import json
import math
import pathlib
import platform
import subprocess
import sys
import types
from datetime import datetime, timezone

REVISION = "59b716523f1ba73be12a9f0f51eb4c072b7fa523"
NUMPY_VERSION = "2.5.5"


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("files", "reference-source", "output"):
        parser.add_argument("--" + name, type=pathlib.Path, required=True)
    args = parser.parse_args()
    root = pathlib.Path(__file__).resolve().parents[1]
    source = args.reference_source.resolve()
    command = lambda *argv: subprocess.check_output(argv, text=True).strip()
    if command("git", "-C", str(source), "rev-parse", "HEAD") != REVISION:
        parser.error("upstream reader/dequantizer revision mismatch")
    if command("git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"):
        parser.error("tracked upstream source must be clean")
    import numpy as np
    if np.__version__ != NUMPY_VERSION:
        parser.error("requires pinned NumPy " + NUMPY_VERSION)
    # Load only unchanged reader/quantization modules, without importing upstream
    # CLI/writer/vocabulary modules and their unrelated Python dependencies.
    package = types.ModuleType("gguf")
    package.__path__ = [str(source / "gguf-py/gguf")]
    sys.modules["gguf"] = package
    reader_module = importlib.import_module("gguf.gguf_reader")
    quant_module = importlib.import_module("gguf.quants")
    pins = [source / "gguf-py/gguf" / name for name in
            ("constants.py", "lazy.py", "quants.py", "gguf_reader.py")]
    hashes = {str(path.relative_to(source)): sha(path) for path in pins}
    catalogue_path = root / "docs/compatibility.json"
    catalogue_hash = sha(catalogue_path)
    catalogue = json.loads(catalogue_path.read_text())
    paths = json.loads(args.files.read_text())
    # The catalogue schema is reviewed separately; fail closed if it changes.
    if catalogue["schema_version"] != 2:
        parser.error("expected catalogue schema 2")
    entries = catalogue["checkpoints"]
    if set(paths) != {entry["id"] for entry in entries}:
        parser.error("file map must cover every exact checkpoint")
    records = []
    for entry in entries:
        key = entry["id"]
        path = pathlib.Path(paths[key])
        digest = sha(path)
        if digest != entry["sha256"]:
            parser.error("checkpoint identity mismatch: " + key)
        reader = reader_module.GGUFReader(path)
        tensors = {tensor.name: tensor for tensor in reader.tensors}
        architecture = reader.fields["general.architecture"].contents()
        ids = ([2, 9259, 236761] if architecture == "gemma3" else
               [9707, 11, 3448] if architecture == "qwen2" else
               [1, 450, 4996] if key.startswith("tinymistral") else [1, 403, 407])
        table = tensors["token_embd.weight"]
        width = int(table.shape[0])
        # Slice packed rows before expansion: at most three embedding rows, not
        # the complete vocabulary or model, are materialized as float32.
        embeddings = quant_module.dequantize(table.data[ids], table.tensor_type).copy()
        if embeddings.shape != (len(ids), width) or embeddings.dtype != np.float32:
            raise ValueError("unexpected upstream embedding shape/dtype")
        if architecture == "gemma3":
            embeddings *= np.float32(math.sqrt(width))
        weights = tensors["blk.0.attn_norm.weight"]
        if weights.tensor_type.name != "F32":
            raise ValueError("qualified norm multipliers must be F32")
        norm_weights = weights.data.astype(np.float64)
        epsilon = float(reader.fields[architecture + ".attention.layer_norm_rms_epsilon"].contents())
        rows = embeddings.astype(np.float64)
        normalized = rows / np.sqrt(np.mean(rows * rows, axis=1, keepdims=True) + epsilon)
        normalized *= norm_weights
        if not np.isfinite(embeddings).all() or not np.isfinite(normalized).all():
            raise ValueError("nonfinite intermediate reference")
        if sha(path) != digest:
            raise ValueError("model changed during reference generation")
        records.append(dict(checkpoint_id=key, model_sha256=digest, prompt=ids,
                            shape=[len(ids), width], epsilon=epsilon,
                            embedding_type=table.tensor_type.name,
                            scaled_embedding=embeddings.flatten().tolist(),
                            layer0_attention_norm=normalized.flatten().tolist()))
        print("reference", key, len(ids) * width * 2, "values", flush=True)
    if catalogue_hash != sha(catalogue_path) or hashes != {str(p.relative_to(source)): sha(p) for p in pins}:
        raise ValueError("reference or catalogue changed during execution")
    report = dict(schema_version=1, measured_at_utc=datetime.now(timezone.utc).isoformat(),
                  reference_revision=REVISION, reference_files_sha256=hashes,
                  script_sha256=sha(pathlib.Path(__file__)), catalogue_sha256=catalogue_hash,
                  python=platform.python_version(), numpy=np.__version__,
                  absolute_relative_tolerance=3e-5, records=records,
                  scope=__doc__.strip())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
