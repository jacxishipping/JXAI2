#!/usr/bin/env python3
"""Generate Q4_0/Q8_0/BF16 fixtures through the pinned ggml shared C reference."""
import argparse
import ctypes
import hashlib
import json
import pathlib
import struct
import subprocess
import sys

REVISION = "59b716523f1ba73be12a9f0f51eb4c072b7fa523"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-source", type=pathlib.Path, required=True)
    parser.add_argument("--library", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "-C", str(args.reference_source), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        parser.error("reference revision differs from pin")
    if subprocess.check_output(["git", "-C", str(args.reference_source), "status", "--porcelain"], text=True).strip():
        parser.error("reference worktree must be clean")
    library = ctypes.CDLL(str(args.library.resolve()))
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(reference_revision=revision, library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(), files={})
    scales = [0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0xb800, 0x7bff]
    for name, width in [("q4_0", 16), ("q8_0", 32)]:
        data = b"".join(struct.pack("<H", scale) + bytes((i*37+j*13)%256 for i in range(width)) for j, scale in enumerate(scales))
        function = getattr(library, "dequantize_row_" + name)
        function.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
        function.restype = None
        source = ctypes.create_string_buffer(data)
        output = (ctypes.c_float * (32*len(scales)))()
        function(source, output, len(output))
        reference = b"".join(struct.pack("<f", n) for n in output)
        for suffix, content in [("blocks", data), ("decoded", reference)]:
            filename = f"{name}.{suffix}.bin"
            (args.output / filename).write_bytes(content)
            report["files"][filename] = dict(bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
    if sys.byteorder != "little":
        parser.error("raw BF16 reference capture requires a little-endian host")
    source = (ctypes.c_uint16 * 65536)(*range(65536))
    output = (ctypes.c_float * 65536)()
    function = library.ggml_bf16_to_fp32_row
    function.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    function.restype = None
    function(source, output, len(output))
    # Copy C memory directly: converting NaNs through Python floats can quiet them.
    reference = ctypes.string_at(ctypes.addressof(output), ctypes.sizeof(output))
    filename = "bf16.decoded.bin"
    (args.output / filename).write_bytes(reference)
    report["files"][filename] = dict(bytes=len(reference), sha256=hashlib.sha256(reference).hexdigest())
    report["bf16_input"] = "all uint16 encodings in increasing order, including NaN payloads"
    (args.output / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")

if __name__ == "__main__":
    main()
