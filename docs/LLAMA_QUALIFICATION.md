# stories260K FP32 checkpoint qualification

On 2026-12-04, the Rust FP32 GGUF adapter loaded the explicitly pinned checkpoint
below, produced finite prefill logits and matched pinned llama.cpp greedy token
IDs for three prompts, sixteen generated tokens each. First-token probabilities
for all 512 vocabulary entries also agree within absolute tolerance `2e-5`;
measured maximum errors are below `7e-7`. The machine-readable evidence is
[stories260k-f32.json](qualification/stories260k-f32.json).

| Artifact | Pin |
|---|---|
| Model | `ggml-org/models`, `tinyllamas/stories260K.gguf` |
| Model repository revision | `499bc8821c6b12b4e53c5bffcb21ec206f212d81` |
| Model SHA-256 | `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d` |
| Reference | llama.cpp `59b716523f1ba73be12a9f0f51eb4c072b7fa523` |
| Runtime format | All FP32; width 64, 5 layers, 8 query / 4 KV heads, head width 8, FFN 172, vocabulary 512 |
| Context | 256 for both engines; GGUF-declared context 2048 |
| Prompts | `[1]`, `[1,403,407]`, `[1,261,376,298]` |
| Decoding | Greedy, no repetition penalty, maximum 16 new IDs, EOS respected |

The reference runs on CPU with one worker and one batch thread, FP32 K/V cache
and flash attention disabled. Its default FP16 KV cache changes probabilities
enough to exceed this run's tolerance; use the explicit FP32 flags below.
The Rust path uses scalar registry implementations. No performance comparison
is claimed. Hardware/OS and binary/source evidence are recorded in the report.
The source was an uncommitted worktree when measured; the binary hash identifies
the exact tested executable. The checkpoint is downloaded separately and is not
redistributed in this repository.

This satisfies the narrow first-inference demonstration for this FP32 checkpoint:
GGUF mapping, finite prefill, cached token-ID generation and reference token
checks. It does not qualify every Llama checkpoint, scaled RoPE, F16/quantization,
text tokenization, perplexity, speed, long context or native ARM execution.
The later [compatibility registry](COMPATIBILITY_REGISTRY.md) registers this
exact artifact without widening this report's numerical or hardware scope.
Milestone release review and later roadmap qualification remain separate gates.

Reproduce the checkpoint download and Rust build:

```sh
curl -L --fail \
  https://huggingface.co/ggml-org/models/resolve/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas/stories260K.gguf \
  -o /tmp/stories260K.gguf
sha256sum /tmp/stories260K.gguf
cargo build --release -p rci-runtime --example llama-generate --locked
RCI_STORIES260K=/tmp/stories260K.gguf cargo test -p rci-runtime \
  --test llama_checkpoint --locked -- --ignored
```

Build the pinned reference with a C++ compiler and CMake 3.31.6 or newer:

```sh
git init /tmp/llama-reference
git -C /tmp/llama-reference remote add origin https://github.com/ggml-org/llama.cpp
git -C /tmp/llama-reference fetch --depth 1 origin 59b716523f1ba73be12a9f0f51eb4c072b7fa523
git -C /tmp/llama-reference checkout --detach FETCH_HEAD
cmake -S /tmp/llama-reference -B /tmp/llama-reference-build \
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/llama-reference-build --target llama-server -j 3
/tmp/llama-reference-build/bin/llama-server \
  --model /tmp/stories260K.gguf --host 127.0.0.1 --port 18081 \
  --ctx-size 256 --parallel 1 --threads 1 --threads-batch 1 \
  --n-gpu-layers 0 --cache-type-k f32 --cache-type-v f32 \
  --flash-attn off --no-warmup
```

In another terminal, run the standard-library-only comparison script:

```sh
python3 scripts/qualify_llama.py --model /tmp/stories260K.gguf \
  --rust-example target/release/examples/llama-generate \
  --reference-source /tmp/llama-reference \
  --reference-url http://127.0.0.1:18081 \
  --output /tmp/stories260k-qualification.json
```

The script verifies the checkpoint hash, clean reference revision, running
server build ID, model path and context, then compares all generated IDs and
first-token probabilities. It does not install or start anything. Stop the
reference server after the comparison. The Rust inference library itself does
not depend on Python, an HTTP service or C++.
