//! Strict Gemma 3 text-only GGUF adapter. Uses shifted GGUF RMS multipliers,
//! split-half Q/K storage, tanh GeGLU and hybrid local/global attention.
//! Vision, Gemma 1/2/3n/4, softcaps, scaled RoPE, fused QKV and biases are rejected.
use crate::llama::{self, DenseArchitecture};
pub use crate::llama::{
    LlamaLoadError as Gemma3LoadError, LlamaLoadOptions as Gemma3LoadOptions,
    LoadedLlama as LoadedGemma3,
};
use std::io::{Read, Seek};
/// Load F32 norms and retained F32/Q4_0/Q8_0/BF16 matrices. Every sixth layer
/// defaults to full attention, local RoPE base defaults to 10000, as in the
/// pinned GGUF reference. Explicit scalar metadata overrides these two defaults.
/// A positive sliding window and head key length are required metadata.
/// Tied embedding/output is copied and charged twice, without FP32 expansion.
pub fn load_gemma3<R: Read + Seek>(
    reader: &mut R,
    options: &Gemma3LoadOptions,
) -> Result<LoadedGemma3, Gemma3LoadError> {
    llama::load_arch(reader, options, true, DenseArchitecture::Gemma3)
}
/// F32-only variant, rejecting every compressed tensor before reading payloads.
pub fn load_gemma3_f32<R: Read + Seek>(
    reader: &mut R,
    options: &Gemma3LoadOptions,
) -> Result<LoadedGemma3, Gemma3LoadError> {
    llama::load_arch(reader, options, false, DenseArchitecture::Gemma3)
}
/// Multi-part counterpart of [`load_gemma3`]; One shard set, one admission
/// budget, the same hybrid-attention policy.
pub fn load_gemma3_shards<R: Read + Seek>(
    readers: &mut [R],
    options: &Gemma3LoadOptions,
) -> Result<LoadedGemma3, Gemma3LoadError> {
    llama::load_arch_shards(readers, options, true, DenseArchitecture::Gemma3)
}
/// F32-only multi-part variant.
pub fn load_gemma3_f32_shards<R: Read + Seek>(
    readers: &mut [R],
    options: &Gemma3LoadOptions,
) -> Result<LoadedGemma3, Gemma3LoadError> {
    llama::load_arch_shards(readers, options, false, DenseArchitecture::Gemma3)
}
