//! Strict dense Qwen2 GGUF token-ID adapter. Qwen2.5 dense checkpoints use this
//! architecture; Qwen3, MoE, multimodal, fused QKV and scaled RoPE are unsupported.
//! Matrices may be F32/Q4_0/Q8_0/BF16; norms and Q/K/V biases must be finite F32.
//! GGUF Q/K outputs retain split-half rotary ordering. No GPT-2/Qwen tokenizer is
//! supplied by this adapter; tokens must come from a matching tokenizer.
use crate::llama::{DenseArchitecture, load_arch};
/// Shared bounded dense-loader options; the entry point fixes the architecture.
pub use crate::llama::{
    LlamaLoadError as Qwen2LoadError, LlamaLoadOptions as Qwen2LoadOptions,
    LoadedLlama as LoadedQwen2,
};
use std::io::{Read, Seek};
pub fn load_qwen2<R: Read + Seek>(
    reader: &mut R,
    options: &Qwen2LoadOptions,
) -> Result<LoadedQwen2, Qwen2LoadError> {
    load_arch(reader, options, true, DenseArchitecture::Qwen2)
}
/// Strict F32-only matrix variant; the Qwen2 bias/rotary contract is identical.
pub fn load_qwen2_f32<R: Read + Seek>(
    reader: &mut R,
    options: &Qwen2LoadOptions,
) -> Result<LoadedQwen2, Qwen2LoadError> {
    load_arch(reader, options, false, DenseArchitecture::Qwen2)
}
