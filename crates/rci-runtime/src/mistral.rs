//! Explicit dense Mistral sliding-window profile over conventional `llama`
//! GGUF tensor mappings. No family detection or sliding-window inference.
pub use crate::llama::LlamaLoadError as MistralLoadError;
use crate::llama::{DenseArchitecture, LlamaLoadOptions, LoadedLlama, load_arch};
use std::io::{Read, Seek};
/// Callers must supply the window from authoritative checkpoint configuration.
/// Older Mistral GGUF conversions can omit this execution-critical metadata.
/// If the GGUF declares a window, it must match this explicit positive value.
pub struct MistralLoadOptions {
    pub dense: LlamaLoadOptions,
    pub sliding_window: u32,
}
pub type LoadedMistral = LoadedLlama;
/// Dense RMSNorm/SwiGLU, adjacent-pair converted RoPE, GQA/MHA, standard sliding
/// causal mask on every layer, and F32/Q4_0/Q8_0/BF16 retained matrices. No
/// eviction, mixture of experts, hybrid windows, scaled RoPE or fused QKV.
pub fn load_mistral_swa<R: Read + Seek>(
    reader: &mut R,
    options: &MistralLoadOptions,
) -> Result<LoadedMistral, MistralLoadError> {
    load_arch(
        reader,
        &options.dense,
        true,
        DenseArchitecture::MistralSwa(options.sliding_window),
    )
}
pub fn load_mistral_swa_f32<R: Read + Seek>(
    reader: &mut R,
    options: &MistralLoadOptions,
) -> Result<LoadedMistral, MistralLoadError> {
    load_arch(
        reader,
        &options.dense,
        false,
        DenseArchitecture::MistralSwa(options.sliding_window),
    )
}
