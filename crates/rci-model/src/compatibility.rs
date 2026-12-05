//! Versioned executable-adapter catalogue and exact measured GGUF identities.
//! Entries describe measured profiles; only strict runtime loading validates a
//! file. No filename, family-name or architecture-only compatibility inference.
use crate::{DecoderDimensions, ModelError, ModelMetadata};
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchitectureId {
    Llama,
    Qwen2,
    MistralSwa,
    Gemma3,
}
impl ArchitectureId {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
            Self::MistralSwa => "mistral_swa",
            Self::Gemma3 => "gemma3",
        }
    }
    pub const fn gguf_architecture(self) -> &'static str {
        match self {
            Self::Llama | Self::MistralSwa => "llama",
            Self::Qwen2 => "qwen2",
            Self::Gemma3 => "gemma3",
        }
    }
}
/// Availability of adapters, not permission to skip file or policy validation.
/// The runtime crate implements matching executable dispatch for all entries.
#[derive(Debug, Default)]
pub struct ArchitectureRegistry;
impl ArchitectureRegistry {
    pub fn supported_architectures(&self) -> &[&str] {
        &["llama", "qwen2", "mistral_swa", "gemma3"]
    }
    pub fn resolve(&self, id: &str) -> Result<ArchitectureId, ModelError> {
        match id {
            "llama" => Ok(ArchitectureId::Llama),
            "qwen2" => Ok(ArchitectureId::Qwen2),
            "mistral_swa" => Ok(ArchitectureId::MistralSwa),
            "gemma3" => Ok(ArchitectureId::Gemma3),
            _ => Err(ModelError::UnsupportedArchitecture),
        }
    }
    /// Check adapter availability and representable baseline head geometry.
    /// This does NOT inspect weights, quantization, tokenizer or rotary/window
    /// configuration; `rci_runtime::registry` performs the strict load.
    pub fn require_execution_support(&self, metadata: &ModelMetadata) -> Result<(), ModelError> {
        let id = self.resolve(metadata.architecture())?;
        if metadata.head_dimension() % 2 != 0 {
            return Err(ModelError::InvalidDimensions(
                "registered full-head RoPE requires even head width",
            ));
        }
        if id != ArchitectureId::Gemma3
            && metadata.query_embedding_length() != metadata.dimensions().embedding_length
        {
            return Err(ModelError::InvalidDimensions(
                "this adapter requires equal residual/query widths",
            ));
        }
        if id == ArchitectureId::Gemma3 && metadata.dimensions().block_count == 62 {
            return Err(ModelError::InvalidDimensions(
                "Gemma 3 27B attention scale is unsupported",
            ));
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixFormat {
    F32,
    Q4_0,
    Q8_0,
    BF16,
}
impl MatrixFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::Q4_0 => "Q4_0",
            Self::Q8_0 => "Q8_0",
            Self::BF16 => "BF16",
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerProfile {
    LlamaSpm,
    Qwen2Bpe,
}
impl TokenizerProfile {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LlamaSpm => "llama_spm",
            Self::Qwen2Bpe => "qwen2_bpe",
        }
    }
}
/// Split-GGUF metadata keys understood by the multi-part loader and recorded by
/// compatibility-catalogue schema 3.
pub const SPLIT_METADATA_KEYS: [&str; 3] = ["split.no", "split.count", "split.tensors.count"];
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionPolicy {
    FullCausal,
    Sliding { window: u32 },
    Hybrid { window: u32, full_interval: usize },
}
/// Immutable exact artifact identity. Fields are private: callers cannot create
/// a different file and label it a built-in qualified checkpoint.
#[derive(Debug, Clone, Copy)]
pub struct Checkpoint {
    id: &'static str,
    architecture: ArchitectureId,
    file_name: &'static str,
    file_len: u64,
    sha256: &'static str,
    repository: &'static str,
    revision: &'static str,
    derivation: Option<&'static str>,
    dimensions: DecoderDimensions,
    head_dimension: usize,
    vocabulary: u32,
    bos: u32,
    eos: u32,
    matrix_formats: &'static [MatrixFormat],
    tokenizer: Option<TokenizerProfile>,
    attention: AttentionPolicy,
    shard_count: u32,
    policy_authority: &'static str,
    report: &'static str,
    report_pointer: &'static str,
    records_pointer: &'static str,
    retained_payload_bytes: u64,
    smoke_prompt: &'static [u32],
    smoke_first_id: u32,
}
impl Checkpoint {
    pub fn id(&self) -> &'static str {
        self.id
    }
    pub fn architecture(&self) -> ArchitectureId {
        self.architecture
    }
    pub fn file_name(&self) -> &'static str {
        self.file_name
    }
    pub fn file_len(&self) -> u64 {
        self.file_len
    }
    pub fn sha256(&self) -> &'static str {
        self.sha256
    }
    pub fn repository(&self) -> &'static str {
        self.repository
    }
    pub fn revision(&self) -> &'static str {
        self.revision
    }
    pub fn derivation(&self) -> Option<&'static str> {
        self.derivation
    }
    pub fn dimensions(&self) -> DecoderDimensions {
        self.dimensions
    }
    pub fn head_dimension(&self) -> usize {
        self.head_dimension
    }
    pub fn vocabulary(&self) -> u32 {
        self.vocabulary
    }
    pub fn bos_token(&self) -> u32 {
        self.bos
    }
    pub fn eos_token(&self) -> u32 {
        self.eos
    }
    pub fn matrix_formats(&self) -> &'static [MatrixFormat] {
        self.matrix_formats
    }
    pub fn tokenizer(&self) -> Option<TokenizerProfile> {
        self.tokenizer
    }
    pub fn attention_policy(&self) -> AttentionPolicy {
        self.attention
    }
    /// Number of GGUF parts the artifact identity covers. All catalogue entries
    /// are single files; `1` is the only value currently registered.
    pub fn shard_count(&self) -> u32 {
        self.shard_count
    }
    pub fn policy_authority(&self) -> &'static str {
        self.policy_authority
    }
    pub fn evidence_report(&self) -> &'static str {
        self.report
    }
    pub fn evidence_sha256_pointer(&self) -> &'static str {
        self.report_pointer
    }
    pub fn evidence_records_pointer(&self) -> &'static str {
        self.records_pointer
    }
    /// Measured retained tensor capacity, not RSS, decoder budget or a ceiling
    /// guaranteed across allocators/platforms. Runtime charges actual capacities.
    pub fn measured_retained_payload_bytes(&self) -> u64 {
        self.retained_payload_bytes
    }
    pub fn smoke_prompt(&self) -> &'static [u32] {
        self.smoke_prompt
    }
    pub fn smoke_first_id(&self) -> u32 {
        self.smoke_first_id
    }
}
pub fn checkpoints() -> &'static [Checkpoint] {
    CHECKPOINTS
}
pub fn checkpoint(id: &str) -> Option<&'static Checkpoint> {
    CHECKPOINTS.iter().find(|entry| entry.id == id)
}

static CHECKPOINTS: &[Checkpoint] = &[
    Checkpoint {
        id: "stories260k-f32",
        architecture: ArchitectureId::Llama,
        file_name: "stories260K.gguf",
        file_len: 1185376,
        sha256: "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d",
        repository: "ggml-org/models",
        revision: "499bc8821c6b12b4e53c5bffcb21ec206f212d81",
        derivation: None,
        dimensions: DecoderDimensions {
            context_length: 2048,
            embedding_length: 64,
            feed_forward_length: 172,
            block_count: 5,
            attention_heads: 8,
            kv_heads: 4,
        },
        head_dimension: 8,
        vocabulary: 512,
        bos: 1,
        eos: 2,
        matrix_formats: &[MatrixFormat::F32],
        tokenizer: Some(TokenizerProfile::LlamaSpm),
        attention: AttentionPolicy::FullCausal,
        shard_count: 1,
        policy_authority: "GGUF conventional dense Llama metadata",
        report: "docs/qualification/stories260k-f32.json",
        report_pointer: "/model_sha256",
        records_pointer: "/records",
        retained_payload_bytes: 1171200,
        smoke_prompt: &[1],
        smoke_first_id: 403,
    },
    Checkpoint {
        id: "stories260k-q4_0-f32down",
        architecture: ArchitectureId::Llama,
        file_name: "stories260K-Q4_0-f32down.gguf",
        file_len: 370720,
        sha256: "c56de803f40abc25afd6d346008a9e876a4c4150640328c07c0dc9d7bdf637c2",
        repository: "ggml-org/models",
        revision: "499bc8821c6b12b4e53c5bffcb21ec206f212d81",
        derivation: Some("pinned llama-quantize --pure --tensor-type ffn_down=f32 Q4_0"),
        dimensions: DecoderDimensions {
            context_length: 2048,
            embedding_length: 64,
            feed_forward_length: 172,
            block_count: 5,
            attention_heads: 8,
            kv_heads: 4,
        },
        head_dimension: 8,
        vocabulary: 512,
        bos: 1,
        eos: 2,
        matrix_formats: &[MatrixFormat::F32, MatrixFormat::Q4_0],
        tokenizer: Some(TokenizerProfile::LlamaSpm),
        attention: AttentionPolicy::FullCausal,
        shard_count: 1,
        policy_authority: "GGUF conventional dense Llama metadata",
        report: "docs/qualification/stories260k-quantized.json",
        report_pointer: "/results/Q4_0/expanded-f32/model_sha256",
        records_pointer: "/results/Q4_0/expanded-f32/records",
        retained_payload_bytes: 356320,
        smoke_prompt: &[1],
        smoke_first_id: 403,
    },
    Checkpoint {
        id: "stories260k-q8_0-f32down",
        architecture: ArchitectureId::Llama,
        file_name: "stories260K-Q8_0-f32down.gguf",
        file_len: 489248,
        sha256: "965d20776151fb925b3fe69cf13b683b4d0747fc3825ee752cfeda423a57f38f",
        repository: "ggml-org/models",
        revision: "499bc8821c6b12b4e53c5bffcb21ec206f212d81",
        derivation: Some("pinned llama-quantize --pure --tensor-type ffn_down=f32 Q8_0"),
        dimensions: DecoderDimensions {
            context_length: 2048,
            embedding_length: 64,
            feed_forward_length: 172,
            block_count: 5,
            attention_heads: 8,
            kv_heads: 4,
        },
        head_dimension: 8,
        vocabulary: 512,
        bos: 1,
        eos: 2,
        matrix_formats: &[MatrixFormat::F32, MatrixFormat::Q8_0],
        tokenizer: Some(TokenizerProfile::LlamaSpm),
        attention: AttentionPolicy::FullCausal,
        shard_count: 1,
        policy_authority: "GGUF conventional dense Llama metadata",
        report: "docs/qualification/stories260k-quantized.json",
        report_pointer: "/results/Q8_0/expanded-f32/model_sha256",
        records_pointer: "/results/Q8_0/expanded-f32/records",
        retained_payload_bytes: 474848,
        smoke_prompt: &[1],
        smoke_first_id: 403,
    },
    Checkpoint {
        id: "stories260k-bf16",
        architecture: ArchitectureId::Llama,
        file_name: "stories260K-BF16.gguf",
        file_len: 601248,
        sha256: "633551c4cd934c2090c88fd56a8e7b1263b1bc6e91b22e41f398a16f4245ebb0",
        repository: "ggml-org/models",
        revision: "499bc8821c6b12b4e53c5bffcb21ec206f212d81",
        derivation: Some("pinned llama-quantize --pure BF16"),
        dimensions: DecoderDimensions {
            context_length: 2048,
            embedding_length: 64,
            feed_forward_length: 172,
            block_count: 5,
            attention_heads: 8,
            kv_heads: 4,
        },
        head_dimension: 8,
        vocabulary: 512,
        bos: 1,
        eos: 2,
        matrix_formats: &[MatrixFormat::BF16],
        tokenizer: Some(TokenizerProfile::LlamaSpm),
        attention: AttentionPolicy::FullCausal,
        shard_count: 1,
        policy_authority: "GGUF conventional dense Llama metadata",
        report: "docs/qualification/stories260k-bf16.json",
        report_pointer: "/results/BF16/expanded-f32/model_sha256",
        records_pointer: "/results/BF16/expanded-f32/records",
        retained_payload_bytes: 587008,
        smoke_prompt: &[1],
        smoke_first_id: 403,
    },
    Checkpoint {
        id: "qwen2.5-0.5b-instruct-q8_0",
        architecture: ArchitectureId::Qwen2,
        file_name: "qwen2.5-0.5b-instruct-q8_0.gguf",
        file_len: 675710816,
        sha256: "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e",
        repository: "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        revision: "9217f5db79a29953eb74d5343926648285ec7e67",
        derivation: None,
        dimensions: DecoderDimensions {
            context_length: 32768,
            embedding_length: 896,
            feed_forward_length: 4864,
            block_count: 24,
            attention_heads: 14,
            kv_heads: 2,
        },
        head_dimension: 64,
        vocabulary: 151936,
        bos: 151643,
        eos: 151645,
        matrix_formats: &[MatrixFormat::Q8_0],
        tokenizer: Some(TokenizerProfile::Qwen2Bpe),
        attention: AttentionPolicy::FullCausal,
        shard_count: 1,
        policy_authority: "GGUF dense Qwen2 metadata",
        report: "docs/qualification/qwen2.5-0.5b-q8.json",
        report_pointer: "/model_sha256",
        records_pointer: "/results/expanded-f32/records",
        retained_payload_bytes: 669763072,
        smoke_prompt: &[9707],
        smoke_first_id: 271,
    },
    Checkpoint {
        id: "tinymistral-248m-q8_0",
        architecture: ArchitectureId::MistralSwa,
        file_name: "tinymistral-248m.q8_0.gguf",
        file_len: 265261344,
        sha256: "dc363a8e84cd930b4ab25265ae147a2b9724381fc51d055fa05366565275ebd0",
        repository: "afrideva/TinyMistral-248M-GGUF",
        revision: "0f29010c4bb4fb72d9df79e7b3212b3987cbd84d",
        derivation: None,
        dimensions: DecoderDimensions {
            context_length: 32768,
            embedding_length: 1024,
            feed_forward_length: 4096,
            block_count: 12,
            attention_heads: 32,
            kv_heads: 8,
        },
        head_dimension: 32,
        vocabulary: 32005,
        bos: 32000,
        eos: 32001,
        matrix_formats: &[MatrixFormat::Q8_0],
        tokenizer: None,
        attention: AttentionPolicy::Sliding { window: 32 },
        shard_count: 1,
        policy_authority: "Locutusque/TinyMistral-248M config.json at e84fb52945d42de4f2361b6047decdc65426dc2b; absent in pinned GGUF",
        report: "docs/qualification/tinymistral-248m-q8.json",
        report_pointer: "/model_sha256",
        records_pointer: "/records",
        retained_payload_bytes: 263600768,
        smoke_prompt: &[1, 450, 4996, 338],
        smoke_first_id: 9649,
    },
    Checkpoint {
        id: "gemma3-270m-q8_0",
        architecture: ArchitectureId::Gemma3,
        file_name: "gemma-3-270m-Q8_0.gguf",
        file_len: 291543744,
        sha256: "e00cf79514204dfe2f4d6943f277ffea7fd8a4c8e955b4b7a869cfc157694881",
        repository: "ggml-org/gemma-3-270m-GGUF",
        revision: "360e988e4c99209d62d171ca1a46aceb4b224791",
        derivation: None,
        dimensions: DecoderDimensions {
            context_length: 32768,
            embedding_length: 640,
            feed_forward_length: 2048,
            block_count: 18,
            attention_heads: 4,
            kv_heads: 1,
        },
        head_dimension: 256,
        vocabulary: 262144,
        bos: 2,
        eos: 1,
        matrix_formats: &[MatrixFormat::Q8_0],
        tokenizer: None,
        attention: AttentionPolicy::Hybrid {
            window: 512,
            full_interval: 6,
        },
        shard_count: 1,
        policy_authority: "GGUF window 512; pinned llama.cpp 59b716523f1ba73be12a9f0f51eb4c072b7fa523 defaults interval 6 and local RoPE base 10000",
        report: "docs/qualification/gemma3-270m-q8.json",
        report_pointer: "/model_sha256",
        records_pointer: "/records",
        retained_payload_bytes: 463276544,
        smoke_prompt: &[2, 9259],
        smoke_first_id: 236764,
    },
];
