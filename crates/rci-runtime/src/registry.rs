//! Executable dispatch over the model registry. Exact checkpoint loading hashes
//! the complete immutable GGUF snapshot before invoking an existing strict
//! loader. General architecture dispatch makes no checkpoint qualification claim.
use crate::{
    gemma3::load_gemma3,
    llama::{LlamaLoadError, LlamaLoadOptions, LoadedLlama, load_llama},
    qwen2::load_qwen2,
};
use rci_model::compatibility::AttentionPolicy;
pub use rci_model::compatibility::{
    ArchitectureId, ArchitectureRegistry, Checkpoint, checkpoint, checkpoints,
};
use sha2::{Digest, Sha256};
use std::io::{Read, Seek, SeekFrom};

#[derive(Debug)]
pub enum RegistryError {
    UnknownCheckpoint,
    InvalidPolicy(&'static str),
    LengthMismatch {
        expected: u64,
        actual: u64,
    },
    DigestMismatch {
        expected: &'static str,
        actual: String,
    },
    CatalogueMismatch(&'static str),
    /// A shard identity list was empty or a digest was not 64 lowercase hex.
    InvalidShardIdentity(&'static str),
    /// The number of supplied parts differs from the expected identity list.
    ShardCountMismatch {
        expected: usize,
        actual: usize,
    },
    ShardLengthMismatch {
        part: usize,
        expected: u64,
        actual: u64,
    },
    ShardDigestMismatch {
        part: usize,
        expected: String,
        actual: String,
    },
    Io(std::io::Error),
    Load(LlamaLoadError),
}
impl std::fmt::Display for RegistryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownCheckpoint => write!(
                f,
                "unknown exact checkpoint ID; list rci_model::compatibility::checkpoints()"
            ),
            Self::InvalidPolicy(reason) => {
                write!(f, "invalid registered architecture policy: {reason}")
            }
            Self::LengthMismatch { expected, actual } => write!(
                f,
                "checkpoint file length mismatch: expected {expected}, observed {actual}"
            ),
            Self::DigestMismatch { expected, actual } => write!(
                f,
                "checkpoint SHA-256 mismatch: expected {expected}, observed {actual}"
            ),
            Self::CatalogueMismatch(field) => write!(
                f,
                "loaded model disagrees with exact checkpoint catalogue: {field}"
            ),
            Self::InvalidShardIdentity(reason) => {
                write!(f, "invalid shard identity: {reason}")
            }
            Self::ShardCountMismatch { expected, actual } => write!(
                f,
                "shard set has {actual} parts but the identity lists {expected}"
            ),
            Self::ShardLengthMismatch {
                part,
                expected,
                actual,
            } => write!(
                f,
                "shard {part} length mismatch: expected {expected}, observed {actual}"
            ),
            Self::ShardDigestMismatch {
                part,
                expected,
                actual,
            } => write!(
                f,
                "shard {part} SHA-256 mismatch: expected {expected}, observed {actual}"
            ),
            Self::Io(e) => write!(f, "checkpoint identity input: {e}"),
            Self::Load(e) => write!(f, "registered strict loader: {e}"),
        }
    }
}
impl std::error::Error for RegistryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Load(e) => Some(e),
            _ => None,
        }
    }
}
impl From<std::io::Error> for RegistryError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<LlamaLoadError> for RegistryError {
    fn from(e: LlamaLoadError) -> Self {
        Self::Load(e)
    }
}
/// Strict loader limits plus a mandatory explicit window only for Mistral SWA.
/// Supplying a window to another profile rejects rather than silently ignoring it.
#[derive(Default)]
pub struct RegistryLoadOptions {
    pub dense: LlamaLoadOptions,
    pub mistral_sliding_window: Option<u32>,
}
/// Route an explicitly requested adapter, including unlisted files. Does not
/// guess a family/window from the filename or label a file checkpoint-qualified.
/// Existing loader validation and payload budgets remain authoritative.
pub fn load_architecture<R: Read + Seek>(
    reader: &mut R,
    architecture: ArchitectureId,
    options: &RegistryLoadOptions,
) -> Result<LoadedLlama, RegistryError> {
    if architecture != ArchitectureId::MistralSwa && options.mistral_sliding_window.is_some() {
        return Err(RegistryError::InvalidPolicy(
            "Mistral window supplied for a different architecture",
        ));
    }
    Ok(match architecture {
        ArchitectureId::Llama => load_llama(reader, &options.dense)?,
        ArchitectureId::Qwen2 => load_qwen2(reader, &options.dense)?,
        ArchitectureId::Gemma3 => load_gemma3(reader, &options.dense)?,
        ArchitectureId::MistralSwa => {
            let window = options.mistral_sliding_window.filter(|&n| n > 0).ok_or(
                RegistryError::InvalidPolicy("Mistral SWA requires an explicit positive window"),
            )?;
            // Borrowing the dense options avoids reconstructing user parse limits.
            crate::llama::load_arch(
                reader,
                &options.dense,
                true,
                crate::llama::DenseArchitecture::MistralSwa(window),
            )?
        }
    })
}
/// Successfully checked exact identity plus a strictly loaded model. This owns
/// no file handle; the caller must keep the reader's backing snapshot immutable
/// for the entire verification/load operation, just as with individual loaders.
pub struct LoadedCheckpoint {
    checkpoint: &'static Checkpoint,
    model: LoadedLlama,
}
impl LoadedCheckpoint {
    pub fn checkpoint(&self) -> &'static Checkpoint {
        self.checkpoint
    }
    pub fn model(&self) -> &LoadedLlama {
        &self.model
    }
    /// Transfer ownership out of the verified wrapper. The resulting model is
    /// ordinary caller-owned state, no longer coupled to a registry identity.
    pub fn into_parts(self) -> (&'static Checkpoint, LoadedLlama) {
        (self.checkpoint, self.model)
    }
}
/// Verify length before reading bytes, then SHA-256 over the entire file using
/// fixed 8 KiB scratch. Rewinds to zero before strict parsing. Does not download,
/// convert, execute chat templates, infer a tokenizer, or change file bytes.
/// Hash scratch/metadata are outside the dense retained-weight payload budget.
/// The catalogue's measured capacity is descriptive; actual capacities are charged.
pub fn load_checkpoint<R: Read + Seek>(
    reader: &mut R,
    id: &str,
    options: &LlamaLoadOptions,
) -> Result<LoadedCheckpoint, RegistryError> {
    let entry = checkpoint(id).ok_or(RegistryError::UnknownCheckpoint)?;
    verify_identity(reader, entry.file_len(), entry.sha256())?;
    let model = match entry.architecture() {
        ArchitectureId::Llama => load_llama(reader, options)?,
        ArchitectureId::Qwen2 => load_qwen2(reader, options)?,
        ArchitectureId::Gemma3 => load_gemma3(reader, options)?,
        ArchitectureId::MistralSwa => {
            let AttentionPolicy::Sliding { window } = entry.attention_policy() else {
                return Err(RegistryError::CatalogueMismatch("Mistral attention policy"));
            };
            crate::llama::load_arch(
                reader,
                options,
                true,
                crate::llama::DenseArchitecture::MistralSwa(window),
            )?
        }
    };
    check_loaded(entry, &model, options)?;
    Ok(LoadedCheckpoint {
        checkpoint: entry,
        model,
    })
}
/// Expected complete-file identity of one part of a multi-part artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardIdentity {
    length: u64,
    sha256: String,
}
impl ShardIdentity {
    /// Reject an empty part or a digest that is not 64 lowercase hex characters.
    pub fn new(length: u64, sha256: impl Into<String>) -> Result<Self, RegistryError> {
        if length == 0 {
            return Err(RegistryError::InvalidShardIdentity(
                "shard length must be positive",
            ));
        }
        let sha256 = sha256.into();
        if sha256.len() != 64
            || !sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
        {
            return Err(RegistryError::InvalidShardIdentity(
                "shard SHA-256 must be 64 lowercase hex characters",
            ));
        }
        Ok(Self { length, sha256 })
    }
    pub fn length(&self) -> u64 {
        self.length
    }
    pub fn sha256(&self) -> &str {
        &self.sha256
    }
}

/// Ordered complete-file identities for every part of a multi-part artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardSetIdentity {
    parts: Vec<ShardIdentity>,
}
impl ShardSetIdentity {
    pub fn new<I: IntoIterator<Item = ShardIdentity>>(parts: I) -> Result<Self, RegistryError> {
        let parts: Vec<ShardIdentity> = parts.into_iter().collect();
        if parts.is_empty() {
            return Err(RegistryError::InvalidShardIdentity(
                "a shard set needs at least one part",
            ));
        }
        Ok(Self { parts })
    }
    pub fn part_count(&self) -> usize {
        self.parts.len()
    }
    pub fn parts(&self) -> &[ShardIdentity] {
        &self.parts
    }
}

/// Verify every part's exact length and SHA-256 before loading the set as one
/// model. Parts are verified in order and stop at the first mismatch, so a
/// corrupt or swapped part never reaches the parser. Identities are supplied by
/// the caller: no built-in multi-part artifact is registered in the catalogue.
/// The caller must keep every backing snapshot immutable for the whole call.
pub fn load_sharded_architecture<R: Read + Seek>(
    readers: &mut [R],
    architecture: ArchitectureId,
    identity: &ShardSetIdentity,
    options: &RegistryLoadOptions,
) -> Result<LoadedLlama, RegistryError> {
    if architecture != ArchitectureId::MistralSwa && options.mistral_sliding_window.is_some() {
        return Err(RegistryError::InvalidPolicy(
            "Mistral window supplied for a different architecture",
        ));
    }
    if readers.len() != identity.part_count() {
        return Err(RegistryError::ShardCountMismatch {
            expected: identity.part_count(),
            actual: readers.len(),
        });
    }
    for (part, (reader, expected)) in readers.iter_mut().zip(identity.parts()).enumerate() {
        verify_shard(reader, expected, part)?;
    }
    Ok(match architecture {
        ArchitectureId::Llama => crate::llama::load_llama_shards(readers, &options.dense)?,
        ArchitectureId::Qwen2 => crate::qwen2::load_qwen2_shards(readers, &options.dense)?,
        ArchitectureId::Gemma3 => crate::gemma3::load_gemma3_shards(readers, &options.dense)?,
        ArchitectureId::MistralSwa => {
            let window = options.mistral_sliding_window.filter(|&n| n > 0).ok_or(
                RegistryError::InvalidPolicy("Mistral SWA requires an explicit positive window"),
            )?;
            crate::llama::load_arch_shards(
                readers,
                &options.dense,
                true,
                crate::llama::DenseArchitecture::MistralSwa(window),
            )?
        }
    })
}

/// Bounded complete-file hash for one part, with the part index in every error.
fn verify_shard<R: Read + Seek>(
    reader: &mut R,
    expected: &ShardIdentity,
    part: usize,
) -> Result<(), RegistryError> {
    let actual = reader.seek(SeekFrom::End(0))?;
    if actual != expected.length {
        return Err(RegistryError::ShardLengthMismatch {
            part,
            expected: expected.length,
            actual,
        });
    }
    reader.seek(SeekFrom::Start(0))?;
    let mut remaining = expected.length;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 8192];
    while remaining != 0 {
        let len = remaining.min(buffer.len() as u64) as usize;
        reader.read_exact(&mut buffer[..len])?;
        digest.update(&buffer[..len]);
        remaining -= len as u64;
    }
    // Detect a length change after the bounded pass; never hash an unbounded
    // growing stream. Concurrent same-length mutation is excluded by contract.
    let actual = reader.seek(SeekFrom::End(0))?;
    if actual != expected.length {
        return Err(RegistryError::ShardLengthMismatch {
            part,
            expected: expected.length,
            actual,
        });
    }
    let actual = format!("{:x}", digest.finalize());
    if actual != expected.sha256 {
        return Err(RegistryError::ShardDigestMismatch {
            part,
            expected: expected.sha256.clone(),
            actual,
        });
    }
    reader.seek(SeekFrom::Start(0))?;
    Ok(())
}

fn verify_identity<R: Read + Seek>(
    reader: &mut R,
    expected_len: u64,
    expected_sha: &'static str,
) -> Result<(), RegistryError> {
    let actual = reader.seek(SeekFrom::End(0))?;
    if actual != expected_len {
        return Err(RegistryError::LengthMismatch {
            expected: expected_len,
            actual,
        });
    }
    reader.seek(SeekFrom::Start(0))?;
    let mut remaining = expected_len;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 8192];
    while remaining != 0 {
        let len = remaining.min(buffer.len() as u64) as usize;
        reader.read_exact(&mut buffer[..len])?;
        digest.update(&buffer[..len]);
        remaining -= len as u64;
    }
    // Detect a length change after the bounded pass; never hash an unbounded
    // growing stream. Concurrent same-length mutation is excluded by contract.
    let actual = reader.seek(SeekFrom::End(0))?;
    if actual != expected_len {
        return Err(RegistryError::LengthMismatch {
            expected: expected_len,
            actual,
        });
    }
    let actual = format!("{:x}", digest.finalize());
    if actual != expected_sha {
        return Err(RegistryError::DigestMismatch {
            expected: expected_sha,
            actual,
        });
    }
    reader.seek(SeekFrom::Start(0))?;
    Ok(())
}
fn check_loaded(
    entry: &Checkpoint,
    model: &LoadedLlama,
    options: &LlamaLoadOptions,
) -> Result<(), RegistryError> {
    let expected = entry.dimensions();
    let c = model.weights.config();
    if (
        c.vocabulary,
        c.heads,
        c.kv_heads,
        c.head_width,
        c.hidden_width,
        c.layers,
        model.weights.embedding_width(),
        c.context as usize,
    ) != (
        entry.vocabulary() as usize,
        expected.attention_heads,
        expected.kv_heads,
        entry.head_dimension(),
        expected.feed_forward_length,
        expected.block_count,
        expected.embedding_length,
        options
            .context_limit
            .map_or(expected.context_length, |v| v as usize),
    ) {
        return Err(RegistryError::CatalogueMismatch("dimensions/context"));
    }
    if model.bos_token != Some(entry.bos_token()) || model.eos_token != Some(entry.eos_token()) {
        return Err(RegistryError::CatalogueMismatch("BOS/EOS"));
    }
    let policy = match (
        model.weights.sliding_window(),
        model.weights.gemma3_config(),
    ) {
        (None, None) => AttentionPolicy::FullCausal,
        (Some(window), None) => AttentionPolicy::Sliding { window },
        (None, Some(g)) => AttentionPolicy::Hybrid {
            window: g.sliding_window,
            full_interval: g.full_attention_interval,
        },
        _ => {
            return Err(RegistryError::CatalogueMismatch(
                "conflicting attention policies",
            ));
        }
    };
    if policy != entry.attention_policy() {
        return Err(RegistryError::CatalogueMismatch("attention policy"));
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, Error};
    const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    #[test]
    fn bounded_identity_verification_covers_vectors_rewinds_and_errors() {
        let mut c = Cursor::new(b"abc".to_vec());
        c.set_position(2);
        verify_identity(&mut c, 3, ABC).unwrap();
        assert_eq!(c.position(), 0);
        verify_identity(
            &mut Cursor::new(Vec::<u8>::new()),
            0,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        )
        .unwrap();
        assert!(matches!(
            verify_identity(&mut c, 2, ABC),
            Err(RegistryError::LengthMismatch {
                expected: 2,
                actual: 3
            })
        ));
        assert!(matches!(
            verify_identity(&mut Cursor::new(b"abd".to_vec()), 3, ABC),
            Err(RegistryError::DigestMismatch { .. })
        ));
        let data = vec![b'a'; 1_000_000];
        verify_identity(
            &mut Cursor::new(data),
            1_000_000,
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
        )
        .unwrap();
        struct Short {
            inner: Cursor<Vec<u8>>,
            fail: bool,
            grow: bool,
            ends: usize,
            largest: usize,
        }
        impl Read for Short {
            fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
                self.largest = self.largest.max(out.len());
                if self.fail {
                    return Err(Error::other("injected read error"));
                }
                let n = out.len().min(2);
                self.inner.read(&mut out[..n])
            }
        }
        impl Seek for Short {
            fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
                if matches!(pos, SeekFrom::End(0)) {
                    self.ends += 1;
                    if self.grow && self.ends == 2 {
                        self.inner.get_mut().push(0);
                    }
                }
                self.inner.seek(pos)
            }
        }
        let make = || Short {
            inner: Cursor::new(b"abc".to_vec()),
            fail: false,
            grow: false,
            ends: 0,
            largest: 0,
        };
        let mut short = make();
        verify_identity(&mut short, 3, ABC).unwrap();
        assert!(short.largest <= 8192);
        let mut broken = make();
        broken.fail = true;
        assert!(matches!(
            verify_identity(&mut broken, 3, ABC),
            Err(RegistryError::Io(_))
        ));
        let mut growing = make();
        growing.grow = true;
        assert!(matches!(
            verify_identity(&mut growing, 3, ABC),
            Err(RegistryError::LengthMismatch { actual: 4, .. })
        ));
    }
    #[test]
    fn exact_checkpoint_boundary_rejects_unknown_length_and_digest_before_parsing() {
        assert!(matches!(
            load_checkpoint(
                &mut Cursor::new(Vec::<u8>::new()),
                "missing",
                &LlamaLoadOptions::default()
            ),
            Err(RegistryError::UnknownCheckpoint)
        ));
        assert!(matches!(
            load_checkpoint(
                &mut Cursor::new(b"GGUF".to_vec()),
                "stories260k-f32",
                &LlamaLoadOptions::default()
            ),
            Err(RegistryError::LengthMismatch { .. })
        ));
        let bytes = vec![0; checkpoint("stories260k-f32").unwrap().file_len() as usize];
        assert!(matches!(
            load_checkpoint(
                &mut Cursor::new(bytes),
                "stories260k-f32",
                &LlamaLoadOptions::default()
            ),
            Err(RegistryError::DigestMismatch { .. })
        ));
    }
}
