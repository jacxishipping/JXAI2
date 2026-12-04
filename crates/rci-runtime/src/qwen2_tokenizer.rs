//! Metadata-only Qwen2 byte BPE adapter. Chat-template metadata is validated as
//! a string and exposed as inert text; no template is evaluated by this module.
pub use crate::llama_tokenizer::SpmLoadError as QwenTokenizerLoadError;
use rci_gguf::{GgufInfo, MetadataValue as M, ParseLimits};
use rci_tokenizer::{
    BpeLimits, BpeMerge, BpeToken, BpeTokenKind, EncodeOptions, Qwen2Bpe, SpecialTokens, TokenId,
    TokenizerError,
};
use std::collections::BTreeMap;
use std::io::{Read, Seek};
type Error = QwenTokenizerLoadError;
#[derive(Debug, Default)]
pub struct QwenTokenizerLoadOptions {
    pub parse_limits: ParseLimits,
    pub tokenizer_limits: BpeLimits,
}
#[derive(Debug)]
pub struct LoadedQwenTokenizer {
    pub tokenizer: Qwen2Bpe,
    pub add_bos: bool,
    pub add_eos: bool,
    pub chat_template: Option<String>,
}
impl LoadedQwenTokenizer {
    pub fn encode_options(&self, max_tokens: usize) -> EncodeOptions {
        EncodeOptions {
            add_bos: self.add_bos,
            add_eos: self.add_eos,
            max_tokens,
        }
    }
}
fn bad(key: &str) -> Error {
    Error::Metadata(key.into())
}
fn boolean(m: &BTreeMap<String, M>, key: &str, default: bool) -> Result<bool, Error> {
    match m.get(key) {
        None => Ok(default),
        Some(M::Bool(b)) => Ok(*b),
        _ => Err(bad(key)),
    }
}
fn id(m: &BTreeMap<String, M>, key: &str) -> Result<Option<TokenId>, Error> {
    match m.get(key) {
        None => Ok(None),
        Some(M::U32(n)) => Ok(Some(TokenId(*n))),
        _ => Err(bad(key)),
    }
}
fn array(m: &mut BTreeMap<String, M>, key: &str, kind: u32) -> Result<Vec<M>, Error> {
    match m.remove(key) {
        Some(M::Array {
            element_type,
            values,
        }) if element_type == kind => Ok(values),
        _ => Err(bad(key)),
    }
}
fn bound(resource: &'static str, required: usize, limit: usize) -> Result<(), Error> {
    if required > limit {
        Err(TokenizerError::ResourceLimit {
            resource,
            required,
            limit,
        }
        .into())
    } else {
        Ok(())
    }
}
/// Only tokenizer.ggml.model=gpt2 and pre=qwen2 are accepted. All arrays, merge
/// components, options, special IDs and retained capacities are checked. The
/// complete GGUF directory is parsed with independent ParseLimits; tensor
/// payloads are never read. Keep a file immutable when loading weights separately.
pub fn load_qwen2_bpe<R: Read + Seek>(
    reader: &mut R,
    options: &QwenTokenizerLoadOptions,
) -> Result<LoadedQwenTokenizer, Error> {
    let mut m = GgufInfo::read(reader, &options.parse_limits)?.metadata;
    for (key, expected) in [
        ("tokenizer.ggml.model", "gpt2"),
        ("tokenizer.ggml.pre", "qwen2"),
    ] {
        if !matches!(m.get(key), Some(M::String(s)) if s == expected) {
            return Err(Error::Unsupported(format!("expected {key}={expected}")));
        }
    }
    for key in m.keys().filter(|k| k.starts_with("tokenizer.")) {
        if !matches!(
            key.as_str(),
            "tokenizer.ggml.model"
                | "tokenizer.ggml.pre"
                | "tokenizer.ggml.tokens"
                | "tokenizer.ggml.token_type"
                | "tokenizer.ggml.merges"
                | "tokenizer.ggml.bos_token_id"
                | "tokenizer.ggml.eos_token_id"
                | "tokenizer.ggml.unknown_token_id"
                | "tokenizer.ggml.padding_token_id"
                | "tokenizer.ggml.add_bos_token"
                | "tokenizer.ggml.add_eos_token"
                | "tokenizer.ggml.add_space_prefix"
                | "tokenizer.ggml.remove_extra_whitespaces"
                | "tokenizer.ggml.clean_spaces"
                | "tokenizer.ggml.ignore_merges"
                | "tokenizer.chat_template"
        ) {
            return Err(Error::Unsupported(key.clone()));
        }
    }
    for key in [
        "tokenizer.ggml.add_space_prefix",
        "tokenizer.ggml.remove_extra_whitespaces",
        "tokenizer.ggml.clean_spaces",
        "tokenizer.ggml.ignore_merges",
    ] {
        if boolean(&m, key, false)? {
            return Err(Error::Unsupported(key.into()));
        }
    }
    let add_bos = boolean(&m, "tokenizer.ggml.add_bos_token", false)?;
    let add_eos = boolean(&m, "tokenizer.ggml.add_eos_token", false)?;
    let specials = SpecialTokens {
        bos: id(&m, "tokenizer.ggml.bos_token_id")?,
        eos: id(&m, "tokenizer.ggml.eos_token_id")?,
        unknown: id(&m, "tokenizer.ggml.unknown_token_id")?,
    };
    if (add_bos && specials.bos.is_none()) || (add_eos && specials.eos.is_none()) {
        return Err(bad("special insertion requires an explicit ID"));
    }
    let chat_template = match m.remove("tokenizer.chat_template") {
        None => None,
        Some(M::String(s)) => Some(s),
        _ => return Err(bad("tokenizer.chat_template")),
    };
    let pieces = array(&mut m, "tokenizer.ggml.tokens", 8)?;
    let kinds = array(&mut m, "tokenizer.ggml.token_type", 5)?;
    let raw_merges = array(&mut m, "tokenizer.ggml.merges", 8)?;
    if pieces.len() != kinds.len() {
        return Err(bad("tokenizer arrays must have identical lengths"));
    }
    let limits = options.tokenizer_limits;
    bound("vocabulary entries", pieces.len(), limits.max_vocabulary)?;
    bound("merge entries", raw_merges.len(), limits.max_merges)?;
    match m.get("tokenizer.ggml.padding_token_id") {
        None | Some(M::U32(u32::MAX)) => (),
        Some(M::U32(n)) if (*n as usize) < pieces.len() => (),
        _ => return Err(bad("tokenizer.ggml.padding_token_id")),
    }
    // Preflight retained record/piece payload before allocating typed vectors.
    // Qwen2Bpe rechecks actual allocated capacities after construction.
    let mut required = pieces
        .len()
        .checked_mul(std::mem::size_of::<BpeToken>() + std::mem::size_of::<usize>())
        .and_then(|n| n.checked_add(raw_merges.len().checked_mul(16)?))
        .ok_or(TokenizerError::ArithmeticOverflow)?;
    for (piece, kind) in pieces.iter().zip(&kinds) {
        let M::String(s) = piece else {
            return Err(bad("tokenizer.ggml.tokens"));
        };
        bound("piece bytes", s.len(), limits.max_piece_bytes)?;
        let extra =
            usize::from(matches!(kind, M::I32(2..=4)) || matches!(kind, M::I32(1)) && s == "</s>")
                * std::mem::size_of::<usize>();
        required = required
            .checked_add(s.capacity())
            .and_then(|n| n.checked_add(extra))
            .ok_or(TokenizerError::ArithmeticOverflow)?;
    }
    bound(
        "retained vocabulary bytes",
        required,
        limits.max_vocabulary_bytes,
    )?;
    let mut tokens = Vec::new();
    tokens
        .try_reserve_exact(pieces.len())
        .map_err(|_| TokenizerError::AllocationFailed)?;
    for (piece, kind) in pieces.into_iter().zip(kinds) {
        let M::String(piece) = piece else {
            return Err(bad("tokenizer.ggml.tokens"));
        };
        let kind = match kind {
            M::I32(1) if piece == "</s>" => BpeTokenKind::NormalControl,
            M::I32(1) => BpeTokenKind::Normal,
            M::I32(2) => BpeTokenKind::Unknown,
            M::I32(3) => BpeTokenKind::Control,
            M::I32(4) => BpeTokenKind::UserDefined,
            M::I32(5) => BpeTokenKind::Unused,
            _ => return Err(Error::Unsupported("Qwen BPE token type".into())),
        };
        tokens.push(BpeToken { piece, kind });
    }
    let mut index = Vec::new();
    index
        .try_reserve_exact(tokens.len())
        .map_err(|_| TokenizerError::AllocationFailed)?;
    index.extend(0..tokens.len());
    index.sort_unstable_by(|&a, &b| tokens[a].piece.cmp(&tokens[b].piece));
    let mut merges = Vec::new();
    merges
        .try_reserve_exact(raw_merges.len())
        .map_err(|_| TokenizerError::AllocationFailed)?;
    for merge in raw_merges {
        let M::String(s) = merge else {
            return Err(bad("tokenizer.ggml.merges"));
        };
        let (left, right) = s
            .split_once(' ')
            .filter(|(a, b)| !a.is_empty() && !b.is_empty() && !b.contains(' '))
            .ok_or_else(|| bad("merge must have two nonempty byte-alphabet components"))?;
        let find = |s: &str| {
            index
                .binary_search_by(|&i| tokens[i].piece.as_str().cmp(s))
                .map(|p| TokenId(index[p] as u32))
                .map_err(|_| bad("unknown merge component"))
        };
        merges.push(BpeMerge {
            left: find(left)?,
            right: find(right)?,
        });
    }
    drop(index);
    drop(m);
    let tokenizer = Qwen2Bpe::new(tokens, merges, specials, limits)?;
    Ok(LoadedQwenTokenizer {
        tokenizer,
        add_bos,
        add_eos,
        chat_template,
    })
}
