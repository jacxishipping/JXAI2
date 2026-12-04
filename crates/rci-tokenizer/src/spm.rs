//! Original Llama score-based SentencePiece BPE, with complete byte fallback.
//! This is not SentencePiece unigram, GPT-2 BPE, or a Unicode normalizer.
use crate::{
    DecodeOptions, EncodeOptions, SpecialTokens, TokenId, Tokenizer, TokenizerError, Vocabulary,
};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpmTokenKind {
    Normal,
    Unknown,
    Control,
    Byte,
}
#[derive(Debug, Clone)]
pub struct SpmToken {
    pub piece: String,
    pub score: f32,
    pub kind: SpmTokenKind,
}
#[derive(Debug, Clone, Copy)]
pub struct SpmLimits {
    pub max_vocabulary: usize,
    /// Actual retained vector/string capacities, excluding allocator bookkeeping.
    pub max_vocabulary_bytes: usize,
    pub max_piece_bytes: usize,
    pub max_input_bytes: usize,
}
impl Default for SpmLimits {
    fn default() -> Self {
        Self {
            max_vocabulary: 262144,
            max_vocabulary_bytes: 32 * 1024 * 1024,
            max_piece_bytes: 32768,
            max_input_bytes: 65536,
        }
    }
}
#[derive(Debug)]
pub struct SentencePieceBpe {
    vocabulary: Vocabulary,
    tokens: Vec<SpmToken>,
    index: Vec<usize>,
    bytes: [TokenId; 256],
    add_space_prefix: bool,
    limits: SpmLimits,
    retained_bytes: usize,
}
fn limit(resource: &'static str, required: usize, bound: usize) -> Result<(), TokenizerError> {
    if required > bound {
        Err(TokenizerError::ResourceLimit {
            resource,
            required,
            limit: bound,
        })
    } else {
        Ok(())
    }
}
fn allocation() -> TokenizerError {
    TokenizerError::AllocationFailed
}
fn invalid(reason: &'static str) -> TokenizerError {
    TokenizerError::InvalidVocabulary(reason)
}
fn byte_piece(piece: &str) -> Option<u8> {
    let b = piece.as_bytes();
    if b.len() != 6 || &b[..3] != b"<0x" || b[5] != b'>' {
        return None;
    }
    let nibble = |b| match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    };
    Some(nibble(b[3])? * 16 + nibble(b[4])?)
}
impl SentencePieceBpe {
    /// Takes ownership without copying piece strings. Every byte fallback must
    /// appear exactly once, all pieces must be unique, and scores must be finite.
    pub fn new(
        tokens: Vec<SpmToken>,
        specials: SpecialTokens,
        add_space_prefix: bool,
        limits: SpmLimits,
    ) -> Result<Self, TokenizerError> {
        limit("vocabulary entries", tokens.len(), limits.max_vocabulary)?;
        let size = u32::try_from(tokens.len()).map_err(|_| TokenizerError::ArithmeticOverflow)?;
        let vocabulary = Vocabulary::new(size, specials)?;
        let mut retained = tokens
            .capacity()
            .checked_mul(std::mem::size_of::<SpmToken>())
            .ok_or(TokenizerError::ArithmeticOverflow)?;
        let mut bytes = [None; 256];
        let mut unknown = None;
        for (id, token) in tokens.iter().enumerate() {
            if token.piece.is_empty() || !token.score.is_finite() {
                return Err(invalid("empty piece or nonfinite score"));
            }
            limit("piece bytes", token.piece.len(), limits.max_piece_bytes)?;
            retained = retained
                .checked_add(token.piece.capacity())
                .ok_or(TokenizerError::ArithmeticOverflow)?;
            if token.kind == SpmTokenKind::Byte {
                let byte = byte_piece(&token.piece)
                    .ok_or_else(|| invalid("byte piece must be <0xXX> with uppercase hex"))?;
                if bytes[usize::from(byte)]
                    .replace(TokenId(id as u32))
                    .is_some()
                {
                    return Err(invalid("duplicate byte fallback"));
                }
            }
            if token.kind == SpmTokenKind::Unknown && unknown.replace(TokenId(id as u32)).is_some()
            {
                return Err(invalid("multiple unknown tokens"));
            }
        }
        if bytes.contains(&None) {
            return Err(invalid("all 256 byte fallbacks are required"));
        }
        if unknown != specials.unknown {
            return Err(invalid("unknown ID must identify the unique unknown token"));
        }
        for id in [specials.bos, specials.eos].into_iter().flatten() {
            if tokens[id.0 as usize].kind != SpmTokenKind::Control {
                return Err(invalid("BOS/EOS must be control tokens"));
            }
        }
        let expected = retained
            .checked_add(
                tokens
                    .len()
                    .checked_mul(std::mem::size_of::<usize>())
                    .ok_or(TokenizerError::ArithmeticOverflow)?,
            )
            .ok_or(TokenizerError::ArithmeticOverflow)?;
        limit(
            "retained vocabulary bytes",
            expected,
            limits.max_vocabulary_bytes,
        )?;
        let mut index = Vec::new();
        index
            .try_reserve_exact(tokens.len())
            .map_err(|_| allocation())?;
        index.extend(0..tokens.len());
        retained = retained
            .checked_add(
                index
                    .capacity()
                    .checked_mul(std::mem::size_of::<usize>())
                    .ok_or(TokenizerError::ArithmeticOverflow)?,
            )
            .ok_or(TokenizerError::ArithmeticOverflow)?;
        limit(
            "retained vocabulary bytes",
            retained,
            limits.max_vocabulary_bytes,
        )?;
        index.sort_unstable_by(|&a, &b| tokens[a].piece.cmp(&tokens[b].piece));
        if index
            .windows(2)
            .any(|p| tokens[p[0]].piece == tokens[p[1]].piece)
        {
            return Err(invalid("duplicate vocabulary piece"));
        }
        Ok(Self {
            vocabulary,
            tokens,
            index,
            bytes: bytes.map(Option::unwrap),
            add_space_prefix,
            limits,
            retained_bytes: retained,
        })
    }
    pub fn token(&self, id: TokenId) -> Result<&SpmToken, TokenizerError> {
        self.tokens
            .get(id.0 as usize)
            .ok_or(TokenizerError::InvalidToken { index: None, id })
    }
    pub fn retained_payload_bytes(&self) -> usize {
        self.retained_bytes
    }
    pub fn add_space_prefix(&self) -> bool {
        self.add_space_prefix
    }
    fn lookup(&self, piece: &str) -> Option<usize> {
        self.index
            .binary_search_by(|&i| self.tokens[i].piece.as_str().cmp(piece))
            .ok()
            .map(|i| self.index[i])
    }
    fn candidate(
        &self,
        left: usize,
        right: usize,
        symbols: &[Symbol],
        text: &str,
    ) -> Option<Merge> {
        let size = symbols[left].len + symbols[right].len;
        let id = self.lookup(&text[symbols[left].start..symbols[left].start + size])?;
        Some(Merge {
            left,
            right,
            size,
            score: self.tokens[id].score,
        })
    }
    /// Decode arbitrary token bytes, including incomplete UTF-8. Leading-space
    /// removal applies only to the first token's rendered piece, as in original
    /// Llama detokenization. Disable it when decoding continuation-only tokens.
    pub fn decode_bytes(
        &self,
        ids: &[TokenId],
        options: DecodeOptions,
        remove_leading_space: bool,
    ) -> Result<Vec<u8>, TokenizerError> {
        self.vocabulary.validate(ids, options.max_tokens)?;
        let visit = |emit: &mut dyn FnMut(u8)| {
            for (index, id) in ids.iter().enumerate() {
                let token = &self.tokens[id.0 as usize];
                let mut first = index == 0 && remove_leading_space;
                let mut output = |byte| {
                    if !(first && byte == b' ') {
                        emit(byte);
                    }
                    first = false;
                };
                match token.kind {
                    SpmTokenKind::Control | SpmTokenKind::Unknown
                        if options.skip_special_tokens => {}
                    SpmTokenKind::Byte => {
                        output(byte_piece(&token.piece).expect("validated byte piece"))
                    }
                    SpmTokenKind::Normal => {
                        for ch in token.piece.chars() {
                            if ch == '\u{2581}' {
                                output(b' ');
                            } else {
                                for b in ch.encode_utf8(&mut [0; 4]).bytes() {
                                    output(b);
                                }
                            }
                        }
                    }
                    _ => {
                        for b in token.piece.bytes() {
                            output(b);
                        }
                    }
                }
            }
        };
        let mut count = 0usize;
        let mut overflow = false;
        visit(&mut |_| match count.checked_add(1) {
            Some(n) => count = n,
            None => overflow = true,
        });
        if overflow {
            return Err(TokenizerError::ArithmeticOverflow);
        }
        if count > options.max_bytes {
            return Err(TokenizerError::ByteLimit {
                required: count,
                limit: options.max_bytes,
            });
        }
        let mut out = Vec::new();
        out.try_reserve_exact(count).map_err(|_| allocation())?;
        visit(&mut |b| out.push(b));
        Ok(out)
    }
}
#[derive(Debug)]
struct Symbol {
    start: usize,
    len: usize,
    prev: Option<usize>,
    next: Option<usize>,
}
#[derive(Debug, Clone, Copy)]
struct Merge {
    left: usize,
    right: usize,
    size: usize,
    score: f32,
}
impl PartialEq for Merge {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Merge {}
impl PartialOrd for Merge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Merge {
    fn cmp(&self, other: &Self) -> Ordering {
        // Finite scores are validated. +/- zero compare equal, as in the C
        // reference. On equal score the leftmost pair wins.
        self.score
            .partial_cmp(&other.score)
            .expect("finite score")
            .then_with(|| other.left.cmp(&self.left))
    }
}
impl Tokenizer for SentencePieceBpe {
    fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }
    fn encode(&self, input: &str, options: EncodeOptions) -> Result<Vec<TokenId>, TokenizerError> {
        limit("input bytes", input.len(), self.limits.max_input_bytes)?;
        let bos = if options.add_bos {
            Some(
                self.vocabulary
                    .specials()
                    .bos
                    .ok_or(TokenizerError::MissingSpecial("BOS"))?,
            )
        } else {
            None
        };
        let eos = if options.add_eos {
            Some(
                self.vocabulary
                    .specials()
                    .eos
                    .ok_or(TokenizerError::MissingSpecial("EOS"))?,
            )
        } else {
            None
        };
        let prefix = self.add_space_prefix && !input.is_empty();
        let normalized_bytes = input
            .len()
            .checked_add(
                input
                    .bytes()
                    .filter(|&b| b == b' ')
                    .count()
                    .checked_mul(2)
                    .ok_or(TokenizerError::ArithmeticOverflow)?,
            )
            .and_then(|n| n.checked_add(if prefix { 3 } else { 0 }))
            .ok_or(TokenizerError::ArithmeticOverflow)?;
        let mut text = String::new();
        text.try_reserve_exact(normalized_bytes)
            .map_err(|_| allocation())?;
        if prefix {
            text.push('\u{2581}');
        }
        for ch in input.chars() {
            text.push(if ch == ' ' { '\u{2581}' } else { ch });
        }
        let symbol_count = text.chars().count();
        let mut symbols = Vec::new();
        symbols
            .try_reserve_exact(symbol_count)
            .map_err(|_| allocation())?;
        for (index, (start, ch)) in text.char_indices().enumerate() {
            symbols.push(Symbol {
                start,
                len: ch.len_utf8(),
                prev: index.checked_sub(1),
                next: (index + 1 < symbol_count).then_some(index + 1),
            });
        }
        // At most n-1 initial pairs and two new pairs per successful merge.
        // Reserve this upper bound so all subsequent queue pushes are infallible.
        let queue_bound = symbol_count
            .checked_mul(3)
            .ok_or(TokenizerError::ArithmeticOverflow)?;
        let mut queue = BinaryHeap::new();
        queue
            .try_reserve_exact(queue_bound)
            .map_err(|_| allocation())?;
        for right in 1..symbol_count {
            if let Some(pair) = self.candidate(right - 1, right, &symbols, &text) {
                queue.push(pair);
            }
        }
        while let Some(pair) = queue.pop() {
            let left = &symbols[pair.left];
            let right = &symbols[pair.right];
            if left.len == 0
                || right.len == 0
                || left.next != Some(pair.right)
                || left.len + right.len != pair.size
            {
                continue;
            }
            let next = right.next;
            symbols[pair.left].len = pair.size;
            symbols[pair.left].next = next;
            symbols[pair.right].len = 0;
            if let Some(next) = next {
                symbols[next].prev = Some(pair.left);
            }
            if let Some(prev) = symbols[pair.left].prev {
                if let Some(pair) = self.candidate(prev, pair.left, &symbols, &text) {
                    queue.push(pair);
                }
            }
            if let Some(next) = next {
                if let Some(pair) = self.candidate(pair.left, next, &symbols, &text) {
                    queue.push(pair);
                }
            }
        }
        let mut count = usize::from(bos.is_some()) + usize::from(eos.is_some());
        for symbol in symbols.iter().filter(|s| s.len != 0) {
            let piece = &text[symbol.start..symbol.start + symbol.len];
            count = count
                .checked_add(if self.lookup(piece).is_some() {
                    1
                } else {
                    piece.len()
                })
                .ok_or(TokenizerError::ArithmeticOverflow)?;
        }
        if count > options.max_tokens {
            return Err(TokenizerError::TokenLimit {
                required: count,
                limit: options.max_tokens,
            });
        }
        let mut out = Vec::new();
        out.try_reserve_exact(count).map_err(|_| allocation())?;
        if let Some(bos) = bos {
            out.push(bos);
        }
        for symbol in symbols.iter().filter(|s| s.len != 0) {
            let piece = &text[symbol.start..symbol.start + symbol.len];
            if let Some(id) = self.lookup(piece) {
                out.push(TokenId(id as u32));
            } else {
                out.extend(piece.bytes().map(|b| self.bytes[usize::from(b)]));
            }
        }
        if let Some(eos) = eos {
            out.push(eos);
        }
        Ok(out)
    }
    fn decode(&self, ids: &[TokenId], options: DecodeOptions) -> Result<String, TokenizerError> {
        String::from_utf8(self.decode_bytes(ids, options, self.add_space_prefix)?)
            .map_err(|_| TokenizerError::InvalidUtf8)
    }
}
