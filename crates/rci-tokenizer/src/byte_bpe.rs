//! Byte-level ranked BPE with a selectable pinned pretokenizer. Two profiles are
//! implemented: `Qwen2` (the pinned Qwen2 split regex, numbers are single digits)
//! and `Llama3` (the GPT-style Llama 3 split regex, numbers group up to three
//! digits). No normalization, chat template, or lossy UTF-8 repair is applied.
//! Unicode classification uses checked-in ranges generated from the qualified
//! reference, not host tables.
use crate::{
    DecodeOptions, EncodeOptions, SpecialTokens, TokenId, Tokenizer, TokenizerError, Vocabulary,
};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
type MergeQueue = BinaryHeap<Reverse<(u32, usize, usize, u32, u32, u32)>>;
mod unicode;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BpeTokenKind {
    Normal,
    /// Normal merge participant also treated as control for parsing/rendering.
    /// Used for the pinned reference's Qwen `</s>` attribute overlay.
    NormalControl,
    Unknown,
    Control,
    UserDefined,
    Unused,
}
#[derive(Debug, Clone)]
pub struct BpeToken {
    pub piece: String,
    pub kind: BpeTokenKind,
}
/// The array position is the merge rank. Both IDs and their concatenation must
/// identify normal tokens; token IDs themselves do not determine merge order.
#[derive(Debug, Clone, Copy)]
pub struct BpeMerge {
    pub left: TokenId,
    pub right: TokenId,
}
#[derive(Debug, Clone, Copy)]
pub struct BpeLimits {
    pub max_vocabulary: usize,
    pub max_merges: usize,
    pub max_special_tokens: usize,
    /// Actual retained vector/string capacities, excluding allocator metadata
    /// and fixed-size inline fields/static Unicode tables.
    pub max_vocabulary_bytes: usize,
    pub max_piece_bytes: usize,
    pub max_input_bytes: usize,
}
impl Default for BpeLimits {
    fn default() -> Self {
        Self {
            max_vocabulary: 262144,
            max_merges: 524288,
            max_special_tokens: 256,
            max_vocabulary_bytes: 64 * 1024 * 1024,
            max_piece_bytes: 32768,
            max_input_bytes: 65536,
        }
    }
}
#[derive(Debug, Clone, Copy)]
struct Ranked {
    left: u32,
    right: u32,
    rank: u32,
    output: u32,
}
/// Selects the pretokenizer split rules applied before BPE merges. Both profiles
/// use the GPT-2 reversible byte alphabet and the same ranked merge algorithm;
/// they differ only in the pinned split regex.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pretokenizer {
    /// `\p{N}`: every Unicode number is one pretoken.
    Qwen2,
    /// `\p{N}{1,3}`: number runs are split into groups of at most three.
    Llama3,
}

#[derive(Debug)]
pub struct ByteBpe {
    vocabulary: Vocabulary,
    tokens: Vec<BpeToken>,
    index: Vec<usize>,
    merges: Vec<Ranked>,
    special_index: Vec<usize>,
    bytes: [TokenId; 256],
    limits: BpeLimits,
    pretokenizer: Pretokenizer,
    retained_bytes: usize,
}
fn invalid(reason: &'static str) -> TokenizerError {
    TokenizerError::InvalidVocabulary(reason)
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
fn reserve<T>(v: &mut Vec<T>, count: usize) -> Result<(), TokenizerError> {
    v.try_reserve_exact(count)
        .map_err(|_| TokenizerError::AllocationFailed)
}
fn add(a: usize, b: usize) -> Result<usize, TokenizerError> {
    a.checked_add(b).ok_or(TokenizerError::ArithmeticOverflow)
}
fn capacity<T>(v: &Vec<T>) -> Result<usize, TokenizerError> {
    v.capacity()
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(TokenizerError::ArithmeticOverflow)
}
/// GPT-2's reversible byte alphabet, including the 68 non-printable-byte code
/// points above U+00FF. It is unrelated to Unicode normalization.
fn byte_char(byte: u8) -> char {
    if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
        return char::from(byte);
    }
    let earlier = (0..byte)
        .filter(|b| !matches!(b, 33..=126 | 161..=172 | 174..=255))
        .count();
    char::from_u32(256 + earlier as u32).expect("byte alphabet")
}
fn char_byte(c: char) -> Option<u8> {
    let n = c as u32;
    if matches!(n, 33..=126 | 161..=172 | 174..=255) {
        return Some(n as u8);
    }
    if !(256..324).contains(&n) {
        return None;
    }
    (0..=255)
        .filter(|b| !matches!(b, 33..=126 | 161..=172 | 174..=255))
        .nth((n - 256) as usize)
}
impl ByteBpe {
    /// Builds a Qwen2-profile tokenizer.
    pub fn new(
        tokens: Vec<BpeToken>,
        merges: Vec<BpeMerge>,
        specials: SpecialTokens,
        limits: BpeLimits,
    ) -> Result<Self, TokenizerError> {
        Self::new_with_pretokenizer(tokens, merges, specials, limits, Pretokenizer::Qwen2)
    }
    pub fn new_with_pretokenizer(
        tokens: Vec<BpeToken>,
        merges: Vec<BpeMerge>,
        specials: SpecialTokens,
        limits: BpeLimits,
        pretokenizer: Pretokenizer,
    ) -> Result<Self, TokenizerError> {
        limit("vocabulary entries", tokens.len(), limits.max_vocabulary)?;
        limit("merge entries", merges.len(), limits.max_merges)?;
        let size = u32::try_from(tokens.len()).map_err(|_| TokenizerError::ArithmeticOverflow)?;
        let vocabulary = Vocabulary::new(size, specials)?;
        let mut retained = capacity(&tokens)?;
        let mut unknown = None;
        let mut special_count = 0;
        for (id, t) in tokens.iter().enumerate() {
            if t.piece.is_empty() {
                return Err(invalid("empty BPE piece"));
            }
            limit("piece bytes", t.piece.len(), limits.max_piece_bytes)?;
            retained = add(retained, t.piece.capacity())?;
            if matches!(t.kind, BpeTokenKind::Normal | BpeTokenKind::NormalControl)
                && t.piece.chars().any(|c| char_byte(c).is_none())
            {
                return Err(invalid("normal BPE piece is outside the byte alphabet"));
            }
            if t.kind == BpeTokenKind::Unknown && unknown.replace(TokenId(id as u32)).is_some() {
                return Err(invalid("multiple unknown tokens"));
            }
            special_count += usize::from(matches!(
                t.kind,
                BpeTokenKind::NormalControl
                    | BpeTokenKind::Control
                    | BpeTokenKind::UserDefined
                    | BpeTokenKind::Unknown
            ));
        }
        limit("special entries", special_count, limits.max_special_tokens)?;
        if unknown != specials.unknown {
            return Err(invalid("unknown ID must identify the unique unknown token"));
        }
        for id in [specials.bos, specials.eos].into_iter().flatten() {
            if !matches!(
                tokens[id.0 as usize].kind,
                BpeTokenKind::Control | BpeTokenKind::NormalControl
            ) {
                return Err(invalid("BOS/EOS must be control tokens"));
            }
        }
        let records = tokens
            .len()
            .checked_mul(std::mem::size_of::<usize>())
            .and_then(|n| n.checked_add(merges.len().checked_mul(std::mem::size_of::<Ranked>())?))
            .and_then(|n| n.checked_add(special_count.checked_mul(std::mem::size_of::<usize>())?))
            .ok_or(TokenizerError::ArithmeticOverflow)?;
        limit(
            "retained vocabulary bytes",
            add(retained, records)?,
            limits.max_vocabulary_bytes,
        )?;
        let mut index = Vec::new();
        reserve(&mut index, tokens.len())?;
        index.extend(0..tokens.len());
        index.sort_unstable_by(|&a, &b| tokens[a].piece.cmp(&tokens[b].piece));
        if index
            .windows(2)
            .any(|p| tokens[p[0]].piece == tokens[p[1]].piece)
        {
            return Err(invalid("duplicate BPE piece"));
        }
        let mut bytes = [TokenId(0); 256];
        for (b, id) in bytes.iter_mut().enumerate() {
            let mut buf = [0; 4];
            let piece = byte_char(b as u8).encode_utf8(&mut buf);
            let pos = index
                .binary_search_by(|&i| tokens[i].piece.as_str().cmp(piece))
                .map_err(|_| invalid("all 256 normal byte tokens are required"))?;
            let i = index[pos];
            if !matches!(
                tokens[i].kind,
                BpeTokenKind::Normal | BpeTokenKind::NormalControl
            ) {
                return Err(invalid("byte alphabet entries must be normal tokens"));
            }
            *id = TokenId(i as u32);
        }
        let mut ranked = Vec::new();
        reserve(&mut ranked, merges.len())?;
        for (rank, merge) in merges.iter().enumerate() {
            let l = tokens
                .get(merge.left.0 as usize)
                .filter(|t| matches!(t.kind, BpeTokenKind::Normal | BpeTokenKind::NormalControl))
                .ok_or_else(|| invalid("merge left must be a normal token"))?;
            let r = tokens
                .get(merge.right.0 as usize)
                .filter(|t| matches!(t.kind, BpeTokenKind::Normal | BpeTokenKind::NormalControl))
                .ok_or_else(|| invalid("merge right must be a normal token"))?;
            let p = index
                .binary_search_by(|&i| {
                    tokens[i]
                        .piece
                        .bytes()
                        .cmp(l.piece.bytes().chain(r.piece.bytes()))
                })
                .map_err(|_| invalid("merge output is missing"))?;
            let out = index[p];
            if !matches!(
                tokens[out].kind,
                BpeTokenKind::Normal | BpeTokenKind::NormalControl
            ) {
                return Err(invalid("merge output must be normal"));
            }
            ranked.push(Ranked {
                left: merge.left.0,
                right: merge.right.0,
                rank: u32::try_from(rank).map_err(|_| TokenizerError::ArithmeticOverflow)?,
                output: out as u32,
            });
        }
        ranked.sort_unstable_by_key(|m| (m.left, m.right));
        if ranked
            .windows(2)
            .any(|p| (p[0].left, p[0].right) == (p[1].left, p[1].right))
        {
            return Err(invalid("duplicate BPE merge pair"));
        }
        let mut special_index = Vec::new();
        reserve(&mut special_index, special_count)?;
        special_index.extend(tokens.iter().enumerate().filter_map(|(i, t)| {
            matches!(
                t.kind,
                BpeTokenKind::NormalControl
                    | BpeTokenKind::Control
                    | BpeTokenKind::UserDefined
                    | BpeTokenKind::Unknown
            )
            .then_some(i)
        }));
        special_index.sort_unstable_by(|&a, &b| {
            tokens[b]
                .piece
                .len()
                .cmp(&tokens[a].piece.len())
                .then(a.cmp(&b))
        });
        retained = add(
            add(add(retained, capacity(&index)?)?, capacity(&ranked)?)?,
            capacity(&special_index)?,
        )?;
        limit(
            "retained vocabulary bytes",
            retained,
            limits.max_vocabulary_bytes,
        )?;
        Ok(Self {
            vocabulary,
            tokens,
            index,
            merges: ranked,
            special_index,
            bytes,
            limits,
            pretokenizer,
            retained_bytes: retained,
        })
    }
    pub fn token(&self, id: TokenId) -> Result<&BpeToken, TokenizerError> {
        self.tokens
            .get(id.0 as usize)
            .ok_or(TokenizerError::InvalidToken { index: None, id })
    }
    /// Lookup a GGUF merge component without copying the vocabulary string.
    pub fn find_token(&self, piece: &str) -> Option<TokenId> {
        self.index
            .binary_search_by(|&i| self.tokens[i].piece.as_str().cmp(piece))
            .ok()
            .map(|p| TokenId(self.index[p] as u32))
    }
    pub fn retained_payload_bytes(&self) -> usize {
        self.retained_bytes
    }
    /// Trait encoding uses parse_special=false: user-defined strings are still
    /// recognized, control/unknown spellings remain ordinary text. Explicitly
    /// opt in here to recognize control strings (e.g. a preformatted chat prompt).
    /// Equal-length overlapping specials use ascending token ID as tie-breaker.
    pub fn encode_with_specials(
        &self,
        text: &str,
        options: EncodeOptions,
        parse_special: bool,
    ) -> Result<Vec<TokenId>, TokenizerError> {
        limit("input bytes", text.len(), self.limits.max_input_bytes)?;
        if options.add_bos && self.vocabulary.specials().bos.is_none() {
            return Err(TokenizerError::MissingSpecial("BOS"));
        }
        if options.add_eos && self.vocabulary.specials().eos.is_none() {
            return Err(TokenizerError::MissingSpecial("EOS"));
        }
        let max = add(text.len(), 1)?;
        let mut fragments = Vec::new();
        reserve(&mut fragments, max)?;
        fragments.push(Fragment::Text(0, text.len()));
        let mut next = Vec::new();
        reserve(&mut next, max)?;
        for &id in &self.special_index {
            if !parse_special && self.tokens[id].kind != BpeTokenKind::UserDefined {
                continue;
            }
            let piece = &self.tokens[id].piece;
            next.clear();
            for f in fragments.drain(..) {
                match f {
                    Fragment::Special(_) => next.push(f),
                    Fragment::Text(mut start, end) => {
                        while let Some(offset) = text[start..end].find(piece) {
                            let pos = start + offset;
                            if start < pos {
                                next.push(Fragment::Text(start, pos));
                            }
                            next.push(Fragment::Special(TokenId(id as u32)));
                            start = pos + piece.len();
                        }
                        if start < end {
                            next.push(Fragment::Text(start, end));
                        }
                    }
                }
            }
            std::mem::swap(&mut fragments, &mut next);
        }
        let mut output = Vec::new();
        reserve(
            &mut output,
            add(
                text.len(),
                usize::from(options.add_bos) + usize::from(options.add_eos),
            )?,
        )?;
        if options.add_bos {
            output.push(self.vocabulary.specials().bos.expect("validated BOS"));
        }
        for f in fragments {
            match f {
                Fragment::Special(id) => output.push(id),
                Fragment::Text(a, b) => self.encode_text(&text[a..b], &mut output)?,
            }
        }
        if options.add_eos {
            output.push(self.vocabulary.specials().eos.expect("validated EOS"));
        }
        self.vocabulary.validate(&output, options.max_tokens)?;
        Ok(output)
    }
    fn encode_text(&self, text: &str, output: &mut Vec<TokenId>) -> Result<(), TokenizerError> {
        let mut chars = Vec::new();
        reserve(&mut chars, add(text.len(), 1)?)?;
        chars.extend(text.char_indices());
        chars.push((text.len(), '\0'));
        let n = chars.len() - 1;
        let mut pos = 0;
        while pos < n {
            let end = word_end(self.pretokenizer, &chars[..n], pos);
            self.encode_word(&text.as_bytes()[chars[pos].0..chars[end].0], output)?;
            pos = end;
        }
        Ok(())
    }
    fn rank(&self, left: u32, right: u32) -> Option<Ranked> {
        self.merges
            .binary_search_by_key(&(left, right), |r| (r.left, r.right))
            .ok()
            .map(|p| self.merges[p])
    }
    fn encode_word(&self, word: &[u8], output: &mut Vec<TokenId>) -> Result<(), TokenizerError> {
        let mut nodes = Vec::new();
        reserve(&mut nodes, word.len())?;
        for (i, &b) in word.iter().enumerate() {
            nodes.push(Node {
                id: self.bytes[b as usize].0,
                prev: i.checked_sub(1),
                next: (i + 1 < word.len()).then_some(i + 1),
                alive: true,
            });
        }
        // At most n-1 initial pairs and two insertions per successful merge.
        let bound = word
            .len()
            .checked_mul(3)
            .ok_or(TokenizerError::ArithmeticOverflow)?;
        let mut queue = BinaryHeap::new();
        queue
            .try_reserve_exact(bound)
            .map_err(|_| TokenizerError::AllocationFailed)?;
        let enqueue = |a: usize, b: usize, nodes: &[Node], queue: &mut MergeQueue| {
            if let Some(r) = self.rank(nodes[a].id, nodes[b].id) {
                queue.push(Reverse((r.rank, a, b, r.left, r.right, r.output)));
            }
        };
        for b in 1..nodes.len() {
            enqueue(b - 1, b, &nodes, &mut queue);
        }
        while let Some(Reverse((_, a, b, l, r, out))) = queue.pop() {
            if !nodes[a].alive
                || !nodes[b].alive
                || nodes[a].next != Some(b)
                || nodes[a].id != l
                || nodes[b].id != r
            {
                continue;
            }
            nodes[a].id = out;
            nodes[a].next = nodes[b].next;
            nodes[b].alive = false;
            if let Some(next) = nodes[a].next {
                nodes[next].prev = Some(a);
                enqueue(a, next, &nodes, &mut queue);
            }
            if let Some(prev) = nodes[a].prev {
                enqueue(prev, a, &nodes, &mut queue);
            }
        }
        output.extend(nodes.iter().filter(|n| n.alive).map(|n| TokenId(n.id)));
        Ok(())
    }
    /// Preserve arbitrary token bytes, including incomplete UTF-8. Control and
    /// unknown tokens obey skip_special_tokens; user-defined tokens always
    /// render literally, and unused tokens render zero bytes, as in reference.
    pub fn decode_bytes(
        &self,
        ids: &[TokenId],
        options: DecodeOptions,
    ) -> Result<Vec<u8>, TokenizerError> {
        self.vocabulary.validate(ids, options.max_tokens)?;
        let mut count = 0;
        for &id in ids {
            let t = &self.tokens[id.0 as usize];
            count = add(
                count,
                match t.kind {
                    BpeTokenKind::Unused => 0,
                    BpeTokenKind::NormalControl | BpeTokenKind::Control | BpeTokenKind::Unknown
                        if options.skip_special_tokens =>
                    {
                        0
                    }
                    BpeTokenKind::Normal => t.piece.chars().count(),
                    _ => t.piece.len(),
                },
            )?;
        }
        if count > options.max_bytes {
            return Err(TokenizerError::ByteLimit {
                required: count,
                limit: options.max_bytes,
            });
        }
        let mut out = Vec::new();
        reserve(&mut out, count)?;
        for &id in ids {
            let t = &self.tokens[id.0 as usize];
            match t.kind {
                BpeTokenKind::Unused => (),
                BpeTokenKind::NormalControl | BpeTokenKind::Control | BpeTokenKind::Unknown
                    if options.skip_special_tokens => {}
                BpeTokenKind::Normal => out.extend(
                    t.piece
                        .chars()
                        .map(|c| char_byte(c).expect("validated byte alphabet")),
                ),
                _ => out.extend_from_slice(t.piece.as_bytes()),
            }
        }
        Ok(out)
    }
}
impl Tokenizer for ByteBpe {
    fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }
    fn encode(&self, text: &str, options: EncodeOptions) -> Result<Vec<TokenId>, TokenizerError> {
        self.encode_with_specials(text, options, false)
    }
    fn decode(&self, ids: &[TokenId], options: DecodeOptions) -> Result<String, TokenizerError> {
        String::from_utf8(self.decode_bytes(ids, options)?).map_err(|_| TokenizerError::InvalidUtf8)
    }
}
#[derive(Debug, Clone, Copy)]
enum Fragment {
    Text(usize, usize),
    Special(TokenId),
}
struct Node {
    id: u32,
    prev: Option<usize>,
    next: Option<usize>,
    alive: bool,
}
// Ordered alternatives of the pinned Qwen2 regular expression, evaluated over
// scalar values with explicit Unicode categories. No regex engine/backtracking.
fn word_end(pretokenizer: Pretokenizer, chars: &[(usize, char)], start: usize) -> usize {
    let n = chars.len();
    let c = chars[start].1;
    let at = |p: usize| chars.get(p).map(|c| c.1);
    let flags = |p: usize| at(p).map(unicode::flags).unwrap_or(0);
    let letter = |p: usize| flags(p) & 1 != 0;
    let number = |p: usize| flags(p) & 2 != 0;
    let space = |p: usize| flags(p) & 4 != 0;
    if c == '\'' {
        let lower = |p| at(p).map(unicode::contraction_lower);
        if matches!(lower(start + 1), Some('s' | 't' | 'm' | 'd')) {
            return start + 2;
        }
        if matches!(
            (lower(start + 1), lower(start + 2)),
            (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l'))
        ) {
            return start + 3;
        }
    }
    if !matches!(c, '\r' | '\n') && !number(start) && (letter(start) || letter(start + 1)) {
        let mut end = start + 1;
        while letter(end) {
            end += 1;
        }
        return end;
    }
    if number(start) {
        // `\p{N}` (Qwen2) vs `\p{N}{1,3}` (Llama 3): the latter groups up to
        // three consecutive numbers into one pretoken.
        if pretokenizer == Pretokenizer::Llama3 {
            let mut end = start + 1;
            while end < n && end - start < 3 && number(end) {
                end += 1;
            }
            return end;
        }
        return start + 1;
    }
    let punct = |p| p < n && !space(p) && !letter(p) && !number(p);
    let p = start + usize::from(c == ' ');
    if punct(p) {
        let mut end = p + 1;
        while punct(end) {
            end += 1;
        }
        while matches!(at(end), Some('\r' | '\n')) {
            end += 1;
        }
        return end;
    }
    let mut end = start;
    let mut newline = None;
    while space(end) {
        if matches!(at(end), Some('\r' | '\n')) {
            newline = Some(end + 1);
        }
        end += 1;
    }
    if let Some(end) = newline {
        return end;
    }
    if end > start + 1 && end < n {
        return end - 1;
    }
    if end > start {
        return end;
    }
    start + 1
}
