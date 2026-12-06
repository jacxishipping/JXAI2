//! Bounded chat-template rendering for GGUF `tokenizer.chat_template` strings.
//!
//! Templates are data, never code: this is a deliberately small Jinja subset
//! implemented here, not a general Jinja engine. Anything outside the subset is
//! rejected with a typed error carrying a byte offset into the template; no
//! construct is silently dropped, approximated or executed.
//!
//! # Supported subset
//!
//! Delimiters: `{{ expression }}`, `{% statement %}`, `{# comment #}`, each with
//! Jinja whitespace control (`{{-`, `-}}`, `{%-`, `-%}`, `{#-`, `-#}`), which
//! trims adjacent whitespace in the rendered output.
//!
//! Statements:
//!
//! - `{% if expr %}`, `{% elif expr %}`, `{% else %}`, `{% endif %}`
//! - `{% for name in messages %}`, `{% endfor %}` — the iterable must evaluate
//!   to a list; each iteration defines `name` and `loop` with `index0`, `index`,
//!   `first` and `last`
//! - `{% set name = expr %}` — assigns in the current scope
//!
//! Expressions, from lowest to highest precedence:
//!
//! - `or`, `and`, `not`
//! - `==`, `!=` (equality is type-exact; different types compare unequal)
//! - `+` (string concatenation for two strings, integer addition for two
//!   integers; mixed operands are rejected)
//! - `|` with the single supported filter `trim`
//! - literals: single- or double-quoted strings with `\n`, `\r`, `\t`, `\\`,
//!   `\'`, `\"`; decimal integers; `true`/`false` (and `True`/`False`)
//! - variables and paths: `ident`, `ident.name`, `ident[expr]` (string keys on
//!   maps, integer indices on lists), and parentheses
//!
//! `{{ }}` prints strings directly and stringifies integers and booleans;
//! rendering a list or map is rejected instead of printing a debug form.
//!
//! Variables available to a template are exactly `messages` (a list of maps with
//! `role` and `content`), `add_generation_prompt`, `bos_token`, `eos_token`, the
//! loop variable inside `for`, `loop`, and names introduced by `{% set %}`.
//!
//! # Explicit exclusions
//!
//! Rejected rather than approximated: every other tag (`macro`, `call`, `filter`,
//! `include`, `import`, `raw`, `with`, `block`, `extends`, `do`, ...); every
//! other filter; function calls such as `raise_exception(...)`; attribute
//! access on non-maps; indexing with the wrong key type or out of range; unknown
//! variables and properties; `{% elif %}`/`{% else %}` outside an `if` or after
//! `{% else %}`; mismatched or unclosed blocks; malformed delimiters and
//! expressions; `for` over a non-list; and mixed-type `+`. Template output is
//! capped at [`MAX_RENDERED_BYTES`].
//!
//! # Tokenizer wiring
//!
//! [`render_chat_tokens`] renders a request and encodes the resulting text with
//! the caller's [`Tokenizer`] implementation, so the template path is exercised
//! together with a real tokenizer rather than producing a string nobody encodes.

use rci_tokenizer::{EncodeOptions, TokenId, Tokenizer, TokenizerError};
use std::collections::BTreeMap;

/// Maximum rendered prompt size. Longer output is rejected instead of allocated.
pub const MAX_RENDERED_BYTES: usize = 8 * 1024 * 1024;

/// One conversation turn rendered by a template.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}
impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }
}

/// Values a template may read. Fields are public so callers can build a request
/// without a builder; the renderer validates roles and template references.
#[derive(Debug, Clone, Default)]
pub struct ChatRequest<'a> {
    pub messages: &'a [ChatMessage],
    pub add_generation_prompt: bool,
    pub bos_token: &'a str,
    pub eos_token: &'a str,
}

/// Typed template failure. Every variant carries a byte offset into the source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatTemplateError {
    UnclosedDelimiter {
        offset: usize,
        delimiter: &'static str,
    },
    MalformedTag {
        offset: usize,
        reason: &'static str,
    },
    UnsupportedTag {
        offset: usize,
        tag: String,
    },
    UnexpectedEndTag {
        offset: usize,
        tag: String,
    },
    UnclosedBlock {
        offset: usize,
        block: &'static str,
    },
    MalformedExpression {
        offset: usize,
        reason: &'static str,
    },
    UnsupportedFilter {
        offset: usize,
        filter: String,
    },
    UnsupportedCall {
        offset: usize,
    },
    UnknownVariable {
        offset: usize,
        name: String,
    },
    UnknownProperty {
        offset: usize,
        property: String,
    },
    InvalidIndex {
        offset: usize,
        reason: &'static str,
    },
    TypeMismatch {
        offset: usize,
        operation: &'static str,
    },
    EmptyRole {
        index: usize,
    },
    RenderLimitExceeded {
        limit: usize,
    },
}
impl std::fmt::Display for ChatTemplateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnclosedDelimiter { offset, delimiter } => {
                write!(f, "chat template at byte {offset}: unclosed `{delimiter}`")
            }
            Self::MalformedTag { offset, reason } => {
                write!(f, "chat template tag at byte {offset}: {reason}")
            }
            Self::UnsupportedTag { offset, tag } => {
                write!(f, "chat template at byte {offset}: unsupported tag `{tag}`")
            }
            Self::UnexpectedEndTag { offset, tag } => write!(
                f,
                "chat template at byte {offset}: `{tag}` without an open block"
            ),
            Self::UnclosedBlock { offset, block } => {
                write!(
                    f,
                    "chat template at byte {offset}: unclosed `{block}` block"
                )
            }
            Self::MalformedExpression { offset, reason } => {
                write!(f, "chat template expression at byte {offset}: {reason}")
            }
            Self::UnsupportedFilter { offset, filter } => write!(
                f,
                "chat template at byte {offset}: unsupported filter `{filter}`"
            ),
            Self::UnsupportedCall { offset } => write!(
                f,
                "chat template at byte {offset}: function calls are not supported"
            ),
            Self::UnknownVariable { offset, name } => {
                write!(
                    f,
                    "chat template at byte {offset}: unknown variable `{name}`"
                )
            }
            Self::UnknownProperty { offset, property } => write!(
                f,
                "chat template at byte {offset}: unknown property `{property}`"
            ),
            Self::InvalidIndex { offset, reason } => {
                write!(f, "chat template at byte {offset}: {reason}")
            }
            Self::TypeMismatch { offset, operation } => write!(
                f,
                "chat template at byte {offset}: invalid operand types for {operation}"
            ),
            Self::EmptyRole { index } => write!(f, "chat message {index} has an empty role"),
            Self::RenderLimitExceeded { limit } => {
                write!(f, "rendered chat prompt exceeds {limit} bytes")
            }
        }
    }
}
impl std::error::Error for ChatTemplateError {}

/// Failure to turn a rendered prompt into tokens.
#[derive(Debug)]
pub enum ChatPromptError {
    Template(ChatTemplateError),
    Tokenizer(TokenizerError),
}
impl std::fmt::Display for ChatPromptError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Template(e) => write!(f, "chat template: {e}"),
            Self::Tokenizer(e) => write!(f, "chat prompt tokenizer: {e}"),
        }
    }
}
impl std::error::Error for ChatPromptError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Template(e) => Some(e),
            Self::Tokenizer(e) => Some(e),
        }
    }
}
impl From<ChatTemplateError> for ChatPromptError {
    fn from(e: ChatTemplateError) -> Self {
        Self::Template(e)
    }
}
impl From<TokenizerError> for ChatPromptError {
    fn from(e: TokenizerError) -> Self {
        Self::Tokenizer(e)
    }
}

/// A parsed template. Parsing validates syntax and rejects unsupported
/// constructs up front; rendering then only resolves values.
#[derive(Debug, Clone)]
pub struct ChatTemplate {
    source: String,
    nodes: Vec<Node>,
}
impl ChatTemplate {
    pub fn parse(source: &str) -> Result<Self, ChatTemplateError> {
        let nodes = parse_nodes(source)?;
        Ok(Self {
            source: source.to_owned(),
            nodes,
        })
    }
    pub fn source(&self) -> &str {
        &self.source
    }
    /// Render `request` to prompt text. Deterministic: identical template and
    /// request always produce identical bytes.
    pub fn render(&self, request: &ChatRequest<'_>) -> Result<String, ChatTemplateError> {
        let mut output = String::new();
        let mut scope: Vec<BTreeMap<String, Value>> = vec![BTreeMap::new()];
        render_nodes(&self.nodes, request, &mut scope, &mut output)?;
        Ok(output)
    }
}

/// Render and encode in one step so the template path is exercised end to end.
pub fn render_chat_tokens(
    template: &ChatTemplate,
    request: &ChatRequest<'_>,
    tokenizer: &dyn Tokenizer,
    options: EncodeOptions,
) -> Result<Vec<TokenId>, ChatPromptError> {
    let text = template.render(request)?;
    Ok(tokenizer.encode(&text, options)?)
}

#[derive(Debug, Clone)]
enum Node {
    Text(String),
    Output {
        offset: usize,
        expr: Expr,
    },
    If {
        branches: Vec<(Option<Expr>, Vec<Node>)>,
    },
    For {
        offset: usize,
        name: String,
        iterable: Expr,
        body: Vec<Node>,
    },
    Set {
        name: String,
        expr: Expr,
    },
}

#[derive(Debug, Clone)]
enum Expr {
    Str(String),
    Int(i64),
    Bool(bool),
    Var {
        offset: usize,
        name: String,
    },
    Prop {
        offset: usize,
        base: Box<Expr>,
        name: String,
    },
    Index {
        offset: usize,
        base: Box<Expr>,
        index: Box<Expr>,
    },
    Not {
        value: Box<Expr>,
    },
    And {
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Or {
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Add {
        offset: usize,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Eq {
        lhs: Box<Expr>,
        rhs: Box<Expr>,
        negate: bool,
    },
    Trim {
        offset: usize,
        value: Box<Expr>,
    },
}

#[derive(Debug, Clone)]
enum Value {
    Str(String),
    Int(i64),
    Bool(bool),
    List(Vec<Value>),
    Map(BTreeMap<String, Value>),
}
impl Value {
    fn truthy(&self) -> bool {
        match self {
            Self::Str(s) => !s.is_empty(),
            Self::Int(n) => *n != 0,
            Self::Bool(b) => *b,
            Self::List(items) => !items.is_empty(),
            Self::Map(map) => !map.is_empty(),
        }
    }
    fn type_name(&self) -> &'static str {
        match self {
            Self::Str(_) => "string",
            Self::Int(_) => "integer",
            Self::Bool(_) => "boolean",
            Self::List(_) => "list",
            Self::Map(_) => "map",
        }
    }
}

// ---------------------------------------------------------------- lexing ----

#[derive(Debug)]
enum Lex {
    Text(String),
    Output { offset: usize, inner: String },
    Tag { offset: usize, inner: String },
    Comment,
    TrimLeft,
    TrimRight,
}
fn lex(source: &str) -> Result<Vec<Lex>, ChatTemplateError> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < source.len() {
        let Some(open) = source[pos..].find('{').map(|i| pos + i) else {
            out.push(Lex::Text(source[pos..].to_owned()));
            break;
        };
        if open > pos {
            out.push(Lex::Text(source[pos..open].to_owned()));
        }
        let rest = &source[open..];
        let (kind, close) = if rest.starts_with("{{") {
            (Kind::Output, "}}")
        } else if rest.starts_with("{%") {
            (Kind::Tag, "%}")
        } else if rest.starts_with("{#") {
            (Kind::Comment, "#}")
        } else {
            // A lone `{` is literal text.
            out.push(Lex::Text("{".to_owned()));
            pos = open + 1;
            continue;
        };
        let mut content_start = open + 2;
        let trim_left = source.as_bytes().get(content_start) == Some(&b'-');
        if trim_left {
            content_start += 1;
        }
        let Some(rel) = source[content_start..].find(close) else {
            return Err(ChatTemplateError::UnclosedDelimiter {
                offset: open,
                delimiter: close,
            });
        };
        let close_at = content_start + rel;
        let mut content_end = close_at;
        let trim_right = content_end > content_start && source.as_bytes()[content_end - 1] == b'-';
        if trim_right {
            content_end -= 1;
        }
        let inner = source[content_start..content_end].to_owned();
        if trim_left {
            out.push(Lex::TrimLeft);
        }
        match kind {
            Kind::Output => out.push(Lex::Output {
                offset: content_start,
                inner,
            }),
            Kind::Tag => out.push(Lex::Tag {
                offset: content_start,
                inner,
            }),
            Kind::Comment => out.push(Lex::Comment),
        }
        if trim_right {
            out.push(Lex::TrimRight);
        }
        pos = close_at + close.len();
    }
    Ok(normalize_trims(out))
}

#[derive(Clone, Copy)]
enum Kind {
    Output,
    Tag,
    Comment,
}

fn normalize_trims(items: Vec<Lex>) -> Vec<Lex> {
    let mut out: Vec<Lex> = Vec::with_capacity(items.len());
    let mut trim_next = false;
    for item in items {
        match item {
            Lex::TrimLeft => {
                if let Some(Lex::Text(text)) = out.last_mut() {
                    let trimmed = text.trim_end().to_owned();
                    *text = trimmed;
                }
            }
            Lex::TrimRight => trim_next = true,
            Lex::Text(text) => {
                let text = if trim_next {
                    text.trim_start().to_owned()
                } else {
                    text
                };
                trim_next = false;
                if text.is_empty() {
                    continue;
                }
                out.push(Lex::Text(text));
            }
            other => {
                trim_next = false;
                out.push(other);
            }
        }
    }
    out
}

// ---------------------------------------------------------------- parsing ---

enum FrameKind {
    Root,
    If {
        branches: Vec<(Option<Expr>, Vec<Node>)>,
        current: Option<Expr>,
        current_nodes: Vec<Node>,
    },
    For {
        name: String,
        iterable: Expr,
        body: Vec<Node>,
    },
}

struct Frame {
    kind: FrameKind,
    offset: usize,
}

fn frame_nodes(frame: &mut Frame) -> &mut Vec<Node> {
    match &mut frame.kind {
        FrameKind::Root => unreachable!("root uses its own node list"),
        FrameKind::If { current_nodes, .. } => current_nodes,
        FrameKind::For { body, .. } => body,
    }
}

fn parse_nodes(source: &str) -> Result<Vec<Node>, ChatTemplateError> {
    let items = lex(source)?;
    let mut root: Vec<Node> = Vec::new();
    let mut frames: Vec<Frame> = vec![Frame {
        kind: FrameKind::Root,
        offset: 0,
    }];
    for item in items {
        match item {
            Lex::Comment => {}
            Lex::Text(text) => {
                if let Some(frame) = frames.last_mut() {
                    if matches!(frame.kind, FrameKind::Root) {
                        root.push(Node::Text(text));
                    } else {
                        frame_nodes(frame).push(Node::Text(text));
                    }
                }
            }
            Lex::Output { offset, inner } => {
                let expr = parse_expression(source, offset, &inner)?;
                let node = Node::Output { offset, expr };
                push_node(&mut root, &mut frames, node);
            }
            Lex::Tag { offset, inner } => {
                handle_tag(source, offset, &inner, &mut root, &mut frames)?;
            }
            Lex::TrimLeft | Lex::TrimRight => unreachable!("normalized away"),
        }
    }
    if let Some(frame) = frames.last() {
        if !matches!(frame.kind, FrameKind::Root) {
            let block = match frame.kind {
                FrameKind::If { .. } => "if",
                _ => "for",
            };
            return Err(ChatTemplateError::UnclosedBlock {
                offset: frame.offset,
                block,
            });
        }
    }
    Ok(root)
}

fn push_node(root: &mut Vec<Node>, frames: &mut [Frame], node: Node) {
    let frame = frames.last_mut().expect("root frame");
    if matches!(frame.kind, FrameKind::Root) {
        root.push(node);
    } else {
        frame_nodes(frame).push(node);
    }
}

fn handle_tag(
    source: &str,
    offset: usize,
    inner: &str,
    root: &mut Vec<Node>,
    frames: &mut Vec<Frame>,
) -> Result<(), ChatTemplateError> {
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return Err(ChatTemplateError::MalformedTag {
            offset,
            reason: "empty tag",
        });
    }
    let split = trimmed.find(char::is_whitespace).unwrap_or(trimmed.len());
    let keyword = &trimmed[..split];
    let rest = &trimmed[split..];
    let rest_offset = offset + (inner.len() - inner.trim_start().len()) + split;
    match keyword {
        "if" => {
            let expr = parse_expression(source, rest_offset, rest)?;
            frames.push(Frame {
                kind: FrameKind::If {
                    branches: Vec::new(),
                    current: Some(expr),
                    current_nodes: Vec::new(),
                },
                offset,
            });
        }
        "elif" => {
            let expr = parse_expression(source, rest_offset, rest)?;
            let Some(frame) = frames.last_mut() else {
                unreachable!("root frame")
            };
            match &mut frame.kind {
                FrameKind::If {
                    branches,
                    current,
                    current_nodes,
                } => {
                    let Some(previous) = current.take() else {
                        return Err(ChatTemplateError::MalformedTag {
                            offset,
                            reason: "`elif` after `else`",
                        });
                    };
                    branches.push((Some(previous), std::mem::take(current_nodes)));
                    *current = Some(expr);
                }
                _ => {
                    return Err(ChatTemplateError::UnexpectedEndTag {
                        offset,
                        tag: "elif".to_owned(),
                    });
                }
            }
        }
        "else" => {
            if !rest.trim().is_empty() {
                return Err(ChatTemplateError::MalformedTag {
                    offset,
                    reason: "`else` takes no expression",
                });
            }
            let Some(frame) = frames.last_mut() else {
                unreachable!("root frame")
            };
            match &mut frame.kind {
                FrameKind::If {
                    branches,
                    current,
                    current_nodes,
                } => {
                    let Some(previous) = current.take() else {
                        return Err(ChatTemplateError::MalformedTag {
                            offset,
                            reason: "duplicate `else`",
                        });
                    };
                    branches.push((Some(previous), std::mem::take(current_nodes)));
                }
                _ => {
                    return Err(ChatTemplateError::UnexpectedEndTag {
                        offset,
                        tag: "else".to_owned(),
                    });
                }
            }
        }
        "endif" => {
            if !rest.trim().is_empty() {
                return Err(ChatTemplateError::MalformedTag {
                    offset,
                    reason: "`endif` takes no expression",
                });
            }
            let Some(frame) = frames.last_mut() else {
                unreachable!("root frame")
            };
            let FrameKind::If {
                branches,
                current,
                current_nodes,
            } = &mut frame.kind
            else {
                return Err(ChatTemplateError::UnexpectedEndTag {
                    offset,
                    tag: "endif".to_owned(),
                });
            };
            let mut branches = std::mem::take(branches);
            branches.push((current.take(), std::mem::take(current_nodes)));
            frames.pop();
            push_node(root, frames, Node::If { branches });
        }
        "for" => {
            let body = rest.trim();
            let Some(in_at) = body.find(" in ") else {
                return Err(ChatTemplateError::MalformedTag {
                    offset,
                    reason: "`for` expects `name in expression`",
                });
            };
            let name = body[..in_at].trim();
            if name.is_empty()
                || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                || name.chars().next().is_some_and(|c| c.is_ascii_digit())
            {
                return Err(ChatTemplateError::MalformedTag {
                    offset,
                    reason: "invalid loop variable name",
                });
            }
            let expr_offset = rest_offset + in_at + 4;
            let iterable = parse_expression(source, expr_offset, &body[in_at + 4..])?;
            frames.push(Frame {
                kind: FrameKind::For {
                    name: name.to_owned(),
                    iterable,
                    body: Vec::new(),
                },
                offset,
            });
        }
        "endfor" => {
            if !rest.trim().is_empty() {
                return Err(ChatTemplateError::MalformedTag {
                    offset,
                    reason: "`endfor` takes no expression",
                });
            }
            let Some(frame) = frames.last_mut() else {
                unreachable!("root frame")
            };
            let FrameKind::For {
                name,
                iterable,
                body,
            } = &mut frame.kind
            else {
                return Err(ChatTemplateError::UnexpectedEndTag {
                    offset,
                    tag: "endfor".to_owned(),
                });
            };
            let mut body = std::mem::take(body);
            let node = Node::For {
                offset: frame.offset,
                name: name.clone(),
                iterable: iterable.clone(),
                body: std::mem::take(&mut body),
            };
            frames.pop();
            push_node(root, frames, node);
        }
        "set" => {
            let body = rest.trim();
            let Some(eq) = body.find('=') else {
                return Err(ChatTemplateError::MalformedTag {
                    offset,
                    reason: "`set` expects `name = expression`",
                });
            };
            if body[eq + 1..].starts_with('=') {
                return Err(ChatTemplateError::MalformedTag {
                    offset,
                    reason: "`set` expects a single `=`",
                });
            }
            let name = body[..eq].trim();
            if name.is_empty()
                || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                || name.chars().next().is_some_and(|c| c.is_ascii_digit())
            {
                return Err(ChatTemplateError::MalformedTag {
                    offset,
                    reason: "invalid assignment name",
                });
            }
            let expr = parse_expression(source, rest_offset + eq + 1, &body[eq + 1..])?;
            push_node(
                root,
                frames,
                Node::Set {
                    name: name.to_owned(),
                    expr,
                },
            );
        }
        other => {
            return Err(ChatTemplateError::UnsupportedTag {
                offset,
                tag: other.to_owned(),
            });
        }
    }
    Ok(())
}

// ------------------------------------------------------------ expressions ---

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String, usize),
    Int(i64, usize),
    Str(String, usize),
    LParen(usize),
    RParen(usize),
    LBracket(usize),
    RBracket(usize),
    Dot(usize),
    Pipe(usize),
    Plus(usize),
    EqEq(usize),
    NotEq(usize),
    End(usize),
}

fn lex_expression(base: usize, source: &str) -> Result<Vec<Tok>, ChatTemplateError> {
    let mut tokens = Vec::new();
    let bytes = source.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let offset = base + i;
        match c {
            b'(' => {
                tokens.push(Tok::LParen(offset));
                i += 1;
            }
            b')' => {
                tokens.push(Tok::RParen(offset));
                i += 1;
            }
            b'[' => {
                tokens.push(Tok::LBracket(offset));
                i += 1;
            }
            b']' => {
                tokens.push(Tok::RBracket(offset));
                i += 1;
            }
            b'.' => {
                tokens.push(Tok::Dot(offset));
                i += 1;
            }
            b'|' => {
                tokens.push(Tok::Pipe(offset));
                i += 1;
            }
            b'+' => {
                tokens.push(Tok::Plus(offset));
                i += 1;
            }
            b'=' => {
                if bytes.get(i + 1) == Some(&b'=') {
                    tokens.push(Tok::EqEq(offset));
                    i += 2;
                } else {
                    return Err(ChatTemplateError::MalformedExpression {
                        offset,
                        reason: "use `==` for comparison",
                    });
                }
            }
            b'!' => {
                if bytes.get(i + 1) == Some(&b'=') {
                    tokens.push(Tok::NotEq(offset));
                    i += 2;
                } else {
                    return Err(ChatTemplateError::MalformedExpression {
                        offset,
                        reason: "`!` is only supported as `!=`",
                    });
                }
            }
            b'\'' | b'"' => {
                let quote = c;
                let mut value = String::new();
                let mut j = i + 1;
                let mut closed = false;
                while j < bytes.len() {
                    match bytes[j] {
                        b'\\' => {
                            let Some(&escaped) = bytes.get(j + 1) else {
                                return Err(ChatTemplateError::MalformedExpression {
                                    offset,
                                    reason: "trailing escape in string",
                                });
                            };
                            let decoded = match escaped {
                                b'n' => '\n',
                                b'r' => '\r',
                                b't' => '\t',
                                b'\\' => '\\',
                                b'\'' => '\'',
                                b'"' => '"',
                                _ => {
                                    return Err(ChatTemplateError::MalformedExpression {
                                        offset: base + j,
                                        reason: "unsupported string escape",
                                    });
                                }
                            };
                            if !decoded.is_ascii() {
                                unreachable!()
                            }
                            value.push(decoded);
                            j += 2;
                        }
                        b if b == quote => {
                            closed = true;
                            j += 1;
                            break;
                        }
                        b'{' | b'}' | b'%' => {
                            return Err(ChatTemplateError::MalformedExpression {
                                offset: base + j,
                                reason: "unexpected delimiter inside string",
                            });
                        }
                        _ => {
                            let ch = source[j..].chars().next().expect("boundary");
                            value.push(ch);
                            j += ch.len_utf8();
                        }
                    }
                }
                if !closed {
                    return Err(ChatTemplateError::UnclosedDelimiter {
                        offset,
                        delimiter: "string",
                    });
                }
                tokens.push(Tok::Str(value, offset));
                i = j;
            }
            b'0'..=b'9' => {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let value: i64 = source[start..i].parse().map_err(|_| {
                    ChatTemplateError::MalformedExpression {
                        offset,
                        reason: "integer literal is out of range",
                    }
                })?;
                tokens.push(Tok::Int(value, offset));
            }
            b if b.is_ascii_alphabetic() || b == b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                tokens.push(Tok::Ident(source[start..i].to_owned(), offset));
            }
            _ => {
                return Err(ChatTemplateError::MalformedExpression {
                    offset,
                    reason: "unsupported character",
                });
            }
        }
    }
    tokens.push(Tok::End(base + source.len()));
    Ok(tokens)
}

struct ExprParser {
    tokens: Vec<Tok>,
    pos: usize,
}

fn parse_expression(_source: &str, base: usize, text: &str) -> Result<Expr, ChatTemplateError> {
    let leading = text.len() - text.trim_start().len();
    let tokens = lex_expression(base + leading, text.trim())?;
    let mut parser = ExprParser { tokens, pos: 0 };
    let expr = parser.parse_or()?;
    match parser.peek() {
        Tok::End(_) => Ok(expr),
        other => Err(ChatTemplateError::MalformedExpression {
            offset: token_offset(other),
            reason: "trailing tokens after expression",
        }),
    }
}

fn token_offset(tok: &Tok) -> usize {
    match tok {
        Tok::Ident(_, o)
        | Tok::Int(_, o)
        | Tok::Str(_, o)
        | Tok::LParen(o)
        | Tok::RParen(o)
        | Tok::LBracket(o)
        | Tok::RBracket(o)
        | Tok::Dot(o)
        | Tok::Pipe(o)
        | Tok::Plus(o)
        | Tok::EqEq(o)
        | Tok::NotEq(o)
        | Tok::End(o) => *o,
    }
}

impl ExprParser {
    fn peek(&self) -> &Tok {
        &self.tokens[self.pos]
    }
    fn next(&mut self) -> Tok {
        let tok = self.tokens[self.pos].clone();
        self.pos += 1;
        tok
    }
    fn ident_is(&self, word: &str) -> bool {
        matches!(self.peek(), Tok::Ident(name, _) if name == word)
    }
    fn parse_or(&mut self) -> Result<Expr, ChatTemplateError> {
        let mut left = self.parse_and()?;
        while self.ident_is("or") {
            self.next();
            let right = self.parse_and()?;
            left = Expr::Or {
                lhs: Box::new(left),
                rhs: Box::new(right),
            };
        }
        Ok(left)
    }
    fn parse_and(&mut self) -> Result<Expr, ChatTemplateError> {
        let mut left = self.parse_not()?;
        while self.ident_is("and") {
            self.next();
            let right = self.parse_not()?;
            left = Expr::And {
                lhs: Box::new(left),
                rhs: Box::new(right),
            };
        }
        Ok(left)
    }
    fn parse_not(&mut self) -> Result<Expr, ChatTemplateError> {
        if self.ident_is("not") {
            self.next();
            return Ok(Expr::Not {
                value: Box::new(self.parse_not()?),
            });
        }
        self.parse_cmp()
    }
    fn parse_cmp(&mut self) -> Result<Expr, ChatTemplateError> {
        let left = self.parse_add()?;
        let negate = match self.peek() {
            Tok::EqEq(_) => false,
            Tok::NotEq(_) => true,
            _ => return Ok(left),
        };
        self.next();
        let right = self.parse_add()?;
        Ok(Expr::Eq {
            lhs: Box::new(left),
            rhs: Box::new(right),
            negate,
        })
    }
    fn parse_add(&mut self) -> Result<Expr, ChatTemplateError> {
        let mut left = self.parse_filter()?;
        while matches!(self.peek(), Tok::Plus(_)) {
            let offset = token_offset(self.peek());
            self.next();
            let right = self.parse_filter()?;
            left = Expr::Add {
                offset,
                lhs: Box::new(left),
                rhs: Box::new(right),
            };
        }
        Ok(left)
    }
    fn parse_filter(&mut self) -> Result<Expr, ChatTemplateError> {
        let mut value = self.parse_primary()?;
        while matches!(self.peek(), Tok::Pipe(_)) {
            let offset = token_offset(self.peek());
            self.next();
            let Tok::Ident(name, _) = self.next() else {
                return Err(ChatTemplateError::MalformedExpression {
                    offset,
                    reason: "filter name expected after `|`",
                });
            };
            if name != "trim" {
                return Err(ChatTemplateError::UnsupportedFilter {
                    offset,
                    filter: name,
                });
            }
            value = Expr::Trim {
                offset,
                value: Box::new(value),
            };
        }
        Ok(value)
    }
    fn parse_primary(&mut self) -> Result<Expr, ChatTemplateError> {
        let tok = self.next();
        let mut expr = match tok {
            Tok::Str(value, _) => Expr::Str(value),
            Tok::Int(value, _) => Expr::Int(value),
            Tok::Ident(name, offset) => match name.as_str() {
                "true" | "True" => Expr::Bool(true),
                "false" | "False" => Expr::Bool(false),
                _ => Expr::Var { offset, name },
            },
            Tok::LParen(_) => {
                let inner = self.parse_or()?;
                match self.next() {
                    Tok::RParen(_) => inner,
                    other => {
                        return Err(ChatTemplateError::MalformedExpression {
                            offset: token_offset(&other),
                            reason: "expected `)`",
                        });
                    }
                }
            }
            other => {
                return Err(ChatTemplateError::MalformedExpression {
                    offset: token_offset(&other),
                    reason: "expected a value",
                });
            }
        };
        loop {
            match self.peek() {
                Tok::Dot(offset) => {
                    let offset = *offset;
                    self.next();
                    let Tok::Ident(name, _) = self.next() else {
                        return Err(ChatTemplateError::MalformedExpression {
                            offset,
                            reason: "property name expected after `.`",
                        });
                    };
                    expr = Expr::Prop {
                        offset,
                        base: Box::new(expr),
                        name,
                    };
                }
                Tok::LBracket(offset) => {
                    let offset = *offset;
                    self.next();
                    let index = self.parse_or()?;
                    match self.next() {
                        Tok::RBracket(_) => {}
                        other => {
                            return Err(ChatTemplateError::MalformedExpression {
                                offset: token_offset(&other),
                                reason: "expected `]`",
                            });
                        }
                    }
                    expr = Expr::Index {
                        offset,
                        base: Box::new(expr),
                        index: Box::new(index),
                    };
                }
                Tok::LParen(offset) => {
                    return Err(ChatTemplateError::UnsupportedCall { offset: *offset });
                }
                _ => break,
            }
        }
        Ok(expr)
    }
}

// -------------------------------------------------------------- rendering ---

fn render_nodes(
    nodes: &[Node],
    request: &ChatRequest<'_>,
    scope: &mut Vec<BTreeMap<String, Value>>,
    output: &mut String,
) -> Result<(), ChatTemplateError> {
    for node in nodes {
        match node {
            Node::Text(text) => push_text(output, text)?,
            Node::Output { offset, expr } => {
                match eval(expr, request, scope)? {
                    Value::Str(text) => push_text(output, &text)?,
                    // Jinja prints integers and booleans; containers are not
                    // defined output in this subset and are rejected.
                    Value::Int(number) => push_text(output, &number.to_string())?,
                    Value::Bool(flag) => push_text(output, if flag { "true" } else { "false" })?,
                    Value::List(_) | Value::Map(_) => {
                        return Err(ChatTemplateError::TypeMismatch {
                            offset: *offset,
                            operation: "output `{{ }}` of a container",
                        });
                    }
                }
            }
            Node::If { branches, .. } => {
                for (condition, body) in branches {
                    let take = match condition {
                        Some(expr) => eval(expr, request, scope)?.truthy(),
                        None => true,
                    };
                    if take {
                        render_nodes(body, request, scope, output)?;
                        break;
                    }
                }
            }
            Node::For {
                offset,
                name,
                iterable,
                body,
            } => {
                let value = eval(iterable, request, scope)?;
                let Value::List(items) = value else {
                    return Err(ChatTemplateError::TypeMismatch {
                        offset: *offset,
                        operation: "`for` iterable",
                    });
                };
                let len = items.len();
                for (index, item) in items.into_iter().enumerate() {
                    let mut frame = BTreeMap::new();
                    frame.insert(name.clone(), item);
                    let mut loop_map = BTreeMap::new();
                    loop_map.insert("index0".to_owned(), Value::Int(index as i64));
                    loop_map.insert("index".to_owned(), Value::Int(index as i64 + 1));
                    loop_map.insert("first".to_owned(), Value::Bool(index == 0));
                    loop_map.insert("last".to_owned(), Value::Bool(index + 1 == len));
                    frame.insert("loop".to_owned(), Value::Map(loop_map));
                    scope.push(frame);
                    let result = render_nodes(body, request, scope, output);
                    scope.pop();
                    result?;
                }
            }
            Node::Set { name, expr } => {
                let value = eval(expr, request, scope)?;
                scope
                    .last_mut()
                    .expect("scope frame")
                    .insert(name.clone(), value);
            }
        }
    }
    Ok(())
}

fn push_text(output: &mut String, text: &str) -> Result<(), ChatTemplateError> {
    if output.len() + text.len() > MAX_RENDERED_BYTES {
        return Err(ChatTemplateError::RenderLimitExceeded {
            limit: MAX_RENDERED_BYTES,
        });
    }
    output.push_str(text);
    Ok(())
}

fn eval(
    expr: &Expr,
    request: &ChatRequest<'_>,
    scope: &[BTreeMap<String, Value>],
) -> Result<Value, ChatTemplateError> {
    match expr {
        Expr::Str(value) => Ok(Value::Str(value.clone())),
        Expr::Int(value) => Ok(Value::Int(*value)),
        Expr::Bool(value) => Ok(Value::Bool(*value)),
        Expr::Var { offset, name } => match name.as_str() {
            "messages" => {
                let mut messages = Vec::with_capacity(request.messages.len());
                for (index, message) in request.messages.iter().enumerate() {
                    if message.role.is_empty() {
                        return Err(ChatTemplateError::EmptyRole { index });
                    }
                    let mut map = BTreeMap::new();
                    map.insert("role".to_owned(), Value::Str(message.role.clone()));
                    map.insert("content".to_owned(), Value::Str(message.content.clone()));
                    messages.push(Value::Map(map));
                }
                Ok(Value::List(messages))
            }
            "add_generation_prompt" => Ok(Value::Bool(request.add_generation_prompt)),
            "bos_token" => Ok(Value::Str(request.bos_token.to_owned())),
            "eos_token" => Ok(Value::Str(request.eos_token.to_owned())),
            _ => {
                for frame in scope.iter().rev() {
                    if let Some(value) = frame.get(name) {
                        return Ok(value.clone());
                    }
                }
                Err(ChatTemplateError::UnknownVariable {
                    offset: *offset,
                    name: name.clone(),
                })
            }
        },
        Expr::Prop { offset, base, name } => {
            let base = eval(base, request, scope)?;
            match base {
                Value::Map(map) => {
                    map.get(name)
                        .cloned()
                        .ok_or_else(|| ChatTemplateError::UnknownProperty {
                            offset: *offset,
                            property: name.clone(),
                        })
                }
                other => Err(ChatTemplateError::TypeMismatch {
                    offset: *offset,
                    operation: property_operation(&other),
                }),
            }
        }
        Expr::Index {
            offset,
            base,
            index,
        } => {
            let base = eval(base, request, scope)?;
            let index = eval(index, request, scope)?;
            match (base, index) {
                (Value::List(items), Value::Int(n)) => {
                    if n < 0 || n as usize >= items.len() {
                        return Err(ChatTemplateError::InvalidIndex {
                            offset: *offset,
                            reason: "list index out of range",
                        });
                    }
                    Ok(items[n as usize].clone())
                }
                (Value::Map(map), Value::Str(key)) => {
                    map.get(&key)
                        .cloned()
                        .ok_or(ChatTemplateError::UnknownProperty {
                            offset: *offset,
                            property: key,
                        })
                }
                (Value::List(_), other) => Err(ChatTemplateError::InvalidIndex {
                    offset: *offset,
                    reason: if other.type_name() == "integer" {
                        "list index is invalid"
                    } else {
                        "list index must be an integer"
                    },
                }),
                (Value::Map(_), other) => Err(ChatTemplateError::InvalidIndex {
                    offset: *offset,
                    reason: if other.type_name() == "string" {
                        "map key is invalid"
                    } else {
                        "map key must be a string"
                    },
                }),
                (other, _) => Err(ChatTemplateError::TypeMismatch {
                    offset: *offset,
                    operation: index_operation(&other),
                }),
            }
        }
        Expr::Not { value, .. } => Ok(Value::Bool(!eval(value, request, scope)?.truthy())),
        Expr::And { lhs, rhs, .. } => {
            let left = eval(lhs, request, scope)?;
            if !left.truthy() {
                return Ok(Value::Bool(false));
            }
            Ok(Value::Bool(eval(rhs, request, scope)?.truthy()))
        }
        Expr::Or { lhs, rhs, .. } => {
            let left = eval(lhs, request, scope)?;
            if left.truthy() {
                return Ok(Value::Bool(true));
            }
            Ok(Value::Bool(eval(rhs, request, scope)?.truthy()))
        }
        Expr::Add { offset, lhs, rhs } => {
            let left = eval(lhs, request, scope)?;
            let right = eval(rhs, request, scope)?;
            match (left, right) {
                (Value::Str(a), Value::Str(b)) => {
                    if a.len() + b.len() > MAX_RENDERED_BYTES {
                        return Err(ChatTemplateError::RenderLimitExceeded {
                            limit: MAX_RENDERED_BYTES,
                        });
                    }
                    Ok(Value::Str(a + &b))
                }
                (Value::Int(a), Value::Int(b)) => {
                    let sum = a.checked_add(b).ok_or(ChatTemplateError::TypeMismatch {
                        offset: *offset,
                        operation: "integer overflow",
                    })?;
                    Ok(Value::Int(sum))
                }
                _ => Err(ChatTemplateError::TypeMismatch {
                    offset: *offset,
                    operation: "`+`",
                }),
            }
        }
        Expr::Eq {
            lhs, rhs, negate, ..
        } => {
            let left = eval(lhs, request, scope)?;
            let right = eval(rhs, request, scope)?;
            let equal = values_equal(&left, &right);
            Ok(Value::Bool(if *negate { !equal } else { equal }))
        }
        Expr::Trim { offset, value } => match eval(value, request, scope)? {
            Value::Str(text) => Ok(Value::Str(text.trim().to_owned())),
            _ => Err(ChatTemplateError::TypeMismatch {
                offset: *offset,
                operation: "`trim` filter",
            }),
        },
    }
}

/// Specific `TypeMismatch` text for property access on a non-map.
fn property_operation(value: &Value) -> &'static str {
    match value {
        Value::Str(_) => "property access on a string",
        Value::Int(_) => "property access on an integer",
        Value::Bool(_) => "property access on a boolean",
        Value::List(_) => "property access on a list",
        Value::Map(_) => unreachable!("maps accept property access"),
    }
}

/// Specific `TypeMismatch` text for indexing a non-list/non-map value.
fn index_operation(value: &Value) -> &'static str {
    match value {
        Value::Str(_) => "indexing a string",
        Value::Int(_) => "indexing an integer",
        Value::Bool(_) => "indexing a boolean",
        Value::List(_) | Value::Map(_) => unreachable!("containers accept indexing"),
    }
}

fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Str(a), Value::Str(b)) => a == b,
        (Value::Int(a), Value::Int(b)) => a == b,
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::List(a), Value::List(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| values_equal(a, b))
        }
        (Value::Map(a), Value::Map(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, value)| b.get(key).is_some_and(|other| values_equal(value, other)))
        }
        _ => false,
    }
}
