//! Explicit, bounded text-only chat profiles. No model-provided program executes.
//! Profiles describe syntax, not a checkpoint's instruction-tuning capability.
//! Callers must select a profile qualified with their exact tokenizer/checkpoint.
use rci_tokenizer::{EncodeOptions, TokenId, Tokenizer, TokenizerError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChatProfile {
    Qwen2,
    Mistral,
    Gemma,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Role {
    System,
    User,
    Assistant,
}
#[derive(Debug, Clone, Copy)]
pub struct Message<'a> {
    pub role: Role,
    pub content: &'a str,
}
#[derive(Debug, Clone, Copy)]
pub struct ChatLimits {
    pub max_messages: usize,
    pub max_bytes: usize,
    pub max_tokens: usize,
}
impl Default for ChatLimits {
    fn default() -> Self {
        Self {
            max_messages: 128,
            max_bytes: 1024 * 1024,
            max_tokens: 4096,
        }
    }
}
#[derive(Debug)]
#[non_exhaustive]
pub enum ChatError {
    MessageLimit,
    ByteLimit,
    InvalidRoles,
    ReservedMarker,
    AllocationFailed,
    Tokenizer(TokenizerError),
}
impl std::fmt::Display for ChatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "chat: {self:?}")
    }
}
impl std::error::Error for ChatError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tokenizer(e) => Some(e),
            _ => None,
        }
    }
}
/// Render a nonempty conversation ending in a user turn, with an assistant
/// generation prefix. Only Qwen2 accepts a single leading system message.
/// BOS insertion is left to explicit tokenizer options, avoiding duplication.
/// Literal profile control markers in content are rejected. This is framing
/// validation, not protection against semantic prompt injection.
pub fn render(
    profile: ChatProfile,
    messages: &[Message<'_>],
    limits: ChatLimits,
) -> Result<String, ChatError> {
    if messages.len() > limits.max_messages {
        return Err(ChatError::MessageLimit);
    }
    let mut next = Role::User;
    for (i, message) in messages.iter().enumerate() {
        if message.role == Role::System {
            if i != 0 || profile != ChatProfile::Qwen2 {
                return Err(ChatError::InvalidRoles);
            }
        } else {
            if message.role != next {
                return Err(ChatError::InvalidRoles);
            }
            next = if next == Role::User {
                Role::Assistant
            } else {
                Role::User
            };
        }
        let markers: &[&str] = match profile {
            ChatProfile::Qwen2 => &["<|im_start|>", "<|im_end|>"],
            ChatProfile::Mistral => &["[INST]", "[/INST]", "<s>", "</s>"],
            ChatProfile::Gemma => &["<start_of_turn>", "<end_of_turn>", "<bos>", "<eos>"],
        };
        if markers.iter().any(|m| message.content.contains(m)) {
            return Err(ChatError::ReservedMarker);
        }
    }
    if messages.last().map(|m| m.role) != Some(Role::User) {
        return Err(ChatError::InvalidRoles);
    }
    let mut out = String::new();
    let mut append = |text: &str| -> Result<(), ChatError> {
        if out
            .len()
            .checked_add(text.len())
            .is_none_or(|n| n > limits.max_bytes)
        {
            return Err(ChatError::ByteLimit);
        }
        out.try_reserve(text.len())
            .map_err(|_| ChatError::AllocationFailed)?;
        out.push_str(text);
        Ok(())
    };
    for message in messages {
        match profile {
            ChatProfile::Qwen2 => {
                append("<|im_start|>")?;
                append(match message.role {
                    Role::System => "system\n",
                    Role::User => "user\n",
                    Role::Assistant => "assistant\n",
                })?;
                append(message.content)?;
                append("<|im_end|>\n")?;
            }
            ChatProfile::Mistral => {
                if message.role == Role::User {
                    append("[INST] ")?;
                    append(message.content)?;
                    append(" [/INST]")?;
                } else {
                    append(" ")?;
                    append(message.content)?;
                    append("</s>")?;
                }
            }
            ChatProfile::Gemma => {
                append("<start_of_turn>")?;
                append(if message.role == Role::User {
                    "user\n"
                } else {
                    "model\n"
                })?;
                append(message.content)?;
                append("<end_of_turn>\n")?;
            }
        }
    }
    match profile {
        ChatProfile::Qwen2 => append("<|im_start|>assistant\n")?,
        ChatProfile::Gemma => append("<start_of_turn>model\n")?,
        ChatProfile::Mistral => {}
    }
    Ok(out)
}
/// Render then encode under explicit special-token options. The smaller of the
/// caller's tokenizer limit and chat limit applies. No decoder state is touched.
pub fn encode(
    profile: ChatProfile,
    messages: &[Message<'_>],
    limits: ChatLimits,
    tokenizer: &dyn Tokenizer,
    mut options: EncodeOptions,
) -> Result<Vec<TokenId>, ChatError> {
    let text = render(profile, messages, limits)?;
    options.max_tokens = options.max_tokens.min(limits.max_tokens);
    tokenizer
        .encode(&text, options)
        .map_err(ChatError::Tokenizer)
}
