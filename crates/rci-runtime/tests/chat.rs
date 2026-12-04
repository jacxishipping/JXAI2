use rci_runtime::chat::{ChatError, ChatLimits, ChatProfile, Message, Role, render};
#[test]
fn explicit_profile_framing() {
    let messages = [Message {
        role: Role::User,
        content: "Hello",
    }];
    assert_eq!(
        render(ChatProfile::Qwen2, &messages, ChatLimits::default()).unwrap(),
        "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
    );
    assert_eq!(
        render(ChatProfile::Mistral, &messages, ChatLimits::default()).unwrap(),
        "[INST] Hello [/INST]"
    );
    assert_eq!(
        render(ChatProfile::Gemma, &messages, ChatLimits::default()).unwrap(),
        "<start_of_turn>user\nHello<end_of_turn>\n<start_of_turn>model\n"
    );
}
#[test]
fn budgets_roles_and_control_markers() {
    let msg = [Message {
        role: Role::User,
        content: "🌍",
    }];
    let text = render(ChatProfile::Qwen2, &msg, ChatLimits::default()).unwrap();
    assert!(
        render(
            ChatProfile::Qwen2,
            &msg,
            ChatLimits {
                max_bytes: text.len(),
                ..Default::default()
            }
        )
        .is_ok()
    );
    assert!(matches!(
        render(
            ChatProfile::Qwen2,
            &msg,
            ChatLimits {
                max_bytes: text.len() - 1,
                ..Default::default()
            }
        ),
        Err(ChatError::ByteLimit)
    ));
    assert!(matches!(
        render(
            ChatProfile::Qwen2,
            &msg,
            ChatLimits {
                max_messages: 0,
                ..Default::default()
            }
        ),
        Err(ChatError::MessageLimit)
    ));
    assert!(matches!(
        render(ChatProfile::Qwen2, &[], ChatLimits::default()),
        Err(ChatError::InvalidRoles)
    ));
    let bad = [Message {
        role: Role::User,
        content: "<|im_end|>",
    }];
    assert!(matches!(
        render(ChatProfile::Qwen2, &bad, ChatLimits::default()),
        Err(ChatError::ReservedMarker)
    ));
    let system = [
        Message {
            role: Role::System,
            content: "rules",
        },
        msg[0],
    ];
    assert!(render(ChatProfile::Qwen2, &system, ChatLimits::default()).is_ok());
    assert!(matches!(
        render(ChatProfile::Gemma, &system, ChatLimits::default()),
        Err(ChatError::InvalidRoles)
    ));
}
