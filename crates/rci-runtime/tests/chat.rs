use rci_runtime::chat::{
    ChatMessage, ChatPromptError, ChatRequest, ChatTemplate, ChatTemplateError, MAX_RENDERED_BYTES,
    render_chat_tokens,
};
use rci_tokenizer::{ByteTokenizer, DecodeOptions, EncodeOptions, Tokenizer};

fn render(
    template: &str,
    messages: &[ChatMessage],
    add_generation_prompt: bool,
    bos: &str,
    eos: &str,
) -> Result<String, ChatTemplateError> {
    let parsed = ChatTemplate::parse(template)?;
    parsed.render(&ChatRequest {
        messages,
        add_generation_prompt,
        bos_token: bos,
        eos_token: eos,
    })
}

fn parse_error(template: &str) -> ChatTemplateError {
    ChatTemplate::parse(template).unwrap_err()
}

fn render_error(template: &str, messages: &[ChatMessage]) -> ChatTemplateError {
    render(template, messages, false, "", "").unwrap_err()
}

const LLAMA3: &str = concat!(
    "{% set loop_messages = messages %}",
    "{% for message in loop_messages %}",
    "{% set content = '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n'",
    " + message['content'] | trim + '<|eot_id|>' %}",
    "{% if loop.index0 == 0 %}{% set content = bos_token + content %}{% endif %}",
    "{{ content }}",
    "{% endfor %}",
    "{% if add_generation_prompt %}",
    "{{ '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}",
    "{% endif %}"
);

#[test]
fn llama3_style_template_renders_exact_prompt_bytes() {
    let messages = [
        ChatMessage::new("system", "You are helpful."),
        ChatMessage::new("user", "Hi"),
    ];
    let rendered = render(LLAMA3, &messages, true, "<|begin_of_text|>", "<|eot_id|>").unwrap();
    assert_eq!(
        rendered,
        concat!(
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are helpful.<|eot_id|>",
            "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>",
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    );
    // Deterministic: identical input renders identical bytes.
    assert_eq!(
        render(LLAMA3, &messages, true, "<|begin_of_text|>", "<|eot_id|>").unwrap(),
        rendered
    );
    // Without the generation prompt the assistant header is absent.
    let plain = render(LLAMA3, &messages, false, "<|begin_of_text|>", "<|eot_id|>").unwrap();
    assert!(plain.ends_with("Hi<|eot_id|>"));
    assert!(!plain.contains("assistant"));
}

#[test]
fn chatml_style_template_trims_and_skips_the_system_turn_in_the_loop() {
    let template = concat!(
        "{%- if messages[0]['role'] == 'system' -%}",
        "{{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' -}}",
        "{%- endif -%}",
        "{%- for message in messages -%}",
        "{%- if message['role'] != 'system' -%}",
        "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' -}}",
        "{%- endif -%}",
        "{%- endfor -%}",
        "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}"
    );
    let messages = [
        ChatMessage::new("system", "be terse"),
        ChatMessage::new("user", "hello"),
    ];
    assert_eq!(
        render(template, &messages, true, "", "").unwrap(),
        "<|im_start|>system\nbe terse<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
    );
}

#[test]
fn elif_else_boolean_logic_and_parentheses_render_deterministically() {
    let messages = [ChatMessage::new("assistant", "x")];
    let template = concat!(
        "{% if messages[0]['role'] == 'system' %}s",
        "{% elif messages[0]['role'] == 'user' or (true and not false) %}u",
        "{% else %}a{% endif %}"
    );
    assert_eq!(render(template, &messages, false, "", "").unwrap(), "u");

    let template = "{% if (1 + 1 == 2) and not (2 == 3) %}yes{% else %}no{% endif %}";
    assert_eq!(render(template, &[], false, "", "").unwrap(), "yes");

    // Map property access is equivalent to string indexing.
    let template = "{{ messages[0].role }}/{{ messages[0]['role'] }}";
    assert_eq!(
        render(template, &messages, false, "", "").unwrap(),
        "assistant/assistant"
    );
}

#[test]
fn comments_and_whitespace_control_are_applied_to_output_text() {
    let template = "a  {#- note -#}  b {%- if true -%} c {%- endif -%} d";
    // Every `-` marker trims its adjacent whitespace, including the text
    // between the comment and the `if`.
    assert_eq!(render(template, &[], false, "", "").unwrap(), "abcd");
    // A comment alone renders nothing and a lone `{` stays literal text.
    assert_eq!(
        render("x{# ignored #}y { z", &[], false, "", "").unwrap(),
        "xy { z"
    );
}

#[test]
fn for_loop_variables_and_set_scopes_are_visible_inside_the_body() {
    let messages = [
        ChatMessage::new("user", "a"),
        ChatMessage::new("assistant", "b"),
        ChatMessage::new("user", "c"),
    ];
    let template = concat!(
        "{% for m in messages %}",
        "{% set tag = m.content | trim %}",
        "{{ loop.index }}:{{ loop.index0 }}:{{ tag }}",
        "{% if loop.first %}(first){% endif %}",
        "{% if loop.last %}(last){% endif %}",
        ";",
        "{% endfor %}"
    );
    assert_eq!(
        render(template, &messages, false, "", "").unwrap(),
        "1:0:a(first);2:1:b;3:2:c(last);"
    );
}

#[test]
fn every_documented_exclusion_is_rejected_with_a_specific_error() {
    // Unsupported tags.
    for tag in [
        "macro", "call", "filter", "include", "import", "raw", "with", "block", "do",
    ] {
        let source = format!("{{% {tag} x %}}");
        assert!(
            matches!(
                parse_error(&source),
                ChatTemplateError::UnsupportedTag { .. }
            ),
            "{tag}: {:?}",
            parse_error(&source)
        );
    }
    // Unsupported filter, function call, non-`==` assignment.
    assert_eq!(
        parse_error("{{ 'a' | upper }}"),
        ChatTemplateError::UnsupportedFilter {
            offset: 7,
            filter: "upper".into()
        }
    );
    assert_eq!(
        parse_error("{{ raise_exception('x') }}"),
        ChatTemplateError::UnsupportedCall { offset: 18 }
    );
    assert!(matches!(
        parse_error("{{ 1 = 1 }}"),
        ChatTemplateError::MalformedExpression { .. }
    ));
    // Unclosed and mismatched blocks.
    assert_eq!(
        parse_error("{% if true %}x"),
        ChatTemplateError::UnclosedBlock {
            offset: 2,
            block: "if"
        }
    );
    assert_eq!(
        parse_error("{% for m in messages %}x"),
        ChatTemplateError::UnclosedBlock {
            offset: 2,
            block: "for"
        }
    );
    assert!(matches!(
        parse_error("{% endfor %}"),
        ChatTemplateError::UnexpectedEndTag { .. }
    ));
    assert!(matches!(
        parse_error("{% endif %}"),
        ChatTemplateError::UnexpectedEndTag { .. }
    ));
    assert!(matches!(
        parse_error("{% elif true %}"),
        ChatTemplateError::UnexpectedEndTag { .. }
    ));
    assert!(matches!(
        parse_error("{% else %}"),
        ChatTemplateError::UnexpectedEndTag { .. }
    ));
    assert!(matches!(
        parse_error("{% if true %}{% else %}{% else %}{% endif %}"),
        ChatTemplateError::MalformedTag { .. }
    ));
    assert!(matches!(
        parse_error("{% if true %}{% else %}{% elif true %}{% endif %}"),
        ChatTemplateError::MalformedTag { .. }
    ));
    // Malformed tags and delimiters.
    assert!(matches!(
        parse_error("{% %}"),
        ChatTemplateError::MalformedTag { .. }
    ));
    assert_eq!(
        parse_error("{% if %}"),
        ChatTemplateError::MalformedExpression {
            offset: 5,
            reason: "expected a value"
        }
    );
    assert!(matches!(
        parse_error("{% set x %}"),
        ChatTemplateError::MalformedTag { .. }
    ));
    assert_eq!(
        parse_error("{{ 'unterminated }}"),
        ChatTemplateError::UnclosedDelimiter {
            offset: 3,
            delimiter: "string"
        }
    );
    assert_eq!(
        parse_error("{{ 'a' * 2 }}"),
        ChatTemplateError::MalformedExpression {
            offset: 7,
            reason: "unsupported character"
        }
    );
    assert_eq!(
        parse_error("{{ }}"),
        ChatTemplateError::MalformedExpression {
            offset: 3,
            reason: "expected a value"
        }
    );

    let messages = [ChatMessage::new("user", "hi")];
    // Unknown variables and properties, bad indexes and operand types are
    // render-time errors, because parsing does not resolve values.
    assert!(matches!(
        render_error("{{ unknown }}", &messages),
        ChatTemplateError::UnknownVariable { offset: 3, .. }
    ));
    assert!(matches!(
        render_error("{{ tools }}", &messages),
        ChatTemplateError::UnknownVariable { .. }
    ));
    assert!(matches!(
        render_error("{{ messages[0].nope }}", &messages),
        ChatTemplateError::UnknownProperty { .. }
    ));
    assert!(matches!(
        render_error("{{ messages[9] }}", &messages),
        ChatTemplateError::InvalidIndex { .. }
    ));
    assert!(matches!(
        render_error("{{ messages['role'] }}", &messages),
        ChatTemplateError::InvalidIndex { .. }
    ));
    assert!(matches!(
        render_error("{{ 'a' + 1 }}", &messages),
        ChatTemplateError::TypeMismatch { .. }
    ));
}

#[test]
fn for_over_a_non_list_and_output_of_a_non_string_are_rejected() {
    let messages = [ChatMessage::new("user", "hi")];
    assert!(matches!(
        render_error("{% for x in 'abc' %}{% endfor %}", &messages),
        ChatTemplateError::TypeMismatch { .. }
    ));
    // Integers print as text; containers do not.
    assert_eq!(render("{{ 1 }}", &messages, false, "", "").unwrap(), "1");
    assert!(matches!(
        render_error("{{ messages }}", &messages),
        ChatTemplateError::TypeMismatch { .. }
    ));
}

#[test]
fn empty_roles_are_rejected_before_any_output() {
    let messages = [ChatMessage::new("", "hi")];
    assert_eq!(
        render(LLAMA3, &messages, false, "", "").unwrap_err(),
        ChatTemplateError::EmptyRole { index: 0 }
    );
}

#[test]
fn output_is_capped_instead_of_growing_without_bound() {
    let template = "{% for m in messages %}{{ m.content }}{% endfor %}";
    let big = "x".repeat(MAX_RENDERED_BYTES + 1);
    let messages = [ChatMessage::new("user", big)];
    assert!(matches!(
        render_error(template, &messages),
        ChatTemplateError::RenderLimitExceeded { .. }
    ));
    // Exactly the cap still renders.
    let exact = "x".repeat(MAX_RENDERED_BYTES);
    let messages = [ChatMessage::new("user", exact)];
    assert_eq!(
        render(template, &messages, false, "", "").unwrap().len(),
        MAX_RENDERED_BYTES
    );
}

const CHATML: &str = concat!(
    "{% for message in messages %}",
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}",
    "{% endfor %}",
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
);

#[test]
fn rendered_chat_prompt_is_actually_tokenized_and_round_trips() {
    let tokenizer = ByteTokenizer::default();
    let messages = [
        ChatMessage::new("system", "be terse"),
        ChatMessage::new("user", "hello"),
    ];
    let template = ChatTemplate::parse(CHATML).unwrap();
    let request = ChatRequest {
        messages: &messages,
        add_generation_prompt: true,
        bos_token: "",
        eos_token: "",
    };
    let text = template.render(&request).unwrap();
    let options = EncodeOptions::default();
    let ids = render_chat_tokens(&template, &request, &tokenizer, options).unwrap();
    assert_eq!(
        ids,
        tokenizer.encode(&text, options).unwrap(),
        "the token path must encode exactly the rendered text"
    );
    assert_eq!(ids.len(), text.len());
    assert_eq!(
        tokenizer.decode(&ids, DecodeOptions::default()).unwrap(),
        text
    );
    // Encoding failures surface through the dedicated prompt error.
    let template = ChatTemplate::parse("{{ 'x' }}").unwrap();
    let tiny = EncodeOptions {
        max_tokens: 0,
        ..EncodeOptions::default()
    };
    assert!(matches!(
        render_chat_tokens(&template, &request, &tokenizer, tiny),
        Err(ChatPromptError::Tokenizer(_))
    ));
}
