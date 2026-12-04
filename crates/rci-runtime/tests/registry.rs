#[path = "support/gguf.rs"]
#[allow(dead_code)]
mod gguf;
#[path = "../examples/support/transformer.rs"]
#[allow(dead_code)]
mod transformer;
use gguf::{Meta, Tensor};
use rci_runtime::{
    decoder::IncrementalDecoder,
    gemma3::load_gemma3,
    llama::{LlamaLoadOptions, load_llama},
    mistral::{MistralLoadOptions, load_mistral_swa},
    qwen2::load_qwen2,
    registry::{ArchitectureId, RegistryError, RegistryLoadOptions, load_architecture},
};
use std::io::{Cursor, Read, Seek, SeekFrom};
fn file(id: ArchitectureId) -> gguf::File {
    let f = transformer::fixture(2, 1, 2, 6, 2, vec![1, 4]).unwrap();
    let mut file = gguf::File::from_weights(2, 1, 2, 6, 2, &f.inputs);
    let ns = id.gguf_architecture();
    for (key, value) in &mut file.metadata {
        if let Some(suffix) = key.strip_prefix("llama.") {
            *key = format!("{ns}.{suffix}");
        }
        if key == "general.architecture" {
            *value = Meta::Text(ns.into());
        }
    }
    let mut norm = |name: String, n| {
        file.tensors.push(Tensor {
            name,
            dims: vec![n],
            values: vec![1.; n as usize],
            kind: 0,
            raw: None,
        })
    };
    if id == ArchitectureId::Gemma3 {
        for l in 0..2 {
            for (name, n) in [
                ("attn_q_norm", 2),
                ("attn_k_norm", 2),
                ("post_attention_norm", 4),
                ("post_ffw_norm", 4),
            ] {
                norm(format!("blk.{l}.{name}.weight"), n);
            }
        }
        for (key, value) in [
            ("attention.key_length", Meta::Number(2)),
            ("attention.sliding_window", Meta::Number(2)),
            ("attention.sliding_window_pattern", Meta::Number(2)),
            ("rope.freq_base", Meta::Float(10000.)),
        ] {
            file.metadata.push((format!("gemma3.{key}"), value));
        }
    }
    if id == ArchitectureId::Qwen2 {
        for l in 0..2 {
            for (name, n) in [("q", 4), ("k", 2), ("v", 2)] {
                file.tensors.push(Tensor {
                    name: format!("blk.{l}.attn_{name}.bias"),
                    dims: vec![n],
                    values: vec![0.125; n as usize],
                    kind: 0,
                    raw: None,
                });
            }
        }
    }
    file
}
#[test]
fn every_registered_dispatch_executes_the_same_strict_adapter_with_bounded_payload() {
    for id in [
        ArchitectureId::Llama,
        ArchitectureId::Qwen2,
        ArchitectureId::MistralSwa,
        ArchitectureId::Gemma3,
    ] {
        let data = file(id).bytes().0;
        let options = RegistryLoadOptions {
            mistral_sliding_window: if id == ArchitectureId::MistralSwa {
                Some(2)
            } else {
                None
            },
            ..Default::default()
        };
        let registered = load_architecture(&mut Cursor::new(&data), id, &options).unwrap();
        let mut reader = Cursor::new(&data);
        let direct = match id {
            ArchitectureId::Llama => load_llama(&mut reader, &options.dense),
            ArchitectureId::Qwen2 => load_qwen2(&mut reader, &options.dense),
            ArchitectureId::Gemma3 => load_gemma3(&mut reader, &options.dense),
            ArchitectureId::MistralSwa => load_mistral_swa(
                &mut reader,
                &MistralLoadOptions {
                    sliding_window: 2,
                    dense: LlamaLoadOptions::default(),
                },
            ),
        }
        .unwrap();
        assert_eq!(
            registered.weights.retained_payload_bytes(),
            direct.weights.retained_payload_bytes()
        );
        let mut a = IncrementalDecoder::new(registered.weights, 1 << 20).unwrap();
        let mut b = IncrementalDecoder::new(direct.weights, 1 << 20).unwrap();
        for part in [&[1, 4][..], &[2][..]] {
            assert_eq!(
                a.step(part).unwrap().logits.as_slice(),
                b.step(part).unwrap().logits.as_slice()
            );
        }
        let (bytes, payload) = file(id).bytes();
        let mut tiny = options;
        tiny.dense.max_weight_bytes = 1;
        let mut guarded = Guard {
            input: Cursor::new(bytes),
            payload: payload as u64,
        };
        assert!(load_architecture(&mut guarded, id, &tiny).is_err());
    }
}
struct Guard {
    input: Cursor<Vec<u8>>,
    payload: u64,
}
impl Read for Guard {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        assert!(self.input.position() < self.payload || out.is_empty());
        self.input.read(out)
    }
}
impl Seek for Guard {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.input.seek(pos)
    }
}
#[test]
fn explicit_policy_errors_happen_before_any_input_and_wrong_architectures_keep_preflight() {
    struct NoInput;
    impl Read for NoInput {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            panic!("invalid policy read input")
        }
    }
    impl Seek for NoInput {
        fn seek(&mut self, _: SeekFrom) -> std::io::Result<u64> {
            panic!("invalid policy sought input")
        }
    }
    for id in [
        ArchitectureId::Llama,
        ArchitectureId::Qwen2,
        ArchitectureId::Gemma3,
    ] {
        let options = RegistryLoadOptions {
            mistral_sliding_window: Some(32),
            ..Default::default()
        };
        assert!(matches!(
            load_architecture(&mut NoInput, id, &options),
            Err(RegistryError::InvalidPolicy(_))
        ));
    }
    for window in [None, Some(0)] {
        let options = RegistryLoadOptions {
            mistral_sliding_window: window,
            ..Default::default()
        };
        assert!(matches!(
            load_architecture(&mut NoInput, ArchitectureId::MistralSwa, &options),
            Err(RegistryError::InvalidPolicy(_))
        ));
    }
    for id in [
        ArchitectureId::Llama,
        ArchitectureId::Qwen2,
        ArchitectureId::MistralSwa,
        ArchitectureId::Gemma3,
    ] {
        let mut f = file(id);
        for (key, value) in &mut f.metadata {
            if key == "general.architecture" {
                *value = Meta::Text("unsupported".into());
            }
        }
        let (bytes, payload) = f.bytes();
        let mut input = Guard {
            input: Cursor::new(bytes),
            payload: payload as u64,
        };
        let options = RegistryLoadOptions {
            mistral_sliding_window: if id == ArchitectureId::MistralSwa {
                Some(2)
            } else {
                None
            },
            ..Default::default()
        };
        assert!(matches!(
            load_architecture(&mut input, id, &options),
            Err(RegistryError::Load(_))
        ));
    }
}
