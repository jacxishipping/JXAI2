use rci_model::compatibility::{
    ArchitectureRegistry, AttentionPolicy, SPLIT_METADATA_KEYS, TokenizerProfile, checkpoints,
};
use serde_json::{Value, json};
pub fn catalogue_json() -> Value {
    json!({
        "schema_version":3,
        "scope":"Exact individually measured GGUF artifacts, not general family or release support. Hash verification plus strict runtime validation is required. Tokenizer labels are separate qualified profiles, not automatically executed. Declared context is a GGUF metadata ceiling, not verified training history. Sharding records how many GGUF parts an identity covers; multi-part loads validate the set as one model under one aggregate admission budget.",
        "architectures":ArchitectureRegistry.supported_architectures().iter().map(|name| {
            let id=ArchitectureRegistry.resolve(name).unwrap();
            json!({"id":id.as_str(),"gguf_architecture":id.gguf_architecture(),"strict_loader":format!("rci_runtime::registry::load_architecture({})",id.as_str()),"requires_explicit_window":id==rci_model::compatibility::ArchitectureId::MistralSwa})
        }).collect::<Vec<_>>(),
        "checkpoints":checkpoints().iter().map(|e| {
            let d=e.dimensions();
            let policy=match e.attention_policy(){
                AttentionPolicy::FullCausal=>json!({"kind":"full_causal"}),
                AttentionPolicy::Sliding{window}=>json!({"kind":"sliding","window":window}),
                AttentionPolicy::Hybrid{window,full_interval}=>json!({"kind":"hybrid","window":window,"full_attention_interval":full_interval}),
            };
            let tokenizer_report=match e.tokenizer(){Some(TokenizerProfile::LlamaSpm)=>Some("docs/qualification/stories260k-spm.json"),Some(TokenizerProfile::Qwen2Bpe)=>Some("docs/qualification/qwen2.5-0.5b-tokenizer.json"),None=>None};
            json!({"id":e.id(),"architecture":e.architecture().as_str(),"file_name_hint":e.file_name(),"file_len":e.file_len(),"sha256":e.sha256(),"repository":e.repository(),"repository_revision":e.revision(),"derivation":e.derivation(),"dimensions":{"declared_context":d.context_length,"embedding_width":d.embedding_length,"feed_forward_width":d.feed_forward_length,"layers":d.block_count,"heads":d.attention_heads,"kv_heads":d.kv_heads,"head_width":e.head_dimension(),"vocabulary":e.vocabulary()},"bos_token":e.bos_token(),"eos_token":e.eos_token(),"matrix_formats":e.matrix_formats().iter().map(|f|f.as_str()).collect::<Vec<_>>(),"activation_dtype":"F32","normalization_dtype":"F32","attention_policy":policy,"sharding":{"part_count":e.shard_count(),"split_metadata_keys":SPLIT_METADATA_KEYS,"aggregate_admission_budget":true},"policy_authority":e.policy_authority(),"tokenizer_profile":e.tokenizer().map(|t|t.as_str()),"tokenizer_evidence_report":tokenizer_report,"evidence_report":e.evidence_report(),"evidence_sha256_json_pointer":e.evidence_sha256_pointer(),"evidence_records_json_pointer":e.evidence_records_pointer(),"measured_retained_payload_bytes":e.measured_retained_payload_bytes(),"smoke_prompt":e.smoke_prompt(),"smoke_first_id":e.smoke_first_id()})
        }).collect::<Vec<_>>()
    })
}
