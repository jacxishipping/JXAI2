use rci_kernels::{
    AttentionError, CausalConfig, KernelError,
    registry::{KernelRegistry, Precision, Request},
};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};
fn meta(d: &[usize]) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(d).unwrap()).unwrap()
}
#[test]
fn attention_preview_preserves_buffers_and_execution_reports_workspace_and_precision() {
    let q = TensorView::new(&[0.; 6], meta(&[3, 2, 1])).unwrap();
    let k = TensorView::new(&[0.; 3], meta(&[3, 1, 1])).unwrap();
    let v = TensorView::new(&[2., 4., 9.], meta(&[3, 1, 1])).unwrap();
    let registry = KernelRegistry::new();
    let config = CausalConfig::new(1., 0, 0, 3).unwrap();
    let mut data = [99.; 6];
    let mut scratch = [777.; 5];
    let report = registry
        .select(&Request::CausalAttention {
            q: &q,
            k: &k,
            v: &v,
            config,
            workspace: &mut scratch,
            out: &mut TensorViewMut::new(&mut data, meta(&[3, 2, 1])).unwrap(),
        })
        .unwrap();
    assert_eq!(data, [99.; 6]);
    assert_eq!(scratch, [777.; 5]);
    assert_eq!(report.workspace_bytes, 24);
    assert_eq!(report.selected.accumulation, Precision::F64);
    assert_eq!(report.selected.dtype, Precision::F32);
    assert_eq!(report.workload.dimensions, [3, 3, 2, 1, 1, 1]);
    assert_eq!(report.selected.id, "scalar.f32.causal_attention");
    let json = serde_json::to_value(&report).unwrap();
    assert_eq!(json["workspace_bytes"], 24);
    assert_eq!(json["selected"]["accumulation"], "F64");
    let result = registry
        .run(Request::CausalAttention {
            q: &q,
            k: &k,
            v: &v,
            config,
            workspace: &mut scratch,
            out: &mut TensorViewMut::new(&mut data, meta(&[3, 2, 1])).unwrap(),
        })
        .unwrap();
    assert_eq!(data, [2., 2., 3., 3., 5., 5.]);
    assert_eq!(scratch[3..], [777.; 2]);
    assert_eq!(result.scalar_value, None);
    assert_eq!(result.report.workspace_bytes, 24);
}
#[test]
fn invalid_attention_previews_and_runs_preserve_output_and_scratch() {
    let q = TensorView::new(&[1.; 2], meta(&[2, 1, 1])).unwrap();
    let k = TensorView::new(&[1.; 2], meta(&[2, 1, 1])).unwrap();
    let registry = KernelRegistry::new();
    let config = CausalConfig::new(1., 0, 0, 2).unwrap();
    for (values, length, expected) in [
        (
            [1., 2.],
            1,
            AttentionError::WorkspaceTooSmall {
                required: 2,
                actual: 1,
            },
        ),
        (
            [1., f32::NAN],
            2,
            AttentionError::NonFiniteInput {
                operand: "v",
                index: [1, 0, 0],
            },
        ),
    ] {
        let v = TensorView::new(&values, meta(&[2, 1, 1])).unwrap();
        let mut data = [99.; 2];
        let mut scratch = vec![777.; length];
        assert_eq!(
            registry
                .select(&Request::CausalAttention {
                    q: &q,
                    k: &k,
                    v: &v,
                    config,
                    workspace: &mut scratch,
                    out: &mut TensorViewMut::new(&mut data, meta(&[2, 1, 1])).unwrap()
                })
                .unwrap_err(),
            KernelError::Attention(expected.clone())
        );
        assert_eq!(
            registry
                .run(Request::CausalAttention {
                    q: &q,
                    k: &k,
                    v: &v,
                    config,
                    workspace: &mut scratch,
                    out: &mut TensorViewMut::new(&mut data, meta(&[2, 1, 1])).unwrap()
                })
                .unwrap_err(),
            KernelError::Attention(expected)
        );
        assert_eq!(data, [99.; 2]);
        assert!(scratch.iter().all(|&x| x == 777.));
    }
}
#[test]
fn online_attention_reports_its_bounded_scratch_and_preview_preserves_storage() {
    let q = TensorView::new(&[0.; 2], meta(&[1, 2, 1])).unwrap();
    let k = TensorView::new(&[0.; 65], meta(&[65, 1, 1])).unwrap();
    let v = TensorView::new(&[2.; 65], meta(&[65, 1, 1])).unwrap();
    let registry = KernelRegistry::scalar();
    let mut scratch = [777.; 35];
    let mut data = [99.; 2];
    let config = CausalConfig::new(1., 64, 0, 65).unwrap();
    let report = registry
        .select(&Request::OnlineAttention {
            q: &q,
            k: &k,
            v: &v,
            config,
            workspace: &mut scratch,
            out: &mut TensorViewMut::new(&mut data, meta(&[1, 2, 1])).unwrap(),
        })
        .unwrap();
    assert_eq!(report.workspace_bytes, 33 * 8);
    assert_eq!(report.selected.id, "scalar.f32.online_attention");
    assert_eq!(report.selected.accumulation, Precision::F64);
    assert_eq!(data, [99.; 2]);
    assert_eq!(scratch, [777.; 35]);
    registry
        .run(Request::OnlineAttention {
            q: &q,
            k: &k,
            v: &v,
            config,
            workspace: &mut scratch,
            out: &mut TensorViewMut::new(&mut data, meta(&[1, 2, 1])).unwrap(),
        })
        .unwrap();
    assert_eq!(data, [2.; 2]);
    assert_eq!(scratch[33..], [777.; 2]);
    data.fill(99.);
    scratch.fill(777.);
    assert!(
        registry
            .run(Request::OnlineAttention {
                q: &q,
                k: &k,
                v: &v,
                config,
                workspace: &mut scratch[..32],
                out: &mut TensorViewMut::new(&mut data, meta(&[1, 2, 1])).unwrap()
            })
            .is_err()
    );
    assert_eq!(data, [99.; 2]);
    assert_eq!(scratch, [777.; 35]);
}
