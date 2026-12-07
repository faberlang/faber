//! Real-source StableHLO parity against the independent AIR evaluator.
use super::super::{AnalyzeRequest, Config, ModuleCompileRequest, Session, analyze_source, compile};
use crate::air::independent_reference::forward::{Data, Tensor, evaluate};
use crate::codegen::Target;

fn f(shape: &[usize], data: &[f32]) -> Tensor {
    Tensor { shape: shape.to_vec(), data: Data::F32(data.to_vec()) }
}
fn i(shape: &[usize], data: &[i32]) -> Tensor {
    Tensor { shape: shape.to_vec(), data: Data::I32(data.to_vec()) }
}
fn json(t: &Tensor) -> serde_json::Value {
    match &t.data {
        Data::F32(data) => serde_json::json!({"dtype":"f32", "shape":t.shape, "data":data}),
        Data::I32(data) => serde_json::json!({"dtype":"i32", "shape":t.shape, "data":data}),
        _ => panic!("unsupported PJRT input/output dtype"),
    }
}

#[test]
fn stablehlo_forward_reference_pjrt() {
    let x = f(&[2, 3], &[1., -2., 3., 4., 0.5, -1.]);
    let cases = [
        (
            "dense",
            include_str!("../../../../scripta/fixtures/stablehlo-xla/source/matmul.fab"),
            vec![x.clone(), f(&[3, 2], &[0.5, -1., 2., 1., -0.5, 0.25])],
        ),
        (
            "prob",
            include_str!("../../../../scripta/fixtures/stablehlo-xla/source/softmax.fab"),
            vec![x.clone()],
        ),
        (
            "norm",
            include_str!("../../../../scripta/fixtures/stablehlo-xla/source/rmsnorm.fab"),
            vec![x, f(&[3], &[1., 0.5, 2.])],
        ),
        (
            "loss",
            include_str!("../../../../scripta/fixtures/stablehlo-xla/source/cross-entropy.fab"),
            vec![
                f(&[2, 3], &[1., 2., 3., -1., 1., 0.]),
                f(&[2, 3], &[0., 0., 1., 0., 1., 0.]),
            ],
        ),
        (
            "step",
            include_str!("../../../../scripta/fixtures/stablehlo-xla/source/stencil.fab"),
            vec![
                f(&[4, 4], &[0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15.]),
                i(&[4], &[3, 0, 1, 2]),
                i(&[4], &[1, 2, 3, 0]),
                i(&[4], &[3, 0, 1, 2]),
                i(&[4], &[1, 2, 3, 0]),
            ],
        ),
    ];
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::AirStableHlo),
    );
    for (name, source, inputs) in cases {
        let analysis = analyze_source(&session, "stablehlo.fab", source, AnalyzeRequest::default()).unwrap();
        let air = crate::air::lower_program_with_imports(
            &analysis.hir,
            &analysis.radix_lanes,
            &analysis.interner,
            &analysis.types,
            &[],
        )
        .unwrap();
        let mut malformed = inputs.clone();
        malformed[0].shape = vec![1];
        assert!(
            evaluate(&air.functions[0], &analysis.types, &malformed).is_err(),
            "{name} accepted a mismatched input shape"
        );
        let result = evaluate(&air.functions[0], &analysis.types, &inputs).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        if name == "dense" {
            assert_eq!(result.data, Data::F32(vec![-5., -2.25, 3.5, -3.75]));
        }
        if name == "step" {
            let mut invalid = inputs.clone();
            invalid[1] = i(&[4], &[4, 0, 1, 2]);
            assert!(evaluate(&air.functions[0], &analysis.types, &invalid).is_err());
        }
        let compiled = compile(&session, "stablehlo.fab", source, ModuleCompileRequest::default());
        let emitted = match compiled.output {
            Some(crate::Output::AirStableHlo(out)) => out.code,
            _ => panic!("{name}: {:?}", compiled.diagnostics),
        };
        if let Some(python) = std::env::var_os("STABLEHLO_XLA_PYTHON") {
            let dir = tempfile::tempdir().unwrap();
            let mlir = dir.path().join("program.mlir");
            let case = dir.path().join("cases.json");
            let reference = dir.path().join("reference.json");
            std::fs::write(&mlir, emitted).unwrap();
            std::fs::write(
                &case,
                serde_json::json!({"cases":[{"name":name,"inputs":inputs.iter().map(json).collect::<Vec<_>>()}]})
                    .to_string(),
            )
            .unwrap();
            std::fs::write(
                &reference,
                serde_json::json!({"cases":[{"name":name,"outputs":[json(&result)]}]}).to_string(),
            )
            .unwrap();
            let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripta/run-stablehlo-xla.py");
            let platform = std::env::var("STABLEHLO_XLA_PLATFORM").unwrap_or_else(|_| "cpu".into());
            let status = std::process::Command::new(python)
                .arg(script)
                .arg("--mlir")
                .arg(mlir)
                .arg("--cases")
                .arg(case)
                .arg("--reference")
                .arg(reference)
                .args(["--entry", name, "--platform", &platform])
                .status()
                .unwrap();
            assert!(status.success(), "{name}: PJRT failed: {status}");
        }
    }
}
