#![cfg(feature = "private-tests")]
//! Complex shaped conversions through analysis, MIR validation and host emission.

use super::byte_slice_view_pipeline_test::with_lowered_case;
use radix_mir::{MirConversionFlavor, MirIntrinsic, MirStatementKind};
use radix_types::Type;

#[test]
fn shaped_complex_tensor_casts_reach_host_lowering() {
    for (from, to) in [
        ("cf32", "cf64"),
        ("cf64", "cf32"),
        ("complexus<f16>", "complexus<fractus[4, 3]>"),
    ] {
        for body in [
            format!("redde src ↠ {to}"),
            format!("sit tensor<{to}, [2, 3]> dst ↞ src\n redde dst"),
        ] {
            let source = format!("functio cast(tensor<{from}, [2, 3]> src) → tensor<{to}, [2, 3]> {{ {body} }}");
            with_lowered_case(&source, "la", false, |program, types| {
                let casts: Vec<_> = program
                    .functions
                    .iter()
                    .flat_map(|f| &f.blocks)
                    .flat_map(|b| &b.statements)
                    .filter_map(|s| match &s.kind {
                        MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                            MirIntrinsic::Convert(c) if c.flavor == MirConversionFlavor::Shaped => Some(c),
                            _ => None,
                        },
                        _ => None,
                    })
                    .collect();
                assert_eq!(casts.len(), 1, "{source}");
                let Type::Tensor(_, from_shape) = types.get(casts[0].source_ty.semantic_id()) else {
                    panic!("source is not a tensor")
                };
                let Type::Tensor(_, to_shape) = types.get(casts[0].target_ty.semantic_id()) else {
                    panic!("target is not a tensor")
                };
                assert!(types.index_equals(*from_shape, *to_shape));
            });
        }
    }
}

#[test]
fn shaped_complex_tensor_emits_host_object() {
    use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
    for (from, to) in [
        ("cf64", "cf32"),
        ("complexus<f16>", "complexus<fractus[4, 3]>"),
        ("complexus<bf16>", "cf64"),
    ] {
        let body = format!(
            "functio cast(tensor<{from}, [2, 3]> src) → tensor<{from}, [2, 3]> {{
            sit tensor<{to}, [2, 3]> mid ← src ↠ {to}
            sit tensor<{from}, [2, 3]> dst ↞ mid
            redde dst
        }}"
        );
        with_lowered_case_mode_and_interner(&body, "la", true, false, |validated, interner| {
            let object = radix_mir_clif::emit_object_with_device(validated, interner, &Default::default())
                .unwrap_or_else(|err| panic!("complex shaped conversion: {err:?}"));
            assert!(!object.bytes.is_empty());
        });
    }
}

#[test]
fn shaped_complex_register_casts_emit_host_object() {
    use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
    for family in ["vector<cf32, [4]>", "matrix<cf32, [2, 3]>"] {
        let target = family.replace("cf32", "cf64");
        let body = format!("functio cast({family} src) → {target} {{ redde src ↠ cf64 }}");
        with_lowered_case_mode_and_interner(&body, "la", true, false, |validated, interner| {
            let object = radix_mir_clif::emit_object_with_device(validated, interner, &Default::default())
                .unwrap_or_else(|err| panic!("{family}: {err:?}"));
            assert!(!object.bytes.is_empty());
        });
    }
}
