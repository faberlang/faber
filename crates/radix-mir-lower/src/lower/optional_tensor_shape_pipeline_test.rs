//! Shape checks on optional tensor parameters must read boxes without unwrapping.
//!
//! Both cases declare the omittable parameters as `tensor<f32, [N]> ∪ none ... coalesce null`, so
//! the formal is a nullable carrier: a present argument is a bare payload whose repeated size is
//! witnessed by the call-boundary shape check, not by an index-equal formal.

use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
use radix_mir::{MirIntrinsic, MirRuntimeCall, MirShapeExpr, MirStatementKind};

/// The `+++ faber` body of a corpus case, rewritten for the single-module lowering harness,
/// which has no Norma import resolver: `console.out ⇇ "§\n"(x)` becomes `print "§"(x)`.
pub(super) fn console_free_body(case: &str) -> String {
    case.split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap()
        .replace("import from \"norma:console\"\n\n", "")
        .replace("console.out ⇇ ", "print ")
        .replace("\\n\"(", "\"(")
        .to_owned()
}

#[test]
fn optional_tensor_shape_boundary_keeps_optional_boxes() {
    let case = include_str!("../../../../corpus/reference/type/tensor-runtime-shape/optional-tensor-boundary.fab");
    let source = console_free_body(case);
    with_lowered_case_mode_and_interner(&source, "en", true, false, |validated, interner| {
        let object = radix_mir_clif::emit_object_with_device(validated, interner, &Default::default())
            .expect("optional tensor shape checks emit on CLIF");
        let bridge = radix_mir_clif::abi::device::TENSOR_SHAPE_CHECK
            .name
            .as_bytes();
        assert!(
            object
                .bytes
                .windows(bridge.len())
                .any(|window| window == bridge),
            "fixture must emit shape checks"
        );
        let unwrap = radix_mir_clif::abi::OPT_BITS.name.as_bytes();
        assert!(
            !object
                .bytes
                .windows(unwrap.len())
                .any(|window| window == unwrap),
            "shape checks must not unwrap optional parameters"
        );
    });
}

#[test]
fn optional_tensor_shape_boundary_restores_ordinary_reads() {
    let case = include_str!("../../../../corpus/behavior/tensor/optional-shape-boundary/main.fab");
    let source = console_free_body(case);
    with_lowered_case_mode_and_interner(&source, "en", true, false, |validated, interner| {
        let object = radix_mir_clif::emit_object_with_device(validated, interner, &Default::default())
            .expect("optional tensor reads emit on CLIF");
        let unwrap = radix_mir_clif::abi::OPT_BITS.name.as_bytes();
        assert!(
            object
                .bytes
                .windows(unwrap.len())
                .any(|window| window == unwrap),
            "ordinary tensor reads still unwrap"
        );
    });
}

/// Every present argument of `check` witnesses the same size parameter, so its three calls
/// (equal sizes, omitted arguments, mismatched sizes) share one instance; the mismatched
/// call keeps a caller-side shape check that relates both scalar carriers, which is the
/// runtime refusal the case expects instead of a compile-time one.
#[test]
fn optional_tensor_shape_boundary_shares_one_instance() {
    let case = include_str!("../../../../corpus/reference/type/tensor-runtime-shape/optional-tensor-boundary.fab");
    let source = console_free_body(case);
    with_lowered_case_mode_and_interner(&source, "en", true, true, |validated, interner| {
        let functions = &validated.program().functions;
        let instances = functions
            .iter()
            .filter(|function| {
                function
                    .name
                    .is_some_and(|name| interner.resolve(name) == "check")
            })
            .collect::<Vec<_>>();
        assert_eq!(instances.len(), 1, "the three `check` calls share one instance");

        let callers = functions
            .iter()
            .filter(|function| function.name.is_none())
            .collect::<Vec<_>>();
        assert_eq!(callers.len(), 1, "one entry body");
        let boundary_checks: Vec<_> = callers[0]
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::RuntimeCall {
                    call: MirRuntimeCall { intrinsic: MirIntrinsic::TensorShapeCheck(check), .. },
                    ..
                } => Some(check.clone()),
                _ => None,
            })
            .filter(|check| {
                check
                    .size_bindings
                    .iter()
                    .any(|binding| binding.parameter == 0)
            })
            .collect();
        assert_eq!(boundary_checks.len(), 3, "one boundary check per `check` call");
        let mismatched = &boundary_checks[2];
        let related: Vec<_> = mismatched
            .relations
            .iter()
            .filter(|relation| relation.left == (MirShapeExpr::TensorAxis { argument: 1, axis: 0 }))
            .map(|relation| relation.right.clone())
            .collect();
        assert_eq!(
            related,
            vec![
                MirShapeExpr::ScalarArgument { argument: 4 },
                MirShapeExpr::ScalarArgument { argument: 3 },
            ],
            "the mismatched call relates its second argument to both size carriers"
        );
    });
}
