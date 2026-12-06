//! Real-pipeline regression for the `indexed-tensor/axis-one-*` corpus cases.
//!
//! The six cases pin the `gather(axis, ids)` / `scatter(axis, ids, updates)`
//! MIR operand order against `validate_tensor_indexed`: the pipeline must
//! hand the validator `[source, ids, axis]` (scatter: `[source, ids, updates,
//! axis, policy]`), never the swapped `[source, axis, ids]` layout whose dual
//! E0470 ("tensor indexed ids is not a tensor<i32 | u32, [n]>" plus "tensor
//! indexed axis must be a nonnegative int constant") rejected the cases at
//! MIR validation.
//!
//! The proof drives the checked-in corpus sources through the module driver's
//! own MIR route: semantic analysis, the AIR backward bundle (bridge-produced
//! forward bodies for the indexed-scatter functions, generated companions for
//! the VJP cases), the HIR-to-MIR lowering that carries a gather-only forward
//! function, companion installation, and MIR validation.

use crate::driver::{AnalyzeRequest, DeviceMode, analyze_source};

const AXIS_ONE_CASES: &[(&str, &str)] = &[
    (
        "axis-one-bounds-clif",
        include_str!("../../../../corpus/behavior/indexed-tensor/axis-one-bounds-clif/main.fab"),
    ),
    (
        "axis-one-bounds-interpreter",
        include_str!("../../../../corpus/behavior/indexed-tensor/axis-one-bounds-interpreter/main.fab"),
    ),
    (
        "axis-one-clif",
        include_str!("../../../../corpus/behavior/indexed-tensor/axis-one-clif/main.fab"),
    ),
    (
        "axis-one-interpreter",
        include_str!("../../../../corpus/behavior/indexed-tensor/axis-one-interpreter/main.fab"),
    ),
    (
        "axis-one-vjp-clif",
        include_str!("../../../../corpus/behavior/indexed-tensor/axis-one-vjp-clif/main.fab"),
    ),
    (
        "axis-one-vjp-interpreter",
        include_str!("../../../../corpus/behavior/indexed-tensor/axis-one-vjp-interpreter/main.fab"),
    ),
];

/// The `+++ faber` body of a corpus case, without frontmatter or expectation
/// sections.
fn case_body(case: &str) -> &str {
    let body = case
        .split_once("+++ faber\n")
        .expect("case has a faber section")
        .1;
    body.split_once("\n+++ ").map_or(body, |(body, _)| body)
}

fn en_locale_pack() -> crate::locale::LocalePack {
    crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).expect("en locale pack")
}

/// Every `axis-one-*` case lowers through the driver's MIR route to validated
/// MIR, and every indexed gather in it carries `[source, ids, axis]`: the ids
/// operand stays at `args[1]` and the axis `1` constant is trailing.
#[test]
fn axis_one_corpus_cases_clear_mir_validation() {
    use crate::mir::{MirCollectionOp, MirConstant, MirIntrinsic, MirOperand, MirStatementKind};

    let session = crate::driver::Session::new(
        crate::driver::Config::default()
            .with_target(crate::codegen::Target::MirClif)
            .with_resolved_locale_pack(en_locale_pack()),
    );
    for (name, case) in AXIS_ONE_CASES {
        let mut analysis = analyze_source(&session, "axis_one.fab", case_body(case), AnalyzeRequest::default())
            .unwrap_or_else(|diagnostics| {
                panic!(
                    "{name}: analysis failed: {:?}",
                    diagnostics
                        .iter()
                        .filter(|diagnostic| diagnostic.severity == crate::diagnostics::Severity::Error)
                        .collect::<Vec<_>>()
                )
            });
        super::prepare_mir_lowering_interner(&mut analysis);
        let lowered = super::lower_mir_with_context_for_target(&mut analysis, false, DeviceMode::default())
            .unwrap_or_else(|error| panic!("{name}: MIR lowering or validation failed: {}", error.message));

        let mut gathers = 0_usize;
        for call in lowered
            .validated
            .program()
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.statements)
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::RuntimeCall { call, .. } => Some(call),
                _ => None,
            })
        {
            match call.intrinsic {
                MirIntrinsic::Collection(MirCollectionOp::TensorIndexedGather) => {
                    gathers += 1;
                    assert_eq!(call.args.len(), 3, "{name}: gather layout is [source, ids, axis]");
                    assert!(
                        !matches!(call.args[1], MirOperand::Constant(_)),
                        "{name}: ids must stay at args[1], not the axis constant: {:?}",
                        call.args
                    );
                    assert_eq!(
                        call.args[2],
                        MirOperand::Constant(MirConstant::Int(1)),
                        "{name}: axis 1 must be the trailing constant"
                    );
                }
                MirIntrinsic::Collection(MirCollectionOp::TensorIndexedScatter) => {
                    assert_eq!(
                        call.args.len(),
                        5,
                        "{name}: scatter layout is [source, ids, updates, axis, policy]"
                    );
                    assert!(
                        !matches!(call.args[1], MirOperand::Constant(_)),
                        "{name}: ids must stay at args[1]: {:?}",
                        call.args
                    );
                    assert!(
                        matches!(call.args[3], MirOperand::Constant(MirConstant::Int(1))),
                        "{name}: axis 1 must precede the policy constant: {:?}",
                        call.args
                    );
                }
                _ => {}
            }
        }
        assert!(gathers > 0, "{name}: the case gathers on axis one");
    }
}
