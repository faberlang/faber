//! The printer contract: validate first; sort failures into `Invalid`, `Refused`
//! and `NotImplemented`; carry stages, launches and bindings.

use crate::common;

use common::{io_params, program, softmax};
use radix_kir::fold::FoldScope;
use radix_kir::printer::{
    Artifact, Binding, PrintError, Printed, PrintedStage, Printer, RefusalClass, admit,
};
use radix_kir::{BoundParam, Program, Stmt, Target, TargetKind};

/// A printer that prints one line per stage.
struct Listing;

impl Printer for Listing {
    fn kind(&self) -> TargetKind {
        TargetKind::Metal
    }

    fn print(&self, program: &Program, target: &Target) -> Result<Printed, PrintError> {
        admit(program, target, self.kind(), "listing")?;
        let stages = program
            .stages
            .iter()
            .map(|stage| PrintedStage {
                entry: stage.name().to_owned(),
                launch: stage.launch.clone(),
                bindings: {
                    let mut bindings = stage
                        .params()
                        .iter()
                        .filter_map(|param| BoundParam::of(param))
                        .enumerate()
                        .map(|(slot, param)| Binding {
                            slot: u32::try_from(slot).expect("small"),
                            source: radix_kir::BindingSource::Param(param),
                        })
                        .collect::<Vec<_>>();
                    let block = radix_kir::ConstantsBlock::layout(stage.name(), stage.params())
                        .expect("layout");
                    bindings.push(Binding {
                        slot: u32::try_from(bindings.len()).expect("small"),
                        source: radix_kir::BindingSource::Constants(block),
                    });
                    bindings
                },
            })
            .collect();
        Ok(Printed {
            artifact: Artifact::Text(format!("{}\n", program.name)),
            stages,
            extent_map: program.extent_map.clone(),
            scratch: program.scratch.clone(),
        })
    }
}

#[test]
fn a_valid_program_prints_with_stages_bindings_and_extent_map() {
    let metal = Target::metal();
    let program = softmax(&metal, FoldScope::Subgroup);
    let printed = Listing.print(&program, &metal).expect("prints");
    assert_eq!(printed.artifact.text(), Some("row_softmax\n"));
    assert_eq!(printed.stages.len(), 1);
    assert_eq!(printed.stages[0].entry, "k");
    // Two bound buffers, then one constants block carrying the folded
    // extents (and any window): every printer emits the block.
    assert_eq!(printed.stages[0].bindings.len(), 3);
    assert_eq!(printed.stages[0].bindings[2].slot, 2);
    let block = match &printed.stages[0].bindings[2].source {
        radix_kir::BindingSource::Constants(block) => block,
        other => panic!("expected a constants block, got {other:?}"),
    };
    assert_eq!(
        block
            .entries
            .iter()
            .filter(|entry| matches!(entry.value, radix_kir::ConstantValue::Extent { .. }))
            .count(),
        2
    );
    assert_eq!(printed.extent_map, program.extent_map);
    assert_eq!(Artifact::Bytes(vec![1]).text(), None);
}

#[test]
fn an_invalid_program_is_refused_as_invalid_with_the_validator_errors() {
    let metal = Target::metal();
    let bad = program(&metal, io_params(), vec![Stmt::Break]);
    match Listing.print(&bad, &metal) {
        Err(PrintError::Invalid(errors)) => assert_ne!(errors.len(), 0),
        other => panic!("expected Invalid, got {other:?}"),
    }
}

#[test]
fn a_valid_program_the_target_cannot_lower_is_refused_with_the_capability_report() {
    // Workgroup folds are valid KIR but the first Cranelift cut has no barriers; a Cranelift-kind printer is refused by name.
    struct Cranelift;
    impl Printer for Cranelift {
        fn kind(&self) -> TargetKind {
            TargetKind::Cranelift
        }
        fn print(&self, program: &Program, target: &Target) -> Result<Printed, PrintError> {
            admit(program, target, self.kind(), "cranelift")?;
            Err(PrintError::not_implemented("everything", "cranelift"))
        }
    }
    let cranelift = Target::cranelift();
    let program = softmax(&cranelift, FoldScope::Workgroup);
    match Cranelift.print(&program, &cranelift) {
        Err(PrintError::Refused { missing }) => {
            assert!(!missing.is_supported());
            assert!(
                missing.render().contains("workgroup-barrier"),
                "{}",
                missing.render()
            );
        }
        other => panic!("expected Refused, got {other:?}"),
    }
}

#[test]
fn a_supported_program_that_the_printer_has_not_implemented_is_named() {
    struct Stub;
    impl Printer for Stub {
        fn kind(&self) -> TargetKind {
            TargetKind::Cranelift
        }
        fn print(&self, program: &Program, target: &Target) -> Result<Printed, PrintError> {
            admit(program, target, self.kind(), "stub")?;
            Err(PrintError::not_implemented("printer", "stub"))
        }
    }
    let t = Target::cranelift();
    let empty = program(&t, io_params(), vec![]);
    let error = Stub.print(&empty, &t).unwrap_err();
    assert_eq!(
        error,
        PrintError::NotImplemented {
            feature: "printer".into(),
            printer: "stub",
            issue: "stub_not_yet".into(),
            class: RefusalClass::NotYet,
        }
    );
    assert_eq!(
        error.to_string(),
        "stub printer: printer is not implemented"
    );
    assert_eq!(error.issue(), Some("stub_not_yet"));
}

/// A printer refusal names its designed gap in the issue a diagnostic carries.
#[test]
fn a_not_implemented_refusal_carries_a_not_yet_issue() {
    let unnamed = PrintError::not_implemented("a construct", "listing");
    assert_eq!(unnamed.issue(), Some("listing_not_yet"));
    let named = PrintError::not_implemented_named("a construct", "listing", "a_construct");
    assert_eq!(named.issue(), Some("listing_a_construct_not_yet"));
    for error in [unnamed, named] {
        assert!(
            error
                .issue()
                .is_some_and(|issue| issue.ends_with("_not_yet")),
            "a not-implemented printer refusal must carry a not-yet issue: {error:?}"
        );
    }
}

#[test]
fn each_refusal_constructor_carries_its_class() {
    let impossible = PrintError::impossible("a language rule", "listing");
    assert_eq!(impossible.class(), Some(RefusalClass::Impossible));
    assert_eq!(impossible.issue(), Some("listing_unsupported"));
    let not_yet = PrintError::not_yet("a construct", "listing");
    assert_eq!(not_yet.class(), Some(RefusalClass::NotYet));
    assert_eq!(not_yet.issue(), Some("listing_not_yet"));
    let internal = PrintError::internal("an unreachable arm", "listing");
    assert_eq!(internal.class(), Some(RefusalClass::Internal));
    assert_eq!(internal.issue(), Some("listing_unsupported"));
    // Impossible and Internal share the unsupported issue but not the class.
    assert_ne!(impossible.class(), internal.class());
    // The unnamed limit constructor builds Impossible, under the same issue.
    let unnamed = PrintError::unsupported("a target limit", "listing");
    assert_eq!(unnamed.class(), Some(RefusalClass::Impossible));
    assert_eq!(unnamed.issue(), Some("listing_unsupported"));
    // The legacy not-implemented constructor keeps building NotYet.
    let legacy = PrintError::not_implemented("a construct", "listing");
    assert_eq!(legacy.class(), Some(RefusalClass::NotYet));
    // The other refusals are not not-implemented gaps and carry no class.
    assert_eq!(PrintError::Invalid(Vec::new()).class(), None);
}

#[test]
fn a_printer_refuses_a_target_of_another_kind_by_name() {
    let nv = Target::nvptx_sm80();
    let program = softmax(&nv, FoldScope::Workgroup);
    let error = Listing.print(&program, &nv).unwrap_err();
    assert!(
        matches!(&error, PrintError::NotImplemented { feature, printer: "listing", .. } if feature.contains("nvptx-sm80")),
        "{error:?}"
    );
}

#[test]
fn a_program_built_for_another_target_is_invalid() {
    let program = softmax(&Target::wgsl(), FoldScope::Workgroup);
    let metal = Target::metal();
    match Listing.print(&program, &metal) {
        Err(PrintError::Invalid(errors)) => {
            assert!(
                errors
                    .iter()
                    .any(|e| matches!(e, radix_kir::ValidationError::TargetMismatch { .. })),
                "{errors:?}"
            );
        }
        other => panic!("expected Invalid, got {other:?}"),
    }
}

#[test]
fn kernel_stages_only_refuses_a_routine_stage_by_name() {
    use radix_kir::build::ProgramBuilder;
    use radix_kir::printer::kernel_stages_only;
    use radix_kir::program::{RoutineCall, RoutineOp, StageSpan};
    use radix_kir::target::accelerate_routines;
    use radix_kir::{Access, KernelTier, Launch, Param, ScalarType, Size, Target};

    let mut target = Target::cranelift();
    target.routines = accelerate_routines();
    let call = RoutineCall {
        name: "gemm_f32".into(),
        params: vec![
            Param::buffer("left", ScalarType::F32, Access::Read),
            Param::buffer("right", ScalarType::F32, Access::Read),
            Param::buffer("out", ScalarType::F32, Access::Write),
        ],
        op: RoutineOp::Gemm {
            left: "left".into(),
            right: "right".into(),
            out: "out".into(),
            m: Size::lit(4),
            k: Size::lit(4),
            n: Size::lit(4),
        },
    };
    let mut builder = ProgramBuilder::new("gemm", &target, KernelTier::Default);
    builder.routine(call, Launch::linear(Size::lit(1), Size::lit(1)));
    builder.span(StageSpan::default());
    let program = builder.build();
    match kernel_stages_only(&program, "listing") {
        Err(PrintError::RoutineStage {
            stage,
            routine,
            printer,
        }) => {
            assert_eq!(
                (stage, routine.as_str(), printer),
                (1, "gemm_f32", "listing")
            );
        }
        other => panic!("expected RoutineStage, got {other:?}"),
    }
}

#[test]
fn a_constants_binding_is_not_a_parameter() {
    use radix_kir::printer::ConstantsBlock;
    let block = ConstantsBlock::layout(
        "k_constants",
        &[radix_kir::Param::Range {
            name: "window".into(),
        }],
    )
    .unwrap();
    let binding = Binding {
        slot: 0,
        source: radix_kir::BindingSource::Constants(block),
    };
    assert_eq!(binding.param(), None);
}

/// A printer refusal's issue says which class it is: a limit or an internal
/// error ends in `_unsupported`, a designed gap in `_not_yet`, and the two
/// differ.
#[test]
fn an_unsupported_refusal_issue_is_not_a_not_yet_issue() {
    let limit = PrintError::unsupported("a construct", "listing");
    let gap = PrintError::not_implemented("a construct", "listing");
    for (name, error) in [("unsupported", &limit)] {
        let issue = error
            .issue()
            .expect("a NotImplemented refusal carries an issue");
        assert_eq!(issue, "listing_unsupported");
        assert!(
            !issue.ends_with("_not_yet"),
            "the {name} refusal must not name a gap: {issue}"
        );
    }
    assert_eq!(gap.issue(), Some("listing_not_yet"));
    assert_ne!(gap.issue(), limit.issue());
}

#[test]
fn bound_parameters_exclude_folded_numeric_scalars() {
    use radix_kir::{Param, ScalarType, Type};
    let numeric = Param::Scalar {
        name: "scale".into(),
        ty: Type::Scalar(ScalarType::F32),
    };
    assert!(BoundParam::of(&numeric).is_none());
    let record = radix_kir::types::Record {
        name: "config".into(),
        size: 4,
        align: 4,
        fields: vec![],
    };
    let param = Param::Scalar {
        name: "config".into(),
        ty: Type::Record(record.clone()),
    };
    assert_eq!(
        BoundParam::of(&param),
        Some(BoundParam::Scalar {
            name: "config".into(),
            record
        })
    );
}
