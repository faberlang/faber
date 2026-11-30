//! The kernel tier reaches the MIR device metadata the emitters read, and the
//! safe switch lowers it to the default tier (operator ruling 2026-10-28).

use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{KernelLowering, MirLoweringOptions, lower_analyzed_unit};
use crate::program::analyze_prepared_program_name;
use radix_mir::device::{KernelTier, MirDeviceRole};
use radix_mir::{MirBinOp, MirCallee, MirConstant, MirFunctionOrigin, MirOperand, MirStatementKind, MirValueKind};

const SOURCE: &str = r#"+++
locale = "en"
+++
@ kernel
@ public
fn plain(f32 x) → f32 { return x + 1.0 }

@ kernel relaxed
@ public
fn loose(f32 x) → f32 { return x + 1.0 }

@ kernel unsafe
@ public
fn raw(f32 x) → f32 { return x + 1.0 }

main {}
"#;

/// The tier carried by each kernel's device metadata row, in source order.
fn lowered_tiers(config: Config) -> Vec<KernelTier> {
    let unit = analyze_prepared_program_name(&Session::new(config), "tiers.fab", SOURCE)
        .unwrap_or_else(|errors| panic!("source must analyze: {errors:?}"));
    let lowered = lower_analyzed_unit(
        unit.application_view(),
        MirLoweringOptions { kernel_lowering: KernelLowering::Device, ..Default::default() },
    )
    .expect("kernels lower");
    lowered
        .validated
        .program()
        .functions
        .iter()
        .filter_map(|function| lowered.device_function_metadata.get(&function.id))
        .map(|metadata| metadata.tier)
        .collect()
}

#[test]
fn the_declared_tier_reaches_the_mir_kernel_metadata() {
    let config = Config::default().with_target(Target::HirTypeScript);
    assert_eq!(
        lowered_tiers(config),
        [KernelTier::Default, KernelTier::Relaxed, KernelTier::Unsafe]
    );
}

#[test]
fn an_inlined_ordinary_helper_keeps_the_calling_entry_tier() {
    let source = r#"+++
locale = "en"
+++
fn helper(f32 x) → f32 { return x + 1.0 }
@ kernel unsafe
@ public
fn launch(f32 x) → f32 { return helper(x) }
main {}
"#;
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let unit = analyze_prepared_program_name(&session, "tier-helper.fab", source)
        .unwrap_or_else(|errors| panic!("helper source must analyze: {errors:?}"));
    // Default (explicit) device mode: the driver admits verified local
    // helpers in every mode, so lowering mirrors that policy without an
    // eligible-mode opt-in.
    let lowered = lower_analyzed_unit(
        unit.application_view(),
        MirLoweringOptions {
            kernel_lowering: KernelLowering::Device,
            infer_kernel_helpers: true,
            ..Default::default()
        },
    )
    .unwrap_or_else(|errors| panic!("legal helper must lower for device: {errors:?}"));
    let functions = &lowered.validated.program().functions;
    let launch = functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| lowered.interner.resolve(name) == "launch")
        })
        .expect("launch body");
    assert_eq!(
        lowered
            .device_function_metadata
            .get(&launch.id)
            .expect("launch device metadata")
            .tier,
        KernelTier::Unsafe
    );
    let helper = functions
        .iter()
        .find(|function| {
            function.source.is_some()
                && function
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "helper")
        })
        .expect("host helper body");
    let helper_fragment = lowered
        .device_function_metadata
        .iter()
        .find(|(_, row)| row.identity.parent == helper.id && row.origin == MirFunctionOrigin::InferredKernelHelper)
        .map(|(id, row)| (*id, row))
        .expect("ordinary helper has an internal device fragment");
    assert_eq!(helper_fragment.1.role, MirDeviceRole::Fragment);
    let entry_statements = launch
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .collect::<Vec<_>>();
    let helper_literal_temp = entry_statements
        .iter()
        .find_map(|statement| match &statement.kind {
            MirStatementKind::Assign {
                place: radix_mir::MirPlace { base: radix_mir::MirPlaceBase::Temp(temp), .. },
                value:
                    radix_mir::MirValue {
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(value))), ..
                    },
            } if *value == 1.0 => Some(*temp),
            _ => None,
        });
    assert!(
        helper_literal_temp.is_some_and(|literal_temp| {
            entry_statements.iter().any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Assign {
                        value: radix_mir::MirValue {
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(radix_mir::MirPlace {
                                    base: radix_mir::MirPlaceBase::Local(_), ..
                                }),
                                rhs: MirOperand::Temp(temp),
                            },
                            ..
                        },
                        ..
                    } if *temp == literal_temp
                )
            })
        }),
        "inlined helper operation x + 1.0 must appear in the entry body"
    );
    let calls_helper = |callee: &MirCallee| match callee {
        MirCallee::Function(id) => *id == helper.id || *id == helper_fragment.0,
        MirCallee::Definition { source, .. } => Some(*source) == helper.source,
        MirCallee::Closure(_) | MirCallee::Value(_) => false,
    };
    assert!(
        launch.blocks.iter().all(|block| {
            block.statements.iter().all(
                |statement| !matches!(&statement.kind, MirStatementKind::Call { callee, .. } if calls_helper(callee)),
            ) && !matches!(
                &block.terminator.kind,
                radix_mir::MirTerminatorKind::TryCall { callee, .. } if calls_helper(callee)
            )
        }),
        "neither the host helper nor its internal device fragment may remain called from the entry"
    );
}

#[test]
fn the_safe_switch_lowers_every_kernel_to_the_default_tier() {
    let config = Config::default()
        .with_target(Target::HirTypeScript)
        .with_safe_kernels();
    assert_eq!(lowered_tiers(config), [KernelTier::Default; 3]);
}

#[test]
fn an_inlined_entry_keeps_the_calling_entry_tier() {
    let source = r#"+++
locale = "en"
+++
@ kernel
fn helper(f32 x) → f32 { return x + 1.0 }
@ kernel unsafe
@ public
fn launch(f32 x) → f32 { return helper(x) }
main {}
"#;
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let unit = analyze_prepared_program_name(&session, "tier-entry.fab", source)
        .unwrap_or_else(|errors| panic!("entry source must analyze: {errors:?}"));
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("entry composition must lower: {errors:?}"));
    let functions = &lowered.validated.program().functions;
    let launch = functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| lowered.interner.resolve(name) == "launch")
        })
        .expect("launch body");
    assert_eq!(
        lowered
            .device_function_metadata
            .get(&launch.id)
            .expect("launch metadata")
            .tier,
        KernelTier::Unsafe
    );
    assert!(
        launch
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| matches!(
                &statement.kind,
                MirStatementKind::Assign {
                    value: radix_mir::MirValue { kind: MirValueKind::Binary { op: MirBinOp::Add, .. }, .. },
                    ..
                }
            )),
        "callee addition must be composed into the caller"
    );
    assert!(
        !functions.iter().any(|function| function
            .name
            .is_some_and(|name| lowered.interner.resolve(name) == "helper")),
        "composed entry must not survive"
    );
}

#[test]
fn nested_entries_inherit_the_default_calling_tier() {
    let source = r#"+++
locale = "en"
+++
@ kernel unsafe
fn inner(f32 x) → f32 { return x + 1.0 }
@ kernel relaxed
fn middle(f32 x) → f32 { return inner(x) * 2.0 }
@ kernel
@ public
fn launch(f32 x) → f32 { return middle(x) }
main {}
"#;
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let unit = analyze_prepared_program_name(&session, "tier-nested-entry.fab", source)
        .unwrap_or_else(|errors| panic!("entry source must analyze: {errors:?}"));
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("nested entry composition must lower: {errors:?}"));
    let functions = &lowered.validated.program().functions;
    let launch = functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| lowered.interner.resolve(name) == "launch")
        })
        .expect("launch body");
    assert_eq!(
        lowered
            .device_function_metadata
            .get(&launch.id)
            .expect("launch metadata")
            .tier,
        KernelTier::Default
    );
    for op in [MirBinOp::Add, MirBinOp::Mul] {
        assert!(launch.blocks.iter().flat_map(|block| &block.statements).any(|statement| matches!(
            &statement.kind,
            MirStatementKind::Assign { value: radix_mir::MirValue { kind: MirValueKind::Binary { op: actual, .. }, .. }, .. } if *actual == op
        )), "nested callee operation {op:?} must be composed into the caller");
    }
    assert!(
        !functions.iter().any(|function| function
            .name
            .is_some_and(|name| matches!(lowered.interner.resolve(name), "inner" | "middle"))),
        "composed entries must not survive"
    );
}

#[test]
fn nested_ordinary_helpers_keep_the_relaxed_calling_tier() {
    let source = r#"+++
locale = "en"
+++
fn inner(f32 x) → f32 { return x + 1.0 }
fn middle(f32 x) → f32 { return inner(x) * 2.0 }
@ kernel relaxed
@ public
fn launch(f32 x) → f32 { return middle(x) }
main {}
"#;
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let unit = analyze_prepared_program_name(&session, "tier-nested-helper.fab", source)
        .unwrap_or_else(|errors| panic!("helper source must analyze: {errors:?}"));
    let lowered = lower_analyzed_unit(
        unit.application_view(),
        MirLoweringOptions {
            kernel_lowering: KernelLowering::Device,
            infer_kernel_helpers: true,
            ..Default::default()
        },
    )
    .unwrap_or_else(|errors| panic!("nested helpers must lower: {errors:?}"));
    let launch = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| lowered.interner.resolve(name) == "launch")
        })
        .expect("launch body");
    assert_eq!(
        lowered
            .device_function_metadata
            .get(&launch.id)
            .expect("launch metadata")
            .tier,
        KernelTier::Relaxed
    );
    for op in [MirBinOp::Add, MirBinOp::Mul] {
        assert!(launch.blocks.iter().flat_map(|block| &block.statements).any(|statement| matches!(
            &statement.kind,
            MirStatementKind::Assign { value: radix_mir::MirValue { kind: MirValueKind::Binary { op: actual, .. }, .. }, .. } if *actual == op
        )), "nested helper operation {op:?} must be composed into the caller");
    }
    let helpers = lowered
        .validated
        .program()
        .functions
        .iter()
        .filter(|function| {
            function
                .name
                .is_some_and(|name| matches!(lowered.interner.resolve(name), "inner" | "middle"))
        })
        .collect::<Vec<_>>();
    let calls_helper = |callee: &MirCallee| match callee {
        MirCallee::Function(id) => helpers.iter().any(|helper| helper.id == *id),
        MirCallee::Definition { source, .. } => helpers.iter().any(|helper| helper.source == Some(*source)),
        MirCallee::Closure(_) | MirCallee::Value(_) => false,
    };
    assert!(
        launch.blocks.iter().all(|block| {
            block.statements.iter().all(|statement| {
                !matches!(
                    &statement.kind, MirStatementKind::Call { callee, .. } if calls_helper(callee)
                )
            }) && !matches!(
                &block.terminator.kind, radix_mir::MirTerminatorKind::TryCall { callee, .. } if calls_helper(callee)
            )
        }),
        "nested helper calls must not survive in the entry"
    );
}

#[test]
fn ordinary_helper_inside_entry_inherits_launch_tier() {
    let source = r#"+++
locale = "en"
+++
fn inner(f32 x) → f32 { return x + 1.0 }
@ kernel unsafe
fn middle(f32 x) → f32 { return inner(x) * 2.0 }
@ kernel relaxed
@ public
fn launch(f32 x) → f32 { return middle(x) }
main {}
"#;
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let unit = analyze_prepared_program_name(&session, "tier-mixed-helper.fab", source)
        .unwrap_or_else(|errors| panic!("mixed helper source must analyze: {errors:?}"));
    let lowered = lower_analyzed_unit(
        unit.application_view(),
        MirLoweringOptions {
            kernel_lowering: KernelLowering::Device,
            infer_kernel_helpers: true,
            ..Default::default()
        },
    )
    .unwrap_or_else(|errors| panic!("mixed helper composition must lower: {errors:?}"));
    let launch = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| lowered.interner.resolve(name) == "launch")
        })
        .expect("launch body");
    assert_eq!(
        lowered
            .device_function_metadata
            .get(&launch.id)
            .expect("launch metadata")
            .tier,
        KernelTier::Relaxed
    );
    let functions = &lowered.validated.program().functions;
    let helpers = functions
        .iter()
        .filter(|function| {
            function
                .name
                .is_some_and(|name| matches!(lowered.interner.resolve(name), "inner" | "middle"))
        })
        .collect::<Vec<_>>();
    let calls_helper = |callee: &MirCallee| match callee {
        MirCallee::Function(id) => {
            helpers.iter().any(|helper| helper.id == *id)
                || lowered.device_function_metadata.get(id).is_some_and(|row| {
                    helpers
                        .iter()
                        .any(|helper| row.identity.parent == helper.id)
                })
        }
        MirCallee::Definition { source, .. } => helpers.iter().any(|helper| helper.source == Some(*source)),
        MirCallee::Closure(_) | MirCallee::Value(_) => false,
    };
    assert!(launch.blocks.iter().all(|block| {
        block.statements.iter().all(|statement| !matches!(&statement.kind, MirStatementKind::Call { callee, .. } if calls_helper(callee)))
            && !matches!(&block.terminator.kind, radix_mir::MirTerminatorKind::TryCall { callee, .. } if calls_helper(callee))
    }), "mixed helper calls must not survive in the entry");
    for op in [MirBinOp::Add, MirBinOp::Mul] {
        assert!(launch.blocks.iter().flat_map(|block| &block.statements).any(|statement| matches!(
            &statement.kind,
            MirStatementKind::Assign { value: radix_mir::MirValue { kind: MirValueKind::Binary { op: actual, .. }, .. }, .. } if *actual == op
        )), "mixed helper operation {op:?} must be composed into the caller");
    }
}
