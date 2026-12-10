//! Kernel forms of the two-channel `never` calls. A `→ never ⇥ string` kernel
//! helper never returns normally: the host form of its caller gives the call no
//! success storage and seals its impossible success edge, the device form
//! composes the helper's throw into the caller, and both keep the error edge
//! that reaches the caller's handler.

use crate::codegen::Target;
use crate::driver::{AnalyzedModule, Config, Session};
use crate::mir::{
    KernelLowering, LoweredMirUnit, MirBlockId, MirError, MirFunction, MirLoweringOptions, MirStatementKind,
    MirTerminatorKind, lower_analyzed_unit,
};
use crate::program::analyze_prepared_program_name;

const GUARDED_QUOTIENT: &str = r#"
@ kernel
fn stop_now() → never ⇥ string { throw "zero" }

@ kernel
@ public
fn quotient(i32 x, i32 n) → void ⇥ string {
    if n ≼ 0 { stop_now() } catch err { panic err }
    let i32 quotient_value ← x % n
}
main {}
"#;

fn analyze(source: &str) -> AnalyzedModule {
    analyze_prepared_program_name(
        &Session::new(Config::default().with_target(Target::HirTypeScript)),
        "never-channel-kernel.fab",
        &format!("+++\nlocale = \"en\"\n+++\n{source}"),
    )
    .unwrap_or_else(|errors| panic!("source must analyze: {errors:?}"))
}

fn with_lowered<R>(source: &str, kernel_lowering: KernelLowering, f: impl FnOnce(&LoweredMirUnit<'_>) -> R) -> R {
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(
        unit.application_view(),
        MirLoweringOptions { kernel_lowering, ..Default::default() },
    )
    .unwrap_or_else(|errors| panic!("{kernel_lowering:?} lowering must validate: {errors:?}"));
    f(&lowered)
}

/// The errors of a lowering that must not validate.
fn lowering_errors(source: &str, kernel_lowering: KernelLowering) -> Vec<MirError> {
    let unit = analyze(source);
    lower_analyzed_unit(
        unit.application_view(),
        MirLoweringOptions { kernel_lowering, ..Default::default() },
    )
    .expect_err("the lowering must refuse")
}

fn function_named<'a>(lowered: &'a LoweredMirUnit<'_>, name: &str) -> &'a MirFunction {
    lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|symbol| lowered.interner.resolve(symbol) == name)
        })
        .unwrap_or_else(|| panic!("no {name} in the lowered program"))
}

fn block<'a>(function: &'a MirFunction, id: &MirBlockId) -> &'a radix_mir::MirBlock {
    function
        .blocks
        .iter()
        .find(|block| block.id == *id)
        .unwrap()
}

/// The caller's host form calls the diverging helper with no success
/// destination: the impossible success block is sealed and the error block is
/// the handler, which aborts with the caught text.
#[test]
fn never_kernel_helper_call_keeps_its_error_edge_without_success_storage() {
    with_lowered(GUARDED_QUOTIENT, KernelLowering::Host, |lowered| {
        let quotient = function_named(lowered, "quotient");
        let calls = quotient
            .blocks
            .iter()
            .filter_map(|block| match &block.terminator.kind {
                MirTerminatorKind::TryCall { destination, ok_block, error_block, .. } => {
                    Some((destination, ok_block, error_block))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        let [(destination, ok_block, error_block)] = calls.as_slice() else {
            panic!("one failable call expected, got {calls:?}");
        };
        assert!(destination.is_none());
        assert_ne!(ok_block, error_block);
        let success = block(quotient, ok_block);
        assert!(success.statements.is_empty());
        assert!(matches!(success.terminator.kind, MirTerminatorKind::Unreachable));
        // The caught edge is the handler: it exits the device block in error
        // and aborts with the caught text instead of returning a value.
        let handler = block(quotient, error_block);
        assert!(matches!(handler.terminator.kind, MirTerminatorKind::Unreachable));
        assert!(
            handler
                .statements
                .iter()
                .any(|stmt| matches!(stmt.kind, MirStatementKind::RuntimeCall { .. })),
            "{:?}",
            handler.statements
        );
        assert!(
            quotient
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .all(|stmt| !matches!(stmt.kind, MirStatementKind::Call { destination: Some(_), .. })),
            "no statement stores a value of the diverging call"
        );
    });
}

/// The device form composes the helper's throw into the caller: the taken
/// guard edge carries the error text to the handler and ends in `unreachable`,
/// and the caller neither calls the helper nor stores any value of it.
#[test]
fn never_kernel_helper_composes_its_throw_into_the_device_caller() {
    with_lowered(GUARDED_QUOTIENT, KernelLowering::Device, |lowered| {
        let quotient = function_named(lowered, "quotient");
        assert!(
            quotient
                .blocks
                .iter()
                .all(|block| !matches!(block.terminator.kind, MirTerminatorKind::TryCall { .. })),
            "the helper body is composed, not called"
        );
        let taken = guard_taken_block(quotient);
        let mut current = taken;
        loop {
            let block = block(quotient, &current);
            assert!(
                block
                    .statements
                    .iter()
                    .all(|stmt| !matches!(stmt.kind, MirStatementKind::Call { .. })),
                "the composed edge calls nothing: {:?}",
                block.statements
            );
            match block.terminator.kind {
                MirTerminatorKind::Goto(target) => current = target,
                MirTerminatorKind::Unreachable => break,
                ref other => panic!("the taken guard edge must not return: {other:?}"),
            }
        }
    });
}

/// `branch %cond <taken> <not-taken>`: the block the true edge leads to.
fn guard_taken_block(quotient: &MirFunction) -> MirBlockId {
    quotient
        .blocks
        .iter()
        .find_map(|block| match &block.terminator.kind {
            MirTerminatorKind::Branch { then_block, .. } => Some(*then_block),
            _ => None,
        })
        .expect("the guard branches")
}

/// A composed throw becomes the caller's own throw site, so a device caller
/// without the helper's `⇥ text` channel is refused by the fragment checker.
#[test]
fn never_kernel_helper_refuses_a_device_caller_without_the_text_channel() {
    let without_channel = GUARDED_QUOTIENT.replacen("→ void ⇥ string {", "→ void {", 1);
    let errors = lowering_errors(&without_channel, KernelLowering::Device);
    assert!(
        errors
            .iter()
            .any(|error| error.issue == radix_mir_lower::fragment_instantiation::ISSUE_THROW_CALLER),
        "{errors:?}"
    );
}
