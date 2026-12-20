//! Device residency on AIR companion links.
//!
//! Proves the driver's companion-link stamping contract:
//!
//! - annotated primals carry the authoritative [`AirBackwardPrimal::
//!   device_resident`] bit onto their link, host primals included;
//! - unannotated callees have no `AirBackwardPrimal` entry, so they inherit
//!   the bit transitively through the AIR call graph: a callee reached from a
//!   device-resident primal joins that primal's device backward pass and its
//!   link carries `device = true`, while a callee reached only from host
//!   primals stays `device = false`;
//! - the inspection path whose links the schema-1 codec consumes
//!   (`prepare_air_for_analysis`) retains those stamped bits end to end.

use super::{AirBackwardPrimal, SpannedCodegenError, prepare_air_for_analysis, stamp_companion_link_device};
use crate::air::{AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirOriginRole, AirProgram, AirValueId};
use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, analyze_source};
use crate::hir::DefId;
use crate::lexer::{Span, Symbol};
use crate::test_support::test_session_la;
use radix_types::TypeId;

/// Unwrap an inspection result, panicking with the codegen error message
/// (`SpannedCodegenError` carries no `Debug` impl).
fn expect_inspection_ok<T>(result: Result<T, SpannedCodegenError>, what: &str) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("{what}: {}", error.message),
    }
}

const DEVICE_PRIMAL: DefId = DefId(7);
const HOST_PRIMAL: DefId = DefId(8);
const DEVICE_CALLEE: DefId = DefId(9);
const DEEP_CALLEE: DefId = DefId(10);
const HOST_CALLEE: DefId = DefId(11);

/// One AIR function per fixture DefId; the handle is derived from the DefId so
/// a link's `primal` resolves to exactly one function.
fn fixture_function(source: DefId, body: AirBlock) -> AirFunction {
    AirFunction {
        id: AirFunctionId(source.0 - 7),
        source,
        name: Symbol(0),
        params: vec![],
        body,
        return_ty: TypeId(0),
        span: Span::default(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

fn call_binding(value: AirValueId, callee: DefId) -> AirBinding {
    AirBinding {
        value,
        expr: AirExpr::Call { callee, args: vec![] },
        ty: TypeId(0),
        span: Span::default(),
        role: AirOriginRole::Primal,
    }
}

fn call_block(callee: DefId) -> AirBlock {
    AirBlock::new(vec![call_binding(AirValueId(1), callee)], Some(AirValueId(1)), Span::default())
}

/// The device primal calls `DEVICE_CALLEE` directly; that callee reaches
/// `DEEP_CALLEE` only from inside a nested `if` block, so inheritance must
/// descend past top-level bindings. The host primal calls `HOST_CALLEE`.
fn fixture_program() -> AirProgram {
    let device_primal = fixture_function(DEVICE_PRIMAL, call_block(DEVICE_CALLEE));
    let host_primal = fixture_function(HOST_PRIMAL, call_block(HOST_CALLEE));
    let device_callee = fixture_function(
        DEVICE_CALLEE,
        AirBlock::new(
            vec![AirBinding {
                value: AirValueId(2),
                expr: AirExpr::If {
                    cond: AirValueId(9),
                    then_block: Box::new(call_block(DEEP_CALLEE)),
                    else_block: None,
                },
                ty: TypeId(0),
                span: Span::default(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(2)),
            Span::default(),
        ),
    );
    let deep_callee = fixture_function(DEEP_CALLEE, AirBlock::new(vec![], None, Span::default()));
    let host_callee = fixture_function(HOST_CALLEE, AirBlock::new(vec![], None, Span::default()));
    AirProgram { functions: vec![device_primal, host_primal, device_callee, deep_callee, host_callee] }
}

/// One annotated primal per fixture DefId with the given kernel residency.
fn fixture_primal(primal_def_id: DefId, device_resident: bool) -> AirBackwardPrimal {
    AirBackwardPrimal {
        primal_def_id,
        companion_def_id: DefId(primal_def_id.0 + 0x1000),
        selected_input_types: vec![TypeId(0)],
        selected_primal_types: vec![TypeId(0)],
        selected_param_sources: vec![primal_def_id],
        ret_ty: TypeId(0),
        explicit_wrt: false,
        companion_name: Symbol(0),
        forward_saved: None,
        device_resident,
    }
}

/// Links in callgraph order with the callgraph's host default on every row.
fn fixture_links() -> Vec<crate::air::AirCompanionLink> {
    (0..5)
        .map(|index| crate::air::AirCompanionLink {
            primal: AirFunctionId(index),
            backward: AirFunctionId(index + 10),
            wrt: vec![],
            explicit_wrt: false,
            device: false,
        })
        .collect()
}

#[test]
fn companion_links_inherit_device_residency_from_calling_kernel() {
    let primals = [fixture_primal(DEVICE_PRIMAL, true), fixture_primal(HOST_PRIMAL, false)];
    let program = fixture_program();
    let mut links = fixture_links();

    stamp_companion_link_device(&mut links, &primals, &program);

    let device_for = |index: u8| {
        links
            .iter()
            .find(|link| link.primal == AirFunctionId(u32::from(index)))
            .unwrap_or_else(|| panic!("fixture link for function {index} must exist"))
            .device
    };
    assert!(device_for(0), "a device-resident primal's own link carries device residency");
    assert!(
        device_for(2),
        "a callee of a device kernel inherits device residency so its companion joins the device \
         backward pass"
    );
    assert!(
        device_for(3),
        "device residency propagates transitively, descending into nested blocks"
    );
    assert!(!device_for(1), "a host primal's link stays a host helper");
    assert!(!device_for(4), "a callee reached only from a host primal stays a host helper");
}

/// One device-resident primal and one host primal, each annotated for
/// backward, with no unannotated callees (the reachable single-module shape).
const DEVICE_AND_HOST_BACKWARD_SOURCE: &str = r#"
@ nucleum
@ radix lane "air"
@ radix backward "kernel_bwd"
functio kernel_loss(tensor<f32, [4]> x) → f32 {
    redde x.mean()
}

@ radix lane "air"
@ radix backward "host_bwd"
functio host_loss(tensor<f32, [4]> x) → f32 {
    redde x.mean()
}
"#;

#[test]
fn prepared_inspection_links_carry_annotated_primal_residency() {
    let session = test_session_la(Target::MirClif);
    let mut analysis = analyze_source(
        &session,
        "companion_link_device.fab",
        DEVICE_AND_HOST_BACKWARD_SOURCE,
        AnalyzeRequest::default(),
    )
    .expect("a device primal and a host primal with backward annotations must analyze");

    let prepared = expect_inspection_ok(
        prepare_air_for_analysis(&mut analysis),
        "the backward primals must prepare an AIR inspection",
    );

    // Resolve each link through the primal function it names, never through
    // link order or name-shaped guesses.
    let device_for_primal = |name: &str| {
        let primal = prepared
            .primals
            .functions
            .iter()
            .find(|function| analysis.interner.resolve(function.name) == name)
            .unwrap_or_else(|| panic!("primal '{name}' must be present in the primal AIR program"));
        let link = prepared
            .companion_links
            .iter()
            .find(|link| link.primal == primal.id)
            .unwrap_or_else(|| panic!("primal '{name}' must retain a companion link"));
        link.device
    };

    assert!(
        device_for_primal("kernel_loss"),
        "the device-resident primal's retained link carries device residency"
    );
    assert!(
        !device_for_primal("host_loss"),
        "the host primal's retained link stays a host helper"
    );
}

#[test]
fn portable_air_saved_companion_has_distinct_dense_handle() {
    let source = r#"
@ radix { lane = "air", backward = "loss_backward", forward_saved = "loss_forward_saved", saves_type = "LossSaves" }
functio loss(tf32[2] a, tf32[2] b) → fractus {
    sit tf32[2] ea ← a.exp()
    sit tf32[2] eb ← b.exp()
    redde (ea + eb).summa()
}
incipit {}
"#;
    let session = test_session_la(Target::MirClif);
    let mut analysis = analyze_source(&session, "saved.fab", source, AnalyzeRequest::default()).expect("analyze");
    let prepared = expect_inspection_ok(prepare_air_for_analysis(&mut analysis), "prepare saved companions");
    let program = prepared.merged_program();
    assert_eq!(prepared.forward_saved_companions.len(), 1);
    let saved = &prepared.forward_saved_companions[0];
    assert_eq!(analysis.interner.resolve(saved.name), "loss_forward_saved");
    assert!(
        prepared
            .primals
            .functions
            .iter()
            .all(|primal| primal.id != saved.id)
    );
    for (index, function) in program.functions.iter().enumerate() {
        assert_eq!(function.id.0 as usize, index);
    }
}
