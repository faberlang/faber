//! An `assert` kept in the lane body lowers as a conditional fault site.
//!
//! The top-of-kernel checks stay in the device body (a device caller inlines
//! them into its own lane), so the lane lowering must take the `Assert`
//! runtime call: a false condition ends the lane through the site's
//! fault-record slot, and a message that is not constant text — which the
//! lane cannot render — is refused by name.

#![allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::*;
use radix_kir::ScalarType;
use radix_kir_oracle::FaultKind;
use radix_lexer::{Span, Symbol};
use radix_mir::{
    MirBinOp, MirConstant, MirIntrinsic, MirOperand, MirPlace, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTempId, MirType,
};
use radix_types::{Primitive, TypeId};

/// The message an assert carries: none (the default text), constant text, or
/// a text the lane would have to render.
#[derive(Clone, Copy)]
enum Message {
    None,
    Constant,
    Rendered,
}

/// The body `out[0] ← in[0]` guarded by `assert in[0] ≽ 4`, with the assert's
/// failure message chosen by `message`.
fn guarded(types: &mut Types, message: Message) -> Body {
    let int_ty = types.int();
    let flag_ty = types.flag();
    let text_ty = types
        .table
        .primitive(Primitive::from_name("textus").unwrap());
    let mut body = Body::new();
    let condition = body.temp(flag_ty);
    let rendered = body.temp(text_ty);
    body.binary(
        MirPlace::temp(MirTempId(condition)),
        flag_ty,
        MirBinOp::GtEq,
        cell_operand(INPUT, 0),
        int(4),
    );
    let site_message = match message {
        Message::None => None,
        Message::Constant => {
            let text: Symbol = types.interner.intern("too small");
            Some(MirOperand::Constant(MirConstant::String(text)))
        }
        Message::Rendered => Some(MirOperand::Temp(MirTempId(rendered))),
    };
    let mut args = vec![temp(condition)];
    args.extend(site_message);
    body.statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Assert,
                args,
                return_ty: MirType::semantic(
                    types
                        .table
                        .primitive(Primitive::from_name("vacuum").unwrap()),
                ),
            },
        },
        span: Span::default(),
    });
    body.copy(cell(OUTPUT, 0), int_ty, cell_operand(INPUT, 0));
    body
}

fn int_elem(types: &mut Types) -> TypeId {
    types.int()
}

#[test]
fn a_true_assert_stores_and_a_false_one_ends_the_lane_through_its_site() {
    let mut types = Types::new();
    let int_ty = int_elem(&mut types);
    let body = guarded(&mut types, Message::None);
    let passing = run_kernel(&mut types, int_ty, ScalarType::I64, &[5], body);
    assert_eq!(passing.out[0], 5, "{passing:?}");
    assert_eq!(passing.fault, None, "{passing:?}");
    let mut types = Types::new();
    let int_ty = int_elem(&mut types);
    let body = guarded(&mut types, Message::None);
    let failing = run_kernel(&mut types, int_ty, ScalarType::I64, &[2], body);
    // The lane leaves through the assert's checked site (the first slot the
    // harness assigns) before it stores.
    assert_eq!(
        failing.fault,
        Some(FaultKind::Explicit {
            code: 100,
            detail: None
        }),
        "{failing:?}"
    );
    assert_eq!(failing.out[0], 0, "{failing:?}");
}

#[test]
fn a_constant_message_assert_lowers_through_the_same_site() {
    let mut types = Types::new();
    let int_ty = int_elem(&mut types);
    let body = guarded(&mut types, Message::Constant);
    let failing = run_kernel(&mut types, int_ty, ScalarType::I64, &[1], body);
    assert_eq!(
        failing.fault,
        Some(FaultKind::Explicit {
            code: 100,
            detail: None
        }),
        "{failing:?}"
    );
}

#[test]
fn an_assert_whose_message_is_not_constant_text_is_refused_by_name() {
    let mut types = Types::new();
    let int_ty = int_elem(&mut types);
    let body = guarded(&mut types, Message::Rendered);
    let error = lower_kernel(&mut types, int_ty, int_ty, body)
        .expect_err("a rendered message has no lane form");
    assert_eq!(
        error.class(),
        radix_kir_lower::RefusalClass::NotYet,
        "{error:?}"
    );
    let form = error.to_string();
    assert!(form.contains("assert"), "names the assert: {form}");
    assert!(form.contains("message"), "names the message: {form}");
}
