//! AIR structural validation: binding order, duplicate detection, and function-local scoping.

use super::validate_program;
use crate::test_support::test_span;
use crate::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirOriginRole, AirParam, AirProgram,
    AirValueId,
};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::TypeId;

fn function(body: AirBlock) -> AirFunction {
    AirFunction {
        id: AirFunctionId(0),
        source: DefId(1),
        name: Symbol(1),
        params: vec![AirParam {
            value: AirValueId(0),
            source: DefId(2),
            name: Some(Symbol(2)),
            ty: TypeId(1),
            mode: radix_hir::HirParamMode::Owned,
            span: test_span(),
        }],
        body,
        return_ty: TypeId(1),
        span: test_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

fn function_with_source(source: u32, body: AirBlock) -> AirFunction {
    AirFunction {
        source: DefId(source),
        ..function(body)
    }
}

#[test]
fn air_validate_accepts_bound_values() {
    let program = AirProgram {
        functions: vec![function(AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Copy(AirValueId(0)),
                ty: TypeId(1),
                span: test_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            test_span(),
        ))],
    };

    assert!(validate_program(&program).is_ok());
}

#[test]
fn air_validate_rejects_use_before_bind() {
    let program = AirProgram {
        functions: vec![function(AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Copy(AirValueId(9)),
                ty: TypeId(1),
                span: test_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            test_span(),
        ))],
    };

    let errors = validate_program(&program).expect_err("invalid air");
    assert!(
        errors
            .iter()
            .any(|err| err.issue == "air_used_before_binding")
    );
}

#[test]
fn air_validate_rejects_duplicate_values() {
    let program = AirProgram {
        functions: vec![function(AirBlock::new(
            vec![AirBinding {
                value: AirValueId(0),
                expr: AirExpr::Copy(AirValueId(0)),
                ty: TypeId(1),
                span: test_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(0)),
            test_span(),
        ))],
    };

    let errors = validate_program(&program).expect_err("invalid air");
    assert!(
        errors
            .iter()
            .any(|err| err.issue == "air_duplicate_binding_value")
    );
}

#[test]
fn air_validate_value_ids_are_function_local() {
    let body = || {
        AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Copy(AirValueId(0)),
                ty: TypeId(1),
                span: test_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            test_span(),
        )
    };
    let program = AirProgram {
        functions: vec![
            function_with_source(1, body()),
            function_with_source(3, body()),
        ],
    };

    assert!(validate_program(&program).is_ok());
}
