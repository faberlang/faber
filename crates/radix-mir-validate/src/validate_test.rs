// similar_names only honors module-level allows (fn/statement allows are
// ignored in this clippy); `callee`/`caller` below are the standard domain
// pair and the similarity is deliberate.
#![allow(clippy::similar_names)]

use super::*;
use crate::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirCallee, MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirGradientOp,
    MirIntrinsic, MirLocal, MirLocalId, MirNamedOperand, MirOperand, MirOptionChainLink,
    MirOptionOp, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirProjection,
    MirRuntimeCall, MirStatement, MirStatementKind, MirSwitchCase, MirTerminator,
    MirTerminatorKind, MirType, MirUnOp, MirValue, MirValueId, MirValueKind,
};
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::{Span, Symbol};
use radix_types::{
    AppliedArg, FuncSig, IndexExpr, IndexId, NumericWidth, ParamType, Primitive, RuntimeExtentId,
    SemanticMutability, SemanticParamMode, Type, TypeId, TypeTable,
};

// -----------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------

/// Create a `tensor<element, [dim1, dim2, ...]>` type.
fn tensor_type(types: &mut TypeTable, element: Primitive, dims: &[u64]) -> TypeId {
    let elem_id = types.primitive(element);
    let dim_ids: Vec<_> = dims
        .iter()
        .map(|&d| types.intern_index(IndexExpr::Literal(d)))
        .collect();
    let shape = if dim_ids.is_empty() {
        types.rank0_shape()
    } else if dim_ids.len() == 1 {
        types.intern_index(IndexExpr::Literal(dims[0]))
    } else {
        types.intern_index(IndexExpr::Tuple(dim_ids))
    };
    types.tensor_with_shape(elem_id, shape)
}

/// Run validation on a program and return the error messages.
fn validate(program: &MirProgram, types: &TypeTable) -> Vec<String> {
    let context = MirValidationContext::new(types);
    validate_with(program, &context)
}

fn validate_with(program: &MirProgram, context: &MirValidationContext<'_>) -> Vec<String> {
    match validate_program(program, context) {
        Ok(()) => vec![],
        Err(errors) => errors.into_iter().map(|e| e.message).collect(),
    }
}

/// Run validation and return the structured errors (issue + message + span).
fn validate_structured(program: &MirProgram, types: &TypeTable) -> Vec<MirValidationError> {
    let context = MirValidationContext::new(types);
    match validate_program(program, &context) {
        Ok(()) => vec![],
        Err(errors) => errors,
    }
}

/// Build a one-function program with a single unary statement:
/// `local1 <- unary(op, local0)`, where local0 has `operand_ty` and the
/// value/local1 have `result_ty`.
fn unary_op_program(
    types: &TypeTable,
    op: MirUnOp,
    operand_ty: MirType,
    result_ty: MirType,
) -> MirProgram {
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    ty: operand_ty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    ty: result_ty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Unary {
                                op,
                                operand: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![],
                                }),
                            },
                            ty: result_ty,
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

fn tensor_mty(types: &mut TypeTable, dims: &[u64]) -> MirType {
    let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let dim_ids: Vec<_> = dims
        .iter()
        .map(|&d| types.intern_index(IndexExpr::Literal(d)))
        .collect();
    let shape = if dim_ids.len() == 1 {
        dim_ids[0]
    } else {
        types.intern_index(IndexExpr::Tuple(dim_ids))
    };
    MirType::semantic(types.tensor_with_shape(f32_ty, shape))
}

#[cfg(test)]
#[path = "validate_layernorm_test.rs"]
mod validate_layernorm_test;

#[cfg(test)]
#[path = "validate_aggregate_test.rs"]
mod validate_aggregate_test;

#[cfg(test)]
#[path = "validate_cfg_test.rs"]
mod validate_cfg_test;

#[cfg(test)]
#[path = "validate_operand_test.rs"]
mod validate_operand_test;

#[cfg(test)]
#[path = "validate_call_test.rs"]
mod validate_call_test;

#[cfg(test)]
#[path = "validate_cross_entropy_integer_test.rs"]
mod validate_cross_entropy_integer_test;

#[cfg(test)]
#[path = "validate_intrinsic_test.rs"]
mod validate_intrinsic_test;

#[cfg(test)]
#[path = "validate_tensor_topk_test.rs"]
mod validate_tensor_topk_test;

#[cfg(test)]
#[path = "validate_shape_test.rs"]
mod validate_shape_test;

#[cfg(test)]
#[path = "validate_device_test.rs"]
mod validate_device_test;

mod message_union_tests {
    use super::*;
    use crate::MirInterner;
    use radix_lexer::Interner;
    use radix_types::TypeTable;

    #[test]
    fn message_union_checks_each_ordinary_field() {
        let mut interner = Interner::new();
        let field = interner.intern("nuntius");
        let other = interner.intern("other");
        let mut types = TypeTable::new();
        let text = types.primitive(Primitive::String);
        let number = types.primitive(Primitive::Int);
        let good = types.intern(Type::Record([(field, text)].into_iter().collect()));
        let bad = types.intern(Type::Record([(field, number)].into_iter().collect()));
        let missing = types.intern(Type::Record([(other, text)].into_iter().collect()));
        let good_union = types.intern(Type::Union(vec![text, good]));
        let bad_union = types.intern(Type::Union(vec![text, bad]));
        let missing_union = types.intern(Type::Union(vec![text, missing]));
        let program = MirProgram::new();
        let mut context = MirValidationContext::new(&types);
        context.interner = MirInterner::Borrowed(&interner);
        let mut validator = Validator {
            program: &program,
            context: &context,
            errors: Vec::new(),
            existing_type_index: std::cell::OnceCell::new(),
        };
        let span = Span::default();
        assert_eq!(
            validator.project_field(MirType::semantic(good_union), field, span),
            Some(MirType::semantic(text))
        );
        assert!(validator.errors.is_empty());
        assert!(
            validator
                .project_field(MirType::semantic(bad_union), field, span)
                .is_none()
        );
        assert!(validator.errors.iter().any(
            |error| error.issue == "mir_validation_message_projection_union_field_is_not_text"
        ));
        validator.errors.clear();
        assert!(
            validator
                .project_field(MirType::semantic(missing_union), field, span)
                .is_none()
        );
        assert!(validator.errors.iter().any(|error| error.issue
            == "mir_validation_record_field_projection_references_unknown_field"));
        validator.errors.clear();
        assert!(
            validator
                .project_field(MirType::semantic(good_union), other, span)
                .is_none()
        );
        assert!(!validator.errors.is_empty());
    }
}
