//! Portable expression forms for access, places, and compound operators.
use super::hir_expr_call::{decode_arguments, encode_arguments, marker, read_marker};
use super::*;
use radix_hir::{
    HirExpressionKind as K, HirNonNullKind as NonNull, HirOptionalChainKind as Chain, HirRefKind,
};
use radix_types::TypeTable;
use radix_types::shaped_compare::{
    ShapedCompare, ShapedCompareOp, ShapedCompareOperands, ShapedCompareType, ShapedFamily,
};

pub(super) fn encode(kind: &K, i: &Interner) -> Result<Sexp, HirArtifactError> {
    let expr = |e: &radix_hir::HirExpression| encode_hir_expression(e, i);
    let optional = |e: Option<&radix_hir::HirExpression>| e.map_or(Ok(Sexp::Nil), expr);
    Ok(match kind {
        K::OptionalChain(base, access) => node(
            "optional-chain",
            [
                expr(base)?,
                match access {
                    Chain::Member(name) => node("member", [encode_symbol(*name, i)]),
                    Chain::Index(index) => node("index", [expr(index)?]),
                    Chain::Call(args) => node("call", [encode_arguments(args, i)?]),
                },
            ],
        ),
        K::NonNull(base, access) => node(
            "non-null",
            [
                expr(base)?,
                match access {
                    NonNull::Value => node("value", []),
                    NonNull::Member(name) => node("member", [encode_symbol(*name, i)]),
                    NonNull::Index(index) => node("index", [expr(index)?]),
                    NonNull::Call(args) => node("call", [encode_arguments(args, i)?]),
                },
            ],
        ),
        K::Ref(kind, value) => node(
            "ref",
            [
                Sexp::Symbol(
                    match kind {
                        HirRefKind::Shared => "shared",
                        HirRefKind::Mutable => "mutable",
                    }
                    .into(),
                ),
                expr(value)?,
            ],
        ),
        K::Marked {
            marker: access,
            expr: value,
        } => node("marked", [marker(Some(*access)), expr(value)?]),
        K::ConversionAssign {
            target,
            source,
            recovery,
            params,
        } => node(
            "conversion-assign",
            [
                expr(target)?,
                expr(source)?,
                optional(recovery.as_deref())?,
                node("parameters", params.iter().map(|s| encode_symbol(*s, i))),
            ],
        ),
        K::CopyInto { target, value } => node("copy-into", [expr(target)?, expr(value)?]),
        K::SinkInto { sink, item } => node("sink-into", [expr(sink)?, expr(item)?]),
        K::Format { value, spec } => node("format", [expr(value)?, encode_symbol(*spec, i)]),
        K::Route { route, opener } => node(
            "route",
            [encode_symbol(*route, i), optional(opener.as_deref())?],
        ),
        K::Gradient {
            call,
            selected_arguments,
        } => node(
            "gradient",
            [
                expr(call)?,
                node(
                    "selectors",
                    selected_arguments
                        .iter()
                        .map(expr)
                        .collect::<Result<Vec<_>, _>>()?,
                ),
            ],
        ),
        K::ShapedConversion(conversion) => node(
            "shaped-conversion",
            [
                encode_span(conversion.operator_span),
                encode_span(conversion.span),
                expr(&conversion.source)?,
                encode_u64(conversion.target_element.0.into()),
                node(
                    "parameters",
                    conversion.params.iter().map(|s| encode_symbol(*s, i)),
                ),
                optional(conversion.recovery.as_deref())?,
            ],
        ),
        K::ShapedConversionAssign(assignment) => node(
            "shaped-conversion-assign",
            [
                encode_span(assignment.operator_span),
                encode_span(assignment.span),
                expr(&assignment.target)?,
                expr(&assignment.source)?,
                node(
                    "parameters",
                    assignment.params.iter().map(|s| encode_symbol(*s, i)),
                ),
                optional(assignment.recovery.as_deref())?,
            ],
        ),
        K::ShapedCompare(compare) => node(
            "shaped-compare",
            [
                Sexp::Symbol(compare.op.name().into()),
                Sexp::Symbol(compare.ty.family.name().into()),
                encode_u64(compare.ty.element.0.into()),
                encode_u64(compare.ty.shape.0.into()),
                node(
                    compare.broadcast().name(),
                    [
                        expr(compare.operands.left())?,
                        expr(compare.operands.right())?,
                    ],
                ),
            ],
        ),
        _ => return Err(invalid("unsupported access or compound expression")),
    })
}

pub(super) fn decode(
    tag: &str,
    args: &[Sexp],
    i: &mut Interner,
    types: &TypeTable,
) -> Result<K, HirArtifactError> {
    let expr = |s: &Sexp, i: &mut Interner| decode_hir_expression(s, i, types).map(Box::new);
    let optional = |s: &Sexp, i: &mut Interner| match s {
        Sexp::Nil => Ok(None),
        _ => expr(s, i).map(Some),
    };
    Ok(match (tag, args) {
        ("optional-chain", [base, access]) => K::OptionalChain(
            expr(base, i)?,
            match index_tag(access)? {
                ("member", [name]) => Chain::Member(decode_symbol(name, i)?),
                ("index", [index]) => Chain::Index(expr(index, i)?),
                ("call", [args]) => Chain::Call(decode_arguments(args, i, types)?),
                _ => return Err(invalid("unknown optional-chain access or arity")),
            },
        ),
        ("non-null", [base, access]) => K::NonNull(
            expr(base, i)?,
            match index_tag(access)? {
                ("value", []) => NonNull::Value,
                ("member", [name]) => NonNull::Member(decode_symbol(name, i)?),
                ("index", [index]) => NonNull::Index(expr(index, i)?),
                ("call", [args]) => NonNull::Call(decode_arguments(args, i, types)?),
                _ => return Err(invalid("unknown non-null access or arity")),
            },
        ),
        ("ref", [Sexp::Symbol(kind), value]) => K::Ref(
            match kind.as_str() {
                "shared" => HirRefKind::Shared,
                "mutable" => HirRefKind::Mutable,
                _ => return Err(invalid("unknown reference kind")),
            },
            expr(value, i)?,
        ),
        ("marked", [access, value]) => K::Marked {
            marker: read_marker(access)?.ok_or_else(|| invalid("missing access marker"))?,
            expr: expr(value, i)?,
        },
        (
            "shaped-conversion",
            [
                operator_span,
                span,
                source,
                target_element,
                params,
                recovery,
            ],
        ) => K::ShapedConversion(radix_hir::HirShapedConversion {
            operator_span: decode_span(operator_span)?,
            span: decode_span(span)?,
            source: expr(source, i)?,
            target_element: TypeId(index_number(target_element)?),
            params: decode_conversion_params(params, i)?,
            recovery: optional(recovery, i)?,
        }),
        ("shaped-conversion-assign", [operator_span, span, target, source, params, recovery]) => {
            K::ShapedConversionAssign(radix_hir::HirShapedConversionAssign {
                operator_span: decode_span(operator_span)?,
                span: decode_span(span)?,
                target: expr(target, i)?,
                source: expr(source, i)?,
                params: decode_conversion_params(params, i)?,
                recovery: optional(recovery, i)?,
            })
        }
        ("conversion-assign", [target, source, recovery, params]) => K::ConversionAssign {
            target: expr(target, i)?,
            source: expr(source, i)?,
            recovery: optional(recovery, i)?,
            params: decode_conversion_params(params, i)?,
        },
        ("copy-into", [target, value]) => K::CopyInto {
            target: expr(target, i)?,
            value: expr(value, i)?,
        },
        ("sink-into", [sink, item]) => K::SinkInto {
            sink: expr(sink, i)?,
            item: expr(item, i)?,
        },
        ("format", [value, spec]) => K::Format {
            value: expr(value, i)?,
            spec: decode_symbol(spec, i)?,
        },
        ("route", [route, opener]) => K::Route {
            route: decode_symbol(route, i)?,
            opener: optional(opener, i)?,
        },
        ("gradient", [call, selectors]) => {
            let ("selectors", selectors) = index_tag(selectors)? else {
                return Err(invalid("expected gradient selectors"));
            };
            K::Gradient {
                call: expr(call, i)?,
                selected_arguments: selectors
                    .iter()
                    .map(|s| decode_hir_expression(s, i, types))
                    .collect::<Result<_, _>>()?,
            }
        }
        (
            "shaped-compare",
            [
                Sexp::Symbol(op),
                Sexp::Symbol(family),
                element,
                shape,
                operands,
            ],
        ) => {
            let op = match op.as_str() {
                "below" => ShapedCompareOp::Below,
                "beloweq" => ShapedCompareOp::BelowEq,
                "above" => ShapedCompareOp::Above,
                "aboveeq" => ShapedCompareOp::AboveEq,
                _ => return Err(invalid("unknown shaped comparison operator")),
            };
            let family = match family.as_str() {
                "vector" => ShapedFamily::Vector,
                "matrix" => ShapedFamily::Matrix,
                "tensor" => ShapedFamily::Tensor,
                _ => return Err(invalid("unknown shaped comparison family")),
            };
            let element = TypeId(index_number(element)?);
            let shape = IndexId(index_number(shape)?);
            if element.0 as usize >= types.type_count() || shape.0 as usize >= types.index_count() {
                return Err(invalid("shaped comparison type or index outside table"));
            }
            let (broadcast, [left, right]) = index_tag(operands)? else {
                return Err(invalid("expected shaped comparison operands"));
            };
            let left = expr(left, i)?;
            let right = expr(right, i)?;
            let operands = match broadcast {
                "shapes" => ShapedCompareOperands::Shapes { left, right },
                "shape_scalar" => ShapedCompareOperands::ShapeScalar { left, right },
                "scalar_shape" => ShapedCompareOperands::ScalarShape { left, right },
                _ => return Err(invalid("unknown shaped comparison broadcast mode")),
            };
            K::ShapedCompare(ShapedCompare {
                op,
                ty: ShapedCompareType {
                    family,
                    element,
                    shape,
                },
                operands,
            })
        }
        _ => return Err(invalid("unknown expression or arity")),
    })
}

fn decode_conversion_params(
    params: &Sexp,
    i: &mut Interner,
) -> Result<Vec<Symbol>, HirArtifactError> {
    let ("parameters", params) = index_tag(params)? else {
        return Err(invalid("expected conversion parameters"));
    };
    params.iter().map(|arg| decode_symbol(arg, i)).collect()
}
