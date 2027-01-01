//! Format 2 expression envelope and supported expression kinds.

use radix_hir::{
    HirArrayElement, HirBinOp, HirCallArg, HirConversionTarget, HirExpression, HirExpressionKind,
    HirRangeKind, HirRangeStepFact,
};
use radix_lexer::Interner;
use radix_sexp::sexp::Sexp;
use radix_types::DefId;

use crate::HirArtifactError;

use super::hir::{encode_argument, encode_store};
use super::meta::encode_type_id;
use super::record::{RecordBuilder, child, fail, indexed};

fn list_field(items: Vec<Sexp>) -> Option<Sexp> {
    if items.is_empty() {
        None
    } else {
        Some(Sexp::List(items))
    }
}

fn def_at(value: DefId, path: &str) -> Result<Sexp, HirArtifactError> {
    crate::sexp::encode_def_id(value)
        .map_err(|error| fail(path, format!("invalid definition identity: {error}")))
}

fn encode_binary_op(op: HirBinOp) -> Sexp {
    Sexp::Symbol(
        match op {
            HirBinOp::Add => "add",
            HirBinOp::Sub => "sub",
            HirBinOp::Mul => "mul",
            HirBinOp::Div => "div",
            HirBinOp::TrueDiv => "true-div",
            HirBinOp::Mod => "mod",
            HirBinOp::Dot => "dot",
            HirBinOp::Cross => "cross",
            HirBinOp::TensorProduct => "tensor-product",
            HirBinOp::Hadamard => "hadamard",
            HirBinOp::HadamardDiv => "hadamard-div",
            HirBinOp::Eq => "eq",
            HirBinOp::NotEq => "not-eq",
            HirBinOp::ApproxEq => "approx-eq",
            HirBinOp::ApproxNotEq => "approx-not-eq",
            HirBinOp::FuzzyEq => "fuzzy-eq",
            HirBinOp::FuzzyNotEq => "fuzzy-not-eq",
            HirBinOp::StrictEq => "strict-eq",
            HirBinOp::StrictNotEq => "strict-not-eq",
            HirBinOp::Lt => "lt",
            HirBinOp::Gt => "gt",
            HirBinOp::LtEq => "lt-eq",
            HirBinOp::GtEq => "gt-eq",
            HirBinOp::And => "and",
            HirBinOp::Or => "or",
            HirBinOp::Coalesce => "coalesce",
            HirBinOp::BitAnd => "bit-and",
            HirBinOp::BitOr => "bit-or",
            HirBinOp::BitXor => "bit-xor",
            HirBinOp::Shl => "shl",
            HirBinOp::Shr => "shr",
            HirBinOp::Is => "is",
            HirBinOp::IsNot => "is-not",
            HirBinOp::InRange => "in-range",
            HirBinOp::Between => "between",
            HirBinOp::NotInRange => "not-in-range",
            HirBinOp::NotBetween => "not-between",
            HirBinOp::Contains => "contains",
            HirBinOp::NotContains => "not-contains",
        }
        .into(),
    )
}

fn expression_kind_name(kind: &HirExpressionKind) -> &'static str {
    use HirExpressionKind as K;
    match kind {
        K::Path(_) => "path",
        K::Literal(_) => "literal",
        K::Empty => "empty",
        K::Binary(..) => "binary",
        K::Unary(..) => "unary",
        K::Call(..) => "call",
        K::Gradient { .. } => "gradient",
        K::MethodCall(..) => "method-call",
        K::Field(..) => "field",
        K::Index(..) => "index",
        K::OptionalChain(..) => "optional-chain",
        K::NonNull(..) => "non-null",
        K::Block(_) => "block",
        K::If { .. } => "if",
        K::Match { .. } => "match",
        K::PolicyDispatch { .. } => "policy-dispatch",
        K::PolicyTest { .. } => "policy-test",
        K::For { .. } => "for",
        K::ForLockstep { .. } => "for-lockstep",
        K::ForFields { .. } => "for-fields",
        K::MapFields {
            space_map: true, ..
        } => "space-map",
        K::MapFields { .. } => "map-fields",
        K::ForRange { .. } => "for-range",
        K::Range { .. } => "range",
        K::Assign(..) => "assign",
        K::Marked { .. } => "marked",
        K::ConversionAssign { .. } => "conversion-assign",
        K::Array(_) => "array",
        K::Struct(..) => "struct",
        K::Tuple(..) => "tuple",
        K::FormatCall(..) => "format-call",
        K::ReadLine => "read-line",
        K::Comptime(_) => "comptime",
        K::Embed(_) => "embed",
        K::Assert(..) => "assert",
        K::Panic(_) => "panic",
        K::Throw(_) => "throw",
        K::Handled { .. } => "handled",
        K::Trap(_) => "trap",
        K::CallDefault { .. } => "call-default",
        K::Closure(..) => "closure",
        K::LegacySuspend(_) => "legacy-suspend",
        K::ReturnAwait(_) => "return-await",
        K::Await(_) => "await",
        K::Yield(_) => "yield",
        K::Ascribe { .. } => "ascribe",
        K::Conversion { .. } => "conversion",
        K::Widen { .. } => "widen",
        K::Route { .. } => "route",
        K::Ref(..) => "ref",
        K::Deref(_) => "deref",
        K::TypeCheck { .. } => "type-check",
        K::CopyInto { .. } => "copy-into",
        K::SinkInto { .. } => "sink-into",
        K::Format { .. } => "format",
        K::Error => "error",
        K::Reduction { .. } => "reduction",
        K::CarriedReduction { .. } => "carried-reduction",
        K::CarriedReduce { .. } => "carried-reduce",
        K::Scan { .. } => "scan",
        K::Sort { .. } => "sort",
        K::SortKeys { .. } => "sort-keys",
        K::ShapedCompare(_) => "shaped-compare",
        K::ShapedConversion(_) => "shaped-conversion",
        K::ShapedConversionAssign(_) => "shaped-conversion-assign",
        K::PointConstruct { .. } => "point-construct",
        K::SpaceSpecialize { .. } => "space-specialize",
    }
}

/// Encode one expression envelope record.
pub(super) fn encode_expression(
    expression: &HirExpression,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let kind = encode_expression_kind(&expression.kind, interner, &child(path, "kind"))?;
    let mut record = RecordBuilder::new("expression", path)?;
    record.field("id", Sexp::Uint(u64::from(expression.id.0)));
    record.field("kind", kind);
    record.field("span", crate::sexp::encode_span(expression.span));
    record.opt("ty", expression.ty.map(encode_type_id));
    record.build()
}

fn encode_expression_kind(
    kind: &HirExpressionKind,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    use HirExpressionKind as K;
    match kind {
        K::Literal(literal) => Ok(crate::sexp::node(
            "literal",
            [crate::sexp::encode_hir_literal(literal, interner)],
        )),
        K::Path(def) => Ok(crate::sexp::node(
            "path",
            [def_at(*def, &child(path, "path"))?],
        )),
        K::Binary(op, left, right) => Ok(crate::sexp::node(
            "binary",
            [
                encode_binary_op(*op),
                encode_expression(left, interner, &child(path, "binary/lhs"))?,
                encode_expression(right, interner, &child(path, "binary/rhs"))?,
            ],
        )),
        K::Call(callee, types, arguments, error) => {
            encode_call(callee, types, arguments, *error, interner, path)
        }
        K::Conversion {
            source,
            target,
            params,
            recovery,
            route,
            implicit,
        } => encode_conversion(
            ConversionFields {
                source,
                target,
                params,
                recovery: recovery.as_deref(),
                route: route.as_ref(),
                implicit: implicit.as_ref(),
            },
            interner,
            path,
        ),
        K::Widen { operand, from, to } => encode_widen(operand, *from, *to, interner, path),
        K::Assert(condition, message) => {
            encode_assert(condition, message.as_deref(), interner, path)
        }
        K::PointConstruct {
            space,
            target,
            fields,
        } => encode_point_construct(space, *target, fields, interner, path),
        K::SpaceSpecialize { space } => Ok(crate::sexp::node(
            "space-specialize",
            [super::hir::encode_space_expr(
                space,
                interner,
                &child(path, "space"),
            )?],
        )),
        K::Array(elements) => encode_array(elements, interner, path),
        K::Range {
            start,
            end,
            step,
            step_fact,
            implied_start,
            descending,
            kind,
        } => encode_range(
            start,
            end,
            step.as_deref(),
            *step_fact,
            *implied_start,
            *descending,
            *kind,
            interner,
            path,
        ),
        other => Err(fail(
            path,
            format!(
                "unsupported expression kind `{}` in format 2 spike",
                expression_kind_name(other)
            ),
        )),
    }
}

fn encode_call(
    callee: &HirExpression,
    types: &[radix_types::TypeId],
    arguments: &[HirCallArg],
    error: Option<DefId>,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let call_path = child(path, "call");
    let mut record = RecordBuilder::new("call", &call_path)?;
    let encoded_arguments = arguments
        .iter()
        .enumerate()
        .map(|(index, argument)| {
            encode_argument(argument, interner, &indexed(&call_path, "arguments", index))
        })
        .collect::<Result<Vec<_>, _>>()?;
    record.opt("arguments", list_field(encoded_arguments));
    record.field(
        "callee",
        encode_expression(callee, interner, &child(&call_path, "callee"))?,
    );
    record.opt(
        "error",
        error
            .map(|def| def_at(def, &child(&call_path, "error")))
            .transpose()?,
    );
    let type_args = types
        .iter()
        .map(|ty| encode_type_id(*ty))
        .collect::<Vec<_>>();
    record.opt("type-args", list_field(type_args));
    record.build()
}

#[derive(Clone, Copy)]
struct ConversionFields<'a> {
    source: &'a HirExpression,
    target: &'a HirConversionTarget,
    params: &'a [radix_lexer::Symbol],
    recovery: Option<&'a HirExpression>,
    route: Option<&'a radix_hir::HirConversionRoute>,
    implicit: Option<&'a radix_hir::HirStoreSite>,
}

fn encode_conversion(
    fields: ConversionFields<'_>,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let conversion_path = child(path, "conversion");
    let mut record = RecordBuilder::new("conversion", &conversion_path)?;
    if let Some(store) = fields.implicit {
        record.field(
            "implicit",
            encode_store(store, interner, &child(&conversion_path, "implicit"))?,
        );
    }
    let param_values = fields
        .params
        .iter()
        .map(|param| crate::sexp::encode_symbol(*param, interner))
        .collect::<Vec<_>>();
    record.opt("params", list_field(param_values));
    if let Some(recovery) = fields.recovery {
        record.field(
            "recovery",
            encode_expression(recovery, interner, &child(&conversion_path, "recovery"))?,
        );
    }
    if let Some(route) = fields.route {
        record.field(
            "route",
            crate::sexp::encode_hir_conversion_route(route, interner).map_err(|error| {
                fail(
                    &child(&conversion_path, "route"),
                    format!("invalid conversion route: {error}"),
                )
            })?,
        );
    }
    record.field(
        "source",
        encode_expression(fields.source, interner, &child(&conversion_path, "source"))?,
    );
    let HirConversionTarget::Type(target) = fields.target;
    record.field("target", encode_type_id(*target));
    record.build()
}

fn encode_widen(
    operand: &HirExpression,
    from: radix_types::TypeId,
    to: radix_types::TypeId,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let widen_path = child(path, "widen");
    let mut record = RecordBuilder::new("widen", &widen_path)?;
    record.field("from", encode_type_id(from));
    record.field(
        "operand",
        encode_expression(operand, interner, &child(&widen_path, "operand"))?,
    );
    record.field("to", encode_type_id(to));
    record.build()
}

fn encode_assert(
    condition: &HirExpression,
    message: Option<&HirExpression>,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let assert_path = child(path, "assert");
    let mut record = RecordBuilder::new("assert", &assert_path)?;
    record.field(
        "condition",
        encode_expression(condition, interner, &child(&assert_path, "condition"))?,
    );
    if let Some(message) = message {
        record.field(
            "message",
            encode_expression(message, interner, &child(&assert_path, "message"))?,
        );
    }
    record.build()
}

fn encode_point_construct(
    space: &radix_hir::HirSpaceExpr,
    target: radix_types::TypeId,
    fields: &[radix_hir::HirObjectField],
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let pc_path = child(path, "point-construct");
    let mut record = RecordBuilder::new("point-construct", &pc_path)?;
    let encoded_fields = fields
        .iter()
        .enumerate()
        .map(|(index, field)| {
            encode_object_field(
                field,
                interner,
                &indexed(&child(&pc_path, "fields"), "field", index),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    record.opt("fields", list_field(encoded_fields));
    record.field(
        "space",
        super::hir::encode_space_expr(space, interner, &child(&pc_path, "space"))?,
    );
    record.field("target", encode_type_id(target));
    record.build()
}

fn encode_object_field(
    field: &radix_hir::HirObjectField,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    use radix_hir::HirObjectKey as K;

    let mut record = RecordBuilder::new("object-field", path)?;
    let key_path = child(path, "key");
    let key = match &field.key {
        K::Ident(sym) => Sexp::List(vec![
            Sexp::Symbol("ident".to_owned()),
            crate::sexp::encode_symbol(*sym, interner),
        ]),
        K::String(sym) => Sexp::List(vec![
            Sexp::Symbol("string".to_owned()),
            crate::sexp::encode_symbol(*sym, interner),
        ]),
        K::Computed(expr) => Sexp::List(vec![
            Sexp::Symbol("computed".to_owned()),
            encode_expression(expr, interner, &child(&key_path, "computed"))?,
        ]),
        K::Spread(expr) => Sexp::List(vec![
            Sexp::Symbol("spread".to_owned()),
            encode_expression(expr, interner, &child(&key_path, "spread"))?,
        ]),
    };
    record.field("key", key);
    if let Some(value) = &field.value {
        record.field(
            "value",
            encode_expression(value, interner, &child(path, "value"))?,
        );
    }
    record.build()
}

fn encode_array(
    elements: &[HirArrayElement],
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let array_path = child(path, "array-lit");
    let mut record = RecordBuilder::new("array-lit", &array_path)?;
    let encoded = elements
        .iter()
        .enumerate()
        .map(|(index, element)| {
            let elem_path = indexed(&child(&array_path, "elements"), "element", index);
            match element {
                HirArrayElement::Expr(expr) => Ok(crate::sexp::node(
                    "element",
                    [encode_expression(expr, interner, &elem_path)?],
                )),
                HirArrayElement::Spread(expr) => Ok(crate::sexp::node(
                    "spread",
                    [encode_expression(expr, interner, &elem_path)?],
                )),
                HirArrayElement::Infer(span) => Ok(crate::sexp::node(
                    "infer",
                    [crate::sexp::encode_span(*span)],
                )),
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    record.opt("elements", list_field(encoded));
    record.build()
}

#[allow(clippy::too_many_arguments)]
fn encode_range(
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    step_fact: HirRangeStepFact,
    implied_start: bool,
    descending: bool,
    kind: HirRangeKind,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let range_path = child(path, "range-expr");
    let mut record = RecordBuilder::new("range-expr", &range_path)?;
    record.flag("descending", descending);
    record.field(
        "end",
        encode_expression(end, interner, &child(&range_path, "end"))?,
    );
    record.flag("implied-start", implied_start);
    record.field(
        "kind",
        Sexp::Symbol(
            match kind {
                HirRangeKind::Inclusive => "inclusive",
                HirRangeKind::Exclusive => "exclusive",
            }
            .into(),
        ),
    );
    record.field(
        "start",
        encode_expression(start, interner, &child(&range_path, "start"))?,
    );
    if let Some(step) = step {
        record.field(
            "step",
            encode_expression(step, interner, &child(&range_path, "step"))?,
        );
    }
    record.field(
        "step-fact",
        Sexp::Symbol(
            match step_fact {
                HirRangeStepFact::Absent => "absent",
                HirRangeStepFact::KnownPositive => "known-positive",
                HirRangeStepFact::KnownNonpositive => "known-nonpositive",
                HirRangeStepFact::Unknown => "unknown",
            }
            .into(),
        ),
    );
    record.build()
}
