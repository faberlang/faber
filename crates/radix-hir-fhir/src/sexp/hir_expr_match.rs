//! Ordered match subjects, patterns and arm bodies.
use super::*;
use radix_hir::{HirExpression, HirMatchArm};
use radix_types::TypeTable;

pub(super) fn encode_match(
    subjects: &[HirExpression],
    arms: &[HirMatchArm],
    exhaustive: bool,
    i: &Interner,
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "match",
        [
            node(
                "subjects",
                subjects
                    .iter()
                    .map(|e| encode_hir_expression(e, i))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            node(
                "arms",
                arms.iter()
                    .map(|arm| {
                        Ok(node(
                            "arm",
                            [
                                node(
                                    "patterns",
                                    arm.patterns
                                        .iter()
                                        .map(|p| encode_hir_pattern(p, i))
                                        .collect::<Result<Vec<_>, _>>()?,
                                ),
                                encode_hir_expression(&arm.body, i)?,
                                encode_span(arm.span),
                            ],
                        ))
                    })
                    .collect::<Result<Vec<_>, HirArtifactError>>()?,
            ),
            Sexp::Bool(exhaustive),
        ],
    ))
}
pub(super) fn decode_match(
    a: &[Sexp],
    i: &mut Interner,
    types: &TypeTable,
) -> Result<(Vec<HirExpression>, Vec<HirMatchArm>, bool), HirArtifactError> {
    let [subjects, arms, Sexp::Bool(exhaustive)] = a else {
        return Err(invalid("invalid match payload"));
    };
    let (tag, subjects) = index_tag(subjects)?;
    if tag != "subjects" {
        return Err(invalid("expected match subjects"));
    }
    let subjects = subjects
        .iter()
        .map(|v| decode_hir_expression(v, i, types))
        .collect::<Result<_, _>>()?;
    let (tag, arms) = index_tag(arms)?;
    if tag != "arms" {
        return Err(invalid("expected match arms"));
    }
    let arms = arms
        .iter()
        .map(|v| {
            let a = children(v, "arm", 3)?;
            let (tag, patterns) = index_tag(&a[0])?;
            if tag != "patterns" {
                return Err(invalid("expected match patterns"));
            }
            Ok(HirMatchArm {
                patterns: patterns
                    .iter()
                    .map(|p| decode_hir_pattern(p, i, types))
                    .collect::<Result<_, _>>()?,
                body: decode_hir_expression(&a[1], i, types)?,
                span: decode_span(&a[2])?,
            })
        })
        .collect::<Result<_, HirArtifactError>>()?;
    Ok((subjects, arms, *exhaustive))
}

fn policy_pattern(p: &radix_hir::HirPolicyPattern, i: &Interner) -> Sexp {
    use radix_hir::HirPolicyPattern as P;
    match p {
        P::Member(s) => node("member", [encode_symbol(*s, i)]),
        P::Wildcard => node("wildcard", []),
        P::Or(ps) => node("or", ps.iter().map(|p| policy_pattern(p, i))),
    }
}
fn read_policy_pattern(
    v: &Sexp,
    i: &mut Interner,
) -> Result<radix_hir::HirPolicyPattern, HirArtifactError> {
    use radix_hir::HirPolicyPattern as P;
    Ok(match index_tag(v)? {
        ("member", [s]) => P::Member(decode_symbol(s, i)?),
        ("wildcard", []) => P::Wildcard,
        ("or", ps) => P::Or(
            ps.iter()
                .map(|p| read_policy_pattern(p, i))
                .collect::<Result<_, _>>()?,
        ),
        _ => return Err(invalid("unknown policy pattern or arity")),
    })
}
pub(super) fn encode_policy(
    param: Symbol,
    span: radix_lexer::Span,
    arms: &[radix_hir::HirPolicyDispatchArm],
    exhaustive: bool,
    i: &Interner,
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "policy-dispatch",
        [
            encode_symbol(param, i),
            encode_span(span),
            node(
                "arms",
                arms.iter()
                    .map(|a| {
                        Ok(node(
                            "arm",
                            [
                                policy_pattern(&a.pattern, i),
                                Sexp::Bool(a.is_default),
                                encode_hir_expression(&a.body, i)?,
                                encode_span(a.span),
                            ],
                        ))
                    })
                    .collect::<Result<Vec<_>, HirArtifactError>>()?,
            ),
            Sexp::Bool(exhaustive),
        ],
    ))
}
pub(super) fn decode_policy(
    a: &[Sexp],
    i: &mut Interner,
    types: &TypeTable,
) -> Result<radix_hir::HirExpressionKind, HirArtifactError> {
    use radix_hir::{HirExpressionKind as K, HirPolicyDispatchArm};
    let [param, span, arms, Sexp::Bool(exhaustive)] = a else {
        return Err(invalid("invalid policy dispatch payload"));
    };
    let param = decode_symbol(param, i)?;
    let (tag, arms) = index_tag(arms)?;
    if tag != "arms" {
        return Err(invalid("expected policy arms"));
    }
    let arms = arms
        .iter()
        .map(|v| {
            let a = children(v, "arm", 4)?;
            let is_default = match a[1] {
                Sexp::Bool(b) => b,
                _ => return Err(invalid("expected default boolean")),
            };
            Ok(HirPolicyDispatchArm {
                pattern: read_policy_pattern(&a[0], i)?,
                is_default,
                body: decode_hir_expression(&a[2], i, types)?,
                span: decode_span(&a[3])?,
            })
        })
        .collect::<Result<_, HirArtifactError>>()?;
    Ok(K::PolicyDispatch {
        param,
        param_span: decode_span(span)?,
        arms,
        exhaustive: *exhaustive,
    })
}
