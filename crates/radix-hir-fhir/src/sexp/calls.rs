//! Checked generic call bindings, in call and declaration order.
use super::*;
use radix_types::{
    GenericBindingSource, GenericWitness, ResolvedGenericBinding, ResolvedGenericCall,
};

/// Encode checked generic calls without rerunning binding or inference.
///
/// # Errors
/// Rejects invalid callee identities.
///
/// # Panics
/// Panics if a referenced symbol is absent from the interner.
pub fn encode_resolved_generic_calls(
    calls: &[ResolvedGenericCall],
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    let calls = calls
        .iter()
        .map(|call| {
            let bindings = call.bindings.iter().map(|binding| {
                let source = match binding.source {
                    GenericBindingSource::Explicit => "explicit",
                    GenericBindingSource::Inferred => "inferred",
                    GenericBindingSource::Defaulted => "defaulted",
                };
                let witness = match binding.witness {
                    GenericWitness::Type(id) => node("type", [encode_u64(u64::from(id.0))]),
                    GenericWitness::Size(id) => node("size", [encode_u64(u64::from(id.0))]),
                    GenericWitness::Policy(arg) => {
                        node("policy", [encode_generic_policy_arg(&arg, interner)])
                    }
                };
                node(
                    "binding",
                    [
                        encode_symbol(binding.name, interner),
                        Sexp::Symbol(source.into()),
                        witness,
                    ],
                )
            });
            Ok(node(
                "call",
                [
                    encode_span(call.call_span),
                    call.call_id
                        .map_or(Sexp::Nil, |id| encode_u64(u64::from(id.0))),
                    call.callee
                        .map(encode_def_id)
                        .transpose()?
                        .unwrap_or(Sexp::Nil),
                    node("bindings", bindings),
                ],
            ))
        })
        .collect::<Result<Vec<_>, HirArtifactError>>()?;
    Ok(node("resolved-generic-calls", calls))
}

/// Decode checked generic calls. Arena and HIR references remain source offsets.
///
/// # Errors
/// Rejects malformed nodes, identities, binding sources, and witness offsets. The artifact
/// integrity validator must still validate references against the reconstructed module.
pub fn decode_resolved_generic_calls(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<Vec<ResolvedGenericCall>, HirArtifactError> {
    let (tag, calls) = index_tag(value)?;
    if tag != "resolved-generic-calls" {
        return Err(invalid("expected resolved generic calls"));
    }
    let mut result = Vec::with_capacity(calls.len());
    for call in calls {
        let a = children(call, "call", 4)?;
        let call_span = decode_span(&a[0])?;
        let call_id = if matches!(a[1], Sexp::Nil) {
            None
        } else {
            Some(radix_hir::HirId(index_number(&a[1])?))
        };
        let callee = if matches!(a[2], Sexp::Nil) {
            None
        } else {
            Some(decode_def_id(&a[2])?)
        };
        let (tag, rows) = index_tag(&a[3])?;
        if tag != "bindings" {
            return Err(invalid("expected generic bindings"));
        }
        let mut bindings = Vec::with_capacity(rows.len());
        for row in rows {
            let b = children(row, "binding", 3)?;
            let name = decode_symbol(&b[0], interner)?;
            let source = match &b[1] {
                Sexp::Symbol(s) if s == "explicit" => GenericBindingSource::Explicit,
                Sexp::Symbol(s) if s == "inferred" => GenericBindingSource::Inferred,
                Sexp::Symbol(s) if s == "defaulted" => GenericBindingSource::Defaulted,
                _ => return Err(invalid("unknown generic binding source")),
            };
            let (tag, args) = index_tag(&b[2])?;
            let witness = match (tag, args) {
                ("type", [id]) => GenericWitness::Type(TypeId(index_number(id)?)),
                ("size", [id]) => GenericWitness::Size(IndexId(index_number(id)?)),
                ("policy", [arg]) => {
                    GenericWitness::Policy(decode_generic_policy_arg(arg, interner)?)
                }
                _ => return Err(invalid("unexpected generic witness")),
            };
            bindings.push(ResolvedGenericBinding {
                name,
                source,
                witness,
            });
        }
        result.push(ResolvedGenericCall {
            call_span,
            call_id,
            callee,
            bindings,
        });
    }
    Ok(result)
}
