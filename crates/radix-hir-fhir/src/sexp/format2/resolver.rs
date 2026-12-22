//! Format 2 resolver conversion rows and checked generic call bindings.

use radix_lexer::Interner;
use radix_sexp::sexp::Sexp;
use radix_types::{GenericBindingSource, GenericWitness, ResolvedGenericCall};

use crate::artifact::ConversionRowSnapshot;
use crate::{HirArtifactError, ResolverSnapshot};

use super::record::{RecordBuilder, child, fail, indexed};

/// Encode supported resolver rows when the snapshot carries conversions.
///
/// Other resolver tables stay default-omitted until their keyed records are
/// part of the spike; any non-empty unsupported table fails by name.
pub(super) fn encode_resolver(
    value: &ResolverSnapshot,
    path: &str,
) -> Result<Option<Sexp>, HirArtifactError> {
    let tables: [(&str, bool); 7] = [
        ("namespace-exports", !value.namespace_exports.is_empty()),
        ("file-interfaces", !value.file_interfaces.is_empty()),
        ("used-namespaces", !value.used_namespaces.is_empty()),
        (
            "imported-nominal-types",
            !value.imported_nominal_types.is_empty(),
        ),
        (
            "ambiguous-nominal-types",
            !value.ambiguous_imported_nominal_types.is_empty(),
        ),
        ("module-bindings", !value.module_bindings.is_empty()),
        (
            "shader-roles",
            !value.selective_shader_contract_roles.is_empty(),
        ),
    ];
    for (table, present) in tables {
        if present {
            return Err(fail(
                &child(path, table),
                format!("resolver table `{table}` is outside the format 2 spike subset"),
            ));
        }
    }
    if value.conversion_rows.is_empty() {
        return Ok(None);
    }
    let mut record = RecordBuilder::new("resolver", path)?;
    record.field(
        "conversions",
        Sexp::List(
            value
                .conversion_rows
                .iter()
                .enumerate()
                .map(|(index, row)| {
                    encode_conversion_row(row, &indexed(path, "conversions", index))
                })
                .collect::<Result<Vec<_>, _>>()?,
        ),
    );
    Ok(Some(record.build()?))
}

fn encode_conversion_row(
    row: &ConversionRowSnapshot,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("conv", path)?;
    record.flag("builtin", row.builtin);
    record.field("destination", Sexp::Uint(u64::from(row.destination.0)));
    if let Some(def_id) = row.fn_def_id {
        record.field("fn", super::record::def_at(def_id, &child(path, "fn"))?);
    }
    record.field("source", Sexp::Uint(u64::from(row.source.0)));
    record.field("span", crate::sexp::encode_span(row.span));
    record.build()
}

/// Encode checked generic call rows when any are recorded.
pub(super) fn encode_resolved_generic_calls(
    calls: &[ResolvedGenericCall],
    interner: &Interner,
    path: &str,
) -> Result<Option<Sexp>, HirArtifactError> {
    if calls.is_empty() {
        return Ok(None);
    }
    let mut record = RecordBuilder::new("resolved-generic-calls", path)?;
    record.field(
        "calls",
        Sexp::List(
            calls
                .iter()
                .enumerate()
                .map(|(index, call)| {
                    encode_generic_call(call, interner, &indexed(path, "calls", index))
                })
                .collect::<Result<Vec<_>, _>>()?,
        ),
    );
    Ok(Some(record.build()?))
}

fn encode_generic_call(
    call: &ResolvedGenericCall,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("generic-call", path)?;
    if !call.bindings.is_empty() {
        record.field(
            "bindings",
            Sexp::List(
                call.bindings
                    .iter()
                    .enumerate()
                    .map(|(index, binding)| {
                        encode_generic_binding(binding, interner, &indexed(path, "bindings", index))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        );
    }
    if let Some(id) = call.call_id {
        record.field("call-id", Sexp::Uint(u64::from(id.0)));
    }
    if let Some(callee) = call.callee {
        record.field(
            "callee",
            super::record::def_at(callee, &child(path, "callee"))?,
        );
    }
    record.field("span", crate::sexp::encode_span(call.call_span));
    record.build()
}

fn encode_generic_binding(
    binding: &radix_types::ResolvedGenericBinding,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("binding", path)?;
    record.field("name", crate::sexp::encode_symbol(binding.name, interner));
    let source = match binding.source {
        GenericBindingSource::Explicit => "explicit",
        GenericBindingSource::Inferred => "inferred",
        GenericBindingSource::Defaulted => "defaulted",
    };
    record.field("source", Sexp::Symbol(source.into()));
    record.field(
        "witness",
        encode_generic_witness(&binding.witness, interner),
    );
    record.build()
}

fn encode_generic_witness(witness: &GenericWitness, interner: &Interner) -> Sexp {
    match witness {
        GenericWitness::Type(ty) => crate::sexp::node("type", [Sexp::Uint(u64::from(ty.0))]),
        GenericWitness::Size(index) => crate::sexp::node("size", [Sexp::Uint(u64::from(index.0))]),
        GenericWitness::Policy(policy) => crate::sexp::node(
            "policy",
            [crate::sexp::encode_generic_policy_arg(policy, interner)],
        ),
    }
}
