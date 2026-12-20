use super::*;
use crate::artifact::RadixForwardSavedWire;

pub(in crate::sexp) fn radix_lanes(
    v: &[RadixLaneEntryWire],
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "lanes",
        v.iter()
            .map(|entry| {
                let lane = match entry.lane {
                    RadixLaneWire::Air => "air",
                    RadixLaneWire::Mir => "mir",
                    RadixLaneWire::HirDirect => "hir-direct",
                };
                let backward = match &entry.backward {
                    None => Sexp::Nil,
                    Some(backward) => node(
                        "backward",
                        [
                            encode_symbol(backward.companion_name, interner),
                            encode_def_id(backward.companion_def_id)?,
                            match &backward.selected_params {
                                None => Sexp::Nil,
                                Some(params) => symbols(params, interner),
                            },
                            match &backward.forward_saved {
                                None => Sexp::Nil,
                                Some(saved) => node(
                                    "forward-saved",
                                    [
                                        encode_symbol(saved.companion_name, interner),
                                        encode_def_id(saved.companion_def_id)?,
                                        encode_def_id(saved.saves_def_id)?,
                                        match saved.saves_type {
                                            None => Sexp::Nil,
                                            Some(name) => encode_symbol(name, interner),
                                        },
                                    ],
                                ),
                            },
                        ],
                    ),
                };
                Ok(node(
                    "lane",
                    [
                        encode_def_id(entry.def_id)?,
                        Sexp::Symbol(lane.into()),
                        backward,
                    ],
                ))
            })
            .collect::<Result<Vec<_>, _>>()?,
    ))
}

pub(in crate::sexp) fn read_radix_lanes(
    v: &Sexp,
    interner: &mut Interner,
) -> Result<Vec<RadixLaneEntryWire>, HirArtifactError> {
    let (tag, rest) = index_tag(v)?;
    if tag != "lanes" {
        return Err(invalid("expected lanes node"));
    }
    rest.iter()
        .map(|lane| {
            let entry = children(lane, "lane", 3)?;
            let Sexp::Symbol(lane_tag) = &entry[1] else {
                return Err(invalid("expected lane"));
            };
            let lane = match lane_tag.as_str() {
                "air" => RadixLaneWire::Air,
                "mir" => RadixLaneWire::Mir,
                "hir-direct" => RadixLaneWire::HirDirect,
                _ => return Err(invalid("unknown lane")),
            };
            let backward = if matches!(&entry[2], Sexp::Nil) {
                None
            } else {
                let fields = children(&entry[2], "backward", 4)?;
                let forward_saved = if matches!(&fields[3], Sexp::Nil) {
                    None
                } else {
                    let saved_fields = children(&fields[3], "forward-saved", 4)?;
                    Some(RadixForwardSavedWire {
                        companion_name: decode_symbol(&saved_fields[0], interner)?,
                        companion_def_id: decode_def_id(&saved_fields[1])?,
                        saves_def_id: decode_def_id(&saved_fields[2])?,
                        saves_type: if matches!(&saved_fields[3], Sexp::Nil) {
                            None
                        } else {
                            Some(decode_symbol(&saved_fields[3], interner)?)
                        },
                    })
                };
                Some(RadixBackwardWire {
                    companion_name: decode_symbol(&fields[0], interner)?,
                    companion_def_id: decode_def_id(&fields[1])?,
                    selected_params: if matches!(&fields[2], Sexp::Nil) {
                        None
                    } else {
                        Some(read_symbols(&fields[2], interner)?)
                    },
                    forward_saved,
                })
            };
            Ok(RadixLaneEntryWire {
                def_id: decode_def_id(&entry[0])?,
                lane,
                backward,
            })
        })
        .collect()
}

pub(in crate::sexp) fn resolved_uses(v: &[ResolvedUseWire]) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "resolved-uses",
        v.iter()
            .map(|use_| {
                let key = match &use_.key {
                    ResolvedUseKeyWire::Local(def_id) => node("local", [encode_def_id(*def_id)?]),
                    ResolvedUseKeyWire::Portable(name) => node("portable", [text(name)]),
                };
                let kind = match use_.kind {
                    ResolvedUseKindWire::Path => "path",
                    ResolvedUseKindWire::Call => "call",
                    ResolvedUseKindWire::MethodCall => "method-call",
                    ResolvedUseKindWire::TypeRef => "type-ref",
                    ResolvedUseKindWire::ImportBinding => "import-binding",
                };
                Ok(node(
                    "use",
                    [
                        key,
                        Sexp::Symbol(kind.into()),
                        match use_.enclosing {
                            None => Sexp::Nil,
                            Some(def_id) => encode_def_id(def_id)?,
                        },
                        match use_.local {
                            None => Sexp::Nil,
                            Some(def_id) => encode_def_id(def_id)?,
                        },
                    ],
                ))
            })
            .collect::<Result<Vec<_>, _>>()?,
    ))
}

pub(in crate::sexp) fn read_resolved_uses(
    v: &Sexp,
) -> Result<Vec<ResolvedUseWire>, HirArtifactError> {
    let (tag, rest) = index_tag(v)?;
    if tag != "resolved-uses" {
        return Err(invalid("expected resolved-uses node"));
    }
    rest.iter()
        .map(|use_| {
            let entry = children(use_, "use", 4)?;
            let (key_tag, key_rest) = index_tag(&entry[0])?;
            let expected = match key_tag {
                "local" | "portable" => 1,
                _ => return Err(invalid("unknown node variant")),
            };
            if key_rest.len() != expected {
                return Err(invalid("node arity mismatch"));
            }
            let key = match key_tag {
                "local" => ResolvedUseKeyWire::Local(decode_def_id(&key_rest[0])?),
                "portable" => ResolvedUseKeyWire::Portable(read_text(&key_rest[0])?),
                _ => return Err(invalid("unknown resolved-use key")),
            };
            let Sexp::Symbol(kind) = &entry[1] else {
                return Err(invalid("expected resolved-use kind"));
            };
            let kind = match kind.as_str() {
                "path" => ResolvedUseKindWire::Path,
                "call" => ResolvedUseKindWire::Call,
                "method-call" => ResolvedUseKindWire::MethodCall,
                "type-ref" => ResolvedUseKindWire::TypeRef,
                "import-binding" => ResolvedUseKindWire::ImportBinding,
                _ => return Err(invalid("unknown resolved-use kind")),
            };
            Ok(ResolvedUseWire {
                key,
                kind,
                enclosing: if matches!(&entry[2], Sexp::Nil) {
                    None
                } else {
                    Some(decode_def_id(&entry[2])?)
                },
                local: if matches!(&entry[3], Sexp::Nil) {
                    None
                } else {
                    Some(decode_def_id(&entry[3])?)
                },
            })
        })
        .collect()
}

pub(in crate::sexp) fn source_identity(v: &SourceIdentity) -> Sexp {
    node("source", [text(&v.content_hash), text(&v.relative_path)])
}

pub(in crate::sexp) fn read_source_identity(v: &Sexp) -> Result<SourceIdentity, HirArtifactError> {
    let args = children(v, "source", 2)?;
    Ok(SourceIdentity {
        content_hash: read_text(&args[0])?,
        relative_path: read_text(&args[1])?,
    })
}

pub(in crate::sexp) fn provider_carriage_with_mode(
    v: &ProviderCarriageEntryWire,
    mode: hir_function::FunctionWireMode,
) -> Result<Sexp, HirArtifactError> {
    match v {
        ProviderCarriageEntryWire::Failed { message } => Ok(node("failed", [text(message)])),
        ProviderCarriageEntryWire::Unit(unit) => {
            let unit = unit.as_ref();
            let unit_interner = Interner::from_string_table(unit.interner.clone());
            Ok(node(
                "unit",
                [
                    hir_module::encode_hir_module_with_mode(&unit.hir, &unit_interner, mode)?,
                    encode_type_table_with_provenance(
                        &unit.types,
                        &unit_interner,
                        unit.authored_wide_int.map(|record| record.first),
                    )?,
                    encode_resolved_generic_calls(&unit.resolved_generic_calls, &unit_interner)?,
                    node("interner", unit.interner.iter().map(|s| text(s))),
                    resolver_snapshot(&unit.resolver, &unit_interner)?,
                    encode_tensor_edge_policies(&unit.tensor_edge_policies)?,
                    encode_shape_obligations(&unit.shape_obligations)?,
                    providers_with_mode(&unit.nested, mode)?,
                    radix_lanes(&unit.radix_lanes, &unit_interner)?,
                    kernel_eligibility(&unit.kernel_eligibility)?,
                    encode_conversion_policy_verdicts(&unit.conversion_policy_verdicts),
                    local_constant_facts(&unit.local_constant_facts)?,
                    match unit.conversation_constructor {
                        None => Sexp::Nil,
                        Some(id) => encode_def_id(id)?,
                    },
                ],
            ))
        }
    }
}

/// Marked local-constant admission facts, one row per fact with its owner,
/// local, dependencies, and deferred mark.
pub(in crate::sexp) fn local_constant_facts(
    facts: &[LocalConstantFactWire],
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "local-constant-facts",
        facts
            .iter()
            .map(|fact| {
                Ok(node(
                    "fact",
                    [
                        encode_def_id(fact.owner)?,
                        encode_def_id(fact.local)?,
                        node(
                            "dependencies",
                            fact.dependencies
                                .iter()
                                .map(|dependency| encode_def_id(*dependency))
                                .collect::<Result<Vec<_>, _>>()?,
                        ),
                        bool_atom(fact.deferred),
                    ],
                ))
            })
            .collect::<Result<Vec<_>, _>>()?,
    ))
}

pub(in crate::sexp) fn read_local_constant_facts(
    v: &Sexp,
) -> Result<Vec<LocalConstantFactWire>, HirArtifactError> {
    let (tag, rest) = index_tag(v)?;
    if tag != "local-constant-facts" {
        return Err(invalid("expected local-constant-facts node"));
    }
    rest.iter()
        .map(|row| {
            let entry = children(row, "fact", 4)?;
            let (deps_tag, deps) = index_tag(&entry[2])?;
            if deps_tag != "dependencies" {
                return Err(invalid("expected dependencies node"));
            }
            let dependencies = deps.iter().map(decode_def_id).collect::<Result<_, _>>()?;
            Ok(LocalConstantFactWire {
                owner: decode_def_id(&entry[0])?,
                local: decode_def_id(&entry[1])?,
                dependencies,
                deferred: read_bool(&entry[3])?,
            })
        })
        .collect()
}

#[cfg(test)]
pub(super) fn read_provider_carriage(
    v: &Sexp,
) -> Result<ProviderCarriageEntryWire, HirArtifactError> {
    read_provider_carriage_with_mode(v, hir_function::FunctionWireMode::Legacy169)
}

pub(super) fn read_provider_carriage_with_mode(
    v: &Sexp,
    mode: hir_function::FunctionWireMode,
) -> Result<ProviderCarriageEntryWire, HirArtifactError> {
    let (tag, rest) = index_tag(v)?;
    let expected = match tag {
        "failed" => 1,
        "unit" => 13,
        _ => return Err(invalid("unknown node variant")),
    };
    if rest.len() != expected {
        return Err(invalid("node arity mismatch"));
    }
    Ok(match tag {
        "failed" => ProviderCarriageEntryWire::Failed {
            message: read_text(&rest[0])?,
        },
        "unit" => {
            let args = rest;
            let interner = {
                let (tag, strings) = index_tag(&args[3])?;
                if tag != "interner" {
                    return Err(invalid("expected interner node"));
                }
                strings
                    .iter()
                    .map(read_text)
                    .collect::<Result<Vec<String>, _>>()?
            };
            let mut live_interner = Interner::from_string_table(interner.clone());
            let types = decode_type_table(&args[1], &mut live_interner)?;
            let resolved_generic_calls =
                decode_resolved_generic_calls(&args[2], &mut live_interner)?;
            let tensor_edge_policies = decode_tensor_edge_policies(&args[5])?;
            let shape_obligations = decode_shape_obligations(&args[6])?;
            let tables = ModuleSideTables {
                resolved_generic_calls: &resolved_generic_calls,
                tensor_edge_policies: Some(&tensor_edge_policies),
                shape_obligations: Some(&shape_obligations),
                capability_provenance: None,
                kernel_requirements: None,
                discard_binding_exprs: &[],
            };
            let hir = hir_module::decode_hir_module_with_mode(
                &args[0],
                &mut live_interner,
                &types,
                &tables,
                mode,
            )?;
            let resolver = read_resolver_snapshot(&args[4], &mut live_interner, &types)?;
            let nested = read_providers_with_mode(&args[7], mode)?;
            ProviderCarriageEntryWire::Unit(Box::new(ProviderUnitWire {
                hir,
                types: types.snapshot(),
                authored_wide_int: authored_wide_int_from_text(&types, &args[1]),
                resolved_generic_calls,
                conversion_policy_verdicts: decode_conversion_policy_verdicts(&args[10])?,
                interner,
                resolver,
                conversation_constructor: match &args[12] {
                    Sexp::Nil => None,
                    value => Some(decode_def_id(value)?),
                },
                tensor_edge_policies,
                shape_obligations,
                radix_lanes: read_radix_lanes(&args[8], &mut live_interner)?,
                kernel_eligibility: read_kernel_eligibility(&args[9])?,
                nested,
                local_constant_facts: read_local_constant_facts(&args[11])?,
            }))
        }
        _ => return Err(invalid("unknown provider carriage entry")),
    })
}

pub(super) fn providers(
    v: &std::collections::BTreeMap<String, ProviderCarriageEntryWire>,
) -> Result<Sexp, HirArtifactError> {
    providers_with_mode(v, hir_function::FunctionWireMode::Legacy169)
}

pub(in crate::sexp) fn providers_with_mode(
    v: &std::collections::BTreeMap<String, ProviderCarriageEntryWire>,
    mode: hir_function::FunctionWireMode,
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "providers",
        v.iter()
            .map(|(path, entry)| {
                Ok(node(
                    "provider",
                    [text(path), provider_carriage_with_mode(entry, mode)?],
                ))
            })
            .collect::<Result<Vec<_>, _>>()?,
    ))
}

pub(super) fn read_providers(
    v: &Sexp,
) -> Result<std::collections::BTreeMap<String, ProviderCarriageEntryWire>, HirArtifactError> {
    read_providers_with_mode(v, hir_function::FunctionWireMode::Legacy169)
}

pub(in crate::sexp) fn read_providers_with_mode(
    v: &Sexp,
    mode: hir_function::FunctionWireMode,
) -> Result<std::collections::BTreeMap<String, ProviderCarriageEntryWire>, HirArtifactError> {
    let mut units = std::collections::BTreeMap::new();
    let (tag, rest) = index_tag(v)?;
    if tag != "providers" {
        return Err(invalid("expected providers node"));
    }
    for provider in rest {
        let entry = children(provider, "provider", 2)?;
        let path = read_text(&entry[0])?;
        let carriage = read_provider_carriage_with_mode(&entry[1], mode)?;
        units.insert(path, carriage);
    }
    Ok(units)
}

// ---------------------------------------------------------------------------
// Whole artifact
// ---------------------------------------------------------------------------
