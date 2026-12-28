use super::*;

pub(super) fn device_body_channel(v: &DeviceBodyChannelWire) -> Sexp {
    match v {
        DeviceBodyChannelWire::Source => Sexp::Symbol("source".into()),
        DeviceBodyChannelWire::Canonical {
            template,
            device_mode,
        } => node(
            "canonical",
            [
                node(
                    "bytes",
                    template.iter().map(|byte| encode_u64(u64::from(*byte))),
                ),
                Sexp::Symbol(
                    match device_mode {
                        radix_types::DeviceMode::Explicit => "explicit",
                        radix_types::DeviceMode::Eligible => "eligible",
                    }
                    .into(),
                ),
            ],
        ),
        DeviceBodyChannelWire::Missing => Sexp::Symbol("missing".into()),
    }
}

pub(super) fn read_device_body_channel(
    v: &Sexp,
) -> Result<DeviceBodyChannelWire, HirArtifactError> {
    if matches!(v, Sexp::Symbol(_)) {
        let Sexp::Symbol(tag) = v else {
            return Err(invalid("expected body channel"));
        };
        return Ok(match tag.as_str() {
            "source" => DeviceBodyChannelWire::Source,
            "missing" => DeviceBodyChannelWire::Missing,
            _ => return Err(invalid("unknown body channel")),
        });
    }
    let args = children(v, "canonical", 2)?;
    let (bytes_tag, bytes) = index_tag(&args[0])?;
    if bytes_tag != "bytes" {
        return Err(invalid("expected bytes node"));
    }
    let template = bytes
        .iter()
        .map(|byte| u8::try_from(decode_u64(byte)?).map_err(|_| invalid("byte overflow")))
        .collect::<Result<_, _>>()?;
    let Sexp::Symbol(mode) = &args[1] else {
        return Err(invalid("expected device mode"));
    };
    let device_mode = match mode.as_str() {
        "explicit" => radix_types::DeviceMode::Explicit,
        "eligible" => radix_types::DeviceMode::Eligible,
        _ => return Err(invalid("unknown device mode")),
    };
    Ok(DeviceBodyChannelWire::Canonical {
        template,
        device_mode,
    })
}

pub(super) fn file_interface_snapshot(
    v: &FileInterfaceSnapshot,
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    let pair = |symbol: Symbol, value: Sexp| node("row", [encode_symbol(symbol, interner), value]);
    Ok(node(
        "interface",
        [
            node(
                "eligibility-contracts",
                v.eligibility_contracts.iter().map(|(symbol, contract)| {
                    pair(
                        *symbol,
                        node(
                            "eligibility",
                            [
                                Sexp::Symbol(
                                    match contract.proof {
                                        EligibilityProofWire::ScalarF32V1 => "scalar-f32-v1",
                                        EligibilityProofWire::PureStaticV1 => "pure-static-v1",
                                    }
                                    .into(),
                                ),
                                device_body_channel(&contract.body),
                            ],
                        ),
                    )
                }),
            ),
            node(
                "device-contracts",
                v.device_contracts.iter().map(|(symbol, contract)| {
                    pair(
                        *symbol,
                        node(
                            "device",
                            [
                                Sexp::Symbol(
                                    match contract.role {
                                        DeviceRoleWire::Kernel => "kernel",
                                    }
                                    .into(),
                                ),
                                Sexp::Symbol(
                                    match contract.visibility {
                                        DeviceVisibilityWire::Public => "public",
                                        DeviceVisibilityWire::Private => "private",
                                    }
                                    .into(),
                                ),
                                device_body_channel(&contract.body),
                            ],
                        ),
                    )
                }),
            ),
            node(
                "exports",
                v.exports
                    .iter()
                    .map(|(symbol, export)| {
                        Ok(pair(*symbol, file_export_snapshot(export, interner)?))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            node(
                "unavailable",
                v.unavailable.iter().map(|(symbol, gates)| {
                    pair(
                        *symbol,
                        node(
                            "gates",
                            gates.iter().map(|gate| {
                                node(
                                    "gate",
                                    [optional_text(&gate.target), optional_text(&gate.reason)],
                                )
                            }),
                        ),
                    )
                }),
            ),
            node(
                "const-values",
                v.const_values
                    .iter()
                    .map(|(symbol, value)| pair(*symbol, const_value(value))),
            ),
            symbols(&v.const_members, interner),
            node(
                "canonical-exports",
                v.canonical_exports.iter().map(|(canonical, key)| {
                    node(
                        "row",
                        [
                            encode_symbol(*canonical, interner),
                            encode_symbol(*key, interner),
                        ],
                    )
                }),
            ),
            symbols(&v.field_walk_templates, interner),
            symbols(&v.air_callables, interner),
            v.identity.as_ref().map_or(Sexp::Nil, |identity| {
                node(
                    "identity",
                    [
                        text(&identity.provider),
                        identity.package.as_deref().map_or(Sexp::Nil, text),
                        node(
                            "module-path",
                            identity.module_path.iter().map(|segment| text(segment)),
                        ),
                    ],
                )
            }),
            node(
                "shader-roles",
                v.shader_contract_roles
                    .iter()
                    .map(|(symbol, role)| pair(*symbol, node("role", [text(role)]))),
            ),
            v.module_deprecation.as_ref().map_or(Sexp::Nil, deprecation),
            node(
                "deprecated",
                v.deprecated
                    .iter()
                    .map(|(symbol, metadata)| pair(*symbol, deprecation(metadata))),
            ),
            node(
                "deprecated-members",
                v.deprecated_members
                    .iter()
                    .map(|((owner, member), metadata)| {
                        node(
                            "row",
                            [
                                encode_symbol(*owner, interner),
                                encode_symbol(*member, interner),
                                deprecation(metadata),
                            ],
                        )
                    }),
            ),
            node(
                "edge-policy-requirements",
                v.tensor_edge_policy_requirements
                    .iter()
                    .map(|(symbol, row)| {
                        Ok(pair(
                            *symbol,
                            super::super::edge::function_requirements(row)?,
                        ))
                    })
                    .collect::<Result<Vec<_>, HirArtifactError>>()?,
            ),
        ],
    ))
}

/// Read a `(row symbol value)` section into owned pairs.
pub(super) fn symbol_rows(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<Vec<(Symbol, Sexp)>, HirArtifactError> {
    let (_tag, rest) = index_tag(value)?;
    rest.iter()
        .map(|row| {
            let entry = children(row, "row", 2)?;
            Ok((decode_symbol(&entry[0], interner)?, entry[1].clone()))
        })
        .collect()
}

pub(super) fn read_file_interface_snapshot(
    v: &Sexp,
    interner: &mut Interner,
    types: &radix_types::TypeTable,
) -> Result<FileInterfaceSnapshot, HirArtifactError> {
    let args = children(v, "interface", 15)?;
    let eligibility_contracts = symbol_rows(&args[0], interner)?
        .into_iter()
        .map(|(symbol, value)| {
            let entry = children(&value, "eligibility", 2)?;
            let Sexp::Symbol(proof) = &entry[0] else {
                return Err(invalid("expected eligibility proof"));
            };
            let proof = match proof.as_str() {
                "scalar-f32-v1" => EligibilityProofWire::ScalarF32V1,
                "pure-static-v1" => EligibilityProofWire::PureStaticV1,
                _ => return Err(invalid("unknown eligibility proof")),
            };
            Ok((
                symbol,
                EligibilityContractWire {
                    proof,
                    body: read_device_body_channel(&entry[1])?,
                },
            ))
        })
        .collect::<Result<_, _>>()?;
    let device_contracts = symbol_rows(&args[1], interner)?
        .into_iter()
        .map(|(symbol, value)| {
            let entry = children(&value, "device", 3)?;
            let Sexp::Symbol(role) = &entry[0] else {
                return Err(invalid("expected device role"));
            };
            let role = match role.as_str() {
                "kernel" => DeviceRoleWire::Kernel,
                _ => return Err(invalid("unknown device role")),
            };
            let Sexp::Symbol(visibility) = &entry[1] else {
                return Err(invalid("expected device visibility"));
            };
            let visibility = match visibility.as_str() {
                "public" => DeviceVisibilityWire::Public,
                "private" => DeviceVisibilityWire::Private,
                _ => return Err(invalid("unknown device visibility")),
            };
            Ok((
                symbol,
                DeviceContractWire {
                    role,
                    visibility,
                    body: read_device_body_channel(&entry[2])?,
                },
            ))
        })
        .collect::<Result<_, _>>()?;
    let exports = symbol_rows(&args[2], interner)?
        .into_iter()
        .map(|(symbol, value)| Ok((symbol, read_file_export_snapshot(&value, interner, types)?)))
        .collect::<Result<_, _>>()?;
    let unavailable = symbol_rows(&args[3], interner)?
        .into_iter()
        .map(|(symbol, value)| {
            let (gates_tag, gates) = index_tag(&value)?;
            if gates_tag != "gates" {
                return Err(invalid("expected gates node"));
            }
            let gates = gates
                .iter()
                .map(|gate| {
                    let entry = children(gate, "gate", 2)?;
                    Ok(crate::UnavailableWire {
                        target: read_optional_text(&entry[0])?,
                        reason: read_optional_text(&entry[1])?,
                    })
                })
                .collect::<Result<_, _>>()?;
            Ok((symbol, gates))
        })
        .collect::<Result<_, _>>()?;
    let const_values = symbol_rows(&args[4], interner)?
        .into_iter()
        .map(|(symbol, value)| Ok((symbol, read_const_value(&value)?)))
        .collect::<Result<_, _>>()?;
    let const_members = read_symbols(&args[5], interner)?;
    let canonical_exports = symbol_rows(&args[6], interner)?
        .into_iter()
        .map(|(canonical, value)| Ok((canonical, decode_symbol(&value, interner)?)))
        .collect::<Result<_, _>>()?;
    let field_walk_templates = read_symbols(&args[7], interner)?;
    let air_callables = read_symbols(&args[8], interner)?;
    let identity = if matches!(&args[9], Sexp::Nil) {
        None
    } else {
        let entry = children(&args[9], "identity", 3)?;
        let (path_tag, segments) = index_tag(&entry[2])?;
        if path_tag != "module-path" {
            return Err(invalid("expected module-path node"));
        }
        Some(InterfaceLibraryIdentityWire {
            provider: read_text(&entry[0])?,
            package: read_optional_text(&entry[1])?,
            module_path: segments.iter().map(read_text).collect::<Result<_, _>>()?,
        })
    };
    let shader_contract_roles = symbol_rows(&args[10], interner)?
        .into_iter()
        .map(|(symbol, value)| {
            let entry = children(&value, "role", 1)?;
            Ok((symbol, read_text(&entry[0])?))
        })
        .collect::<Result<_, _>>()?;
    let module_deprecation = if matches!(&args[11], Sexp::Nil) {
        None
    } else {
        Some(read_deprecation(&args[11])?)
    };
    let deprecated = symbol_rows(&args[12], interner)?
        .into_iter()
        .map(|(symbol, value)| Ok((symbol, read_deprecation(&value)?)))
        .collect::<Result<_, _>>()?;
    let deprecated_members = symbol_rows(&args[13], interner)?
        .into_iter()
        .map(|(owner, value)| {
            let entry = children(&value, "row", 2)?;
            Ok((
                (owner, decode_symbol(&entry[0], interner)?),
                read_deprecation(&entry[1])?,
            ))
        })
        .collect::<Result<_, _>>()?;
    if index_tag(&args[14])?.0 != "edge-policy-requirements" {
        return Err(invalid("expected edge-policy requirements"));
    }
    let tensor_edge_policy_requirements = symbol_rows(&args[14], interner)?
        .into_iter()
        .map(|(symbol, value)| {
            Ok((
                symbol,
                super::super::edge::read_function_requirements(&value)?,
            ))
        })
        .collect::<Result<_, HirArtifactError>>()?;
    Ok(FileInterfaceSnapshot {
        eligibility_contracts,
        device_contracts,
        exports,
        unavailable,
        const_values,
        const_members,
        canonical_exports,
        tensor_edge_policy_requirements,
        field_walk_templates,
        air_callables,
        identity,
        shader_contract_roles,
        module_deprecation,
        deprecated,
        deprecated_members,
    })
}

pub(super) fn nominal_kind(v: &NominalKind) -> Sexp {
    let tag = match v {
        NominalKind::Struct => "struct",
        NominalKind::Enum => "enum",
        NominalKind::Interface => "interface",
        NominalKind::Space => "space",
    };
    Sexp::Symbol(tag.into())
}

pub(super) fn read_nominal_kind(v: &Sexp) -> Result<NominalKind, HirArtifactError> {
    let Sexp::Symbol(tag) = v else {
        return Err(invalid("expected nominal kind"));
    };
    Ok(match tag.as_str() {
        "struct" => NominalKind::Struct,
        "enum" => NominalKind::Enum,
        "interface" => NominalKind::Interface,
        "space" => NominalKind::Space,
        _ => return Err(invalid("unknown nominal kind")),
    })
}

pub(in crate::sexp) fn resolver_snapshot(
    v: &crate::ResolverSnapshot,
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "resolver",
        [
            node(
                "namespace-exports",
                v.namespace_exports.iter().map(|(symbol, members)| {
                    node(
                        "row",
                        [encode_symbol(*symbol, interner), symbols(members, interner)],
                    )
                }),
            ),
            node(
                "file-interfaces",
                v.file_interfaces
                    .iter()
                    .map(|(symbol, interface)| {
                        Ok(node(
                            "row",
                            [
                                encode_symbol(*symbol, interner),
                                file_interface_snapshot(interface, interner)?,
                            ],
                        ))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            symbols(&v.used_namespaces, interner),
            node(
                "imported-nominal-types",
                v.imported_nominal_types.iter().map(|((kind, symbol), ty)| {
                    node(
                        "row",
                        [
                            nominal_kind(kind),
                            encode_symbol(*symbol, interner),
                            ty_id(*ty),
                        ],
                    )
                }),
            ),
            node(
                "ambiguous-nominal-types",
                v.ambiguous_imported_nominal_types
                    .iter()
                    .map(|(kind, symbol)| {
                        node(
                            "row",
                            [nominal_kind(kind), encode_symbol(*symbol, interner)],
                        )
                    }),
            ),
            node(
                "conversions",
                v.conversion_rows
                    .iter()
                    .map(|row| {
                        Ok(node(
                            "conv",
                            [
                                ty_id(row.source),
                                ty_id(row.destination),
                                match row.fn_def_id {
                                    None => Sexp::Nil,
                                    Some(def_id) => encode_def_id(def_id)?,
                                },
                                encode_span(row.span),
                                bool_atom(row.builtin),
                            ],
                        ))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            node(
                "module-bindings",
                v.module_bindings
                    .iter()
                    .map(|(def_id, symbol)| {
                        Ok(node(
                            "row",
                            [encode_def_id(*def_id)?, encode_symbol(*symbol, interner)],
                        ))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            node(
                "shader-roles",
                v.selective_shader_contract_roles
                    .iter()
                    .map(|(def_id, role)| Ok(node("row", [encode_def_id(*def_id)?, text(role)])))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        ],
    ))
}

pub(in crate::sexp) fn read_resolver_snapshot(
    v: &Sexp,
    interner: &mut Interner,
    types: &radix_types::TypeTable,
) -> Result<crate::ResolverSnapshot, HirArtifactError> {
    let args = children(v, "resolver", 8)?;
    let rows = |value: &Sexp| -> Result<Vec<Sexp>, HirArtifactError> {
        let (_tag, rest) = index_tag(value)?;
        Ok(rest.to_vec())
    };
    let namespace_exports = rows(&args[0])?
        .iter()
        .map(|row| {
            let entry = children(row, "row", 2)?;
            Ok((
                decode_symbol(&entry[0], interner)?,
                read_symbols(&entry[1], interner)?,
            ))
        })
        .collect::<Result<_, _>>()?;
    let file_interfaces = rows(&args[1])?
        .iter()
        .map(|row| {
            let entry = children(row, "row", 2)?;
            Ok((
                decode_symbol(&entry[0], interner)?,
                read_file_interface_snapshot(&entry[1], interner, types)?,
            ))
        })
        .collect::<Result<_, _>>()?;
    let used_namespaces = read_symbols(&args[2], interner)?;
    let imported_nominal_types = rows(&args[3])?
        .iter()
        .map(|row| {
            let entry = children(row, "row", 3)?;
            Ok((
                (
                    read_nominal_kind(&entry[0])?,
                    decode_symbol(&entry[1], interner)?,
                ),
                read_ty_id(&entry[2])?,
            ))
        })
        .collect::<Result<_, _>>()?;
    let ambiguous_imported_nominal_types = rows(&args[4])?
        .iter()
        .map(|row| {
            let entry = children(row, "row", 2)?;
            Ok((
                read_nominal_kind(&entry[0])?,
                decode_symbol(&entry[1], interner)?,
            ))
        })
        .collect::<Result<_, _>>()?;
    let conversion_rows = rows(&args[5])?
        .iter()
        .map(|row| {
            let entry = children(row, "conv", 5)?;
            Ok(ConversionRowSnapshot {
                source: read_ty_id(&entry[0])?,
                destination: read_ty_id(&entry[1])?,
                fn_def_id: if matches!(&entry[2], Sexp::Nil) {
                    None
                } else {
                    Some(decode_def_id(&entry[2])?)
                },
                span: decode_span(&entry[3])?,
                builtin: read_bool(&entry[4])?,
            })
        })
        .collect::<Result<_, _>>()?;
    let module_bindings = rows(&args[6])?
        .iter()
        .map(|row| {
            let entry = children(row, "row", 2)?;
            Ok((
                decode_def_id(&entry[0])?,
                decode_symbol(&entry[1], interner)?,
            ))
        })
        .collect::<Result<_, _>>()?;
    let selective_shader_contract_roles = rows(&args[7])?
        .iter()
        .map(|row| {
            let entry = children(row, "row", 2)?;
            Ok((decode_def_id(&entry[0])?, read_text(&entry[1])?))
        })
        .collect::<Result<_, _>>()?;
    Ok(crate::ResolverSnapshot {
        namespace_exports,
        file_interfaces,
        used_namespaces,
        imported_nominal_types,
        ambiguous_imported_nominal_types,
        conversion_rows,
        module_bindings,
        selective_shader_contract_roles,
    })
}

// ---------------------------------------------------------------------------
// CLI program
// ---------------------------------------------------------------------------
