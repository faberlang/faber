use super::*;

pub(super) fn field_modifier(v: &FieldModifier) -> Sexp {
    let tag = match v {
        FieldModifier::Let => "let",
        FieldModifier::Mut => "mut",
        FieldModifier::Const => "const",
    };
    Sexp::Symbol(tag.into())
}

pub(super) fn read_field_modifier(v: &Sexp) -> Result<FieldModifier, HirArtifactError> {
    let Sexp::Symbol(tag) = v else {
        return Err(invalid("expected field modifier"));
    };
    Ok(match tag.as_str() {
        "let" => FieldModifier::Let,
        "mut" => FieldModifier::Mut,
        "const" => FieldModifier::Const,
        _ => return Err(invalid("unknown field modifier")),
    })
}

pub(super) fn member_visibility(v: &MemberVisibility) -> Sexp {
    let tag = match v {
        MemberVisibility::Public => "public",
        MemberVisibility::Internal => "internal",
        MemberVisibility::Private => "private",
    };
    Sexp::Symbol(tag.into())
}

pub(super) fn read_member_visibility(v: &Sexp) -> Result<MemberVisibility, HirArtifactError> {
    let Sexp::Symbol(tag) = v else {
        return Err(invalid("expected member visibility"));
    };
    Ok(match tag.as_str() {
        "public" => MemberVisibility::Public,
        "internal" => MemberVisibility::Internal,
        "private" => MemberVisibility::Private,
        _ => return Err(invalid("unknown member visibility")),
    })
}

pub(super) fn const_value(v: &ConstValueWire) -> Sexp {
    match v {
        ConstValueWire::Int { high, low } => {
            node("int", [encode_i128(i128::from(*high)), encode_u64(*low)])
        }
        ConstValueWire::Float(value) => node("float", [encode_f64(*value)]),
        ConstValueWire::Bool(value) => node("bool", [bool_atom(*value)]),
        ConstValueWire::Text(value) => node("text", [text(value)]),
        ConstValueWire::List(values) => node("list", values.iter().map(const_value)),
    }
}

pub(super) fn read_const_value(v: &Sexp) -> Result<ConstValueWire, HirArtifactError> {
    let (tag, rest) = index_tag(v)?;
    let expected = match tag {
        "int" => Some(2),
        "float" | "bool" | "text" => Some(1),
        "list" => None,
        _ => return Err(invalid("unknown constant")),
    };
    if expected.is_some_and(|n| rest.len() != n) {
        return Err(invalid("constant arity mismatch"));
    }
    Ok(match tag {
        "int" => ConstValueWire::Int {
            high: read_i64(&rest[0])?,
            low: decode_u64(&rest[1])?,
        },
        "float" => ConstValueWire::Float(decode_f64(&rest[0])?),
        "bool" => ConstValueWire::Bool(read_bool(&rest[0])?),
        "text" => ConstValueWire::Text(read_text(&rest[0])?),
        "list" => ConstValueWire::List(
            rest.iter()
                .map(read_const_value)
                .collect::<Result<_, _>>()?,
        ),
        _ => return Err(invalid("unknown constant value")),
    })
}

pub(super) fn struct_field_snapshot(
    v: &crate::StructFieldSnapshot,
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "field",
        [
            encode_symbol(v.name, interner),
            ty_id(v.ty),
            bool_atom(v.optional),
            bool_atom(v.required),
            v.modifier.as_ref().map_or(Sexp::Nil, field_modifier),
            member_visibility(&v.visibility),
            v.init
                .as_ref()
                .map_or(Ok(Sexp::Nil), |init| encode_hir_expression(init, interner))?,
        ],
    ))
}

pub(super) fn read_struct_field_snapshot(
    v: &Sexp,
    interner: &mut Interner,
    types: &radix_types::TypeTable,
) -> Result<crate::StructFieldSnapshot, HirArtifactError> {
    let args = children(v, "field", 7)?;
    Ok(crate::StructFieldSnapshot {
        name: decode_symbol(&args[0], interner)?,
        ty: read_ty_id(&args[1])?,
        optional: read_bool(&args[2])?,
        required: read_bool(&args[3])?,
        modifier: if matches!(&args[4], Sexp::Nil) {
            None
        } else {
            Some(read_field_modifier(&args[4])?)
        },
        visibility: read_member_visibility(&args[5])?,
        init: if matches!(&args[6], Sexp::Nil) {
            None
        } else {
            Some(decode_hir_expression(&args[6], interner, types)?)
        },
    })
}

pub(super) fn struct_method_snapshot(
    v: &crate::StructMethodSnapshot,
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "method",
        [
            encode_def_id(v.def_id)?,
            encode_symbol(v.name, interner),
            encode_symbol(v.surface_name, interner),
            encode_func_sig(&v.sig, interner)?,
            member_visibility(&v.visibility),
            node(
                "gates",
                v.unavailable.iter().map(|gate| {
                    node(
                        "gate",
                        [optional_text(&gate.target), optional_text(&gate.reason)],
                    )
                }),
            ),
        ],
    ))
}

pub(super) fn read_struct_method_snapshot(
    v: &Sexp,
    interner: &mut Interner,
) -> Result<crate::StructMethodSnapshot, HirArtifactError> {
    let args = children(v, "method", 6)?;
    let (gates_tag, gates) = index_tag(&args[5])?;
    if gates_tag != "gates" {
        return Err(invalid("expected gates node"));
    }
    let unavailable = gates
        .iter()
        .map(|gate| {
            let entry = children(gate, "gate", 2)?;
            Ok(crate::UnavailableWire {
                target: read_optional_text(&entry[0])?,
                reason: read_optional_text(&entry[1])?,
            })
        })
        .collect::<Result<_, _>>()?;
    Ok(crate::StructMethodSnapshot {
        def_id: decode_def_id(&args[0])?,
        name: decode_symbol(&args[1], interner)?,
        surface_name: decode_symbol(&args[2], interner)?,
        sig: decode_func_sig(&args[3], interner)?,
        visibility: read_member_visibility(&args[4])?,
        unavailable,
    })
}

pub(super) fn file_export_snapshot(
    v: &FileExportSnapshot,
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    Ok(match v {
        FileExportSnapshot::Function(sig) => node("function", [encode_func_sig(sig, interner)?]),
        FileExportSnapshot::Type { ty, def_id } => node(
            "type",
            [
                ty_id(*ty),
                match def_id {
                    None => Sexp::Nil,
                    Some(def_id) => encode_def_id(*def_id)?,
                },
            ],
        ),
        FileExportSnapshot::Enum {
            def_id,
            ty,
            variants,
            shared_fields,
        } => node(
            "enum",
            [
                encode_def_id(*def_id)?,
                ty_id(*ty),
                node(
                    "variants",
                    variants
                        .iter()
                        .map(|variant| {
                            Ok(node(
                                "variant",
                                [
                                    encode_def_id(variant.def_id)?,
                                    encode_symbol(variant.name, interner),
                                    node(
                                        "fields",
                                        variant
                                            .fields
                                            .iter()
                                            .map(|field| struct_field_snapshot(field, interner))
                                            .collect::<Result<Vec<_>, _>>()?,
                                    ),
                                    bool_atom(variant.payload_unresolved),
                                ],
                            ))
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                node(
                    "fields",
                    shared_fields
                        .iter()
                        .map(|field| struct_field_snapshot(field, interner))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
            ],
        ),
        FileExportSnapshot::Struct {
            def_id,
            ty,
            type_params,
            fields,
            methods,
            is_json,
            implements,
        } => node(
            "struct",
            [
                encode_def_id(*def_id)?,
                ty_id(*ty),
                symbols(type_params, interner),
                node(
                    "fields",
                    fields
                        .iter()
                        .map(|field| struct_field_snapshot(field, interner))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                node(
                    "methods",
                    methods
                        .iter()
                        .map(|method| struct_method_snapshot(method, interner))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                bool_atom(*is_json),
                node(
                    "implements",
                    implements
                        .iter()
                        .map(|contract| encode_contract_ref(contract))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
            ],
        ),
        FileExportSnapshot::Space {
            def_id,
            ty,
            axes,
            methods,
        } => node(
            "space",
            [
                encode_def_id(*def_id)?,
                ty_id(*ty),
                node(
                    "axes",
                    axes.iter()
                        .map(|(name, axis_def)| {
                            Ok(node(
                                "axis",
                                [encode_symbol(*name, interner), encode_def_id(*axis_def)?],
                            ))
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                node(
                    "methods",
                    methods
                        .iter()
                        .map(|(name, method_def)| {
                            Ok(node(
                                "method",
                                [encode_symbol(*name, interner), encode_def_id(*method_def)?],
                            ))
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                ),
            ],
        ),
    })
}

pub(super) fn read_file_export_snapshot(
    v: &Sexp,
    interner: &mut Interner,
    types: &radix_types::TypeTable,
) -> Result<FileExportSnapshot, HirArtifactError> {
    let (tag, rest) = index_tag(v)?;
    let expected = match tag {
        "function" => 1,
        "type" => 2,
        "enum" => 4,
        "struct" => 7,
        "space" => 4,
        _ => return Err(invalid("unknown node variant")),
    };
    if rest.len() != expected {
        return Err(invalid("node arity mismatch"));
    }
    Ok(match tag {
        "function" => FileExportSnapshot::Function(decode_func_sig(&rest[0], interner)?),
        "type" => FileExportSnapshot::Type {
            ty: read_ty_id(&rest[0])?,
            def_id: if matches!(&rest[1], Sexp::Nil) {
                None
            } else {
                Some(decode_def_id(&rest[1])?)
            },
        },
        "enum" => {
            let variants = {
                let (variants_tag, variant_nodes) = index_tag(&rest[2])?;
                if variants_tag != "variants" {
                    return Err(invalid("expected variants node"));
                }
                variant_nodes
                    .iter()
                    .map(|variant| {
                        let entry = children(variant, "variant", 4)?;
                        let (fields_tag, field_nodes) = index_tag(&entry[2])?;
                        if fields_tag != "fields" {
                            return Err(invalid("expected fields node"));
                        }
                        Ok(EnumVariantSnapshot {
                            def_id: decode_def_id(&entry[0])?,
                            name: decode_symbol(&entry[1], interner)?,
                            fields: field_nodes
                                .iter()
                                .map(|field| read_struct_field_snapshot(field, interner, types))
                                .collect::<Result<_, _>>()?,
                            payload_unresolved: read_bool(&entry[3])?,
                        })
                    })
                    .collect::<Result<_, _>>()?
            };
            let shared_fields = {
                let (fields_tag, field_nodes) = index_tag(&rest[3])?;
                if fields_tag != "fields" {
                    return Err(invalid("expected fields node"));
                }
                field_nodes
                    .iter()
                    .map(|field| read_struct_field_snapshot(field, interner, types))
                    .collect::<Result<_, _>>()?
            };
            FileExportSnapshot::Enum {
                def_id: decode_def_id(&rest[0])?,
                ty: read_ty_id(&rest[1])?,
                variants,
                shared_fields,
            }
        }
        "struct" => {
            let fields = {
                let (fields_tag, field_nodes) = index_tag(&rest[3])?;
                if fields_tag != "fields" {
                    return Err(invalid("expected fields node"));
                }
                field_nodes
                    .iter()
                    .map(|field| read_struct_field_snapshot(field, interner, types))
                    .collect::<Result<_, _>>()?
            };
            let methods = {
                let (methods_tag, method_nodes) = index_tag(&rest[4])?;
                if methods_tag != "methods" {
                    return Err(invalid("expected methods node"));
                }
                method_nodes
                    .iter()
                    .map(|method| read_struct_method_snapshot(method, interner))
                    .collect::<Result<_, _>>()?
            };
            let implements = {
                let (implements_tag, contract_nodes) = index_tag(&rest[6])?;
                if implements_tag != "implements" {
                    return Err(invalid("expected implements node"));
                }
                contract_nodes
                    .iter()
                    .map(decode_contract_ref)
                    .collect::<Result<_, _>>()?
            };
            FileExportSnapshot::Struct {
                def_id: decode_def_id(&rest[0])?,
                ty: read_ty_id(&rest[1])?,
                type_params: read_symbols(&rest[2], interner)?,
                fields,
                methods,
                is_json: read_bool(&rest[5])?,
                implements,
            }
        }
        "space" => {
            let axes = {
                let (axes_tag, axis_nodes) = index_tag(&rest[2])?;
                if axes_tag != "axes" {
                    return Err(invalid("expected axes node"));
                }
                axis_nodes
                    .iter()
                    .map(|axis| {
                        let entry = children(axis, "axis", 2)?;
                        Ok((
                            decode_symbol(&entry[0], interner)?,
                            decode_def_id(&entry[1])?,
                        ))
                    })
                    .collect::<Result<_, HirArtifactError>>()?
            };
            let methods = {
                let (methods_tag, method_nodes) = index_tag(&rest[3])?;
                if methods_tag != "methods" {
                    return Err(invalid("expected methods node"));
                }
                method_nodes
                    .iter()
                    .map(|method| {
                        let entry = children(method, "method", 2)?;
                        Ok((
                            decode_symbol(&entry[0], interner)?,
                            decode_def_id(&entry[1])?,
                        ))
                    })
                    .collect::<Result<_, HirArtifactError>>()?
            };
            FileExportSnapshot::Space {
                def_id: decode_def_id(&rest[0])?,
                ty: read_ty_id(&rest[1])?,
                axes,
                methods,
            }
        }
        _ => return Err(invalid("unknown file export")),
    })
}
