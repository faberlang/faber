use super::*;

fn decode_bool(value: &Sexp) -> Result<bool, HirArtifactError> {
    match value {
        Sexp::Bool(flag) => Ok(*flag),
        _ => Err(invalid("expected boolean")),
    }
}

// Generic application and callable-contract nodes.

/// Encode a compile-time policy argument as a tagged node.
///
/// # Panics
/// Panics if a referenced symbol is absent from `interner`.
pub fn encode_generic_policy_arg(value: &GenericPolicyArg, interner: &Interner) -> Sexp {
    match value {
        GenericPolicyArg::Policy(word) => node("policy", [encode_symbol(*word, interner)]),
        GenericPolicyArg::Param(name) => node("param", [encode_symbol(*name, interner)]),
        GenericPolicyArg::Infer(var) => node("infer", [encode_policy_var(*var)]),
    }
}

/// Decode a compile-time policy argument node.
///
/// # Errors
/// Rejects unknown tags, wrong arity, and malformed atoms.
pub fn decode_generic_policy_arg(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<GenericPolicyArg, HirArtifactError> {
    let (tag, args) = index_tag(value)?;
    Ok(match (tag, args) {
        ("policy", [word]) => GenericPolicyArg::Policy(decode_symbol(word, interner)?),
        ("param", [name]) => GenericPolicyArg::Param(decode_symbol(name, interner)?),
        ("infer", [var]) => GenericPolicyArg::Infer(decode_policy_var(var)?),
        _ => return Err(invalid("unexpected policy argument tag or arity")),
    })
}

/// Encode one checked generic application argument.
///
/// # Panics
/// Panics if a referenced symbol is absent from `interner`.
pub fn encode_applied_arg(value: &AppliedArg, interner: &Interner) -> Sexp {
    match value {
        AppliedArg::Type(ty) => node("type", [encode_u64(u64::from(ty.0))]),
        AppliedArg::Size(index) => node("size", [encode_u64(u64::from(index.0))]),
        AppliedArg::Policy(arg) => node("policy", [encode_generic_policy_arg(arg, interner)]),
    }
}

/// Decode one checked generic application argument.
///
/// # Errors
/// Rejects unknown tags, wrong arity, and malformed atoms.
pub fn decode_applied_arg(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<AppliedArg, HirArtifactError> {
    let (tag, args) = index_tag(value)?;
    Ok(match (tag, args) {
        ("type", [ty]) => AppliedArg::Type(TypeId(index_number(ty)?)),
        ("size", [index]) => AppliedArg::Size(IndexId(index_number(index)?)),
        ("policy", [arg]) => AppliedArg::Policy(decode_generic_policy_arg(arg, interner)?),
        _ => return Err(invalid("unexpected applied argument tag or arity")),
    })
}

/// Encode one contract named by an `implet` clause with its type arguments.
///
/// # Errors
/// Rejects invalid definition identities.
pub fn encode_contract_ref(value: &ContractRef) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "contract",
        [encode_def_id(value.contract)?]
            .into_iter()
            .chain(value.args.iter().map(|arg| encode_u64(u64::from(arg.0)))),
    ))
}

/// Decode one `implet` contract reference. Type arguments remain source-arena
/// offsets; the caller must validate them against the reconstructed arena.
///
/// # Errors
/// Rejects unknown tags, wrong arity, and malformed atoms.
pub fn decode_contract_ref(value: &Sexp) -> Result<ContractRef, HirArtifactError> {
    let (tag, args) = index_tag(value)?;
    Ok(match (tag, args) {
        ("contract", [def, rest @ ..]) => ContractRef {
            contract: decode_def_id(def)?,
            args: rest
                .iter()
                .map(|arg| index_number(arg).map(TypeId))
                .collect::<Result<_, _>>()?,
        },
        _ => return Err(invalid("unexpected contract tag or arity")),
    })
}

/// Encode an admission rule for one generic parameter.
///
/// # Errors
/// Rejects invalid definition identities in `implet` clauses.
pub fn encode_type_param_constraint(value: &TypeParamConstraint) -> Result<Sexp, HirArtifactError> {
    Ok(match value {
        TypeParamConstraint::Any => Sexp::Symbol("any".into()),
        TypeParamConstraint::OneOf(types) => {
            node("one-of", types.iter().map(|ty| encode_u64(u64::from(ty.0))))
        }
        TypeParamConstraint::Implements(contracts) => node(
            "implements",
            contracts
                .iter()
                .map(encode_contract_ref)
                .collect::<Result<Vec<_>, _>>()?,
        ),
        TypeParamConstraint::Float => Sexp::Symbol("float".into()),
        TypeParamConstraint::Signed => Sexp::Symbol("signed".into()),
        TypeParamConstraint::Unsigned => Sexp::Symbol("unsigned".into()),
        TypeParamConstraint::Bits => Sexp::Symbol("bits".into()),
        TypeParamConstraint::Word => Sexp::Symbol("word".into()),
        TypeParamConstraint::Page => Sexp::Symbol("page".into()),
        TypeParamConstraint::Decimal => Sexp::Symbol("decimal".into()),
    })
}

/// Decode an admission rule for one generic parameter.
///
/// # Errors
/// Rejects unknown constraint spellings, tags, and arity.
pub fn decode_type_param_constraint(value: &Sexp) -> Result<TypeParamConstraint, HirArtifactError> {
    match value {
        Sexp::Symbol(text) => match text.as_str() {
            "any" => Ok(TypeParamConstraint::Any),
            "float" => Ok(TypeParamConstraint::Float),
            "signed" => Ok(TypeParamConstraint::Signed),
            "unsigned" => Ok(TypeParamConstraint::Unsigned),
            "bits" => Ok(TypeParamConstraint::Bits),
            "word" => Ok(TypeParamConstraint::Word),
            "page" => Ok(TypeParamConstraint::Page),
            "decimal" => Ok(TypeParamConstraint::Decimal),
            _ => Err(invalid("unknown type parameter constraint")),
        },
        Sexp::List(_) => {
            let (tag, args) = index_tag(value)?;
            Ok(match (tag, args) {
                ("one-of", types) => TypeParamConstraint::OneOf(
                    types
                        .iter()
                        .map(|ty| index_number(ty).map(TypeId))
                        .collect::<Result<_, _>>()?,
                ),
                ("implements", contracts) => TypeParamConstraint::Implements(
                    contracts
                        .iter()
                        .map(decode_contract_ref)
                        .collect::<Result<_, _>>()?,
                ),
                _ => return Err(invalid("unexpected constraint tag or arity")),
            })
        }
        _ => Err(invalid("unknown type parameter constraint")),
    }
}

/// Encode a declaration-time `=` default of one generic parameter.
///
/// # Panics
/// Panics if a referenced symbol is absent from `interner`.
pub fn encode_semantic_generic_param_default(
    value: &SemanticGenericParamDefault,
    interner: &Interner,
) -> Sexp {
    match value {
        SemanticGenericParamDefault::Type(ty) => node("type", [encode_u64(u64::from(ty.0))]),
        SemanticGenericParamDefault::Size(size) => node("size", [encode_u64(*size)]),
        SemanticGenericParamDefault::PolicyName(word) => {
            node("policy-name", [encode_symbol(*word, interner)])
        }
        SemanticGenericParamDefault::Policy(arg) => {
            node("policy", [encode_generic_policy_arg(arg, interner)])
        }
    }
}

/// Decode a declaration-time `=` default of one generic parameter.
///
/// # Errors
/// Rejects unknown tags, wrong arity, and malformed atoms.
pub fn decode_semantic_generic_param_default(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<SemanticGenericParamDefault, HirArtifactError> {
    let (tag, args) = index_tag(value)?;
    Ok(match (tag, args) {
        ("type", [ty]) => SemanticGenericParamDefault::Type(TypeId(index_number(ty)?)),
        ("size", [size]) => SemanticGenericParamDefault::Size(decode_u64(size)?),
        ("policy-name", [word]) => {
            SemanticGenericParamDefault::PolicyName(decode_symbol(word, interner)?)
        }
        ("policy", [arg]) => {
            SemanticGenericParamDefault::Policy(decode_generic_policy_arg(arg, interner)?)
        }
        _ => return Err(invalid("unexpected default tag or arity")),
    })
}

/// Encode the resolved member set of a scoped policy parameter's domain.
///
/// The leading kind atom records the written domain kind: `named` domains hold
/// authored enum member identities, `listed` domains resolve reduction members
/// to builtin identities.
///
/// # Panics
/// Panics if a member symbol is absent from `interner`.
pub fn encode_policy_domain(value: &PolicyDomain, interner: &Interner) -> Sexp {
    let mut items = vec![Sexp::Symbol(
        match value.kind {
            PolicyDomainKind::Named => "named",
            PolicyDomainKind::Listed => "listed",
        }
        .to_owned(),
    )];
    items.extend(
        value
            .members
            .iter()
            .map(|member| encode_symbol(*member, interner)),
    );
    node("domain", items)
}

/// Decode the member set of a scoped policy parameter's domain, interning
/// member symbols in the destination interner.
///
/// # Errors
/// Rejects unknown tags and malformed member atoms.
pub fn decode_policy_domain(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<PolicyDomain, HirArtifactError> {
    let (tag, items) = index_tag(value)?;
    if tag != "domain" {
        return Err(invalid("expected domain node"));
    }
    let [kind, members @ ..] = items else {
        return Err(invalid("expected domain kind and members"));
    };
    let Sexp::Symbol(kind) = kind else {
        return Err(invalid("expected domain kind"));
    };
    let kind = match kind.as_str() {
        "named" => PolicyDomainKind::Named,
        "listed" => PolicyDomainKind::Listed,
        _ => return Err(invalid("expected domain kind")),
    };
    Ok(PolicyDomain {
        members: members
            .iter()
            .map(|member| decode_symbol(member, interner))
            .collect::<Result<_, _>>()?,
        kind,
    })
}

/// Encode one ordered generic parameter of a callable contract.
///
/// # Errors
/// Rejects invalid definition identities carried by the constraint.
///
/// # Panics
/// Panics if a referenced symbol is absent from `interner`.
pub fn encode_generic_param_descriptor(
    value: &GenericParamDescriptor,
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "generic-param",
        [
            encode_symbol(value.name, interner),
            encode_generic_param_sort(value.sort),
            encode_type_param_constraint(&value.constraint)?,
            value.default.as_ref().map_or(Sexp::Nil, |default| {
                encode_semantic_generic_param_default(default, interner)
            }),
            value
                .domain
                .as_ref()
                .map_or(Sexp::Nil, |domain| encode_policy_domain(domain, interner)),
        ],
    ))
}

/// Decode one ordered generic parameter of a callable contract, interning its
/// symbols in the destination interner.
///
/// # Errors
/// Rejects unknown tags, wrong arity, unknown sorts and constraints, and
/// malformed defaults and domains.
pub fn decode_generic_param_descriptor(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<GenericParamDescriptor, HirArtifactError> {
    let args = children(value, "generic-param", 5)?;
    Ok(GenericParamDescriptor {
        name: decode_symbol(&args[0], interner)?,
        sort: decode_generic_param_sort(&args[1])?,
        constraint: decode_type_param_constraint(&args[2])?,
        default: if matches!(args[3], Sexp::Nil) {
            None
        } else {
            Some(decode_semantic_generic_param_default(&args[3], interner)?)
        },
        domain: if matches!(args[4], Sexp::Nil) {
            None
        } else {
            Some(decode_policy_domain(&args[4], interner)?)
        },
    })
}

/// Encode one callable value parameter with its passing mode and optionality.
pub fn encode_param_type(value: &ParamType) -> Sexp {
    node(
        "param-type",
        [
            encode_u64(u64::from(value.ty.0)),
            encode_semantic_param_mode(value.mode),
            Sexp::Bool(value.optional),
            Sexp::Bool(value.sponte),
        ],
    )
}

/// Decode one callable value parameter.
///
/// # Errors
/// Rejects wrong arity, unknown modes, and malformed atoms.
pub fn decode_param_type(value: &Sexp) -> Result<ParamType, HirArtifactError> {
    let args = children(value, "param-type", 4)?;
    Ok(ParamType {
        ty: TypeId(index_number(&args[0])?),
        mode: decode_semantic_param_mode(&args[1])?,
        optional: decode_bool(&args[2])?,
        sponte: decode_bool(&args[3])?,
    })
}

/// Encode a callable's contract with all ten signature fields explicit,
/// including the four posture flags.
///
/// # Errors
/// Rejects invalid definition identities carried by generic constraints.
///
/// # Panics
/// Panics if a referenced symbol is absent from `interner`.
pub fn encode_func_sig(value: &FuncSig, interner: &Interner) -> Result<Sexp, HirArtifactError> {
    let type_params = value
        .type_params
        .iter()
        .map(|param| encode_generic_param_descriptor(param, interner))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(node(
        "func",
        [
            node("type-params", type_params),
            node("params", value.params.iter().map(encode_param_type)),
            encode_u64(u64::from(value.ret.0)),
            value
                .err
                .map_or(Sexp::Nil, |err| encode_u64(u64::from(err.0))),
            Sexp::Bool(value.is_async),
            Sexp::Bool(value.is_generator),
            Sexp::Bool(value.is_capturing),
            Sexp::Bool(value.is_pure),
            Sexp::Bool(value.is_readonly),
            Sexp::Bool(value.is_static),
        ],
    ))
}

/// Decode a callable's contract, interning its symbols in the destination
/// interner. Type references remain source-arena offsets; the caller must
/// validate them against the reconstructed arena.
///
/// # Errors
/// Rejects unknown tags, wrong arity, malformed lists, and anything the
/// nested parameter and constraint codecs refuse.
pub fn decode_func_sig(value: &Sexp, interner: &mut Interner) -> Result<FuncSig, HirArtifactError> {
    let (tag, args) = index_tag(value)?;
    if tag != "func" {
        return Err(invalid("expected func node"));
    }
    let [
        type_params,
        params,
        ret,
        err,
        Sexp::Bool(is_async),
        Sexp::Bool(is_generator),
        Sexp::Bool(is_capturing),
        Sexp::Bool(is_pure),
        Sexp::Bool(is_readonly),
        Sexp::Bool(is_static),
    ] = args
    else {
        return Err(invalid("unexpected func tag or arity"));
    };
    let (params_tag, params_args) = index_tag(params)?;
    if params_tag != "params" {
        return Err(invalid("expected params node"));
    }
    let params = params_args
        .iter()
        .map(decode_param_type)
        .collect::<Result<_, _>>()?;
    let (tps_tag, tps_args) = index_tag(type_params)?;
    if tps_tag != "type-params" {
        return Err(invalid("expected type-params node"));
    }
    let type_params = tps_args
        .iter()
        .map(|param| decode_generic_param_descriptor(param, interner))
        .collect::<Result<_, _>>()?;
    Ok(FuncSig {
        type_params,
        params,
        ret: TypeId(index_number(ret)?),
        err: if matches!(err, Sexp::Nil) {
            None
        } else {
            Some(TypeId(index_number(err)?))
        },
        is_async: *is_async,
        is_generator: *is_generator,
        is_capturing: *is_capturing,
        is_pure: *is_pure,
        is_readonly: *is_readonly,
        is_static: *is_static,
    })
}
