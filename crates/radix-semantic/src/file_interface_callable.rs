//! Callable signature transport and return-shape normalization.
use super::*;

// CALLABLE CONTRACT

/// Rebuild the semantic portion of a callable in the consumer's arenas.
///
/// Preserves generic/value parameter order, defaults, modes, and flags. Reconstructs absent return
/// wrappers from async/generator flags, moving a separate error type into a newly created async
/// wrapper. Axis markers, tensor-policy requirements, eligibility proofs, and device contracts are
/// not fields of `FuncSig` and must be installed separately by declaration-aware consumers. An
/// attached eligibility contract must pass `eligibility_contract_valid` before signature import;
/// its body is not reanalyzed. The resolver and arenas must be coherent, with nominal shells
/// registered. Allocations are not rolled back on error.
///
/// # Errors
///
/// Returns `EligibilityContractInvalid` before importing signature types if the attached proof's
/// signature or channel is invalid. Also returns `FileInterfaceError` when any parameter, return,
/// alternate-exit, constraint alternative, or type-valued default fails type import, including
/// nominal, index-arithmetic, and nested eligibility-contract failures.
///
/// # Panics
///
/// Can panic if resolver-held type IDs do not belong to the supplied type table.
pub fn import_interface_callable_with_resolver(
    callable: &InterfaceCallable,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
) -> FileInterfaceResult<FuncSig> {
    import_interface_callable_with_identity(callable, types, interner, resolver, None)
}

/// Rebuild a callable snapshot while attributing imported space refinement witnesses to
/// `interface_identity` when supplied.
///
/// # Errors
///
/// Same as [`import_interface_callable_with_resolver`].
///
/// # Panics
///
/// Can panic if resolver-held type IDs do not belong to the supplied type table.
pub fn import_interface_callable_with_identity(
    callable: &InterfaceCallable,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
    interface_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<FuncSig> {
    import_interface_callable_inner(
        callable,
        types,
        interner,
        super::ImportContext {
            resolver: Some(resolver),
            interface_identity,
        },
    )
}

// The decision is independent of arena allocation; applying it is the only effectful step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReturnWrapper {
    AsyncCursor,
    Promise,
    Array,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReturnTransition {
    Keep,
    AsyncCursor,
    Promise,
    Array,
}

fn return_shape_transition(
    is_async: bool,
    is_generator: bool,
    wrapper: ReturnWrapper,
) -> ReturnTransition {
    match (is_async, is_generator, wrapper) {
        (true, true, ReturnWrapper::AsyncCursor)
        | (true, false, ReturnWrapper::Promise)
        | (false, true, ReturnWrapper::Array)
        | (
            false,
            false,
            ReturnWrapper::AsyncCursor
            | ReturnWrapper::Promise
            | ReturnWrapper::Array
            | ReturnWrapper::Other,
        ) => ReturnTransition::Keep,
        (true, true, ReturnWrapper::Promise | ReturnWrapper::Array | ReturnWrapper::Other) => {
            ReturnTransition::AsyncCursor
        }
        (true, false, ReturnWrapper::AsyncCursor | ReturnWrapper::Array | ReturnWrapper::Other) => {
            ReturnTransition::Promise
        }
        (
            false,
            true,
            ReturnWrapper::AsyncCursor | ReturnWrapper::Promise | ReturnWrapper::Other,
        ) => ReturnTransition::Array,
    }
}

#[cfg(test)]
#[path = "file_interface_proof_test.rs"]
mod proof_test;

/// Supply return wrappers absent from syntax-built snapshots without double-wrapping semantic ones.
///
/// A new async cursor consumes `err`, defaulting its alternate type to `numquam`; a new promise
/// consumes `err` only when present. A synchronous generator becomes an array and keeps a separate
/// error channel. Existing matching wrappers leave both `ret` and `err` unchanged: wrapper/error
/// consistency is assumed from the producer, not repaired here.
fn import_callable_return_shape(
    callable: &InterfaceCallable,
    mut ret: TypeId,
    mut err: Option<TypeId>,
    types: &mut TypeTable,
) -> (TypeId, Option<TypeId>) {
    err = types.inhabited_error_channel(err);
    let shape = if matches!(types.get(ret), Type::AsyncCursor(_, _)) {
        ReturnWrapper::AsyncCursor
    } else if matches!(
        types.get(ret),
        Type::Promise(_) | Type::PromiseFailable(_, _)
    ) {
        ReturnWrapper::Promise
    } else if matches!(types.get(ret), Type::Array(_)) {
        ReturnWrapper::Array
    } else {
        ReturnWrapper::Other
    };
    match return_shape_transition(callable.is_async, callable.is_generator, shape) {
        ReturnTransition::Keep => {}
        ReturnTransition::AsyncCursor => {
            let alternate = err
                .take()
                .unwrap_or_else(|| types.primitive(Primitive::Never));
            ret = types.async_cursor(ret, alternate);
        }
        ReturnTransition::Promise => {
            ret = if let Some(err_ty) = err.take() {
                types.promissum_failable(ret, err_ty)
            } else {
                types.promissum(ret)
            };
        }
        ReturnTransition::Array => ret = types.array(ret),
    }
    (ret, err)
}

/// Import semantic signature fields, normalizing the return shape before rebuilding parameter rows.
///
/// Declaration-only metadata deliberately stays outside `FuncSig`. Defaults are copied by their own
/// variant without verifying that they match the declared parameter sort; producers own that
/// invariant. Eligibility is checked before arena mutation so an inconsistent attached proof cannot
/// be silently discarded when the signature is reduced to `FuncSig`.
pub(super) fn import_interface_callable_inner(
    callable: &InterfaceCallable,
    types: &mut TypeTable,
    interner: &mut Interner,
    ctx: super::ImportContext<'_>,
) -> FileInterfaceResult<FuncSig> {
    if !callable.eligibility_contract_valid() {
        return Err(FileInterfaceError::EligibilityContractInvalid);
    }
    let ret = import_interface_type_inner(&callable.ret, types, interner, ctx)?;
    let err = callable
        .err
        .as_ref()
        .map(|err| import_interface_type_inner(err, types, interner, ctx))
        .transpose()?;
    let (ret, err) = import_callable_return_shape(callable, ret, err, types);
    Ok(FuncSig {
        type_params: callable
            .type_params
            .iter()
            .map(|param| {
                Ok(GenericParamDescriptor {
                    name: interner.intern(&param.name),
                    sort: match param.kind {
                        GenericParamKind::Type => GenericParamSort::Type,
                        GenericParamKind::Size => GenericParamSort::Size,
                        GenericParamKind::Policy => GenericParamSort::Policy,
                    },
                    constraint: import_type_param_constraint(
                        &param.constraint,
                        types,
                        interner,
                        ctx,
                    )?,
                    default: param
                        .default
                        .as_ref()
                        .map(|default| match default {
                            InterfaceGenericParamDefault::Typus(snapshot) => {
                                import_interface_type_inner(snapshot, types, interner, ctx)
                                    .map(SemanticGenericParamDefault::Type)
                            }
                            InterfaceGenericParamDefault::Magnitudo(value) => {
                                Ok(SemanticGenericParamDefault::Size(*value))
                            }
                            InterfaceGenericParamDefault::Via(member) => Ok(
                                SemanticGenericParamDefault::PolicyName(interner.intern(member)),
                            ),
                        })
                        .transpose()?,
                    domain: param.domain.as_ref().map(|members| PolicyDomain {
                        members: members
                            .iter()
                            .map(|member| interner.intern(member))
                            .collect(),
                        kind: if param.domain_named {
                            radix_types::PolicyDomainKind::Named
                        } else {
                            radix_types::PolicyDomainKind::Listed
                        },
                    }),
                })
            })
            .collect::<FileInterfaceResult<Vec<_>>>()?,
        params: callable
            .params
            .iter()
            .map(|param| {
                Ok(ParamType {
                    ty: import_interface_type_inner(&param.ty, types, interner, ctx)?,
                    mode: param.mode,
                    optional: param.optional,
                    sponte: param.sponte,
                })
            })
            .collect::<FileInterfaceResult<Vec<_>>>()?,
        ret,
        err,
        is_async: callable.is_async,
        is_generator: callable.is_generator,
        is_capturing: callable.is_capturing,
        is_pure: callable.is_pure,
        is_readonly: callable.is_readonly,
        is_static: callable.is_static,
    })
}

/// Snapshot a semantic callable with nominal names and resolver-known imported identities.
///
/// Generic and value parameter order, constraints, defaults, return/error types, and
/// async/generator flags are copied from `sig`. Tensor-policy requirements start empty, parameter
/// `axis` flags start false, and `eligibility` and `device` are `None`; a declaration-aware builder
/// must attach these separately. The signature, resolver, arenas, and symbols must come from one
/// analysis; inputs are not mutated. No exporting-module identity fallback is supplied for local
/// nominals.
///
/// # Errors
///
/// Returns `FileInterfaceError` if any signature type, constraint alternative, or type-valued
/// default cannot be snapshotted. `Implet` generic bounds are unsupported rather than exported as
/// unbounded.
///
/// # Panics
///
/// Panics if a visited type/index ID or symbol is outside the supplied arenas. IDs and names from a
/// different analysis are not checked for ownership; callers must supply coherent companion state.
pub fn snapshot_interface_callable_with_resolver(
    sig: &FuncSig,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
) -> FileInterfaceResult<InterfaceCallable> {
    snapshot_interface_callable_inner(sig, types, interner, Some(resolver), None)
}

/// Snapshot a semantic callable with a fallback home-module identity for nested nominals.
///
/// Generic and value parameter order, constraints, defaults, return/error types, and
/// async/generator flags are copied from `sig`. Tensor-policy requirements start empty, parameter
/// `axis` flags start false, and `eligibility` and `device` are `None`; a declaration-aware builder
/// must attach these separately. The signature, resolver, arenas, and symbols must come from one
/// analysis; inputs are not mutated. `module_identity` has the same fallback semantics as
/// `snapshot_interface_type_with_identity`; `None` leaves local nominals identity-less when the
/// resolver supplies no identity.
///
/// # Errors
///
/// Returns `FileInterfaceError` if any signature type, constraint alternative, or type-valued
/// default cannot be snapshotted. `Implet` generic bounds are unsupported rather than exported as
/// unbounded.
///
/// # Panics
///
/// Panics if a visited type/index ID or symbol is outside the supplied arenas. IDs and names from a
/// different analysis are not checked for ownership; callers must supply coherent companion state.
pub fn snapshot_interface_callable_with_identity(
    sig: &FuncSig,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceCallable> {
    snapshot_interface_callable_inner(sig, types, interner, Some(resolver), module_identity)
}

/// Snapshot a type declaration's generic parameter descriptors (names, kinds,
/// optional defaults, and optional scoped policy domains) into portable
/// [`InterfaceGenericParam`] entries.
///
/// # Errors
///
/// Returns `FileInterfaceError` if a type-valued default cannot be snapshotted.
pub fn snapshot_interface_generic_params_with_identity(
    descriptors: &[GenericParamDescriptor],
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<Vec<InterfaceGenericParam>> {
    descriptors
        .iter()
        .map(|param| {
            Ok(InterfaceGenericParam {
                name: interner.resolve(param.name).to_owned(),
                kind: match param.sort {
                    GenericParamSort::Type => GenericParamKind::Type,
                    GenericParamSort::Size => GenericParamKind::Size,
                    GenericParamSort::Policy => GenericParamKind::Policy,
                },
                default: param
                    .default
                    .as_ref()
                    .map(|default| {
                        snapshot_generic_param_default(
                            default,
                            types,
                            interner,
                            Some(resolver),
                            module_identity,
                        )
                    })
                    .transpose()?,
                domain: param.domain.as_ref().map(|domain| {
                    domain
                        .members
                        .iter()
                        .map(|member| interner.resolve(*member).to_owned())
                        .collect()
                }),
                domain_named: matches!(
                    param.domain,
                    Some(radix_types::PolicyDomain {
                        kind: radix_types::PolicyDomainKind::Named,
                        ..
                    })
                ),
            })
        })
        .collect()
}

fn snapshot_generic_param_default(
    default: &SemanticGenericParamDefault,
    types: &TypeTable,
    interner: &Interner,
    resolver: Option<&Resolver>,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceGenericParamDefault> {
    match default {
        SemanticGenericParamDefault::Type(ty) => {
            snapshot_interface_type_inner(*ty, types, interner, resolver, module_identity)
                .map(|snapshot| InterfaceGenericParamDefault::Typus(Box::new(snapshot)))
        }
        SemanticGenericParamDefault::Size(value) => {
            Ok(InterfaceGenericParamDefault::Magnitudo(*value))
        }
        SemanticGenericParamDefault::PolicyName(member) => Ok(InterfaceGenericParamDefault::Via(
            interner.resolve(*member).to_owned(),
        )),
        SemanticGenericParamDefault::Policy(
            radix_types::GenericPolicyArg::Policy(member)
            | radix_types::GenericPolicyArg::Param(member),
        ) => Ok(InterfaceGenericParamDefault::Via(
            interner.resolve(*member).to_owned(),
        )),
        // A policy default is a spelled member; a hole has no witness.
        SemanticGenericParamDefault::Policy(radix_types::GenericPolicyArg::Infer(_)) => {
            Err(FileInterfaceError::InferenceTypeUnsupported)
        }
    }
}

/// Copy only facts present in `FuncSig`, carrying nominal context through all signature types.
///
/// Do not infer declaration metadata from semantic passing modes or return types: producers with
/// HIR and side tables augment the resulting callable after this conversion.
pub(super) fn snapshot_interface_callable_inner(
    sig: &FuncSig,
    types: &TypeTable,
    interner: &Interner,
    resolver: Option<&Resolver>,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceCallable> {
    Ok(InterfaceCallable {
        mutates_receiver: None,
        type_params: sig
            .type_params
            .iter()
            .map(|param| {
                Ok(InterfaceCallableParam {
                    name: interner.resolve(param.name).to_owned(),
                    kind: match param.sort {
                        GenericParamSort::Type => GenericParamKind::Type,
                        GenericParamSort::Size => GenericParamKind::Size,
                        GenericParamSort::Policy => GenericParamKind::Policy,
                    },
                    constraint: snapshot_type_param_constraint(
                        &param.constraint,
                        types,
                        interner,
                        resolver,
                        module_identity,
                    )?,
                    default: param
                        .default
                        .as_ref()
                        .map(|default| {
                            snapshot_generic_param_default(
                                default,
                                types,
                                interner,
                                resolver,
                                module_identity,
                            )
                        })
                        .transpose()?,
                    domain: param.domain.as_ref().map(|domain| {
                        domain
                            .members
                            .iter()
                            .map(|member| interner.resolve(*member).to_owned())
                            .collect()
                    }),
                    domain_named: matches!(
                        param.domain,
                        Some(radix_types::PolicyDomain {
                            kind: radix_types::PolicyDomainKind::Named,
                            ..
                        })
                    ),
                })
            })
            .collect::<FileInterfaceResult<Vec<_>>>()?,
        tensor_edge_policy_requirements: Vec::new(),
        params: sig
            .params
            .iter()
            .map(|param| {
                Ok(InterfaceParam {
                    ty: snapshot_interface_type_inner(
                        param.ty,
                        types,
                        interner,
                        resolver,
                        module_identity,
                    )?,
                    mode: param.mode,
                    optional: param.optional,
                    sponte: param.sponte,
                    // Producers with source access overwrite this from the
                    // declaration's `axis` marker (`set_axis_params`); a
                    // `FuncSig` alone cannot carry the marker.
                    axis: false,
                    // Producers with HIR access overwrite this via
                    // `set_default_params` so `sponte` + default is preserved.
                    has_default: param.optional && !param.sponte,
                })
            })
            .collect::<FileInterfaceResult<Vec<_>>>()?,
        ret: Box::new(snapshot_interface_type_inner(
            sig.ret,
            types,
            interner,
            resolver,
            module_identity,
        )?),
        err: sig
            .err
            .map(|err| {
                snapshot_interface_type_inner(err, types, interner, resolver, module_identity)
                    .map(Box::new)
            })
            .transpose()?,
        is_async: sig.is_async,
        is_generator: sig.is_generator,
        is_capturing: sig.is_capturing,
        is_pure: sig.is_pure,
        is_readonly: sig.is_readonly,
        is_static: sig.is_static,
        // A semantic `FuncSig` carries neither a body proof nor an authored device role.
        // Export builders with analyzed bodies attach proofs separately from role/body channels;
        // inferring either here would turn a matching signature into an unjustified body claim.
        eligibility: None,
        device: None,
    })
}

/// Remap each allowed alternative without changing its order or interpreting an empty list as
/// `Any`.
fn import_type_param_constraint(
    constraint: &InterfaceTypeParamConstraint,
    types: &mut TypeTable,
    interner: &mut Interner,
    ctx: super::ImportContext<'_>,
) -> FileInterfaceResult<TypeParamConstraint> {
    match constraint {
        InterfaceTypeParamConstraint::Any => Ok(TypeParamConstraint::Any),
        InterfaceTypeParamConstraint::OneOf(options) => options
            .iter()
            .map(|option| import_interface_type_inner(option, types, interner, ctx))
            .collect::<FileInterfaceResult<Vec<_>>>()
            .map(TypeParamConstraint::OneOf),
        InterfaceTypeParamConstraint::Implements(bounds) => {
            let resolver = ctx
                .resolver
                .ok_or(FileInterfaceError::NominalTypeUnsupported {
                    kind: InterfaceNominalKind::Interface,
                })?;
            bounds
                .iter()
                .map(|bound| import_contract_ref_with_resolver(bound, types, interner, resolver))
                .collect::<FileInterfaceResult<Vec<_>>>()
                .map(TypeParamConstraint::Implements)
        }
        InterfaceTypeParamConstraint::Float => Ok(TypeParamConstraint::Float),
        InterfaceTypeParamConstraint::Signed => Ok(TypeParamConstraint::Signed),
        InterfaceTypeParamConstraint::Unsigned => Ok(TypeParamConstraint::Unsigned),
        InterfaceTypeParamConstraint::Bits => Ok(TypeParamConstraint::Bits),
        InterfaceTypeParamConstraint::Word => Ok(TypeParamConstraint::Word),
        InterfaceTypeParamConstraint::Page => Ok(TypeParamConstraint::Page),
        InterfaceTypeParamConstraint::Decimal => Ok(TypeParamConstraint::Decimal),
    }
}

/// Snapshot representable constraints without weakening unsupported contract bounds to `Any`.
fn snapshot_type_param_constraint(
    constraint: &TypeParamConstraint,
    types: &TypeTable,
    interner: &Interner,
    resolver: Option<&Resolver>,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceTypeParamConstraint> {
    match constraint {
        TypeParamConstraint::Any => Ok(InterfaceTypeParamConstraint::Any),
        TypeParamConstraint::OneOf(options) => options
            .iter()
            .map(|option| {
                snapshot_interface_type_inner(*option, types, interner, resolver, module_identity)
            })
            .collect::<FileInterfaceResult<Vec<_>>>()
            .map(InterfaceTypeParamConstraint::OneOf),
        TypeParamConstraint::Float => Ok(InterfaceTypeParamConstraint::Float),
        TypeParamConstraint::Signed => Ok(InterfaceTypeParamConstraint::Signed),
        TypeParamConstraint::Unsigned => Ok(InterfaceTypeParamConstraint::Unsigned),
        TypeParamConstraint::Bits => Ok(InterfaceTypeParamConstraint::Bits),
        TypeParamConstraint::Word => Ok(InterfaceTypeParamConstraint::Word),
        TypeParamConstraint::Page => Ok(InterfaceTypeParamConstraint::Page),
        TypeParamConstraint::Decimal => Ok(InterfaceTypeParamConstraint::Decimal),
        TypeParamConstraint::Implements(bounds) => {
            let resolver = resolver.ok_or(FileInterfaceError::NominalTypeUnsupported {
                kind: InterfaceNominalKind::Interface,
            })?;
            bounds
                .iter()
                .map(|bound| {
                    snapshot_contract_ref_with_identity(
                        bound,
                        types,
                        interner,
                        resolver,
                        module_identity,
                    )
                })
                .collect::<FileInterfaceResult<Vec<_>>>()
                .map(InterfaceTypeParamConstraint::Implements)
        }
    }
}

/// Snapshot one type-parameter constraint for the E1754 offender probe, which must refuse on
/// exactly the constraints a callable snapshot refuses on: an `implet` bound, or a OneOf option
/// that fails the type snapshot.
pub fn snapshot_interface_type_param_constraint_with_identity(
    constraint: &TypeParamConstraint,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceTypeParamConstraint> {
    snapshot_type_param_constraint(constraint, types, interner, Some(resolver), module_identity)
}
