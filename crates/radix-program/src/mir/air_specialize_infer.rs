//! Infer concrete generic witnesses for cloned or nested cross-package AIR calls.
//!
//! When a generic AIR function `loss<M, K, N>` calls an imported generic AIR
//! function `nn.linear<M, K, N>`, semantic `air_specialize` clones `loss` into
//! concrete instances (`loss__4_4_4`, `loss__8_8_8`) whose bodies retain the
//! template call's `Span` while receiving concrete substituted parameter, argument,
//! and return types. Because `TypeTable::resolved_generic_calls` is keyed only by
//! `Span`, those concrete clones still look up the template's symbolic `[M, K, N]`
//! bindings. This helper distinguishes concrete bindings from symbolic ones and
//! unifies concrete call-site argument/result types against the imported target's
//! declared parameters to recover concrete `ResolvedGenericCall` witnesses.

use radix_module::hir::{DefId, HirFunction, HirTypeParam};
use radix_module::lexer::{Interner, Span};
use radix_module::semantic::{
    GenericBindingSource, GenericWitness, IndexExpr, IndexId, ResolvedGenericBinding,
    ResolvedGenericCall, Type, TypeId, TypeTable,
};
use radix_module::syntax::GenericParamKind;
use radix_types::{
    AppliedArg, ExplicitSize, GenericPolicyArg, parse_explicit_policy, parse_explicit_size,
};
use std::collections::HashMap;

/// Return `true` only when every witness in `bindings` is free of type/size/policy parameters and
/// solver inference holes.
pub(super) fn bindings_are_concrete(
    bindings: &[ResolvedGenericBinding],
    types: &TypeTable,
) -> bool {
    bindings.iter().all(|binding| match binding.witness {
        GenericWitness::Type(ty) => !type_contains_symbolic(ty, types),
        GenericWitness::Size(index) => !index_contains_symbolic(index, types),
        GenericWitness::Policy(policy) => matches!(policy, GenericPolicyArg::Policy(_)),
    })
}

/// Attempt to infer concrete `ResolvedGenericCall` bindings for one cross-unit generic AIR call
/// from explicit generic arguments and substituted caller argument/return types.
#[allow(clippy::too_many_arguments)]
pub(super) fn infer_concrete_call(
    target_def: DefId,
    target_params: &[HirTypeParam],
    target_fn: &HirFunction,
    target_types: &TypeTable,
    target_interner: &Interner,
    explicit_args: &[TypeId],
    arg_types: &[Option<TypeId>],
    ret_type: Option<TypeId>,
    caller_types: &mut TypeTable,
    caller_interner: &Interner,
    call_span: Span,
) -> Option<ResolvedGenericCall> {
    let mut formal_index = HashMap::new();
    for (index, param) in target_params.iter().enumerate() {
        formal_index.insert(
            target_interner.resolve(param.name).to_owned(),
            (index, param.kind),
        );
    }

    let mut bound: Vec<Option<(GenericBindingSource, GenericWitness)>> =
        vec![None; target_params.len()];

    if !explicit_args.is_empty() && explicit_args.len() <= target_params.len() {
        let mut size_args = Vec::new();
        let mut policy_args = Vec::new();
        let mut type_args = Vec::new();
        for &ty in explicit_args {
            if let Type::Param(sym) = caller_types.get(ty) {
                let raw = caller_interner.resolve(*sym);
                if parse_explicit_size(raw).is_some() {
                    size_args.push(ty);
                    continue;
                }
                if parse_explicit_policy(raw).is_some() {
                    policy_args.push(ty);
                    continue;
                }
            }
            type_args.push(ty);
        }
        let mut size_iter = size_args.into_iter();
        let mut policy_iter = policy_args.into_iter();
        let mut type_iter = type_args.into_iter();
        for (idx, param) in target_params.iter().enumerate() {
            match param.kind {
                GenericParamKind::Size => {
                    if let Some(ty) = size_iter.next()
                        && let Type::Param(sym) = caller_types.get(ty)
                        && let Some(parsed) = parse_explicit_size(caller_interner.resolve(*sym))
                    {
                        match parsed {
                            ExplicitSize::Natural(value) => {
                                let resolved_index = find_literal_index(caller_types, value)
                                    .unwrap_or_else(|| {
                                        caller_types.intern_index(IndexExpr::Literal(value))
                                    });
                                bound[idx] = Some((
                                    GenericBindingSource::Explicit,
                                    GenericWitness::Size(resolved_index),
                                ));
                            }
                            ExplicitSize::Shape(dims) => {
                                let elem_indices: Vec<_> = dims
                                    .into_iter()
                                    .map(|value| {
                                        find_literal_index(caller_types, value).unwrap_or_else(
                                            || caller_types.intern_index(IndexExpr::Literal(value)),
                                        )
                                    })
                                    .collect();
                                let resolved_index =
                                    caller_types.intern_index(IndexExpr::Tuple(elem_indices));
                                bound[idx] = Some((
                                    GenericBindingSource::Explicit,
                                    GenericWitness::Size(resolved_index),
                                ));
                            }
                            ExplicitSize::Name(_) => {}
                        }
                    }
                }
                GenericParamKind::Type => {
                    if let Some(ty) = type_iter.next()
                        && !type_contains_symbolic(ty, caller_types)
                    {
                        bound[idx] =
                            Some((GenericBindingSource::Explicit, GenericWitness::Type(ty)));
                    }
                }
                GenericParamKind::Policy => {
                    if let Some(ty) = policy_iter.next()
                        && let Type::Param(sym) = caller_types.get(ty)
                        && let Some(name) = parse_explicit_policy(caller_interner.resolve(*sym))
                        && let Some(policy_sym) = caller_interner.lookup(name)
                    {
                        bound[idx] = Some((
                            GenericBindingSource::Explicit,
                            GenericWitness::Policy(GenericPolicyArg::Policy(policy_sym)),
                        ));
                    }
                }
            }
        }
    }

    let mut unifier = CallTypeUnifier {
        target_types,
        target_interner,
        caller_types,
        formal_index: &formal_index,
        bound: &mut bound,
    };
    for (formal, actual) in target_fn.params.iter().zip(arg_types.iter()) {
        if let Some(actual_ty) = *actual {
            unifier.unify_type(formal.ty, actual_ty);
        }
    }
    if let (Some(formal_ret), Some(actual_ret)) = (target_fn.ret_ty, ret_type) {
        unifier.unify_type(formal_ret, actual_ret);
    }

    let mut bindings = Vec::with_capacity(target_params.len());
    for (param, entry) in target_params.iter().zip(bound) {
        let (source, witness) = entry?;
        bindings.push(ResolvedGenericBinding {
            name: caller_interner.lookup(target_interner.resolve(param.name))?,
            source,
            witness,
        });
    }
    if !bindings_are_concrete(&bindings, caller_types) {
        return None;
    }
    Some(ResolvedGenericCall {
        call_span,
        callee: Some(target_def),
        bindings,
    })
}

fn find_literal_index(types: &TypeTable, value: u64) -> Option<IndexId> {
    (0..types.index_count())
        .filter_map(|raw| u32::try_from(raw).ok().map(IndexId))
        .find(|id| types.get_index(*id) == &IndexExpr::Literal(value))
}

struct CallTypeUnifier<'a> {
    target_types: &'a TypeTable,
    target_interner: &'a Interner,
    caller_types: &'a TypeTable,
    formal_index: &'a HashMap<String, (usize, GenericParamKind)>,
    bound: &'a mut [Option<(GenericBindingSource, GenericWitness)>],
}

impl CallTypeUnifier<'_> {
    fn unify_type(&mut self, formal: TypeId, actual: TypeId) {
        let (_, formal) = self.target_types.peel_access_marker(formal);
        let (_, actual) = self.caller_types.peel_access_marker(actual);
        match (self.target_types.get(formal), self.caller_types.get(actual)) {
            (Type::Param(sym), _) => {
                let name = self.target_interner.resolve(*sym);
                if let Some(&(idx, GenericParamKind::Type)) = self.formal_index.get(name)
                    && !type_contains_symbolic(actual, self.caller_types)
                {
                    self.bound[idx].get_or_insert((
                        GenericBindingSource::Inferred,
                        GenericWitness::Type(actual),
                    ));
                }
            }
            (Type::Tensor(fe, fs), Type::Tensor(ae, as_))
            | (Type::Vector(fe, fs), Type::Vector(ae, as_))
            | (Type::Matrix(fe, fs), Type::Matrix(ae, as_))
            | (Type::Sparse(fe, fs), Type::Sparse(ae, as_))
            | (Type::Range(fe, fs), Type::Range(ae, as_)) => {
                self.unify_type(*fe, *ae);
                self.unify_index(*fs, *as_);
            }
            (Type::Array(fe), Type::Array(ae))
            | (Type::Queue(fe), Type::Queue(ae))
            | (Type::Stack(fe), Type::Stack(ae))
            | (Type::Set(fe), Type::Set(ae))
            | (Type::Option(fe), Type::Option(ae))
            | (Type::Promise(fe), Type::Promise(ae))
            | (Type::Cursor(fe), Type::Cursor(ae))
            | (Type::Atomic(fe), Type::Atomic(ae)) => self.unify_type(*fe, *ae),
            (
                Type::BoundedArray {
                    element: fe,
                    capacity: fc,
                },
                Type::BoundedArray {
                    element: ae,
                    capacity: ac,
                },
            )
            | (
                Type::BoundedQueue {
                    element: fe,
                    capacity: fc,
                },
                Type::BoundedQueue {
                    element: ae,
                    capacity: ac,
                },
            )
            | (
                Type::BoundedStack {
                    element: fe,
                    capacity: fc,
                },
                Type::BoundedStack {
                    element: ae,
                    capacity: ac,
                },
            ) => {
                self.unify_type(*fe, *ae);
                self.unify_index(*fc, *ac);
            }
            (Type::BoundedString { capacity: fc }, Type::BoundedString { capacity: ac })
            | (Type::BoundedAscii { capacity: fc }, Type::BoundedAscii { capacity: ac })
            | (Type::BoundedBytes { capacity: fc }, Type::BoundedBytes { capacity: ac })
            | (Type::Words { count: fc }, Type::Words { count: ac })
            | (Type::Pages { count: fc }, Type::Pages { count: ac }) => {
                self.unify_index(*fc, *ac);
            }
            (Type::Tuple(fs), Type::Tuple(as_)) if fs.len() == as_.len() => {
                for (ft, at) in fs.iter().zip(as_.iter()) {
                    self.unify_type(*ft, *at);
                }
            }
            (Type::Applied(fb, fa), Type::Applied(ab, aa)) if fa.len() == aa.len() => {
                self.unify_type(*fb, *ab);
                for (f_arg, a_arg) in fa.iter().zip(aa.iter()) {
                    match (f_arg, a_arg) {
                        (AppliedArg::Type(ft), AppliedArg::Type(at)) => {
                            self.unify_type(*ft, *at);
                        }
                        (AppliedArg::Size(fs), AppliedArg::Size(as_)) => {
                            self.unify_index(*fs, *as_);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    fn unify_index(&mut self, formal: IndexId, actual: IndexId) {
        match (
            self.target_types.get_index(formal),
            self.caller_types.get_index(actual),
        ) {
            (IndexExpr::Param(sym), _) => {
                let name = self.target_interner.resolve(*sym);
                if let Some(&(idx, GenericParamKind::Size)) = self.formal_index.get(name)
                    && !index_contains_symbolic(actual, self.caller_types)
                {
                    self.bound[idx].get_or_insert((
                        GenericBindingSource::Inferred,
                        GenericWitness::Size(actual),
                    ));
                }
            }
            (IndexExpr::Tuple(fs), IndexExpr::Tuple(as_)) if fs.len() == as_.len() => {
                for (fi, ai) in fs.iter().zip(as_.iter()) {
                    self.unify_index(*fi, *ai);
                }
            }
            _ => {}
        }
    }
}

fn type_contains_symbolic(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::Param(_) | Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. } => true,
        Type::Array(inner)
        | Type::Queue(inner)
        | Type::Stack(inner)
        | Type::Set(inner)
        | Type::Promise(inner)
        | Type::Cursor(inner)
        | Type::Atomic(inner)
        | Type::Option(inner)
        | Type::Ref(_, inner)
        | Type::Alias(_, inner) => type_contains_symbolic(*inner, types),
        Type::BoundedArray { element, capacity }
        | Type::BoundedQueue { element, capacity }
        | Type::BoundedStack { element, capacity } => {
            type_contains_symbolic(*element, types) || index_contains_symbolic(*capacity, types)
        }
        Type::BoundedString { capacity }
        | Type::BoundedAscii { capacity }
        | Type::BoundedBytes { capacity }
        | Type::Words { count: capacity }
        | Type::Pages { count: capacity } => index_contains_symbolic(*capacity, types),
        Type::WitnessRangedInt { lo, hi, .. } => {
            index_contains_symbolic(*lo, types) || index_contains_symbolic(*hi, types)
        }
        Type::RangedArray { element, .. } => type_contains_symbolic(*element, types),
        Type::Map(k, v)
        | Type::Ledger(k, v)
        | Type::PromiseFailable(k, v)
        | Type::AsyncCursor(k, v) => {
            type_contains_symbolic(*k, types) || type_contains_symbolic(*v, types)
        }
        Type::Tensor(elem, shape)
        | Type::Vector(elem, shape)
        | Type::Matrix(elem, shape)
        | Type::Sparse(elem, shape)
        | Type::Range(elem, shape) => {
            type_contains_symbolic(*elem, types) || index_contains_symbolic(*shape, types)
        }
        Type::Tuple(items) | Type::Union(items) | Type::Intersection(items) => items
            .iter()
            .any(|item| type_contains_symbolic(*item, types)),
        Type::Record(fields) => fields.values().any(|ty| type_contains_symbolic(*ty, types)),
        Type::Applied(base, args) => {
            type_contains_symbolic(*base, types)
                || args.iter().any(|arg| match arg {
                    AppliedArg::Type(t) => type_contains_symbolic(*t, types),
                    AppliedArg::Size(i) => index_contains_symbolic(*i, types),
                    AppliedArg::Policy(policy) => {
                        matches!(
                            policy,
                            GenericPolicyArg::Param(_) | GenericPolicyArg::Infer(_)
                        )
                    }
                })
        }
        Type::Func(sig) => {
            sig.params
                .iter()
                .any(|p| type_contains_symbolic(p.ty, types))
                || type_contains_symbolic(sig.ret, types)
                || sig.err.is_some_and(|e| type_contains_symbolic(e, types))
        }
        Type::Primitive(_)
        | Type::TensorEdgePolicy(_)
        | Type::SizedNumeric(_, _)
        | Type::Bits(_)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::SizedInstant(_)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Error => false,
    }
}

fn index_contains_symbolic(index: IndexId, types: &TypeTable) -> bool {
    match types.get_index(index) {
        IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => true,
        IndexExpr::Affine { base, .. } => index_contains_symbolic(*base, types),
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            index_contains_symbolic(*lhs, types) || index_contains_symbolic(*rhs, types)
        }
        IndexExpr::Divide { numerator, .. } => index_contains_symbolic(*numerator, types),
        IndexExpr::Tuple(items) => items
            .iter()
            .any(|item| index_contains_symbolic(*item, types)),
        IndexExpr::Literal(_) | IndexExpr::LengthRange { .. } => false,
    }
}
