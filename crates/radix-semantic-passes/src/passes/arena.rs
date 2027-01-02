//! Phase 1 soundness verifier for `arena` functions and `genus` methods.
//!
//! Enforces the boundary and body contract for every [`HirFunction`] with
//! `is_arena == true`:
//! - Rejects `arena` combined with `static`, `async`, `generator`, `external`
//!   (bodyless), or generic type parameters (including enclosing generic `genus`).
//! - Rejects `mut` non-scalar parameters (while allowing `mut` parameters that
//!   satisfy [`is_arena_boundary_scalar`]) and mutating `genus` receivers.
//! - Rejects parameters or `genus` receivers whose transitive type graph carries
//!   a non-`pure` `capture` closure, an `interface`, dynamic `any`/`valor`/`json`,
//!   or a `sermo` handle.
//! - Requires both normal return (`→ R`) and error channel (`⇥ E`) types to
//!   satisfy arena promotability (recursively across nominal structs and enums).
//! - Rejects `thread` (`filum`) execution and `do device` (`fac machina`) blocks
//!   inside `arena` bodies, while permitting ordinary callees, local `mut`
//!   aggregates, and locally created non-escaping `capture` closures.

use std::collections::HashSet;

use handroll::{FxHashMap, FxHashSet};
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_block, walk_expr};
use radix_hir::{
    DefId, HirArgMarker, HirBlock, HirBreakableKind, HirExpression, HirExpressionKind, HirFunction,
    HirItemKind, HirModule, HirNonNullKind, HirOptionalChainKind, HirParamMode, HirReceiver,
    HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{AppliedArg, SemanticMutability};

use super::method_receiver_mutation;
use crate::builtins::frame_types::{meus_def_id, sermo_def_id, tuus_def_id};
use crate::{Primitive, Resolver, SemanticError, SemanticErrorKind, Type, TypeId, TypeTable};

/// Returns `true` if `ty` is a physical-`Rep`-aligned scalar that may cross an
/// `arena` boundary by value (including as a `mut` parameter).
///
/// Strictly accepts: `void`, `never`, `bool`, fixed integers (`int`/`signed`/
/// `unsigned`/`size`) of width at most 64 bits, binary floats (`f16`..`f64` and
/// parameterized `float[S, E, M]`), and raw `bits` of width at most 64 bits.
/// Wide integers (`> 64` bits), `inf`, `decimal`, `bits > 64`, `instant`,
/// `complex`, `enum`, and all aggregate/handle types return `false`.
#[must_use]
pub fn is_arena_boundary_scalar(types: &TypeTable, ty: TypeId) -> bool {
    let mut visiting = FxHashSet::default();
    is_arena_boundary_scalar_inner(types, ty, &mut visiting)
}

fn is_arena_boundary_scalar_inner(
    types: &TypeTable,
    ty: TypeId,
    visiting: &mut FxHashSet<TypeId>,
) -> bool {
    if !visiting.insert(ty) {
        return false;
    }
    match types.get(ty) {
        Type::Alias(_, inner) | Type::Ref(_, inner) => {
            is_arena_boundary_scalar_inner(types, *inner, visiting)
        }
        Type::Primitive(prim) => match prim {
            Primitive::Void
            | Primitive::Never
            | Primitive::Bool
            | Primitive::Int
            | Primitive::Signed
            | Primitive::Unsigned
            | Primitive::Float => true,
            Primitive::Ascii
            | Primitive::String
            | Primitive::None
            | Primitive::Unknown
            | Primitive::Bytes
            | Primitive::Regex
            | Primitive::Match
            | Primitive::Json
            | Primitive::Value
            | Primitive::Instant
            | Primitive::Decimal => false,
        },
        Type::SizedNumeric(prim, width) => match prim {
            Primitive::Int | Primitive::Signed | Primitive::Unsigned => {
                width.is_fixed_int() && !width.is_wide_int()
            }
            Primitive::Float => width.is_float(),
            Primitive::Ascii
            | Primitive::String
            | Primitive::Bool
            | Primitive::None
            | Primitive::Void
            | Primitive::Never
            | Primitive::Unknown
            | Primitive::Bytes
            | Primitive::Regex
            | Primitive::Match
            | Primitive::Json
            | Primitive::Value
            | Primitive::Instant
            | Primitive::Decimal => false,
        },
        Type::Bits(width) => !width.is_wide(),
        Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => width.is_fixed_int() && !width.is_wide_int(),
        Type::PolicyFloat(_, width) | Type::RangedFloat { width, .. } => width.is_float(),
        Type::TensorEdgePolicy(_)
        | Type::Array(_)
        | Type::BoundedArray { .. }
        | Type::RangedArray { .. }
        | Type::Queue(_)
        | Type::BoundedQueue { .. }
        | Type::Stack(_)
        | Type::BoundedStack { .. }
        | Type::Heap { .. }
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedBytes { .. }
        | Type::Map(_, _)
        | Type::Ledger(_, _)
        | Type::Record(_)
        | Type::Set(_)
        | Type::Promise(_)
        | Type::PromiseFailable(_, _)
        | Type::Cursor(_)
        | Type::AsyncCursor(_, _)
        | Type::Tensor(_, _)
        | Type::Vector(_, _)
        | Type::Matrix(_, _)
        | Type::Sparse(_, _)
        | Type::Atomic(_)
        | Type::Range(_, _)
        | Type::Pages { .. }
        | Type::SizedInstant(_)
        | Type::Option(_)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Func(_)
        | Type::Param(_)
        | Type::Applied(_, _)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Union(_)
        | Type::Intersection(_)
        | Type::Tuple(_)
        | Type::Error
        | Type::SymbolicFloat { .. }
        | Type::Complex(_)
        | Type::SymbolicSigned { .. }
        | Type::SymbolicUnsigned { .. }
        | Type::SymbolicBits { .. }
        | Type::SymbolicDecimal { .. }
        | Type::Space(_)
        | Type::Point(_)
        | Type::Field { .. }
        | Type::Rational => false,
    }
}

/// Returns `true` if `ty` can be safely promoted out of a child arena on return
/// or through the `⇥ E` error channel.
///
/// This standalone structural query uses `visiting` for cycle protection
/// without retaining newly visited types on return, so failed or
/// cycle-dependent types never pollute subsequent queries that reuse the same
/// `HashSet`.
/// Because `Type::Struct` and `Type::Enum` store only a [`DefId`] in
/// [`TypeTable`], callers without a declaration graph cannot inspect their
/// fields or variants, so nominal structs and enums conservatively return
/// `false` here. The verifier pass [`check`] uses the module's HIR and
/// [`Resolver`] to walk nominal definitions recursively with cycle detection.
#[must_use]
pub fn is_arena_promotable(types: &TypeTable, ty: TypeId, visiting: &mut HashSet<TypeId>) -> bool {
    if visiting.contains(&ty) {
        return true;
    }
    let mut state = PromotabilityState::new(types, None, visiting);
    let result = state.classify(ScopedType { ty, env: 0 });
    matches!(result, Promotability::Promotable)
}

enum Promotability {
    Promotable,
    ContainsError,
    Forbidden(&'static str),
}

struct ArenaTypeContext {
    sermo_def: Option<DefId>,
    meus_def: Option<DefId>,
    tuus_def: Option<DefId>,
    struct_fields: FxHashMap<DefId, Vec<TypeId>>,
    struct_type_params: FxHashMap<DefId, Vec<Symbol>>,
    enum_payloads: FxHashMap<DefId, Vec<TypeId>>,
    enum_type_params: FxHashMap<DefId, Vec<Symbol>>,
    unresolved_enums: FxHashSet<DefId>,
}

impl ArenaTypeContext {
    fn from_module(hir: &HirModule, resolver: &Resolver) -> Self {
        let mut struct_fields: FxHashMap<DefId, Vec<TypeId>> = FxHashMap::default();
        let mut struct_type_params: FxHashMap<DefId, Vec<Symbol>> = FxHashMap::default();
        let mut enum_payloads: FxHashMap<DefId, Vec<TypeId>> = FxHashMap::default();
        let mut enum_type_params: FxHashMap<DefId, Vec<Symbol>> = FxHashMap::default();
        let mut unresolved_enums = FxHashSet::default();

        for (def_id, fields, _, type_params) in resolver.imported_file_structs() {
            struct_fields.insert(def_id, fields.into_iter().map(|field| field.ty).collect());
            if !type_params.is_empty() {
                struct_type_params.insert(def_id, type_params);
            }
        }
        for (def_id, _, variants) in resolver.imported_file_enums() {
            let mut payloads: Vec<TypeId> = resolver
                .commune_fields(def_id)
                .iter()
                .map(|field| field.ty)
                .collect();
            for variant in variants {
                if variant.payload_unresolved {
                    unresolved_enums.insert(def_id);
                }
                payloads.extend(variant.fields.into_iter().map(|field| field.ty));
            }
            enum_payloads.insert(def_id, payloads);
            if let Some(params) = resolver.imported_enum_type_params(def_id) {
                enum_type_params.insert(def_id, params.to_vec());
            }
        }

        for item in &hir.items {
            match &item.kind {
                HirItemKind::Struct(struct_item) => {
                    struct_fields.insert(
                        item.def_id,
                        struct_item
                            .fields
                            .iter()
                            .filter(|field| !field.is_static())
                            .map(|field| field.ty)
                            .collect(),
                    );
                    struct_type_params.insert(
                        item.def_id,
                        struct_item
                            .type_params
                            .iter()
                            .map(|param| param.name)
                            .collect(),
                    );
                }
                HirItemKind::Enum(enum_item) => {
                    let mut payloads: Vec<TypeId> = enum_item
                        .commune_fields
                        .iter()
                        .map(|field| field.ty)
                        .collect();
                    for variant in &enum_item.variants {
                        payloads.extend(variant.fields.iter().map(|field| field.ty));
                    }
                    enum_payloads.insert(item.def_id, payloads);
                    enum_type_params.insert(
                        item.def_id,
                        enum_item
                            .type_params
                            .iter()
                            .map(|param| param.name)
                            .collect(),
                    );
                }
                HirItemKind::Function(_)
                | HirItemKind::Interface(_)
                | HirItemKind::TypeAlias(_)
                | HirItemKind::Schema(_)
                | HirItemKind::Space(_)
                | HirItemKind::Constant(_)
                | HirItemKind::Import(_) => {}
            }
        }

        Self {
            sermo_def: sermo_def_id(resolver),
            meus_def: meus_def_id(resolver),
            tuus_def: tuus_def_id(resolver),
            struct_fields,
            struct_type_params,
            enum_payloads,
            enum_type_params,
            unresolved_enums,
        }
    }

    fn is_conversation_def(&self, def_id: DefId) -> bool {
        Some(def_id) == self.sermo_def
            || Some(def_id) == self.meus_def
            || Some(def_id) == self.tuus_def
    }

    fn check_promotable(&self, types: &TypeTable, ty: TypeId) -> Promotability {
        let empty = HashSet::new();
        let mut state = PromotabilityState::new(types, Some(self), &empty);
        state.classify(ScopedType { ty, env: 0 })
    }

    fn find_forbidden_input(&self, types: &TypeTable, ty: TypeId) -> Option<&'static str> {
        let mut visiting = FxHashSet::default();
        find_forbidden_input_inner(types, ty, self, &mut visiting)
    }
}

fn is_error_type(types: &TypeTable, mut ty: TypeId) -> bool {
    let mut visiting = FxHashSet::default();
    loop {
        if !visiting.insert(ty) {
            return false;
        }
        match types.get(ty) {
            Type::Error => return true,
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            _ => return false,
        }
    }
}

fn is_mutable_arena_param(types: &TypeTable, mode: HirParamMode, ty: TypeId) -> bool {
    matches!(mode, HirParamMode::Mut | HirParamMode::From) || types.is_mut_or_own_view(ty)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum NominalKind {
    Struct,
    Enum,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ScopedType {
    ty: TypeId,
    env: usize,
}

struct EnvInterner {
    envs: Vec<Vec<(Symbol, ScopedType)>>,
    index: FxHashMap<Vec<(Symbol, ScopedType)>, usize>,
}

impl EnvInterner {
    fn new() -> Self {
        let mut envs = Vec::with_capacity(4);
        envs.push(Vec::new());
        let mut index = FxHashMap::default();
        index.insert(Vec::new(), 0);
        Self { envs, index }
    }

    fn intern(&mut self, mut bindings: Vec<(Symbol, ScopedType)>) -> usize {
        bindings.sort_unstable_by_key(|(sym, _)| sym.0);
        if let Some(&id) = self.index.get(&bindings) {
            return id;
        }
        let id = self.envs.len();
        self.index.insert(bindings.clone(), id);
        self.envs.push(bindings);
        id
    }

    fn lookup(&self, env: usize, param: Symbol) -> Option<ScopedType> {
        let bindings = self.envs.get(env)?;
        bindings
            .binary_search_by_key(&param.0, |(sym, _)| sym.0)
            .ok()
            .map(|idx| bindings[idx].1)
    }

    fn has_non_ground_binding(&self, env: usize) -> bool {
        self.envs
            .get(env)
            .is_some_and(|bindings| bindings.iter().any(|(_, bound)| bound.env != 0))
    }
}

fn resolve_scoped(types: &TypeTable, envs: &EnvInterner, mut scoped: ScopedType) -> ScopedType {
    let mut seen = FxHashSet::default();
    while seen.insert(scoped) {
        match types.get(scoped.ty) {
            Type::Param(sym) => {
                if let Some(bound) = envs.lookup(scoped.env, *sym) {
                    scoped = bound;
                } else {
                    break;
                }
            }
            Type::Alias(_, inner) => {
                scoped.ty = *inner;
            }
            _ => break,
        }
    }
    scoped
}

fn bind_type_params(
    types: &TypeTable,
    envs: &mut EnvInterner,
    params: &[Symbol],
    args: &[AppliedArg],
    caller_env: usize,
) -> usize {
    let bindings: Vec<(Symbol, ScopedType)> = params
        .iter()
        .zip(args.iter())
        .filter_map(|(&param, arg)| match arg {
            AppliedArg::Type(arg_ty) => {
                let resolved = resolve_scoped(
                    types,
                    envs,
                    ScopedType {
                        ty: *arg_ty,
                        env: caller_env,
                    },
                );
                Some((param, resolved))
            }
            AppliedArg::Size(_) | AppliedArg::Policy(_) => None,
        })
        .collect();
    envs.intern(bindings)
}

fn is_borrowed_view_payload(types: &TypeTable, envs: &EnvInterner, mut scoped: ScopedType) -> bool {
    let mut visiting = FxHashSet::default();
    while visiting.insert(scoped) {
        scoped = resolve_scoped(types, envs, scoped);
        match types.get(scoped.ty) {
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. } => {
                let resolved_elem = resolve_scoped(
                    types,
                    envs,
                    ScopedType {
                        ty: *element,
                        env: scoped.env,
                    },
                );
                return matches!(
                    types.get(resolved_elem.ty),
                    Type::Bits(radix_types::BitsWidth::B8)
                );
            }
            Type::Primitive(Primitive::Bytes | Primitive::String | Primitive::Ascii)
            | Type::BoundedBytes { .. }
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. } => return true,
            _ => return false,
        }
    }
    false
}

fn combine_promotability(results: impl IntoIterator<Item = Promotability>) -> Promotability {
    let mut saw_error = false;
    for result in results {
        match result {
            Promotability::Promotable => {}
            Promotability::ContainsError => saw_error = true,
            forbidden @ Promotability::Forbidden(_) => return forbidden,
        }
    }
    if saw_error {
        Promotability::ContainsError
    } else {
        Promotability::Promotable
    }
}

struct PromotabilityState<'a> {
    types: &'a TypeTable,
    ctx: Option<&'a ArenaTypeContext>,
    envs: EnvInterner,
    visiting: FxHashSet<ScopedType>,
    active_nominals: FxHashSet<(NominalKind, DefId, usize)>,
    active_nonregular: FxHashSet<(NominalKind, DefId, TypeId)>,
}

impl<'a> PromotabilityState<'a> {
    fn new(
        types: &'a TypeTable,
        ctx: Option<&'a ArenaTypeContext>,
        initial_visiting: &HashSet<TypeId>,
    ) -> Self {
        Self {
            types,
            ctx,
            envs: EnvInterner::new(),
            visiting: initial_visiting
                .iter()
                .copied()
                .map(|ty| ScopedType { ty, env: 0 })
                .collect(),
            active_nominals: FxHashSet::default(),
            active_nonregular: FxHashSet::default(),
        }
    }

    fn classify_nominal(&mut self, kind: NominalKind, def_id: DefId, env: usize) -> Promotability {
        let Some(ctx) = self.ctx else {
            return Promotability::Forbidden(match kind {
                NominalKind::Struct => "nominal struct",
                NominalKind::Enum => "nominal enum",
            });
        };
        let member_tys = match kind {
            NominalKind::Struct => {
                if ctx.is_conversation_def(def_id) {
                    return Promotability::Forbidden("conversation handle");
                }
                let Some(fields) = ctx.struct_fields.get(&def_id) else {
                    return Promotability::Forbidden("opaque struct");
                };
                fields.clone()
            }
            NominalKind::Enum => {
                if ctx.unresolved_enums.contains(&def_id) {
                    return Promotability::Forbidden("unresolved enum payload");
                }
                let Some(payloads) = ctx.enum_payloads.get(&def_id) else {
                    return Promotability::Forbidden("opaque enum");
                };
                payloads.clone()
            }
        };
        let key = (kind, def_id, env);
        if !self.active_nominals.insert(key) {
            return Promotability::Promotable;
        }
        let result = combine_promotability(
            member_tys
                .into_iter()
                .map(|ty| self.classify(ScopedType { ty, env })),
        );
        self.active_nominals.remove(&key);
        result
    }

    fn classify_applied(
        &mut self,
        applied_ty: TypeId,
        base: TypeId,
        args: &[AppliedArg],
        env: usize,
    ) -> Promotability {
        let resolved_base = resolve_scoped(self.types, &self.envs, ScopedType { ty: base, env });
        let mut results = Vec::with_capacity(args.len() + 1);
        for arg in args {
            if let AppliedArg::Type(arg_ty) = arg {
                results.push(self.classify(ScopedType { ty: *arg_ty, env }));
            }
        }
        let target = match self.types.get(resolved_base.ty) {
            Type::Struct(def_id) => Some((NominalKind::Struct, *def_id)),
            Type::Enum(def_id) => Some((NominalKind::Enum, *def_id)),
            _ => None,
        };
        if let Some((kind, def_id)) = target {
            let params = self
                .ctx
                .and_then(|ctx| match kind {
                    NominalKind::Struct => ctx.struct_type_params.get(&def_id),
                    NominalKind::Enum => ctx.enum_type_params.get(&def_id),
                })
                .map_or(&[][..], Vec::as_slice);
            let child_env = bind_type_params(self.types, &mut self.envs, params, args, env);
            if self.envs.has_non_ground_binding(child_env) {
                let nonregular_key = (kind, def_id, applied_ty);
                if !self.active_nonregular.insert(nonregular_key) {
                    results.push(Promotability::Promotable);
                } else {
                    results.push(self.classify_nominal(kind, def_id, child_env));
                    self.active_nonregular.remove(&nonregular_key);
                }
            } else {
                results.push(self.classify_nominal(kind, def_id, child_env));
            }
        } else {
            results.push(self.classify(resolved_base));
        }
        combine_promotability(results)
    }

    fn classify(&mut self, scoped: ScopedType) -> Promotability {
        if !self.visiting.insert(scoped) {
            return Promotability::Promotable;
        }
        let env = scoped.env;
        let result = match self.types.get(scoped.ty) {
            Type::Primitive(prim) => match prim {
                Primitive::Void
                | Primitive::Never
                | Primitive::Bool
                | Primitive::None
                | Primitive::Int
                | Primitive::Signed
                | Primitive::Unsigned
                | Primitive::Float
                | Primitive::String
                | Primitive::Ascii
                | Primitive::Bytes
                | Primitive::Instant
                | Primitive::Decimal => Promotability::Promotable,
                Primitive::Unknown => Promotability::Forbidden("unknown"),
                Primitive::Value => Promotability::Forbidden("value"),
                Primitive::Json => Promotability::Forbidden("json"),
                Primitive::Regex => Promotability::Forbidden("regex"),
                Primitive::Match => Promotability::Forbidden("match"),
            },
            Type::TensorEdgePolicy(_) => Promotability::Forbidden("policy marker"),
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. }
            | Type::Queue(elem)
            | Type::BoundedQueue { element: elem, .. }
            | Type::Stack(elem)
            | Type::BoundedStack { element: elem, .. }
            | Type::Heap { element: elem, .. }
            | Type::Set(elem)
            | Type::Option(elem)
            | Type::Range(elem, _)
            | Type::Tensor(elem, _)
            | Type::Vector(elem, _)
            | Type::Matrix(elem, _)
            | Type::Sparse(elem, _)
            | Type::Atomic(elem)
            | Type::Complex(elem) => self.classify(ScopedType { ty: *elem, env }),
            Type::Map(k, v) | Type::Ledger(k, v) => combine_promotability([
                self.classify(ScopedType { ty: *k, env }),
                self.classify(ScopedType { ty: *v, env }),
            ]),
            Type::BoundedString { .. } | Type::BoundedAscii { .. } | Type::BoundedBytes { .. } => {
                Promotability::Promotable
            }
            Type::Record(fields) => {
                let field_tys: Vec<TypeId> = fields.values().copied().collect();
                combine_promotability(
                    field_tys
                        .into_iter()
                        .map(|field_ty| self.classify(ScopedType { ty: field_ty, env })),
                )
            }
            Type::Tuple(members) | Type::Union(members) | Type::Intersection(members) => {
                let member_tys: Vec<TypeId> = members.clone();
                combine_promotability(
                    member_tys
                        .into_iter()
                        .map(|member_ty| self.classify(ScopedType { ty: member_ty, env })),
                )
            }
            Type::SizedNumeric(prim, _) => match prim {
                Primitive::Int
                | Primitive::Signed
                | Primitive::Unsigned
                | Primitive::Float
                | Primitive::Decimal => Promotability::Promotable,
                Primitive::Unknown => Promotability::Forbidden("unknown"),
                Primitive::Value => Promotability::Forbidden("value"),
                Primitive::Json => Promotability::Forbidden("json"),
                Primitive::Regex => Promotability::Forbidden("regex"),
                Primitive::Match => Promotability::Forbidden("match"),
                Primitive::Ascii
                | Primitive::String
                | Primitive::Bool
                | Primitive::None
                | Primitive::Void
                | Primitive::Never
                | Primitive::Bytes
                | Primitive::Instant => Promotability::Promotable,
            },
            Type::Bits(_)
            | Type::Pages { .. }
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SizedInstant(_)
            | Type::SymbolicFloat { .. }
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. } => Promotability::Promotable,
            Type::Alias(_, inner) => self.classify(ScopedType { ty: *inner, env }),
            Type::Ref(mutability, inner) => match mutability {
                SemanticMutability::Mutable => Promotability::Forbidden("mutable reference"),
                SemanticMutability::Immutable
                    if is_borrowed_view_payload(
                        self.types,
                        &self.envs,
                        ScopedType { ty: *inner, env },
                    ) =>
                {
                    Promotability::Forbidden("borrowed view")
                }
                SemanticMutability::Immutable
                | SemanticMutability::Own
                | SemanticMutability::Copy => self.classify(ScopedType { ty: *inner, env }),
            },
            Type::Struct(def_id) => self.classify_nominal(NominalKind::Struct, *def_id, 0),
            Type::Enum(def_id) => self.classify_nominal(NominalKind::Enum, *def_id, 0),
            Type::Applied(base, args) => {
                let args = args.clone();
                self.classify_applied(scoped.ty, *base, &args, env)
            }
            Type::Interface(_) => Promotability::Forbidden("interface"),
            Type::Space(_) => Promotability::Forbidden("space"),
            Type::Point(_) => Promotability::Promotable,
            Type::Field { .. } => Promotability::Forbidden("field"),
            Type::Func(_) => Promotability::Forbidden("closure or function value"),
            Type::Promise(_) | Type::PromiseFailable(_, _) => Promotability::Forbidden("promise"),
            Type::Cursor(_) | Type::AsyncCursor(_, _) => Promotability::Forbidden("cursor"),
            Type::Param(sym) => {
                if let Some(bound) = self.envs.lookup(env, *sym) {
                    self.classify(bound)
                } else {
                    Promotability::Forbidden("generic parameter")
                }
            }
            Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. } => {
                Promotability::Forbidden("unresolved type")
            }
            Type::Error => Promotability::ContainsError,
            Type::Rational => Promotability::Forbidden("rational"),
        };
        self.visiting.remove(&scoped);
        result
    }
}

fn find_forbidden_input_inner(
    types: &TypeTable,
    ty: TypeId,
    ctx: &ArenaTypeContext,
    visiting: &mut FxHashSet<TypeId>,
) -> Option<&'static str> {
    if !visiting.insert(ty) {
        return None;
    }
    match types.get(ty) {
        Type::Func(sig) => {
            if sig.is_capturing && !sig.is_pure {
                Some("non-pure capturing closure")
            } else {
                None
            }
        }
        Type::Interface(_) => Some("interface"),
        Type::Primitive(Primitive::Value) => Some("value"),
        Type::Primitive(Primitive::Unknown) => Some("unknown"),
        Type::Primitive(Primitive::Json) => Some("json"),
        Type::Primitive(
            Primitive::Ascii
            | Primitive::String
            | Primitive::Int
            | Primitive::Float
            | Primitive::Bool
            | Primitive::None
            | Primitive::Void
            | Primitive::Never
            | Primitive::Bytes
            | Primitive::Regex
            | Primitive::Match
            | Primitive::Instant
            | Primitive::Decimal
            | Primitive::Signed
            | Primitive::Unsigned,
        )
        | Type::TensorEdgePolicy(_)
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedBytes { .. }
        | Type::SizedNumeric(_, _)
        | Type::Bits(_)
        | Type::Pages { .. }
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::SizedInstant(_)
        | Type::Param(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Error
        | Type::SymbolicFloat { .. }
        | Type::SymbolicSigned { .. }
        | Type::SymbolicUnsigned { .. }
        | Type::SymbolicBits { .. }
        | Type::SymbolicDecimal { .. }
        | Type::Space(_)
        | Type::Point(_)
        | Type::Field { .. }
        | Type::Rational => None,
        Type::Alias(_, inner)
        | Type::Ref(_, inner)
        | Type::Array(inner)
        | Type::BoundedArray { element: inner, .. }
        | Type::RangedArray { element: inner, .. }
        | Type::Queue(inner)
        | Type::BoundedQueue { element: inner, .. }
        | Type::Stack(inner)
        | Type::BoundedStack { element: inner, .. }
        | Type::Heap { element: inner, .. }
        | Type::Set(inner)
        | Type::Option(inner)
        | Type::Range(inner, _)
        | Type::Tensor(inner, _)
        | Type::Vector(inner, _)
        | Type::Matrix(inner, _)
        | Type::Sparse(inner, _)
        | Type::Atomic(inner)
        | Type::Complex(inner)
        | Type::Promise(inner)
        | Type::Cursor(inner) => find_forbidden_input_inner(types, *inner, ctx, visiting),
        Type::PromiseFailable(a, b)
        | Type::AsyncCursor(a, b)
        | Type::Map(a, b)
        | Type::Ledger(a, b) => find_forbidden_input_inner(types, *a, ctx, visiting)
            .or_else(|| find_forbidden_input_inner(types, *b, ctx, visiting)),
        Type::Record(fields) => fields
            .values()
            .copied()
            .find_map(|field_ty| find_forbidden_input_inner(types, field_ty, ctx, visiting)),
        Type::Tuple(members) | Type::Union(members) | Type::Intersection(members) => members
            .iter()
            .copied()
            .find_map(|member_ty| find_forbidden_input_inner(types, member_ty, ctx, visiting)),
        Type::Struct(def_id) => {
            if ctx.is_conversation_def(*def_id) {
                return Some("conversation handle");
            }
            ctx.struct_fields.get(def_id).and_then(|fields| {
                fields
                    .iter()
                    .copied()
                    .find_map(|field_ty| find_forbidden_input_inner(types, field_ty, ctx, visiting))
            })
        }
        Type::Enum(def_id) => ctx.enum_payloads.get(def_id).and_then(|payloads| {
            payloads
                .iter()
                .copied()
                .find_map(|payload_ty| find_forbidden_input_inner(types, payload_ty, ctx, visiting))
        }),
        Type::Applied(base, args) => find_forbidden_input_inner(types, *base, ctx, visiting)
            .or_else(|| {
                args.iter().find_map(|arg| match arg {
                    AppliedArg::Type(arg_ty) => {
                        find_forbidden_input_inner(types, *arg_ty, ctx, visiting)
                    }
                    AppliedArg::Size(_) | AppliedArg::Policy(_) => None,
                })
            }),
    }
}

/// Check all `is_arena` functions and `genus` methods in `hir` against the
/// Phase 1 arena boundary and body soundness contract.
#[must_use]
pub fn check(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
) -> Vec<SemanticError> {
    let has_any_arena = hir.items.iter().any(|item| match &item.kind {
        HirItemKind::Function(func) => func.is_arena,
        HirItemKind::Struct(struct_item) => struct_item
            .methods
            .iter()
            .any(|method| method.func.is_arena),
        HirItemKind::Enum(_)
        | HirItemKind::Interface(_)
        | HirItemKind::TypeAlias(_)
        | HirItemKind::Schema(_)
        | HirItemKind::Space(_)
        | HirItemKind::Constant(_)
        | HirItemKind::Import(_) => false,
    });
    if !has_any_arena {
        return Vec::new();
    }

    let ctx = ArenaTypeContext::from_module(hir, resolver);
    // Seed the fixed point with imported receiver-write summaries, treating
    // unknown imported methods (`None`) as mutating (fail closed). Only
    // methods explicitly proven non-mutating (`Some(false)`) may be called on
    // `self` or its fields inside an `arena` method.
    let mut imported_mutating = FxHashSet::default();
    let mut proven_non_mutating_imported = FxHashSet::default();
    for (def, _fields, methods, _) in resolver.imported_file_structs() {
        for method in methods {
            match method.mutates_receiver {
                Some(false) => {
                    proven_non_mutating_imported.insert((def, method.name));
                    proven_non_mutating_imported.insert((def, method.surface_name));
                }
                Some(true) | None => {
                    imported_mutating.insert((def, method.name));
                    imported_mutating.insert((def, method.surface_name));
                }
            }
        }
    }
    let mutating_methods =
        method_receiver_mutation::collect_with_seed(hir, types, interner, &imported_mutating);
    let mut local_methods = FxHashMap::default();
    for item in &hir.items {
        if let HirItemKind::Struct(struct_item) = &item.kind {
            for method in &struct_item.methods {
                local_methods.insert(
                    (item.def_id, method.func.name),
                    (&method.func, method.receiver),
                );
            }
        }
    }
    let receiver_ctx = ReceiverSafetyCtx {
        types,
        interner,
        mutating_methods: &mutating_methods,
        proven_non_mutating_imported: &proven_non_mutating_imported,
        local_methods,
    };
    let mut checker = ArenaChecker {
        resolver,
        types,
        interner,
        ctx,
        receiver_ctx,
        diagnostics: Vec::new(),
    };

    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) if func.is_arena => {
                let is_external = item.is_external_route(interner) || func.body.is_none();
                checker.check_callable(func, item.span, is_external, None, false);
            }
            HirItemKind::Struct(struct_item) => {
                let struct_is_generic = !struct_item.type_params.is_empty();
                for method in &struct_item.methods {
                    if !method.func.is_arena {
                        continue;
                    }
                    let is_external = method.func.body.is_none();
                    checker.check_callable(
                        &method.func,
                        method.span,
                        is_external,
                        Some((item.def_id, method.receiver)),
                        struct_is_generic,
                    );
                }
            }
            HirItemKind::Function(_)
            | HirItemKind::Enum(_)
            | HirItemKind::Interface(_)
            | HirItemKind::TypeAlias(_)
            | HirItemKind::Schema(_)
            | HirItemKind::Space(_)
            | HirItemKind::Constant(_)
            | HirItemKind::Import(_) => {}
        }
    }

    checker.diagnostics
}

struct ArenaChecker<'a> {
    resolver: &'a Resolver,
    types: &'a TypeTable,
    interner: &'a Interner,
    ctx: ArenaTypeContext,
    receiver_ctx: ReceiverSafetyCtx<'a>,
    diagnostics: Vec<SemanticError>,
}

impl ArenaChecker<'_> {
    fn format_type(&self, ty: TypeId) -> String {
        crate::format_faber_type(ty, self.types, self.interner, &|def_id| {
            self.resolver.get_symbol(def_id).map_or_else(
                || "?".to_owned(),
                |sym| self.interner.resolve(sym.name).to_owned(),
            )
        })
    }

    fn check_callable(
        &mut self,
        func: &HirFunction,
        span: Span,
        is_external: bool,
        receiver: Option<(DefId, HirReceiver)>,
        enclosing_generic: bool,
    ) {
        if func.is_static {
            self.emit_posture_forbidden("static", span);
        }
        if func.is_async || func.posture.is_async() {
            self.emit_posture_forbidden("async", span);
        }
        if func.is_generator || func.posture.is_stream() {
            self.emit_posture_forbidden("generator", span);
        }
        if is_external {
            self.emit_posture_forbidden("external", span);
        }
        if !func.type_params.is_empty() || enclosing_generic {
            self.diagnostics.push(SemanticError::from_id(
                DiagnosticId::ArenaGenericForbidden,
                SemanticErrorKind::TypeMismatch,
                span,
            ));
        }

        if let Some((struct_def, recv_mode)) = receiver {
            let mut active_methods = FxHashSet::default();
            let receiver_unsafe = recv_mode == HirReceiver::MutRef
                || self
                    .receiver_ctx
                    .mutating_methods
                    .contains(&(struct_def, func.name))
                || !self.receiver_ctx.verify_method_body(
                    struct_def,
                    func.name,
                    func,
                    &mut active_methods,
                );
            if receiver_unsafe {
                self.diagnostics.push(
                    SemanticError::from_id(
                        DiagnosticId::ArenaMutReceiverForbidden,
                        SemanticErrorKind::TypeMismatch,
                        span,
                    )
                    .with_arg("method", self.interner.resolve(func.name).to_owned()),
                );
            }
            if let Some(fields) = self.ctx.struct_fields.get(&struct_def).cloned() {
                for field_ty in fields {
                    if is_error_type(self.types, field_ty) {
                        continue;
                    }
                    if let Some(reason) = self.ctx.find_forbidden_input(self.types, field_ty) {
                        let rendered = self.format_type(field_ty);
                        self.diagnostics.push(
                            SemanticError::from_id(
                                DiagnosticId::ArenaInputTypeForbidden,
                                SemanticErrorKind::TypeMismatch,
                                span,
                            )
                            .with_arg("name", "self")
                            .with_arg("type", rendered)
                            .with_arg("reason", reason),
                        );
                        break;
                    }
                }
            }
        }

        for param in &func.params {
            if is_error_type(self.types, param.ty) {
                continue;
            }
            let param_name = self.interner.resolve(param.name).to_owned();
            if is_mutable_arena_param(self.types, param.mode, param.ty)
                && !is_arena_boundary_scalar(self.types, param.ty)
            {
                let rendered = self.format_type(param.ty);
                self.diagnostics.push(
                    SemanticError::from_id(
                        DiagnosticId::ArenaMutNonScalarParam,
                        SemanticErrorKind::TypeMismatch,
                        param.span,
                    )
                    .with_arg("param", param_name.clone())
                    .with_arg("type", rendered),
                );
            }
            if let Some(reason) = self.ctx.find_forbidden_input(self.types, param.ty) {
                let rendered = self.format_type(param.ty);
                self.diagnostics.push(
                    SemanticError::from_id(
                        DiagnosticId::ArenaInputTypeForbidden,
                        SemanticErrorKind::TypeMismatch,
                        param.span,
                    )
                    .with_arg("name", param_name)
                    .with_arg("type", rendered)
                    .with_arg("reason", reason),
                );
            }
        }

        if let Some(ret_ty) = func.ret_ty {
            self.check_exit_type("return", ret_ty, span);
        }
        if let Some(err_ty) = func.err_ty {
            self.check_exit_type("error", err_ty, span);
        }

        if let Some(body) = &func.body {
            let mut body_checker = ArenaBodyChecker {
                diagnostics: &mut self.diagnostics,
            };
            body_checker.visit_block(body);
        }
    }

    fn emit_posture_forbidden(&mut self, modifier: &'static str, span: Span) {
        self.diagnostics.push(
            SemanticError::from_id(
                DiagnosticId::ArenaPostureForbidden,
                SemanticErrorKind::TypeMismatch,
                span,
            )
            .with_arg("modifier", modifier),
        );
    }

    fn check_exit_type(&mut self, channel: &'static str, ty: TypeId, span: Span) {
        if is_error_type(self.types, ty) {
            return;
        }
        if let Promotability::Forbidden(reason) = self.ctx.check_promotable(self.types, ty) {
            let rendered = self.format_type(ty);
            self.diagnostics.push(
                SemanticError::from_id(
                    DiagnosticId::ArenaExitTypeNotPromotable,
                    SemanticErrorKind::TypeMismatch,
                    span,
                )
                .with_arg("channel", channel)
                .with_arg("type", rendered)
                .with_arg("reason", reason),
            );
        }
    }
}

struct ArenaBodyChecker<'a> {
    diagnostics: &'a mut Vec<SemanticError>,
}

impl HirVisitor for ArenaBodyChecker<'_> {
    fn visit_block(&mut self, block: &HirBlock) {
        if block.breakable == Some(HirBreakableKind::DoDevice) {
            self.diagnostics.push(SemanticError::from_id(
                DiagnosticId::ArenaDoDeviceForbidden,
                SemanticErrorKind::TypeMismatch,
                block.span,
            ));
        }
        walk_block(self, block);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::For { filum: Some(_), .. }
            | HirExpressionKind::ForLockstep {
                thread: Some(_), ..
            }
            | HirExpressionKind::Reduction { filum: Some(_), .. }
            | HirExpressionKind::Scan { .. } => {
                self.diagnostics.push(SemanticError::from_id(
                    DiagnosticId::ArenaThreadForbidden,
                    SemanticErrorKind::TypeMismatch,
                    expr.span,
                ));
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

struct ReceiverSafetyCtx<'a> {
    types: &'a TypeTable,
    interner: &'a Interner,
    mutating_methods: &'a FxHashSet<(DefId, Symbol)>,
    proven_non_mutating_imported: &'a FxHashSet<(DefId, Symbol)>,
    local_methods: FxHashMap<(DefId, Symbol), (&'a HirFunction, HirReceiver)>,
}

impl ReceiverSafetyCtx<'_> {
    /// Fail-closed check proving `func` neither mutates `self` (directly or
    /// through an imported/unverified method) nor escapes a non-scalar
    /// `self`-rooted reference where aliasing could hide mutation.
    fn verify_method_body(
        &self,
        struct_def: DefId,
        method_name: Symbol,
        func: &HirFunction,
        active_methods: &mut FxHashSet<(DefId, Symbol)>,
    ) -> bool {
        if self.mutating_methods.contains(&(struct_def, method_name)) {
            return false;
        }
        if method_receiver_mutation::proves_no_receiver_mutation(func) {
            return true;
        }
        if func.body.is_none() {
            return false;
        }
        let key = (struct_def, method_name);
        if !active_methods.insert(key) {
            return false;
        }
        let mut scan = ReceiverEscapeScan {
            ctx: self,
            self_def: struct_def,
            active_methods,
            allow_self_read: false,
            in_closure: false,
            unsafe_found: false,
        };
        scan.visit_function(func);
        let safe = !scan.unsafe_found;
        scan.active_methods.remove(&key);
        safe
    }
}

fn is_self_rooted(expr: &HirExpression, self_def: DefId) -> bool {
    match &expr.kind {
        HirExpressionKind::Path(def) => *def == self_def,
        HirExpressionKind::Field(object, _)
        | HirExpressionKind::Index(object, _)
        | HirExpressionKind::Deref(object) => is_self_rooted(object, self_def),
        HirExpressionKind::NonNull(inner, kind) => match kind {
            HirNonNullKind::Value | HirNonNullKind::Member(_) | HirNonNullKind::Index(_) => {
                is_self_rooted(inner, self_def)
            }
            HirNonNullKind::Call(_) => false,
        },
        HirExpressionKind::OptionalChain(inner, kind) => match kind {
            HirOptionalChainKind::Member(_) | HirOptionalChainKind::Index(_) => {
                is_self_rooted(inner, self_def)
            }
            HirOptionalChainKind::Call(_) => false,
        },
        _ => false,
    }
}

struct ReceiverEscapeScan<'a, 'b> {
    ctx: &'a ReceiverSafetyCtx<'b>,
    self_def: DefId,
    active_methods: &'a mut FxHashSet<(DefId, Symbol)>,
    allow_self_read: bool,
    in_closure: bool,
    unsafe_found: bool,
}

impl ReceiverEscapeScan<'_, '_> {
    fn is_scalar_expr(&self, expr: &HirExpression) -> bool {
        expr.ty
            .is_some_and(|ty| is_arena_boundary_scalar(self.ctx.types, ty))
    }

    fn visit_expr_with_read(&mut self, expr: &HirExpression, allow_self_read: bool) {
        if self.unsafe_found {
            return;
        }
        let prev = self.allow_self_read;
        self.allow_self_read = allow_self_read;
        self.visit_expr(expr);
        self.allow_self_read = prev;
    }

    fn arg_mutates_self(&self, arg: &radix_hir::HirCallArg) -> bool {
        if arg.marker != Some(HirArgMarker::Mut) {
            return false;
        }
        let target = super::tensor_window::writable_window_receiver(
            &arg.expr,
            self.ctx.types,
            self.ctx.interner,
        )
        .unwrap_or(&arg.expr);
        is_self_rooted(target, self.self_def)
    }

    fn is_proven_non_mutating_method(
        &mut self,
        receiver: &HirExpression,
        name: Symbol,
        arg_count: usize,
    ) -> bool {
        let Some(ty) = receiver.ty else {
            return false;
        };
        if let Some(def) = method_receiver_mutation::class_def(self.ctx.types, ty) {
            if self.ctx.mutating_methods.contains(&(def, name)) {
                return false;
            }
            if self.ctx.proven_non_mutating_imported.contains(&(def, name)) {
                return true;
            }
            if let Some(&(callee, recv_mode)) = self.ctx.local_methods.get(&(def, name)) {
                if recv_mode == HirReceiver::MutRef {
                    return false;
                }
                return self
                    .ctx
                    .verify_method_body(def, name, callee, self.active_methods);
            }
            // Imported or external method without an explicit `Some(false)` proof: fail closed.
            return false;
        }
        let method_name = radix_semantic_core::passes::shared::normalize_power_glyph_name(
            self.ctx.interner.resolve(name),
        );
        radix_intrinsics::lookup_method_for_type_id(ty, self.ctx.types, method_name, arg_count)
            .is_some_and(|info| !radix_intrinsics::is_mutating_receiver(info))
    }
}

impl HirVisitor for ReceiverEscapeScan<'_, '_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if self.unsafe_found {
            return;
        }
        match &stmt.kind {
            HirStatementKind::IncDec(inc_dec) => {
                if is_self_rooted(&inc_dec.target, self.self_def) {
                    self.unsafe_found = true;
                    return;
                }
                self.visit_expr_with_read(&inc_dec.target, false);
            }
            HirStatementKind::Return(Some(value)) => {
                let allow = !self.in_closure && is_self_rooted(value, self.self_def);
                self.visit_expr_with_read(value, allow);
            }
            _ => {
                let prev = self.allow_self_read;
                self.allow_self_read = false;
                radix_hir::visit::walk_stmt(self, stmt);
                self.allow_self_read = prev;
            }
        }
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.unsafe_found {
            return;
        }
        match &expr.kind {
            HirExpressionKind::Assign(target, value) => {
                if is_self_rooted(target, self.self_def) {
                    self.unsafe_found = true;
                    return;
                }
                self.visit_expr_with_read(target, false);
                self.visit_expr_with_read(value, false);
            }
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                ..
            } => {
                if is_self_rooted(target, self.self_def) {
                    self.unsafe_found = true;
                    return;
                }
                self.visit_expr_with_read(target, false);
                self.visit_expr_with_read(source, false);
                if let Some(recovery) = recovery {
                    self.visit_expr_with_read(recovery, false);
                }
            }
            HirExpressionKind::CopyInto { target, value, .. } => {
                let receiver = super::tensor_window::writable_window_receiver(
                    target,
                    self.ctx.types,
                    self.ctx.interner,
                );
                if is_self_rooted(receiver.unwrap_or(target), self.self_def) {
                    self.unsafe_found = true;
                    return;
                }
                self.visit_expr_with_read(target, false);
                self.visit_expr_with_read(value, false);
            }
            HirExpressionKind::SinkInto { sink, item, .. } => {
                if is_self_rooted(sink, self.self_def) {
                    self.unsafe_found = true;
                    return;
                }
                self.visit_expr_with_read(sink, false);
                self.visit_expr_with_read(item, false);
            }
            HirExpressionKind::Field(object, _) | HirExpressionKind::Deref(object) => {
                if !self.allow_self_read
                    && is_self_rooted(expr, self.self_def)
                    && !self.is_scalar_expr(expr)
                {
                    self.unsafe_found = true;
                    return;
                }
                self.visit_expr_with_read(object, is_self_rooted(object, self.self_def));
            }
            HirExpressionKind::Index(object, index) => {
                if !self.allow_self_read
                    && is_self_rooted(expr, self.self_def)
                    && !self.is_scalar_expr(expr)
                {
                    self.unsafe_found = true;
                    return;
                }
                self.visit_expr_with_read(object, is_self_rooted(object, self.self_def));
                self.visit_expr_with_read(index, false);
            }
            HirExpressionKind::NonNull(inner, kind) => match kind {
                HirNonNullKind::Value | HirNonNullKind::Member(_) => {
                    if !self.allow_self_read
                        && is_self_rooted(expr, self.self_def)
                        && !self.is_scalar_expr(expr)
                    {
                        self.unsafe_found = true;
                        return;
                    }
                    self.visit_expr_with_read(inner, is_self_rooted(inner, self.self_def));
                }
                HirNonNullKind::Index(index) => {
                    if !self.allow_self_read
                        && is_self_rooted(expr, self.self_def)
                        && !self.is_scalar_expr(expr)
                    {
                        self.unsafe_found = true;
                        return;
                    }
                    self.visit_expr_with_read(inner, is_self_rooted(inner, self.self_def));
                    self.visit_expr_with_read(index, false);
                }
                HirNonNullKind::Call(args) => {
                    for arg in args {
                        if self.arg_mutates_self(arg) {
                            self.unsafe_found = true;
                            return;
                        }
                        self.visit_expr_with_read(&arg.expr, false);
                    }
                    self.visit_expr_with_read(inner, false);
                }
            },
            HirExpressionKind::OptionalChain(inner, kind) => match kind {
                HirOptionalChainKind::Member(_) => {
                    if !self.allow_self_read
                        && is_self_rooted(expr, self.self_def)
                        && !self.is_scalar_expr(expr)
                    {
                        self.unsafe_found = true;
                        return;
                    }
                    self.visit_expr_with_read(inner, is_self_rooted(inner, self.self_def));
                }
                HirOptionalChainKind::Index(index) => {
                    if !self.allow_self_read
                        && is_self_rooted(expr, self.self_def)
                        && !self.is_scalar_expr(expr)
                    {
                        self.unsafe_found = true;
                        return;
                    }
                    self.visit_expr_with_read(inner, is_self_rooted(inner, self.self_def));
                    self.visit_expr_with_read(index, false);
                }
                HirOptionalChainKind::Call(args) => {
                    for arg in args {
                        if self.arg_mutates_self(arg) {
                            self.unsafe_found = true;
                            return;
                        }
                        self.visit_expr_with_read(&arg.expr, false);
                    }
                    self.visit_expr_with_read(inner, false);
                }
            },
            HirExpressionKind::Binary(_, lhs, rhs) => {
                self.visit_expr_with_read(lhs, is_self_rooted(lhs, self.self_def));
                self.visit_expr_with_read(rhs, is_self_rooted(rhs, self.self_def));
            }
            HirExpressionKind::Unary(_, operand) => {
                self.visit_expr_with_read(operand, is_self_rooted(operand, self.self_def));
            }
            HirExpressionKind::MethodCall(receiver, name, _, args, _) => {
                for arg in args {
                    if self.arg_mutates_self(arg) {
                        self.unsafe_found = true;
                        return;
                    }
                    self.visit_expr_with_read(&arg.expr, false);
                }
                if is_self_rooted(receiver, self.self_def) {
                    if !self.is_proven_non_mutating_method(receiver, *name, args.len()) {
                        self.unsafe_found = true;
                        return;
                    }
                    self.visit_expr_with_read(receiver, true);
                } else {
                    self.visit_expr_with_read(receiver, false);
                }
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                for arg in args {
                    if self.arg_mutates_self(arg) {
                        self.unsafe_found = true;
                        return;
                    }
                    self.visit_expr_with_read(&arg.expr, false);
                }
                self.visit_expr_with_read(callee, false);
            }
            HirExpressionKind::Path(def) if *def == self.self_def => {
                if !self.allow_self_read && !self.is_scalar_expr(expr) {
                    self.unsafe_found = true;
                }
            }
            HirExpressionKind::Closure(..) => {
                let prev_closure = self.in_closure;
                let prev_read = self.allow_self_read;
                self.in_closure = true;
                self.allow_self_read = false;
                walk_expr(self, expr);
                self.in_closure = prev_closure;
                self.allow_self_read = prev_read;
            }
            _ => {
                let prev = self.allow_self_read;
                self.allow_self_read = false;
                walk_expr(self, expr);
                self.allow_self_read = prev;
            }
        }
    }
}
