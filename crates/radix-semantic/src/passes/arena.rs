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
    DefId, HirBlock, HirBreakableKind, HirExpression, HirExpressionKind, HirFunction, HirItemKind,
    HirModule, HirParamMode, HirReceiver,
};
use radix_lexer::{Interner, Span};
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
        | Type::Rational => false,
    }
}

/// Returns `true` if `ty` can be safely promoted out of a child arena on return
/// or through the `⇥ E` error channel.
///
/// This standalone structural query uses `visiting` for cycle protection.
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
    let mut fx_visiting: FxHashSet<TypeId> = visiting.iter().copied().collect();
    let result = classify_promotable(types, ty, None, &mut fx_visiting);
    visiting.extend(fx_visiting);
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
    enum_payloads: FxHashMap<DefId, Vec<TypeId>>,
    unresolved_enums: FxHashSet<DefId>,
}

impl ArenaTypeContext {
    fn from_module(hir: &HirModule, resolver: &Resolver) -> Self {
        let mut struct_fields: FxHashMap<DefId, Vec<TypeId>> = FxHashMap::default();
        let mut enum_payloads: FxHashMap<DefId, Vec<TypeId>> = FxHashMap::default();
        let mut unresolved_enums = FxHashSet::default();

        for (def_id, fields, _, _) in resolver.imported_file_structs() {
            struct_fields.insert(def_id, fields.into_iter().map(|field| field.ty).collect());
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
                }
                HirItemKind::Function(_)
                | HirItemKind::Interface(_)
                | HirItemKind::TypeAlias(_)
                | HirItemKind::Schema(_)
                | HirItemKind::Constant(_)
                | HirItemKind::Import(_) => {}
            }
        }

        Self {
            sermo_def: sermo_def_id(resolver),
            meus_def: meus_def_id(resolver),
            tuus_def: tuus_def_id(resolver),
            struct_fields,
            enum_payloads,
            unresolved_enums,
        }
    }

    fn is_conversation_def(&self, def_id: DefId) -> bool {
        Some(def_id) == self.sermo_def
            || Some(def_id) == self.meus_def
            || Some(def_id) == self.tuus_def
    }

    fn check_promotable(&self, types: &TypeTable, ty: TypeId) -> Promotability {
        let mut visiting = FxHashSet::default();
        classify_promotable(types, ty, Some(self), &mut visiting)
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

fn is_borrowed_view_payload(types: &TypeTable, mut ty: TypeId) -> bool {
    let mut visiting = FxHashSet::default();
    loop {
        if !visiting.insert(ty) {
            return false;
        }
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::Array(element) | Type::BoundedArray { element, .. } => {
                return matches!(types.get(*element), Type::Bits(radix_types::BitsWidth::B8));
            }
            Type::Primitive(Primitive::Bytes | Primitive::String | Primitive::Ascii)
            | Type::BoundedBytes { .. }
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. } => return true,
            _ => return false,
        }
    }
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

fn classify_promotable(
    types: &TypeTable,
    ty: TypeId,
    ctx: Option<&ArenaTypeContext>,
    visiting: &mut FxHashSet<TypeId>,
) -> Promotability {
    if !visiting.insert(ty) {
        return Promotability::Promotable;
    }
    match types.get(ty) {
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
        | Type::Complex(elem) => classify_promotable(types, *elem, ctx, visiting),
        Type::Map(k, v) | Type::Ledger(k, v) => combine_promotability([
            classify_promotable(types, *k, ctx, visiting),
            classify_promotable(types, *v, ctx, visiting),
        ]),
        Type::BoundedString { .. } | Type::BoundedAscii { .. } | Type::BoundedBytes { .. } => {
            Promotability::Promotable
        }
        Type::Record(fields) => {
            let field_tys: Vec<TypeId> = fields.values().copied().collect();
            combine_promotability(
                field_tys
                    .into_iter()
                    .map(|field_ty| classify_promotable(types, field_ty, ctx, visiting)),
            )
        }
        Type::Tuple(members) | Type::Union(members) | Type::Intersection(members) => {
            let member_tys: Vec<TypeId> = members.clone();
            combine_promotability(
                member_tys
                    .into_iter()
                    .map(|member_ty| classify_promotable(types, member_ty, ctx, visiting)),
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
        Type::Alias(_, inner) => classify_promotable(types, *inner, ctx, visiting),
        Type::Ref(mutability, inner) => {
            if *mutability == SemanticMutability::Immutable
                && is_borrowed_view_payload(types, *inner)
            {
                Promotability::Forbidden("borrowed view")
            } else {
                classify_promotable(types, *inner, ctx, visiting)
            }
        }
        Type::Struct(def_id) => {
            let Some(ctx) = ctx else {
                return Promotability::Forbidden("nominal struct");
            };
            if ctx.is_conversation_def(*def_id) {
                return Promotability::Forbidden("conversation handle");
            }
            let Some(fields) = ctx.struct_fields.get(def_id) else {
                return Promotability::Forbidden("opaque struct");
            };
            let field_tys = fields.clone();
            combine_promotability(
                field_tys
                    .into_iter()
                    .map(|field_ty| classify_promotable(types, field_ty, Some(ctx), visiting)),
            )
        }
        Type::Enum(def_id) => {
            let Some(ctx) = ctx else {
                return Promotability::Forbidden("nominal enum");
            };
            if ctx.unresolved_enums.contains(def_id) {
                return Promotability::Forbidden("unresolved enum payload");
            }
            let Some(payloads) = ctx.enum_payloads.get(def_id) else {
                return Promotability::Forbidden("opaque enum");
            };
            let payload_tys = payloads.clone();
            combine_promotability(
                payload_tys
                    .into_iter()
                    .map(|payload_ty| classify_promotable(types, payload_ty, Some(ctx), visiting)),
            )
        }
        Type::Applied(base, args) => {
            let mut results = Vec::with_capacity(args.len() + 1);
            results.push(classify_promotable(types, *base, ctx, visiting));
            for arg in args {
                if let AppliedArg::Type(arg_ty) = arg {
                    results.push(classify_promotable(types, *arg_ty, ctx, visiting));
                }
            }
            combine_promotability(results)
        }
        Type::Interface(_) => Promotability::Forbidden("interface"),
        Type::Func(_) => Promotability::Forbidden("closure or function value"),
        Type::Promise(_) | Type::PromiseFailable(_, _) => Promotability::Forbidden("promise"),
        Type::Cursor(_) | Type::AsyncCursor(_, _) => Promotability::Forbidden("cursor"),
        Type::Param(_) => Promotability::Forbidden("generic parameter"),
        Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. } => {
            Promotability::Forbidden("unresolved type")
        }
        Type::Error => Promotability::ContainsError,
        Type::Rational => Promotability::Forbidden("rational"),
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
pub(crate) fn check(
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
        | HirItemKind::Constant(_)
        | HirItemKind::Import(_) => false,
    });
    if !has_any_arena {
        return Vec::new();
    }

    let ctx = ArenaTypeContext::from_module(hir, resolver);
    let mutating_methods = method_receiver_mutation::collect(hir, types, interner);
    let mut checker = ArenaChecker {
        resolver,
        types,
        interner,
        ctx,
        mutating_methods,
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
    mutating_methods: FxHashSet<(DefId, radix_lexer::Symbol)>,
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
            if recv_mode == HirReceiver::MutRef
                || self.mutating_methods.contains(&(struct_def, func.name))
            {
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
            if param.mode == HirParamMode::Mut && !is_arena_boundary_scalar(self.types, param.ty) {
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
