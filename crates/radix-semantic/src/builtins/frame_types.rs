//! Registration, semantic type construction, and HIR shells for compiler-owned frame streams.
//!
//! `scrinium` carries envelopes, `status` their lifecycle tags, `sermo` conversations, and
//! `meus`/`tuus` directional views. This module owns their canonical names and nominal identities,
//! not stream execution, reader spellings (`locale`), or conversation checking
//! (`passes::typecheck::sermo_route`). Typecheck finalization uses the erasure helper here to
//! discard conversation-only type arguments before downstream HIR/MIR consumers see the carriers.
//!
//! The registration gateway scans parsed syntax before declaration collection; HIR lowering uses
//! the same scan to decide whether to append shells. Imported interfaces can also require the
//! identities without requiring source-visible shells. The resolver, type table, interner, and
//! HIR list must belong to one analysis. Definition IDs are resolver-local, type IDs table-local,
//! and symbols interner-local; type constructors do not validate supplied nominal identities.
//!
//! Registration skips existing type bindings without adopting them into builtin slots. Injection
//! skips absent slots and already-present item IDs, reuses registered type/variant identities, and
//! allocates fresh field/parameter IDs. Synthetic items use default spans and `HirId(0)`, not an
//! authored source location. These routines emit no diagnostics and perform no I/O or execution.
//! Definition failures assert in debug builds rather than returning source errors; an incomplete
//! usage scan conservatively requests registration. See `builtins` for phase ordering and gates.

use crate::{Primitive, Resolver, SymbolKind, Type, TypeId, TypeTable};
use radix_hir::{DefId, HirEnum, HirField, HirId, HirItem, HirItemKind, HirStruct, HirVariant};
use radix_lexer::{Interner, Span};
use radix_types::BuiltinTypeHead;

/// Canonical names of the five frame types.
///
/// Reader locale packs may surface other spellings (`channel` for `sermo`
/// under `en`); these constants are the resolver and HIR identities.
const SCRINIUM_NAME: &str = BuiltinTypeHead::Frame.canonical_name();
/// Canonical lifecycle enum name.
const STATUS_NAME: &str = BuiltinTypeHead::Status.canonical_name();
/// Canonical conversation carrier name.
const SERMO_NAME: &str = BuiltinTypeHead::Channel.canonical_name();
/// Canonical outbound directional-view name.
const MEUS_NAME: &str = BuiltinTypeHead::SendView.canonical_name();
/// Canonical inbound directional-view name.
const TUUS_NAME: &str = BuiltinTypeHead::ReceiveView.canonical_name();

/// Compute an injected envelope field type using this analysis's table and resolver.
///
/// Resolver access lets the `status` row refer to its registered nominal enum. Keeping one
/// function-pointer shape makes the field catalog declaration-ordered without a parallel match.
type FieldTypeFn = fn(&mut TypeTable, &Resolver) -> TypeId;

/// The `scrinium` envelope fields, in declaration order.
///
/// Order and length are load-bearing beyond this table: the typecheck
/// collector reads the registered field symbols back and zips them against
/// its own parallel name/type arrays, so a row added, removed, or reordered
/// here must be mirrored there or the struct silently typechecks with the
/// wrong field types. Injection overrides the `data` row with parameter `T`; the collector
/// separately supplies its `valor` view. Nullable envelope fields are unions with `nihil`
/// here; omission is represented independently by each HIR field's `sponte` flag.
const SCRINIUM_FIELDS: &[(&str, FieldTypeFn)] = &[
    ("id", |types, _| types.primitive(Primitive::String)),
    ("parent_id", |types, _| {
        let text = types.primitive(Primitive::String);
        let nihil = types.primitive(Primitive::None);
        types.intern(Type::Union(vec![text, nihil]))
    }),
    ("call", |types, _| types.primitive(Primitive::Ascii)),
    ("status", |types, resolver| {
        status_type_id(types, resolver).unwrap_or_else(|| types.primitive(Primitive::Unknown))
    }),
    ("data", |types, _| types.primitive(Primitive::Value)),
    ("created_ms", |types, _| types.primitive(Primitive::Int)),
    ("from", |types, _| {
        let text = types.primitive(Primitive::String);
        let nihil = types.primitive(Primitive::None);
        types.intern(Type::Union(vec![text, nihil]))
    }),
    ("trace", |types, _| {
        let value = types.primitive(Primitive::Value);
        let nihil = types.primitive(Primitive::None);
        types.intern(Type::Union(vec![value, nihil]))
    }),
];

/// Define a checked-absent type name without hiding the mutation in a debug assertion.
///
/// The caller has checked the type namespace, not all possible value-name collisions. A
/// definition error panics in debug builds and is ignored in release; no diagnostic is emitted.
fn define_builtin_symbol(resolver: &mut Resolver, symbol: crate::Symbol) {
    // The registration is a side effect: it must happen in every profile. A
    // `debug_assert!` around the call itself would compile the mutation out of release builds,
    // making otherwise identical source resolve differently between build profiles.
    let defined = resolver.define(symbol);
    debug_assert!(
        defined.is_ok(),
        "builtin frame symbol registers exactly once"
    );
}

/// The `status` lifecycle variants, in declaration order.
///
/// One row per state a frame stream can report; the injected HIR enum keeps
/// this order, and the typecheck collector registers the same rows so
/// patterns resolve against them.
const STATUS_VARIANTS: &[&str] = &["request", "item", "byte", "bulk", "done", "error", "cancel"];

/// Whether one `scrinium` field may be omitted when a frame is constructed.
///
/// Only `status` and `data` return `false`; every other string, including an unknown field
/// name, returns `true`. This does not check catalog membership; callers must establish it
/// separately. Injection uses the result for `HirField::sponte`; the typecheck collector uses
/// it for requiredness and pre-interns the optional field-access carrier. Nullable value types
/// and permission to omit a field are separate properties.
#[must_use]
pub fn scrinium_field_sponte(name: &str) -> bool {
    !matches!(name, "status" | "data")
}

/// Register the compiler-owned frame types in the resolver.
///
/// Registers `scrinium`, `status`, `sermo`, `meus`, and `tuus` in this fixed
/// order, each guarded by a type-namespace lookup (idempotent, never
/// shadowing). The resolver records each definition id in its own slot,
/// which is what the `*_def_id` accessors and the type constructors below
/// key on. An existing type binding is skipped without filling its builtin slot, so a skipped
/// registration need not make the corresponding accessor return `Some`. Use the resolver,
/// table, and interner of one analysis, normally before collecting user declarations. Symbols
/// use builtin-range IDs, leaving the ordinary definition counter unchanged. No HIR is appended.
///
/// # Panics
///
/// In debug builds, panics if defining a checked-absent type name fails. Definition attempts
/// run in release builds too, but their errors are not reported there.
pub fn register(resolver: &mut Resolver, types: &mut TypeTable, interner: &mut Interner) {
    register_scrinium(resolver, types, interner);
    register_status(resolver, types, interner);
    register_sermo(resolver, types, interner);
    register_meus(resolver, types, interner);
    register_tuus(resolver, types, interner);
}

/// Define `scrinium<T>` as a struct symbol and record its field list.
///
/// The recorded field symbols are what the typecheck collector zips against
/// its own field arrays when it builds the struct-field table for the
/// builtin; see the ordering invariant on `SCRINIUM_FIELDS`. No field types are computed yet,
/// so registration can precede `status` without needing its enum identity.
fn register_scrinium(resolver: &mut Resolver, types: &mut TypeTable, interner: &mut Interner) {
    let name = interner.intern(SCRINIUM_NAME);
    if resolver.lookup_type(name).is_some() {
        return;
    }
    let def_id = resolver.fresh_builtin_def_id();
    let symbol = crate::Symbol {
        def_id,
        name,
        kind: SymbolKind::Struct,
        ty: Some(types.intern(Type::Struct(def_id))),
        mutable: false,
        span: Span::default(),
    };
    define_builtin_symbol(resolver, symbol);
    let field_symbols = SCRINIUM_FIELDS
        .iter()
        .map(|(name, _)| interner.intern(name))
        .collect();
    resolver.register_builtin_scrinium(def_id, field_symbols);
}

/// Define the `status` enum and its seven lifecycle variants.
fn register_status(resolver: &mut Resolver, types: &mut TypeTable, interner: &mut Interner) {
    let name = interner.intern(STATUS_NAME);
    if resolver.lookup_type(name).is_some() {
        return;
    }
    let def_id = resolver.fresh_builtin_def_id();
    let symbol = crate::Symbol {
        def_id,
        name,
        kind: SymbolKind::Enum,
        ty: Some(types.intern(Type::Enum(def_id))),
        mutable: false,
        span: Span::default(),
    };
    define_builtin_symbol(resolver, symbol);
    for variant in STATUS_VARIANTS {
        let variant_name = interner.intern(variant);
        let variant_def = resolver.fresh_builtin_def_id();
        let variant_symbol = crate::Symbol {
            def_id: variant_def,
            name: variant_name,
            kind: SymbolKind::Variant,
            ty: None,
            mutable: false,
            span: Span::default(),
        };
        // Status members belong to the enum's variant namespace, not the
        // surrounding value namespace. Keeping them unbound lets ordinary
        // bindings such as an imported module named `item` coexist with the
        // compiler-owned frame enum while `lookup_variant_bare` still resolves
        // unqualified status patterns when appropriate.
        resolver.register_unbound_symbol(variant_symbol);
        resolver.register_builtin_status_variant(def_id, variant_def, variant_name);
    }
    resolver.register_builtin_status(def_id);
}

/// Shared shape of the two directional views (`meus`, `tuus`): a struct
/// symbol plus a resolver slot filled through `register_id`.
///
/// The views carry no fields of their own; their payload type exists only
/// at the type level (see [`directional_view_payload_type_id`]).
fn register_directional_view(
    resolver: &mut Resolver,
    types: &mut TypeTable,
    interner: &mut Interner,
    name: &str,
    register_id: fn(&mut Resolver, DefId),
) {
    let symbol = interner.intern(name);
    if resolver.lookup_type(symbol).is_some() {
        return;
    }
    let def_id = resolver.fresh_builtin_def_id();
    let ty = types.intern(Type::Struct(def_id));
    define_builtin_symbol(
        resolver,
        crate::Symbol {
            def_id,
            name: symbol,
            kind: SymbolKind::Struct,
            ty: Some(ty),
            mutable: false,
            span: Span::default(),
        },
    );
    register_id(resolver, def_id);
}

/// Register the outbound half-stream view `meus<T>` (frames written toward
/// the conversation peer, `da`/`fini`).
fn register_meus(resolver: &mut Resolver, types: &mut TypeTable, interner: &mut Interner) {
    register_directional_view(resolver, types, interner, MEUS_NAME, |resolver, def_id| {
        resolver.register_builtin_meus(def_id);
    });
}

/// Register the inbound half-stream view `tuus<T>` (frames read from the
/// conversation peer, `accipe`/`cursor`).
fn register_tuus(resolver: &mut Resolver, types: &mut TypeTable, interner: &mut Interner) {
    register_directional_view(resolver, types, interner, TUUS_NAME, |resolver, def_id| {
        resolver.register_builtin_tuus(def_id);
    });
}

/// Define `sermo`, the conversation carrier, as a struct symbol.
fn register_sermo(resolver: &mut Resolver, types: &mut TypeTable, interner: &mut Interner) {
    let name = interner.intern(SERMO_NAME);
    if resolver.lookup_type(name).is_some() {
        return;
    }
    let def_id = resolver.fresh_builtin_def_id();
    let symbol = crate::Symbol {
        def_id,
        name,
        kind: SymbolKind::Struct,
        ty: Some(types.intern(Type::Struct(def_id))),
        mutable: false,
        span: Span::default(),
    };
    define_builtin_symbol(resolver, symbol);
    resolver.register_builtin_sermo(def_id);
}

/// Return the registered `scrinium` envelope struct identity in this resolver.
///
/// `None` means its builtin slot was not installed, including when registration skipped an
/// existing type binding. This does not rediscover the identity by spelling or prove HIR injection.
#[must_use]
pub fn scrinium_def_id(resolver: &Resolver) -> Option<DefId> {
    resolver.builtin_scrinium_def_id()
}

/// Return the registered `status` lifecycle enum identity in this resolver.
///
/// `None` means its builtin slot was not installed, including when registration skipped an
/// existing type binding. This does not rediscover the identity by spelling or prove HIR injection.
#[must_use]
pub fn status_def_id(resolver: &Resolver) -> Option<DefId> {
    resolver.builtin_status_def_id()
}

/// Return the registered `sermo` conversation carrier identity in this resolver.
///
/// `None` means its builtin slot was not installed, including when registration skipped an
/// existing type binding. This does not rediscover the identity by spelling or prove HIR injection.
#[must_use]
pub fn sermo_def_id(resolver: &Resolver) -> Option<DefId> {
    resolver.builtin_sermo_def_id()
}

/// Return the registered `meus` outbound view identity in this resolver.
///
/// `None` means its builtin slot was not installed, including when registration skipped an
/// existing type binding. This does not rediscover the identity by spelling or prove HIR injection.
#[must_use]
pub fn meus_def_id(resolver: &Resolver) -> Option<DefId> {
    resolver.builtin_meus_def_id()
}

/// Return the registered `tuus` inbound view identity in this resolver.
///
/// `None` means its builtin slot was not installed, including when registration skipped an
/// existing type binding. This does not rediscover the identity by spelling or prove HIR injection.
#[must_use]
pub fn tuus_def_id(resolver: &Resolver) -> Option<DefId> {
    resolver.builtin_tuus_def_id()
}

/// Intern the bare `scrinium` struct type before applying a payload.
///
/// `def_id` must be the registered envelope identity in the analysis paired with `types`.
/// It is used unchecked; the returned ID belongs to `types`, not a global type namespace.
pub fn scrinium_type_id(types: &mut TypeTable, def_id: DefId) -> TypeId {
    types.intern(Type::Struct(def_id))
}

/// `scrinium<T>`: the frame envelope applied to one payload type. The
/// payload parameter is the injected struct's `T`, so `data` has type `T`
/// inside the applied frame. Supply the registered envelope definition and a payload ID from
/// `types`; the constructor interns both the base and application without validating either.
pub fn scrinium_payload_type_id(
    types: &mut TypeTable,
    def_id: DefId,
    payload_ty: TypeId,
) -> TypeId {
    let base = scrinium_type_id(types, def_id);
    types.intern(Type::Applied(
        base,
        vec![radix_types::AppliedArg::Type(payload_ty)],
    ))
}

/// The `status` enum type; `None` exactly when [`status_def_id`] is `None`
/// (its builtin slot was not installed).
///
/// The resolver and type table must describe the same analysis. `Some` interns a nominal enum
/// type; it does not imply that a matching HIR declaration was injected.
pub fn status_type_id(types: &mut TypeTable, resolver: &Resolver) -> Option<TypeId> {
    status_def_id(resolver).map(|def_id| types.intern(Type::Enum(def_id)))
}

/// The bare `sermo` carrier type (see [`sermo_typed_type_id`] for the
/// conversation-typed form).
///
/// The caller supplies the registered `sermo` definition for this analysis. No resolver lookup
/// or kind check occurs; the returned nominal ID is interned in `types`.
pub fn sermo_type_id(types: &mut TypeTable, def_id: DefId) -> TypeId {
    types.intern(Type::Struct(def_id))
}

/// `sermo<O, R>`: the conversation type keyed by what the caller sends (`O`,
/// the opener and any later `meus` frames) and what each item frame returns
/// (`R`).
///
/// The loose spelling `sermo` means `sermo<valor, valor>`, and that one
/// application is interned as the bare carrier itself, so the loose form has
/// exactly one `TypeId`: callers can compare against [`sermo_type_id`]
/// without knowing which spelling the source used. This normalization belongs to this helper;
/// it does not make arbitrary `Type::Applied` construction canonical. Supply a registered
/// `sermo` definition and opener/reply IDs from `types`; argument validity is not checked.
pub fn sermo_typed_type_id(
    types: &mut TypeTable,
    def_id: DefId,
    opener: TypeId,
    reply: TypeId,
) -> TypeId {
    let base = sermo_type_id(types, def_id);
    let value = types.primitive(Primitive::Value);
    if opener == value && reply == value {
        return base;
    }
    types.intern(Type::Applied(
        base,
        vec![
            radix_types::AppliedArg::Type(opener),
            radix_types::AppliedArg::Type(reply),
        ],
    ))
}

/// Static view of a conversation type: bare `sermo` or `sermo<O, R>`.
///
/// The caller must pass a type already resolved past inference; the
/// typecheck `sermo_route` helpers (the primary consumers) resolve inferred
/// types before classifying. Contained type IDs refer to the same type table as the input;
/// classification does not establish assignability, route provenance, or runtime support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SermoShape {
    /// Bare `sermo`, which means `sermo<valor, valor>`.
    Bare,
    /// An application with exactly two type arguments: `opener` is the sent payload (`O`),
    /// and `reply` is the received item payload (`R`). Both IDs belong to the inspected table;
    /// this shape alone does not establish whether a route or an annotation produced it.
    Typed { opener: TypeId, reply: TypeId },
}

/// Classify `ty` (already resolved past inference) as a conversation type.
///
/// Returns `None` when `ty` is not a conversation type at all — including an
/// applied form whose base is not the builtin `sermo`, or one whose
/// arguments are not exactly two type arguments. `sermo_def` must be the registered
/// conversation definition in the same analysis. No inference solving, alias expansion,
/// allocation, or diagnostics occur here.
///
/// # Panics
///
/// Panics if `ty`, or an inspected applied base, is out of bounds for `types`.
#[must_use]
pub fn sermo_shape(types: &TypeTable, sermo_def: DefId, ty: TypeId) -> Option<SermoShape> {
    match types.get(ty) {
        Type::Struct(def_id) if *def_id == sermo_def => Some(SermoShape::Bare),
        Type::Applied(base, args) => {
            if !matches!(types.get(*base), Type::Struct(def_id) if *def_id == sermo_def) {
                return None;
            }
            match args.as_slice() {
                [
                    radix_types::AppliedArg::Type(opener),
                    radix_types::AppliedArg::Type(reply),
                ] => Some(SermoShape::Typed {
                    opener: *opener,
                    reply: *reply,
                }),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Marker argument on a `meus<T>` view whose peer is a Faber handler.
///
/// A Faber-side handler cannot read later frames (two-way handlers are a
/// deferred feature), so `da` on such a view is a compile error. The marker
/// is the second applied argument that distinguishes the closed view. It is
/// typecheck-only: `passes::typecheck::finalize` erases the second argument from closed views
/// it canonicalizes. The sentinel is the table's `numquam` primitive, not a fresh payload type;
/// it does not validate whether a particular conversation is handler-backed.
#[must_use]
pub fn closed_meus_marker(types: &mut TypeTable) -> TypeId {
    types.primitive(Primitive::Never)
}

/// `meus<T>` whose outbound side is closed toward a Faber handler; see
/// [`closed_meus_marker`] for what the closure means.
///
/// Supply the registered `meus` definition and a payload ID from this table. This interns a
/// two-argument application `[payload, numquam]` without checking route provenance or payload
/// validity; typechecking owns whether further sends are permitted.
pub fn closed_meus_type_id(types: &mut TypeTable, meus_def: DefId, payload_ty: TypeId) -> TypeId {
    let base = types.intern(Type::Struct(meus_def));
    let marker = closed_meus_marker(types);
    types.intern(Type::Applied(
        base,
        vec![
            radix_types::AppliedArg::Type(payload_ty),
            radix_types::AppliedArg::Type(marker),
        ],
    ))
}

/// Erase the outer conversation-only arguments recognized by typecheck finalization.
///
/// An application whose nominal base matches registered `sermo` becomes its bare base,
/// regardless of argument count or kind. A registered `meus` application with exactly two
/// arguments keeps only its first argument; this does not check that the second is the closed
/// marker. Callers must provide already checked shapes from the same resolver/type-table pair.
/// This is not recursive: children and unrelated applications are not rebuilt here.
///
/// Returns `None` when no recognized outer erasure applies, including missing builtin slots;
/// that is not a type error. `Some` is either the existing base or an interned one-argument
/// application. No runtime conversion, diagnostic, or wire-format change occurs.
///
/// # Panics
///
/// Panics if `ty`, or an inspected applied base, is out of bounds for `types`.
#[must_use]
pub fn erase_conversation_type(
    types: &mut TypeTable,
    resolver: &Resolver,
    ty: TypeId,
) -> Option<TypeId> {
    let Type::Applied(base, args) = types.get(ty).clone() else {
        return None;
    };
    let Type::Struct(def_id) = types.get(base).clone() else {
        return None;
    };
    if Some(def_id) == sermo_def_id(resolver) {
        return Some(base);
    }
    if Some(def_id) == meus_def_id(resolver) && args.len() == 2 {
        return Some(types.intern(Type::Applied(base, vec![args[0]])));
    }
    None
}

/// `meus<T>` / `tuus<T>`: a directional half-stream view applied to one
/// payload type.
///
/// `view_def` must be the registered directional-view identity in the same analysis, and
/// `payload_ty` must belong to `types`. The nominal struct and single-argument application are
/// interned without checking the view kind or payload; the returned ID belongs to this table.
pub fn directional_view_payload_type_id(
    types: &mut TypeTable,
    view_def: DefId,
    payload_ty: TypeId,
) -> TypeId {
    let base = types.intern(Type::Struct(view_def));
    types.intern(Type::Applied(
        base,
        vec![radix_types::AppliedArg::Type(payload_ty)],
    ))
}

/// Conservatively decide whether parsed syntax requires frame registration and HIR shells.
///
/// Recognizes `ad` expressions, canonical or locale-bound `meus`/`tuus` member names, and named
/// or final qualified type segments spelling `sermo`, `scrinium`, `meus`, `tuus`, `channel`,
/// `frame`, `send`, or `recv`. A locale pack additionally recognizes any of its frame type
/// bindings. The lifecycle name `status` is not hard-coded here and has no dedicated
/// `FrameTypeKind` binding, so that name alone does not request the enum in the standard packs.
/// `None` disables pack-specific recognition.
///
/// A top-level import whose path is exactly `norma:db` requests shells even without explicit
/// frame syntax, because imported database values carry compiler frame leases. This check
/// precedes traversal. The remaining scan is syntactic, not resolved-use analysis: matching
/// spellings can over-approximate actual use, and aliases are not expanded.
///
/// The program and interner must belong to the same parse. Source is not mutated, and no
/// diagnostic is emitted. Returns `true` on the first match or on an incomplete depth-limited
/// walk; the scan retains only that a depth refusal occurred, not its details. Returns
/// `false` only when the scan finishes without a recognized use or depth refusal.
#[must_use]
///
/// `locale_pack` supplies reader spellings of the sermo view methods
/// (`s.receive<T>()` under en is `s.tuus<T>()`) and of the type names; member
/// names are not canonicalized before semantic analysis, so both spellings
/// must be recognized here.
///
/// # Panics
///
/// Panics if an inspected syntax symbol is out of bounds for `interner`.
pub fn program_needs_frame_types(
    program: &radix_syntax::Program,
    interner: &Interner,
    locale_pack: Option<&crate::locale::LocalePack>,
) -> bool {
    use radix_syntax::{
        DepthExceeded, ExprKind, Program, StmtKind, Visitor, walk_stmt, walk_type_expr,
    };

    /// First-match scanner: `found` latches at the first frame use so the
    /// walk can stop early instead of visiting the whole program.
    struct FrameUsageVisitor<'a> {
        interner: &'a Interner,
        locale_pack: Option<&'a crate::locale::LocalePack>,
        found: bool,
        /// Whether the walker refused to enter a depth-limited node.
        depth_exceeded: bool,
    }

    impl FrameUsageVisitor<'_> {
        /// Stop at the first recognized use; depth refusal is retained for a conservative result.
        fn scan(&mut self, program: &Program) {
            for stmt in &program.statements {
                self.visit_stmt(stmt);
                if self.found {
                    break;
                }
            }
        }
    }

    impl Visitor for FrameUsageVisitor<'_> {
        fn on_depth_exceeded(&mut self, _exceeded: DepthExceeded) {
            self.depth_exceeded = true;
        }

        fn visit_stmt(&mut self, stmt: &radix_syntax::Stmt) {
            if self.found {
                return;
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &radix_syntax::Expr) {
            if self.found {
                return;
            }
            if matches!(&expr.kind, ExprKind::Route(_)) {
                self.found = true;
                return;
            }
            if let ExprKind::Member(member) = &expr.kind {
                let name = self.interner.resolve(member.member.name);
                let pack_view = self
                    .locale_pack
                    .and_then(|pack| pack.type_binding_kind(name));
                if matches!(
                    BuiltinTypeHead::from_canonical_name(name),
                    Some(BuiltinTypeHead::SendView | BuiltinTypeHead::ReceiveView)
                ) || matches!(
                    pack_view,
                    Some(crate::locale::TypeBindingKind::Frame(
                        crate::locale::FrameTypeKind::Meus | crate::locale::FrameTypeKind::Tuus
                    ))
                ) {
                    self.found = true;
                    return;
                }
            }
            radix_syntax::walk_expr(self, expr);
        }

        fn visit_type_expr(&mut self, ty: &radix_syntax::TypeExpr) {
            if self.found {
                return;
            }
            let spelling = match &ty.kind {
                radix_syntax::TypeExprKind::Named(name, _) => {
                    Some(self.interner.resolve(name.name))
                }
                radix_syntax::TypeExprKind::Qualified(path, _) => {
                    path.last().map(|name| self.interner.resolve(name.name))
                }
                _ => None,
            };
            let pack_frame = spelling.and_then(|name| {
                self.locale_pack
                    .and_then(|pack| pack.type_binding_kind(name))
            });
            let typed_frame = ty
                .builtin_head
                .map(BuiltinTypeHead::from_syntax)
                .is_some_and(BuiltinTypeHead::is_frame_carrier_or_view);
            if typed_frame
                || spelling.is_some_and(|name| {
                    BuiltinTypeHead::from_canonical_name(name)
                        .is_some_and(BuiltinTypeHead::is_frame_carrier_or_view)
                        || matches!(name, "channel" | "frame" | "send" | "recv")
                })
                || matches!(pack_frame, Some(crate::locale::TypeBindingKind::Frame(_)))
            {
                self.found = true;
                return;
            }
            walk_type_expr(self, ty);
        }
    }

    // `norma:db` values own private compiler frame leases. Their imported
    // signatures need the frame HIR shells for MIR ownership classification,
    // even when consumer code does not spell `channel`/`sermo` itself. Do not
    // infer that need from resolver registration alone: package interfaces
    // may be present without the consumer importing this API.
    if program.statements.iter().any(|stmt| {
        matches!(
            &stmt.kind,
            StmtKind::Import(import) if matches!(interner.resolve(import.path), "norma:db" | "faber:db")
        )
    }) {
        return true;
    }

    let mut visitor = FrameUsageVisitor {
        interner,
        locale_pack,
        found: false,
        depth_exceeded: false,
    };
    visitor.scan(program);
    visitor.found || visitor.depth_exceeded
}

/// Append HIR declarations for registered frame types, without running a usage scan.
///
/// The gateway must decide whether the program needs shells, using the same scan as at
/// registration. With coherent resolver/table/interner state, appends in the fixed order
/// `status`, `scrinium`, `sermo`, `meus`, `tuus`. Each helper skips an absent builtin slot or
/// an item whose definition ID already exists; missing slots may therefore produce only a
/// subset of the declarations, without diagnostics. Existing items are not shape-validated.
///
/// Type and variant IDs reuse registration rows; fields and generic parameters receive fresh
/// ordinary resolver IDs. Every item uses default spans and `HirId(0)`, with no presentation
/// anchor. This is declaration synthesis before typechecking, not a fully typed-HIR guarantee.
pub fn inject_hir_items(
    items: &mut Vec<HirItem>,
    resolver: &mut Resolver,
    types: &mut TypeTable,
    interner: &mut Interner,
) {
    // Emit the lifecycle enum before the envelope that refers to it, preserving a stable
    // dependency-first declaration order for downstream consumers.
    inject_status(items, resolver, types, interner);
    inject_scrinium(items, resolver, types, interner);
    inject_sermo(items, resolver, types, interner);
    inject_directional_view(items, resolver, types, interner, MEUS_NAME, meus_def_id);
    inject_directional_view(items, resolver, types, interner, TUUS_NAME, tuus_def_id);
}

/// Append the `scrinium<T>` struct: the envelope fields with `data: T`, and
/// `status` typed through the registered builtin (fallback `ignotum` only
/// if `status` was somehow never registered).
fn inject_scrinium(
    items: &mut Vec<HirItem>,
    resolver: &mut Resolver,
    types: &mut TypeTable,
    interner: &mut Interner,
) {
    let Some(def_id) = scrinium_def_id(resolver) else {
        return;
    };
    if items.iter().any(|item| item.def_id == def_id) {
        return;
    }

    let mut fields = Vec::new();
    let payload_param = interner.intern("T");
    for (field_name, field_ty) in SCRINIUM_FIELDS {
        let sponte = scrinium_field_sponte(field_name);
        let ty = if *field_name == "data" {
            types.intern(Type::Param(payload_param))
        } else {
            field_ty(types, resolver)
        };
        fields.push(HirField {
            def_id: resolver.fresh_def_id(),
            name: interner.intern(field_name),
            ty,
            sponte,
            modifier: None,
            annotations: Vec::new(),
            init: None,
            span: Span::default(),
        });
    }

    items.push(HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id,
        kind: HirItemKind::Struct(HirStruct {
            name: interner.intern(SCRINIUM_NAME),
            type_params: vec![radix_hir::HirTypeParam {
                domain: None,
                def_id: resolver.fresh_def_id(),
                kind: radix_syntax::GenericParamKind::Type,
                name: payload_param,
                span: Span::default(),
                constraint: radix_hir::HirTypeParamConstraint::Any,
                default: None,
            }],
            fields,
            methods: Vec::new(),
            implements: Vec::new(),
        }),
        span: Span::default(),
    });
}

/// Append the `status` enum, rebuilding its variants from the registered
/// rows so declaration order is preserved exactly as registered.
fn inject_status(
    items: &mut Vec<HirItem>,
    resolver: &mut Resolver,
    _types: &mut TypeTable,
    interner: &mut Interner,
) {
    let Some(def_id) = status_def_id(resolver) else {
        return;
    };
    if items.iter().any(|item| item.def_id == def_id) {
        return;
    }

    let variants = resolver
        .builtin_status_variants(def_id)
        .into_iter()
        .map(|(variant_def, name)| HirVariant {
            def_id: variant_def,
            name,
            fields: Vec::new(),
            span: Span::default(),
        })
        .collect();

    items.push(HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id,
        kind: HirItemKind::Enum(HirEnum {
            name: interner.intern(STATUS_NAME),
            type_params: Vec::new(),
            commune_fields: Vec::new(),
            variants,
        }),
        span: Span::default(),
    });
}

/// Append the payload-generic struct for one directional view (`meus<T>` or
/// `tuus<T>`). No fields: the payload exists only at the type level.
fn inject_directional_view(
    items: &mut Vec<HirItem>,
    resolver: &mut Resolver,
    _types: &mut TypeTable,
    interner: &mut Interner,
    name: &str,
    def_id_lookup: fn(&Resolver) -> Option<DefId>,
) {
    let Some(def_id) = def_id_lookup(resolver) else {
        return;
    };
    if items.iter().any(|item| item.def_id == def_id) {
        return;
    }
    let payload_param = interner.intern("T");
    items.push(HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id,
        kind: HirItemKind::Struct(HirStruct {
            name: interner.intern(name),
            type_params: vec![radix_hir::HirTypeParam {
                domain: None,
                def_id: resolver.fresh_def_id(),
                kind: radix_syntax::GenericParamKind::Type,
                name: payload_param,
                span: Span::default(),
                constraint: radix_hir::HirTypeParamConstraint::Any,
                default: None,
            }],
            fields: Vec::new(),
            methods: Vec::new(),
            implements: Vec::new(),
        }),
        span: Span::default(),
    });
}

/// Append the bare `sermo` carrier struct: no fields and no type
/// parameters. Conversation typing is compile-time-only — finalization
/// erases conversation applications it canonicalizes. Keeping the shell non-generic makes
/// those erased types refer to an ordinary nominal declaration.
fn inject_sermo(
    items: &mut Vec<HirItem>,
    resolver: &mut Resolver,
    _types: &mut TypeTable,
    interner: &mut Interner,
) {
    let Some(def_id) = sermo_def_id(resolver) else {
        return;
    };
    if items.iter().any(|item| item.def_id == def_id) {
        return;
    }

    items.push(HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id,
        kind: HirItemKind::Struct(HirStruct {
            name: interner.intern(SERMO_NAME),
            type_params: Vec::new(),
            fields: Vec::new(),
            methods: Vec::new(),
            implements: Vec::new(),
        }),
        span: Span::default(),
    });
}

// Focused tests cover conservative scanning, namespace coexistence, and shell injection gates.
#[cfg(test)]
#[path = "frame_usage_budget_test.rs"]
mod frame_usage_budget_test;
