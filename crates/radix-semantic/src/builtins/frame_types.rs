//! Compiler-owned frame stream types (`scrinium`, `status`, `sermo`, `meus`,
//! `tuus`).
//!
//! The frame stream surface — streaming an `ad` endpoint, exchanging frames
//! through a conversation — is compiler-owned, so its types are builtins
//! rather than library declarations. This module registers the five types
//! in the resolver (only when the program needs them; the gateway is
//! [`program_needs_frame_types`]) and injects the matching HIR items at
//! lowering, again gated on the same scan. It also owns the type-constructor
//! helpers (`scrinium<T>`, `sermo<O, R>`, the directional views) that
//! resolution, typechecking, and lowering share, so every phase spells a
//! frame type the same way.
//!
//! What deliberately lives elsewhere: the semantic rules for streaming and
//! conversation typing (the typecheck passes), lowering and codegen of frame
//! operations (the MIR and codegen crates), and the reader spellings of the
//! type names (the locale packs; the constants here are the canonical
//! names).
//!
//! Failure policy: registration and injection emit no diagnostics and touch
//! nothing but the shared resolver, type table, and interner. Every
//! registration is guarded by a type-namespace lookup, so the functions are
//! idempotent and never shadow an existing binding. Registration must keep
//! its side effects in release builds too — see the note on
//! `define_builtin_symbol`.

use crate::{Primitive, Resolver, SymbolKind, Type, TypeId, TypeTable};
use radix_hir::{DefId, HirEnum, HirField, HirId, HirItem, HirItemKind, HirStruct, HirVariant};
use radix_lexer::{Interner, Span};

/// Canonical names of the five frame types.
///
/// Reader locale packs may surface other spellings (`channel` for `sermo`
/// under `en`); these constants are the resolver and HIR identities.
const SCRINIUM_NAME: &str = "scrinium";
const STATUS_NAME: &str = "status";
const SERMO_NAME: &str = "sermo";
const MEUS_NAME: &str = "meus";
const TUUS_NAME: &str = "tuus";

/// WHY: alias keeps the field-table signature readable; the function-pointer
/// type is structural and reused across every builtin frame field. Taking
/// `&Resolver` (not just `&mut TypeTable`) lets a field pick a
/// registration-dependent type, which `status` needs.
type FieldTypeFn = fn(&mut TypeTable, &Resolver) -> TypeId;

/// The `scrinium` envelope fields, in declaration order.
///
/// Order and length are load-bearing beyond this table: the typecheck
/// collector reads the registered field symbols back and zips them against
/// its own parallel name/type arrays, so a row added, removed, or reordered
/// here must be mirrored there or the struct silently typechecks with the
/// wrong field types. `data` is typed `T` at injection; the closure here
/// supplies the resolution-time view. Nullable envelope fields are unions
/// with `nihil` rather than optional types at this level.
const SCRINIUM_FIELDS: &[(&str, FieldTypeFn)] = &[
    ("id", |types, _| types.primitive(Primitive::Textus)),
    ("parent_id", |types, _| {
        let textus = types.primitive(Primitive::Textus);
        let nihil = types.primitive(Primitive::Nihil);
        types.intern(Type::Union(vec![textus, nihil]))
    }),
    ("call", |types, _| types.primitive(Primitive::Ascii)),
    ("status", |types, resolver| {
        status_type_id(types, resolver).unwrap_or_else(|| types.primitive(Primitive::Ignotum))
    }),
    ("data", |types, _| types.primitive(Primitive::Valor)),
    ("created_ms", |types, _| types.primitive(Primitive::Numerus)),
    ("from", |types, _| {
        let textus = types.primitive(Primitive::Textus);
        let nihil = types.primitive(Primitive::Nihil);
        types.intern(Type::Union(vec![textus, nihil]))
    }),
    ("trace", |types, _| {
        let valor = types.primitive(Primitive::Valor);
        let nihil = types.primitive(Primitive::Nihil);
        types.intern(Type::Union(vec![valor, nihil]))
    }),
];

fn define_builtin_symbol(resolver: &mut Resolver, symbol: crate::Symbol) {
    // The registration is a side effect: it must happen in every profile. A
    // `debug_assert!` around the call itself compiles the whole expression out
    // of release builds, which once dropped every builtin frame symbol
    // (`sermo`, `scrinium`, `status`, `meus`, `tuus`) and made release reject
    // programs a debug build accepts.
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
/// Only `status` and `data` are required; the remaining envelope attributes
/// are optional. The typecheck collector consults this row when it builds
/// the builtin struct-field table (optional fields also receive the
/// `Option<T>` carrier there, because the LLVM lane lays nullable fields out
/// that way).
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
/// key on; without registration those answer `None`/bare types.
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
/// builtin; see the invariant note on [`SCRINIUM_FIELDS`].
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

/// The builtin `scrinium` definition id, when the frame types were
/// registered.
#[must_use]
pub fn scrinium_def_id(resolver: &Resolver) -> Option<DefId> {
    resolver.builtin_scrinium_def_id()
}

/// The builtin `status` definition id, when the frame types were registered.
#[must_use]
pub fn status_def_id(resolver: &Resolver) -> Option<DefId> {
    resolver.builtin_status_def_id()
}

/// The builtin `sermo` definition id, when the frame types were registered.
#[must_use]
pub fn sermo_def_id(resolver: &Resolver) -> Option<DefId> {
    resolver.builtin_sermo_def_id()
}

/// The builtin `meus` definition id, when the frame types were registered.
#[must_use]
pub fn meus_def_id(resolver: &Resolver) -> Option<DefId> {
    resolver.builtin_meus_def_id()
}

/// The builtin `tuus` definition id, when the frame types were registered.
#[must_use]
pub fn tuus_def_id(resolver: &Resolver) -> Option<DefId> {
    resolver.builtin_tuus_def_id()
}

/// The bare `scrinium` struct type, before a payload is applied.
pub fn scrinium_type_id(types: &mut TypeTable, def_id: DefId) -> TypeId {
    types.intern(Type::Struct(def_id))
}

/// `scrinium<T>`: the frame envelope applied to one payload type. The
/// payload parameter is the injected struct's `T`, so `data` has type `T`
/// inside the applied frame.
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
/// (frame types not registered).
pub fn status_type_id(types: &mut TypeTable, resolver: &Resolver) -> Option<TypeId> {
    status_def_id(resolver).map(|def_id| types.intern(Type::Enum(def_id)))
}

/// The bare `sermo` carrier type (see [`sermo_typed_type_id`] for the
/// conversation-typed form).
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
/// without knowing which spelling the source used.
pub fn sermo_typed_type_id(
    types: &mut TypeTable,
    def_id: DefId,
    opener: TypeId,
    reply: TypeId,
) -> TypeId {
    let base = sermo_type_id(types, def_id);
    let valor = types.primitive(Primitive::Valor);
    if opener == valor && reply == valor {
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
/// types before classifying.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SermoShape {
    /// Bare `sermo`, which means `sermo<valor, valor>`.
    Bare,
    /// `sermo<O, R>` from a Faber route or a written annotation.
    Typed { opener: TypeId, reply: TypeId },
}

/// Classify `ty` (already resolved past inference) as a conversation type.
///
/// Returns `None` when `ty` is not a conversation type at all — including an
/// applied form whose base is not the builtin `sermo`, or one whose
/// arguments are not exactly two type arguments.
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
/// typecheck-only: finalization erases it, and no backend ever sees it.
#[must_use]
pub fn closed_meus_marker(types: &mut TypeTable) -> TypeId {
    types.primitive(Primitive::Numquam)
}

/// `meus<T>` whose outbound side is closed toward a Faber handler; see
/// [`closed_meus_marker`] for what the closure means.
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

/// Compile-time-only erasure of conversation typing.
///
/// `sermo<O, R>` becomes the bare `sermo` carrier and a closed two-argument
/// `meus` application becomes plain `meus<T>`: the wire format is unchanged
/// by conversation typing, so every backend keeps matching the shapes it
/// already knows. Returns `None` when `ty` needs no erasure (not an applied
/// conversation type).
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

/// Return whether the parsed program needs the frame types registered.
///
/// The scan looks for a stream expression (`ad`), a `meus`/`tuus` member
/// view, a type position naming any frame type — canonical, historical
/// English, or reader-locale spelling — and, before any of that, an import
/// of `norma:db`, whose values own private compiler frame leases even when
/// the consumer never spells a frame type itself.
///
/// Answers fail-closed: if the walker refuses to descend past its depth
/// limit the scan is incomplete, so the builtins are registered rather than
/// reporting "not used" for a subtree that was never read. The refused depth
/// is recorded on the visitor for callers that can report it.
#[must_use]
///
/// `locale_pack` supplies reader spellings of the sermo view methods
/// (`s.recv<T>()` under en is `s.tuus<T>()`) and of the type names; member
/// names are not canonicalized before semantic analysis, so both spellings
/// must be recognized here.
pub fn program_needs_frame_types(
    program: &radix_syntax::Program,
    interner: &Interner,
    locale_pack: Option<&crate::locale::LocalePack>,
) -> bool {
    use radix_syntax::{
        DepthExceeded, ExprKind, Program, StmtKind, Visitor, walk_stmt, walk_type_expr,
    };

    // `norma:db` values own private compiler frame leases. Their imported
    // signatures need the frame HIR shells for MIR ownership classification,
    // even when consumer code does not spell `channel`/`sermo` itself. Do not
    // infer that need from resolver registration alone: package interfaces
    // may be present without the consumer importing this API.
    if program.statements.iter().any(|stmt| {
        matches!(&stmt.kind, StmtKind::Import(import) if interner.resolve(import.path) == "norma:db")
    }) {
        return true;
    }

    /// First-match scanner: `found` latches at the first frame use so the
    /// walk can stop early instead of visiting the whole program.
    struct FrameUsageVisitor<'a> {
        interner: &'a Interner,
        locale_pack: Option<&'a crate::locale::LocalePack>,
        found: bool,
        /// Depth the walker refused to enter, if it stopped short.
        depth_exceeded: Option<DepthExceeded>,
    }

    impl FrameUsageVisitor<'_> {
        /// Walk the program, stopping at the first `ad`/`meus`/`tuus` use.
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
        fn on_depth_exceeded(&mut self, exceeded: DepthExceeded) {
            self.depth_exceeded = Some(exceeded);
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
            if matches!(&expr.kind, ExprKind::Ad(_)) {
                self.found = true;
                return;
            }
            if let ExprKind::Member(member) = &expr.kind {
                let name = self.interner.resolve(member.member.name);
                let pack_view = self
                    .locale_pack
                    .and_then(|pack| pack.type_binding_kind(name));
                if matches!(name, "meus" | "tuus")
                    || matches!(
                        pack_view,
                        Some(crate::locale::TypeBindingKind::Frame(
                            crate::locale::FrameTypeKind::Meus | crate::locale::FrameTypeKind::Tuus
                        ))
                    )
                {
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
            if spelling.is_some_and(|name| {
                matches!(
                    name,
                    "sermo" | "scrinium" | "meus" | "tuus" | "channel" | "frame" | "send" | "recv"
                )
            }) || matches!(pack_frame, Some(crate::locale::TypeBindingKind::Frame(_)))
            {
                self.found = true;
                return;
            }
            walk_type_expr(self, ty);
        }
    }

    let mut visitor = FrameUsageVisitor {
        interner,
        locale_pack,
        found: false,
        depth_exceeded: None,
    };
    visitor.scan(program);
    visitor.found || visitor.depth_exceeded.is_some()
}

/// Append the builtin frame type items to lowered HIR when the program
/// uses them.
///
/// The same needs-scan gates injection and registration. Injection order is
/// fixed — `status`, `scrinium`, `sermo`, `meus`, `tuus` — and each item is
/// skipped when the list already carries its definition id, so a repeated
/// injection cannot duplicate an item.
pub fn inject_hir_items(
    items: &mut Vec<HirItem>,
    resolver: &mut Resolver,
    types: &mut TypeTable,
    interner: &mut Interner,
) {
    // WHY: `status` must precede `scrinium` in generated Rust so derived impls
    // and smoke compiles see the enum before the struct that references it.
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
                def_id: resolver.fresh_def_id(),
                kind: radix_syntax::GenericParamKind::Typus,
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
                def_id: resolver.fresh_def_id(),
                kind: radix_syntax::GenericParamKind::Typus,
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
/// erases the applied forms, so the backends only ever meet this bare
/// carrier.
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

// In-file pin for the scan above.
#[cfg(test)]
#[path = "frame_usage_budget_test.rs"]
mod frame_usage_budget_test;
