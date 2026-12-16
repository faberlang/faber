//! Registration and HIR synthesis for the built-in fault unions (implicit prelude).
//!
//! The canonical shape of the five families lives in the embedded source
//! `runtime/faults.fab` (`include_str!`): one non-generic union per built-in
//! family (`ConversioFault`, `IndexFault`, `MapFault`, `RangeFault`,
//! `ArithmeticaFault`), whose variants carry only compile-time-constant
//! per-site facts (today: `string` fields on `ConversioFault`). This module
//! reads that shape and follows the `trapped` precedent: registration runs
//! before user declaration collection, an existing type binding for a family
//! name wins and skips that family, and variant names live only in the
//! per-union namespace (`define_builtin_variant`), never as bare lexical
//! names. `lower` injects a family's HIR enum item at the end of lowering
//! when the program names it; conversions also seed `ConversioFault` so its
//! identity is available without a spelling. The gate is a conservative syntax
//! scan over statements, expressions, types, and patterns, like `forma`'s.
//!
//! The embedded source is compiler-owned, and its reader below accepts
//! exactly the documented shape: `union <Name> { <Variant> [, …] }` with
//! optional `{ <type> <field> … }` payloads, `#` line comments, and `@`
//! annotation words outside union bodies. Field types resolve through the
//! primitive registry plus the English `string` row; an unresolvable field
//! spelling reads as no payload rather than failing analysis. The unit tests
//! pin the whole read-back shape, so a file edit the reader cannot follow
//! fails in tests instead of drifting silently. Registration and injection
//! create symbols with default spans and no diagnostics; see `builtins` for
//! the phase gateway.

use radix_hir::{DefId, HirEnum, HirId, HirItem, HirItemKind, HirVariant, HirVariantField};
use radix_lexer::{Interner, Span};
use radix_types::Primitive;
use serde::{Deserialize, Serialize};

use crate::{Resolver, TypeId, TypeTable};

/// Embedded canonical source of the built-in fault families.
/// Public source exports must include `runtime/faults.fab` at this relative path.
const FAULTS_SOURCE: &str = include_str!("../../../../runtime/faults.fab");

/// The five built-in fault families, in declaration order.
///
/// Locale packs surface other reader spellings (en `ConversionFault` /
/// `ArithmeticFault`); these are the names used in resolver and HIR identities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FaultFamilyKind {
    /// Failed or unfittable conversion (`ConversioFault`).
    Conversio,
    /// Bound that does not address the collection (`IndexFault`).
    Index,
    /// Keyed or bounded collection broken in use (`MapFault`).
    Map,
    /// Range or interval that cannot yield members (`RangeFault`).
    Range,
    /// Integer arithmetic that cannot produce a value (`ArithmeticaFault`).
    Arithmetica,
}

impl FaultFamilyKind {
    /// Every family, in declaration order.
    pub const ALL: [Self; 5] = [
        Self::Conversio,
        Self::Index,
        Self::Map,
        Self::Range,
        Self::Arithmetica,
    ];

    /// Canonical Latin spelling (the registered union name).
    #[must_use]
    pub const fn latin(self) -> &'static str {
        match self {
            Self::Conversio => "ConversioFault",
            Self::Index => "IndexFault",
            Self::Map => "MapFault",
            Self::Range => "RangeFault",
            Self::Arithmetica => "ArithmeticaFault",
        }
    }
}

/// One variant of a [`FamilyShape`], as read from the embedded source.
struct VariantShape {
    /// Declared variant name.
    name: &'static str,
    /// Payload fields in declaration order; empty for a bare variant.
    fields: Vec<(&'static str, Primitive)>,
}

/// One fault union as read from the embedded source.
struct FamilyShape {
    /// Which family the union declares.
    kind: FaultFamilyKind,
    /// Variants in declaration order.
    variants: Vec<VariantShape>,
}

/// Read and cache the embedded fault source into family shapes.
fn families() -> &'static [FamilyShape] {
    static FAMILIES: std::sync::OnceLock<Vec<FamilyShape>> = std::sync::OnceLock::new();
    FAMILIES.get_or_init(read_families)
}

/// Read the embedded fault source into family shapes.
///
/// Tolerant of comments, blank lines, annotations, and whitespace; strict
/// inside union bodies. Unparseable residue yields fewer families, and the
/// tests pin the full expected shape.
#[must_use]
fn read_families() -> Vec<FamilyShape> {
    let tokens = tokenize(FAULTS_SOURCE);
    let mut families = Vec::new();
    let mut cursor = 0usize;
    while cursor < tokens.len() {
        if tokens[cursor] != "union" {
            // Annotation words, stray commas, and anything outside a union
            // body are skipped; union parsing itself is strict.
            cursor += 1;
            continue;
        }
        cursor += 1;
        let Some(name) = tokens.get(cursor).copied() else {
            break;
        };
        let Some(kind) = FaultFamilyKind::ALL.into_iter().find(|k| k.latin() == name) else {
            cursor += 1;
            continue;
        };
        cursor += 1;
        let Some(open) = tokens.get(cursor) else {
            break;
        };
        if *open != "{" {
            continue;
        }
        cursor += 1;
        let (variants, next) = read_variants(&tokens, cursor);
        cursor = next;
        families.push(FamilyShape { kind, variants });
    }
    families
}

/// Split the source into word and punctuation tokens, dropping `#` comments.
fn tokenize(source: &'static str) -> Vec<&'static str> {
    let mut tokens = Vec::new();
    let mut start = None;
    let mut chars = source.char_indices().peekable();
    while let Some((index, character)) = chars.next() {
        match character {
            '#' => {
                if let Some(word) = start.take() {
                    tokens.push(&source[word..index]);
                }
                for (_, rest) in chars.by_ref() {
                    if rest == '\n' {
                        break;
                    }
                }
            }
            '{' | '}' | ',' | '@' => {
                if let Some(word) = start.take() {
                    tokens.push(&source[word..index]);
                }
                tokens.push(&source[index..index + character.len_utf8()]);
            }
            character if character.is_whitespace() => {
                if let Some(word) = start.take() {
                    tokens.push(&source[word..index]);
                }
            }
            _ => {
                start.get_or_insert(index);
            }
        }
    }
    if let Some(word) = start {
        tokens.push(&source[word..]);
    }
    tokens
}

/// Read union variants until the union's closing brace.
///
/// Returns the variants and the cursor just past the closing brace; an
/// unterminated body returns what was read and ends the scan.
fn read_variants(tokens: &[&'static str], mut cursor: usize) -> (Vec<VariantShape>, usize) {
    let mut variants = Vec::new();
    while let Some(token) = tokens.get(cursor).copied() {
        match token {
            "}" => return (variants, cursor + 1),
            "," => cursor += 1,
            name => {
                cursor += 1;
                let mut fields = Vec::new();
                if tokens.get(cursor).copied() == Some("{") {
                    cursor += 1;
                    while let Some(field) = tokens.get(cursor).copied() {
                        match field {
                            "}" => {
                                cursor += 1;
                                break;
                            }
                            "," => cursor += 1,
                            type_word => {
                                cursor += 1;
                                let field_name = tokens.get(cursor).copied();
                                if let (Some(field_name), Some(primitive)) =
                                    (field_name, primitive_for(type_word))
                                    && field_name.chars().all(|character| {
                                        character.is_alphanumeric() || character == '_'
                                    })
                                {
                                    fields.push((field_name, primitive));
                                    cursor += 1;
                                }
                            }
                        }
                    }
                }
                variants.push(VariantShape { name, fields });
            }
        }
    }
    (variants, cursor)
}

/// Resolve a declared field-type spelling to its semantic primitive.
///
/// The registry owns the canonical Latin rows; the embedded source may also
/// spell the English surface (`string`). Anything else reads as no payload.
fn primitive_for(type_word: &str) -> Option<Primitive> {
    match type_word {
        "string" => Some(Primitive::String),
        other => Primitive::from_name(other),
    }
}

/// Return `true` when `interner` contains any built-in fault family's canonical spelling.
///
/// Because lexing/parsing interns every identifier (and normalizes localized type spellings
/// such as `ConversionFault` to `ConversioFault`), a program whose `interner` lacks all five
/// family spellings cannot reference any built-in fault union.
#[must_use]
pub fn program_may_use_faults(interner: &Interner) -> bool {
    FaultFamilyKind::ALL
        .into_iter()
        .any(|kind| interner.lookup(kind.latin()).is_some())
}

/// Register the five built-in fault unions in the resolver.
///
/// Call with coherent analysis tables before user declaration collection, like
/// [`crate::builtins::trapped::register`]. A family whose name already has a
/// type binding is left untouched, without variants or injection — a user
/// declaration collected later competes under the ordinary duplicate rules,
/// exactly as for `trapped`. Registration is idempotent. Variant failures
/// emit no diagnostics and are not rolled back.
///
/// # Panics
///
/// In debug builds, panics if defining a family fails or a variant name is
/// already registered under the fresh parent.
pub fn register(resolver: &mut Resolver, types: &mut TypeTable, interner: &mut Interner) {
    for kind in FaultFamilyKind::ALL {
        register_family(resolver, types, interner, kind);
    }
}

/// Register one compiler-owned family without reserving unrelated names.
pub(crate) fn register_family(
    resolver: &mut Resolver,
    types: &mut TypeTable,
    interner: &mut Interner,
    kind: FaultFamilyKind,
) {
    if let Some(shape) = families().iter().find(|shape| shape.kind == kind) {
        let name = interner.intern(shape.kind.latin());
        if resolver.lookup_type(name).is_some() {
            return;
        }
        let def_id = resolver.fresh_builtin_def_id();
        let defined = resolver.define(crate::Symbol {
            def_id,
            name,
            kind: crate::SymbolKind::Enum,
            ty: Some(types.intern(crate::Type::Enum(def_id))),
            mutable: false,
            span: Span::default(),
        });
        if defined.is_err() {
            debug_assert!(
                defined.is_ok(),
                "builtin fault family registers exactly once"
            );
            return;
        }
        for variant in &shape.variants {
            let defined = resolver.define_builtin_variant(
                def_id,
                interner.intern(variant.name),
                Span::default(),
            );
            debug_assert!(
                defined.is_some(),
                "builtin fault family defines each variant exactly once"
            );
        }
    }
}

/// The interned union type of one registered family.
///
/// Sink sites call this to deliver a family into an accumulating trap hole.
/// `None` means registration skipped the family (a user declaration owns the
/// name), so the caller keeps its ordinary channel type. Shares the
/// builtin-range identity lookup with [`def_id`]; `interner` must be the
/// resolver's analysis interner.
#[must_use]
pub fn family_type(
    resolver: &Resolver,
    types: &mut TypeTable,
    interner: &Interner,
    kind: FaultFamilyKind,
) -> Option<TypeId> {
    let def_id = def_id(resolver, interner, kind)?;
    Some(types.intern(crate::Type::Enum(def_id)))
}

/// Lookup the builtin definition id of one family.
///
/// Re-derives the id from the type namespace and keeps only builtin ids, so a
/// user-declared type that happens to be named like a family — possible only
/// when registration skipped that family — is not mistaken for the builtin.
/// `None` means the namespace supplies no builtin-range identity. `interner`
/// must be the resolver's analysis interner.
#[must_use]
pub fn def_id(resolver: &Resolver, interner: &Interner, kind: FaultFamilyKind) -> Option<DefId> {
    let name = interner.lookup(kind.latin())?;
    resolver
        .lookup_type(name)
        .filter(|def_id| def_id.is_builtin())
}

/// Concrete conversion channels accept the canonical member through aliases.
/// Only a standalone legacy channel opts into text delivery.
pub(crate) fn accepts_conversion(
    types: &TypeTable,
    channel: TypeId,
    family: Option<DefId>,
) -> bool {
    use crate::Type;
    let mut pending = vec![(channel, true)];
    let mut seen = std::collections::HashSet::new();
    while let Some((ty, standalone)) = pending.pop() {
        if !seen.insert(ty) {
            continue;
        }
        match types.get(ty) {
            Type::Alias(_, inner) => pending.push((*inner, standalone)),
            Type::Union(members) => pending.extend(members.iter().map(|ty| (*ty, false))),
            Type::Enum(def) if Some(*def) == family => return true,
            Type::Primitive(Primitive::String | Primitive::Unknown) if standalone => return true,
            _ => {}
        }
    }
    false
}

/// Which families the parsed program needs, in [`FaultFamilyKind::ALL`] order.
///
/// A spelling counts anywhere the syntax walker visits identifier, type, and
/// pattern positions: statements, expressions, written types, and discerne
/// arms. Any conversion also seeds `ConversioFault`. Member names
/// (`expr.ConversioFault`) are excluded, as in the `forma` scan. An incomplete
/// walk is fail-closed: every family counts as named, so
/// no subtree that was never read can suppress its declaration.
#[must_use]
pub(crate) fn family_usage(
    program: &radix_syntax::Program,
    interner: &Interner,
) -> [bool; FaultFamilyKind::ALL.len()] {
    use radix_syntax::{DepthExceeded, ExprKind, Visitor, walk_expr, walk_stmt, walk_type_expr};

    struct FaultUsageVisitor {
        names: [Option<radix_lexer::Symbol>; FaultFamilyKind::ALL.len()],
        found: [bool; FaultFamilyKind::ALL.len()],
        /// Pointers to member-name identifiers, which never name a family.
        member_names: std::collections::HashSet<*const radix_syntax::Ident>,
        depth_exceeded: bool,
    }

    impl FaultUsageVisitor {
        fn mark_conversio(&mut self) {
            if let Some(index) = FaultFamilyKind::ALL
                .iter()
                .position(|kind| *kind == FaultFamilyKind::Conversio)
            {
                self.found[index] = true;
            }
        }
    }

    impl Visitor for FaultUsageVisitor {
        fn on_depth_exceeded(&mut self, _exceeded: DepthExceeded) {
            self.depth_exceeded = true;
        }

        fn visit_stmt(&mut self, stmt: &radix_syntax::Stmt) {
            if let radix_syntax::StmtKind::For(for_stmt) = &stmt.kind
                && for_stmt.conversions.iter().flatten().any(Option::is_some)
            {
                self.mark_conversio();
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &radix_syntax::Expr) {
            match &expr.kind {
                ExprKind::Conversion(_) | ExprKind::ShapedConversion(_) => {
                    self.mark_conversio();
                }
                ExprKind::Assign(assign)
                    if matches!(
                        assign.op,
                        radix_syntax::AssignOp::ConversionAssign
                            | radix_syntax::AssignOp::ShapedConversionAssign(_)
                    ) =>
                {
                    self.mark_conversio();
                }
                ExprKind::Object(obj)
                    if obj.fields.iter().any(|field| {
                        field.op == Some(radix_syntax::FieldInitOp::ConversionAssign)
                    }) =>
                {
                    self.mark_conversio();
                }
                ExprKind::Variant(variant)
                    if variant
                        .fields
                        .iter()
                        .any(|field| field.op == radix_syntax::FieldInitOp::ConversionAssign) =>
                {
                    self.mark_conversio();
                }
                ExprKind::Reduce(reduce)
                    if reduce.binding_conversion.is_some()
                        || reduce
                            .lockstep_binding_conversions
                            .iter()
                            .any(Option::is_some) =>
                {
                    self.mark_conversio();
                }
                ExprKind::Scan(scan) if scan.binding_conversion.is_some() => {
                    self.mark_conversio();
                }
                ExprKind::Member(member) => {
                    self.member_names.insert(std::ptr::from_ref(&member.member));
                }
                ExprKind::OptionalChain(opt) => {
                    if let radix_syntax::OptionalChainKind::Member(ident) = &opt.chain {
                        self.member_names.insert(std::ptr::from_ref(ident));
                    }
                }
                ExprKind::NonNull(non_null) => {
                    if let radix_syntax::NonNullKind::Member(ident) = &non_null.chain {
                        self.member_names.insert(std::ptr::from_ref(ident));
                    }
                }
                _ => {}
            }
            walk_expr(self, expr);
        }

        fn visit_type_expr(&mut self, ty: &radix_syntax::TypeExpr) {
            walk_type_expr(self, ty);
        }

        fn visit_ident(&mut self, ident: &radix_syntax::Ident) {
            if !self.member_names.contains(&std::ptr::from_ref(ident))
                && let Some(index) = self.names.iter().position(|name| *name == Some(ident.name))
            {
                self.found[index] = true;
            }
        }
    }

    let names = FaultFamilyKind::ALL.map(|kind| interner.lookup(kind.latin()));
    let mut visitor = FaultUsageVisitor {
        names,
        found: [false; FaultFamilyKind::ALL.len()],
        member_names: std::collections::HashSet::new(),
        depth_exceeded: false,
    };
    visitor.visit_program(program);
    if visitor.depth_exceeded {
        return [true; FaultFamilyKind::ALL.len()];
    }
    visitor.found
}

/// Append one family's HIR enum item when the program needs it.
///
/// Nothing is appended when the family is not registered or the
/// item list already carries its definition id. Spans and the `HirId` are
/// placeholders: the item is compiler-owned and has no source location. The
/// variant definition ids are the ones registration entered in the per-union
/// namespace, so constructors and patterns resolved against them keep working;
/// a missing variant row skips the family's item as defense in depth. All
/// inputs must share one analysis.
fn inject_hir_item(
    items: &mut Vec<HirItem>,
    resolver: &mut Resolver,
    types: &mut TypeTable,
    interner: &mut Interner,
    kind: FaultFamilyKind,
) {
    let Some(def_id) = def_id(resolver, interner, kind) else {
        return;
    };
    if items.iter().any(|item| item.def_id == def_id) {
        return;
    }
    let Some(shape) = families().iter().find(|family| family.kind == kind) else {
        return;
    };
    let mut variants = Vec::with_capacity(shape.variants.len());
    for variant in &shape.variants {
        let Some(variant_def) = resolver.variant_child(def_id, interner.intern(variant.name))
        else {
            return;
        };
        let fields = variant
            .fields
            .iter()
            .map(|(field, primitive)| HirVariantField {
                name: interner.intern(field),
                ty: types.primitive(*primitive),
                span: Span::default(),
            })
            .collect();
        variants.push(HirVariant {
            def_id: variant_def,
            name: interner.intern(variant.name),
            fields,
            span: Span::default(),
        });
    }
    items.push(HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id,
        kind: HirItemKind::Enum(HirEnum {
            name: interner.intern(kind.latin()),
            type_params: Vec::new(),
            commune_fields: Vec::new(),
            variants,
        }),
        span: Span::default(),
    });
}

/// Append every needed family's HIR enum item to lowered HIR.
///
/// Called by the injection gateway after lowering user items, with the
/// program, resolver, type table, and interner of one analysis. Each family
/// is gated independently: naming one family injects only that family's
/// declaration; conversion syntax also requests the conversion family.
pub fn inject_hir_items(
    items: &mut Vec<HirItem>,
    program: &radix_syntax::Program,
    resolver: &mut Resolver,
    types: &mut TypeTable,
    interner: &mut Interner,
) {
    let usage = family_usage(program, interner);
    for (index, kind) in FaultFamilyKind::ALL.into_iter().enumerate() {
        if usage[index] {
            inject_hir_item(items, resolver, types, interner, kind);
        }
    }
}

#[cfg(test)]
#[path = "faults_test.rs"]
mod faults_test;
