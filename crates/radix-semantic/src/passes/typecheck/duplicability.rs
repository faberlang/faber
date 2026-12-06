//! Deep-copy eligibility checks over semantic types, not runtime values.
//!
//! This module searches for identity-bearing members: builtin conversations
//! (`sermo`, `meus`, `tuus`), structs declaring the registered closing contract,
//! and that contract's bare interface type. Access-marker validity belongs to
//! lowering and store checking; closing-contract registration belongs to
//! `closing`, and builtin identities come from `builtins::frame_types`.
//!
//! Callers supply a same-analysis `TypeId` and acquisition span after declaration
//! collection has populated struct fields, enum payloads, generic parameters,
//! and implemented contracts. `stmt` and `item` check declared `copy` slots;
//! `expr` checks value-side `copy`; `call` checks concrete arguments when a
//! declared parameter contains a generic carrier. Alias and substitution chains
//! must satisfy the inference resolver's acyclicity assumptions.
//!
//! A refusal appends one `CopyNonduplicable` diagnostic with issue
//! `copy_nonduplicable_member`, a `head` spelling, and a `path` for a nested
//! member. HIR is not rewritten. Applied fields may intern substituted types
//! and fresh holes, and inference resolution may compress substitutions; there
//! is no file or process I/O and no rollback of those in-memory effects.
//!
//! Silence is not a proof for every possible type: unresolved carriers, missing
//! declaration metadata, unhandled type forms, active nominal cycles, and paths
//! past `MAX_DEPTH` yield no refusal. The generic-carrier query likewise returns
//! false at its depth limit. The callers, rather than this walk, own the timing
//! of deferred checks and the decision to continue after diagnostics.

use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::Span;
use radix_types::{AccessMarker, AppliedArg, Type, TypeId};

use super::TypeChecker;
use crate::SemanticErrorKind;
use crate::builtins::frame_types;
use crate::locale::{FrameTypeKind, LocalePack, TypeBindingKind};

/// Deepest walk through one type. Bounds both cyclic genus graphs (together
/// with the path-local `seen` set below) and pathologically deep nesting;
/// past the cap the walk stops and admits rather than refusing on depth
/// alone. The closable-cycle walk in `closing` uses the same cap.
const MAX_DEPTH: u32 = 64;

/// Path segment for an unnamed member: a collection element, a wrapper
/// payload, a union member, or a tuple position.
const ANONYMOUS_SEGMENT: &str = "[…]";

impl TypeChecker<'_> {
    /// Refuse a `copy`-marked binding slot whose payload transitively holds a
    /// non-duplicable member. `slot_ty` is the declared type with its access
    /// marker; the refusal fires only for the `copy` marker (`own` takes the
    /// resource over, it never duplicates). A slot that already carries the
    /// error type is skipped: an earlier diagnostic owns that failure.
    ///
    /// Uses the checker's declaration tables and may append one diagnostic at
    /// `span`. Other access markers are ignored, not validated by this helper;
    /// an unresolved payload remains subject to the walk's deferred-check limits.
    pub(super) fn refuse_copy_slot_of_nonduplicable(&mut self, slot_ty: TypeId, span: Span) {
        if slot_ty == self.error_type {
            return;
        }
        let resolved = self.resolve_inferred_type(slot_ty);
        let (marker, payload) = self.types.peel_access_marker(resolved);
        if marker != Some(AccessMarker::Copy) {
            return;
        }
        self.refuse_copy_of_nonduplicable(payload, span);
    }

    /// Refuse a `copy` acquisition over `payload` when it transitively holds
    /// a non-duplicable member. `payload` is the copied value's type past the
    /// `copy` marker; `span` points at the acquisition. The diagnostic's
    /// `head` arg names the offending member's locale surface; the `path` arg
    /// is its member path rooted at the copied value's nominal name
    /// (`Pocket.s`) and is omitted when the value itself is the member.
    ///
    /// Reports only the first member found; it does not return an eligibility
    /// token or deduplicate diagnostics across calls. Nominal traversal uses
    /// field spans and variant IDs for ordering; other composites use their
    /// stored child order. Missing names can produce empty path segments.
    pub(super) fn refuse_copy_of_nonduplicable(&mut self, payload: TypeId, span: Span) {
        let root = self.root_path_segment(payload);
        let Some((path, head)) =
            self.nonduplicable_member(payload, root.clone(), &mut FxHashSet::default(), 0)
        else {
            return;
        };
        let mut args: Vec<(&'static str, String)> = vec![("head", head)];
        // An empty root or a direct nominal offender needs no member path;
        // retain the full rooted path only when the search descended.
        let reported = if path == root { String::new() } else { path };
        if !reported.is_empty() {
            args.push(("path", reported));
        }
        self.error_id_with_args(
            SemanticErrorKind::CopyNonduplicable,
            radix_diagnostics::DiagnosticId::CopyNonduplicableMember,
            span,
            &args,
        );
    }

    /// The path root for one copied value: its nominal name when the value
    /// is a genus or enum, empty for every other shape. Applied
    /// nominal types use their base's name, without printing type arguments.
    /// Callers normally pass a payload with its access marker already peeled.
    fn root_path_segment(&self, payload: TypeId) -> String {
        match self.types.get(self.resolve_inferred_type(payload)).clone() {
            Type::Struct(def) | Type::Enum(def) => self.def_surface_name(def),
            Type::Applied(base, _) => match self.types.get(base) {
                Type::Struct(def) | Type::Enum(def) => self.def_surface_name(*def),
                _ => String::new(),
            },
            _ => String::new(),
        }
    }

    /// Whether `ty` is an unsolved generic carrier a declaration cannot
    /// decide duplicability for. The call site uses this on the callee's
    /// *declared* parameter payload: a declared concrete payload was refused
    /// at its declaration, a declared generic one decides at the argument.
    ///
    /// This recognizes unresolved type parameters and holes through the
    /// supported structural children and applied type arguments. It does not
    /// open nominal field declarations or inspect size arguments. A false
    /// result can also mean that the depth bound stopped the search; it does
    /// not certify that all inference has finished. No diagnostic is emitted.
    pub(super) fn type_is_generic_carrier(&self, ty: TypeId) -> bool {
        self.type_contains_generic_carrier(ty, &mut FxHashSet::default(), 0)
    }

    /// Containment query using resolved type IDs as a global visited set.
    ///
    /// Aliases and access markers are transparent, but nominal declarations
    /// are not expanded. Unlike the diagnostic walk, no member path needs to
    /// be preserved, so revisiting a type can stop immediately. Resolution may
    /// path-compress inference substitutions despite this method taking `&self`.
    fn type_contains_generic_carrier(
        &self,
        ty: TypeId,
        seen: &mut FxHashSet<TypeId>,
        depth: u32,
    ) -> bool {
        if depth > MAX_DEPTH {
            return false;
        }
        let resolved = self.resolve_inferred_type(ty);
        if !seen.insert(resolved) {
            return false;
        }
        let (_, payload) = self.types.peel_access_marker(resolved);
        match self.types.get(payload) {
            Type::Param(_) | Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. } => true,
            Type::Alias(_, inner) => self.type_contains_generic_carrier(*inner, seen, depth + 1),
            Type::Union(members) | Type::Tuple(members) | Type::Intersection(members) => members
                .iter()
                .any(|member| self.type_contains_generic_carrier(*member, seen, depth + 1)),
            other => {
                let mut children = Vec::new();
                collect_member_children(other, &mut children);
                children
                    .into_iter()
                    .any(|child| self.type_contains_generic_carrier(child, seen, depth + 1))
            }
        }
    }

    /// Find the first identity-bearing member in depth-first traversal order.
    ///
    /// Returns its path (equal to the root for a direct offender) and locale
    /// head spelling. `None` means no offender was found in the supported,
    /// bounded traversal, including error types and unresolved leaves; it is
    /// not an exhaustive duplicability proof. Struct fields use span order,
    /// enum variants use numeric ID order, and structural children retain
    /// their stored order.
    ///
    /// `seen` contains active nominal `DefId`s, not instantiated `TypeId`s:
    /// a second application of the same declaration on a path also stops.
    /// Entries are removed on exit so sibling fields remain independent.
    /// `depth` counts descent edges; values above `MAX_DEPTH` admit silently.
    fn nonduplicable_member(
        &mut self,
        ty: TypeId,
        path: String,
        seen: &mut FxHashSet<DefId>,
        depth: u32,
    ) -> Option<(String, String)> {
        if depth > MAX_DEPTH {
            return None;
        }
        let resolved = self.resolve_inferred_type(ty);
        let (_, payload) = self.types.peel_access_marker(resolved);
        match self.types.get(payload).clone() {
            // A lowerer-level refusal already reported this acquisition.
            Type::Error => None,
            Type::Struct(def) => {
                if let Some(head) = self.conversation_head(def) {
                    return Some((path, head));
                }
                if self.def_is_closable(def) {
                    return Some((path, self.def_surface_name(def)));
                }
                if !seen.insert(def) {
                    return None;
                }
                // `seen` guards the current path only: remove on the way out
                // so a member type shared by two fields is still walked from
                // the second one.
                let found = self.search_struct_fields(def, &path, seen, depth, None);
                seen.remove(&def);
                found
            }
            Type::Enum(def) => {
                if !seen.insert(def) {
                    return None;
                }
                let found = self.search_enum_variants(def, &path, seen, depth, None);
                seen.remove(&def);
                found
            }
            Type::Interface(def) => {
                // A value typed as the closing contract itself holds a
                // resource with identity.
                (self.types.closing_contract == Some(def))
                    .then(|| (path, self.def_surface_name(def)))
            }
            Type::Applied(base, args) => match self.types.get(base).clone() {
                Type::Struct(def) => {
                    if let Some(head) = self.conversation_head(def) {
                        return Some((path, head));
                    }
                    if self.def_is_closable(def) {
                        return Some((path, self.def_surface_name(def)));
                    }
                    if !seen.insert(def) {
                        return None;
                    }
                    let found = self.search_struct_fields(def, &path, seen, depth, Some(&args));
                    seen.remove(&def);
                    found
                }
                Type::Enum(def) => {
                    if !seen.insert(def) {
                        return None;
                    }
                    let found = self.search_enum_variants(def, &path, seen, depth, Some(&args));
                    seen.remove(&def);
                    found
                }
                _ => self.search_children(
                    args.iter().filter_map(|arg| match arg {
                        AppliedArg::Type(inner) => Some(*inner),
                        AppliedArg::Size(_) | AppliedArg::Policy(_) => None,
                    }),
                    &path,
                    seen,
                    depth,
                ),
            },
            Type::Alias(_, inner) => self.nonduplicable_member(inner, path, seen, depth + 1),
            Type::Union(members) | Type::Tuple(members) | Type::Intersection(members) => {
                self.search_children(members.into_iter(), &path, seen, depth)
            }
            other => {
                let mut children = Vec::new();
                collect_member_children(&other, &mut children);
                self.search_children(children.into_iter(), &path, seen, depth)
            }
        }
    }

    /// Walk one genus's instance fields in declaration order (span order,
    /// because the field table is a hash map keyed by symbol). Const fields
    /// are skipped: a `fixum`/`const` member is shared through the type name,
    /// not stored per instance, so a deep duplicate does not copy it. With
    /// `applied_args`, each field type is re-substituted through the genus's
    /// type parameters, so a generic field is judged at the instantiated
    /// member, not as an unresolved parameter. Size witnesses are substituted
    /// alongside type witnesses, but only stored value types are searched.
    /// Missing struct metadata returns `None`; missing interner access leaves
    /// field-name segments empty. Substitution may allocate types and holes.
    fn search_struct_fields(
        &mut self,
        def: DefId,
        path: &str,
        seen: &mut FxHashSet<DefId>,
        depth: u32,
        applied_args: Option<&[AppliedArg]>,
    ) -> Option<(String, String)> {
        let info = self.nominals.structs.get(&def)?;
        let mut fields: Vec<_> = info
            .fields
            .iter()
            .filter(|(_, field)| field.modifier != Some(radix_syntax::FieldModifier::Const))
            .map(|(name, field)| (*name, *field))
            .collect();
        fields.sort_by_key(|(_, field)| field.span.start);
        let parameters = self
            .nominals
            .type_params_by_def
            .get(&def)
            .cloned()
            .unwrap_or_default();
        let mut variables = FxHashMap::default();
        let mut shape_variables = FxHashMap::default();
        if let Some(applied_args) = applied_args {
            for (parameter, argument) in parameters.iter().zip(applied_args) {
                match argument {
                    AppliedArg::Type(witness) => {
                        variables.insert(*parameter, *witness);
                    }
                    AppliedArg::Size(witness) => {
                        shape_variables.insert(*parameter, *witness);
                    }
                    AppliedArg::Policy(_) => {}
                }
            }
        }
        for (name, field) in fields {
            let segment = self
                .interner
                .map(|interner| interner.resolve(name).to_owned())
                .unwrap_or_default();
            let child_path = join_field(path, &segment);
            // Substitute the applied arguments into the declared field type:
            // a generic field must be judged at the instantiated member, not
            // left speaking the genus's own parameter.
            let field_ty = if applied_args.is_some() {
                self.substitute_type_params(field.ty, &mut variables, Some(&mut shape_variables))
            } else {
                field.ty
            };
            if let Some(found) = self.nonduplicable_member(field_ty, child_path, seen, depth + 1) {
                return Some(found);
            }
        }
        None
    }

    /// Walk enum payloads by ascending variant ID, then payload-vector order.
    ///
    /// Collection supplies parent/type/name tables, including shared fields
    /// before variant-specific fields. `applied_args = None` leaves declared
    /// field types unchanged; `Some` substitutes both type and size witnesses.
    /// Missing payload tables are skipped and missing field names use `[…]`.
    /// The first found offender is returned, or `None` if none is found.
    fn search_enum_variants(
        &mut self,
        def: DefId,
        path: &str,
        seen: &mut FxHashSet<DefId>,
        depth: u32,
        applied_args: Option<&[AppliedArg]>,
    ) -> Option<(String, String)> {
        let mut variants: Vec<DefId> = self
            .variants
            .variant_parent
            .iter()
            .filter(|(_, parent)| **parent == def)
            .map(|(variant, _)| *variant)
            .collect();
        variants.sort_by_key(|variant| variant.0);
        let parameters = self
            .nominals
            .type_params_by_def
            .get(&def)
            .cloned()
            .unwrap_or_default();
        let mut variables = FxHashMap::default();
        let mut shape_variables = FxHashMap::default();
        if let Some(applied_args) = applied_args {
            for (parameter, argument) in parameters.iter().zip(applied_args) {
                match argument {
                    AppliedArg::Type(witness) => {
                        variables.insert(*parameter, *witness);
                    }
                    AppliedArg::Size(witness) => {
                        shape_variables.insert(*parameter, *witness);
                    }
                    AppliedArg::Policy(_) => {}
                }
            }
        }
        for variant in variants {
            let Some(fields) = self.variants.variant_fields.get(&variant).cloned() else {
                continue;
            };
            let names = self
                .variants
                .variant_field_names
                .get(&variant)
                .cloned()
                .unwrap_or_default();
            for (index, field_ty) in fields.into_iter().enumerate() {
                let segment = names
                    .get(index)
                    .and_then(|name| {
                        self.interner
                            .map(|interner| interner.resolve(*name).to_owned())
                    })
                    .unwrap_or_else(|| ANONYMOUS_SEGMENT.to_owned());
                let child_path = join_anonymous(path, &segment);
                let field_ty = if applied_args.is_some() {
                    self.substitute_type_params(
                        field_ty,
                        &mut variables,
                        Some(&mut shape_variables),
                    )
                } else {
                    field_ty
                };
                if let Some(found) =
                    self.nonduplicable_member(field_ty, child_path, seen, depth + 1)
                {
                    return Some(found);
                }
            }
        }
        None
    }

    /// Search children in iterator order under one shared anonymous segment.
    ///
    /// The path deliberately omits tuple positions and union-arm identities;
    /// it locates a nested value member rather than a unique runtime address.
    /// An empty iterator or a walk with no found offender returns `None`.
    fn search_children(
        &mut self,
        children: impl Iterator<Item = TypeId>,
        path: &str,
        seen: &mut FxHashSet<DefId>,
        depth: u32,
    ) -> Option<(String, String)> {
        let child_path = join_anonymous(path, ANONYMOUS_SEGMENT);
        for child in children {
            if let Some(found) =
                self.nonduplicable_member(child, child_path.clone(), seen, depth + 1)
            {
                return Some(found);
            }
        }
        None
    }

    /// Locale spelling for a resolver-recognized conversation-family definition.
    ///
    /// Returns `None` for all other definitions, including ordinary structs
    /// with similar names. Without a locale pack, uses the kind's Latin name.
    fn conversation_head(&self, def: DefId) -> Option<String> {
        let kind = if Some(def) == frame_types::sermo_def_id(self.resolver) {
            FrameTypeKind::Sermo
        } else if Some(def) == frame_types::meus_def_id(self.resolver) {
            FrameTypeKind::Meus
        } else if Some(def) == frame_types::tuus_def_id(self.resolver) {
            FrameTypeKind::Tuus
        } else {
            return None;
        };
        let surface = self
            .config
            .locale_pack
            .map_or(kind.latin(), |pack: &LocalePack| {
                pack.type_surface(TypeBindingKind::Frame(kind))
            });
        Some(surface.to_owned())
    }

    /// Resolver/interner display name, with the literal fallback `sermo`.
    ///
    /// The fallback is used for any definition lacking a display name, not
    /// just a conversation: diagnostics remain printable without an interner,
    /// but the fallback need not identify the actual nominal declaration.
    fn def_surface_name(&self, def: DefId) -> String {
        self.function_display_name(def)
            .unwrap_or_else(|| "sermo".to_owned())
    }
}

/// Join a named field onto the path: `Pocket` + `s` is `Pocket.s`.
fn join_field(path: &str, segment: &str) -> String {
    let mut joined = String::with_capacity(path.len() + segment.len() + 1);
    joined.push_str(path);
    if !path.is_empty() {
        joined.push('.');
    }
    joined.push_str(segment);
    joined
}

/// Join an unnamed member onto the path: `Pocket.conns` + `[…]` is
/// `Pocket.conns[…]`.
fn join_anonymous(path: &str, segment: &str) -> String {
    let mut joined = String::with_capacity(path.len() + segment.len());
    joined.push_str(path);
    joined.push_str(segment);
    joined
}

/// Append the structural children inspected by both walks, leaving `out`'s prefix intact.
///
/// Function signatures are skipped: parameter types are not stored members.
/// Record values are anonymous children in the record map's iteration order;
/// applied size arguments are not value children. Nominal fields, aliases,
/// unions, tuples, and intersections are handled by the callers. Any form not
/// matched here contributes no children; this is not a general type visitor.
fn collect_member_children(ty: &Type, out: &mut Vec<TypeId>) {
    match ty {
        Type::Array(inner)
        | Type::Queue(inner)
        | Type::Stack(inner)
        | Type::Set(inner)
        | Type::Promise(inner)
        | Type::Cursor(inner)
        | Type::Option(inner)
        | Type::Ref(_, inner)
        | Type::Atomic(inner) => out.push(*inner),
        Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
        | Type::BoundedQueue { element, .. }
        | Type::BoundedStack { element, .. } => out.push(*element),
        Type::Map(key, value)
        | Type::Ledger(key, value)
        | Type::PromiseFailable(key, value)
        | Type::AsyncCursor(key, value) => {
            out.push(*key);
            out.push(*value);
        }
        Type::Record(fields) => out.extend(fields.values().copied()),
        Type::Applied(_, args) => {
            out.extend(args.iter().filter_map(|arg| match arg {
                AppliedArg::Type(inner) => Some(*inner),
                AppliedArg::Size(_) | AppliedArg::Policy(_) => None,
            }));
        }
        _ => {}
    }
}
