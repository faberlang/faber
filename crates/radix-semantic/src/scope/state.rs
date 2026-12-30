//! Pure state structures and state machines backing [`super::Resolver`].
//!
//! Each table here groups fields that share an invariant or transition boundary:
//! - [`LexicalScopes`] owns the append-only frame arena and its eager nearest-name shadow index.
//! - [`DefIdAllocator`] keeps builtin and user definition bands disjoint.
//! - [`BuiltinRegistry`] bundles coupled builtin registrations, [`BuiltinTrappedState`], and
//!   [`GpuBuiltinTable`].
//! - [`VariantRegistry`] and [`BareVariantBucket`] index enum/union variants and classify bare
//!   lookups without illegal `(count, option)` pairs.
//! - [`ImportedNominalIndex`] enforces monotonic legacy short-name ambiguity via
//!   [`LegacyNominalEntry`] and pairs canonical `(TypeId, DefId)` rows via
//!   [`CanonicalImportedNominal`].
//! - [`NamespacePolicy`], [`ImportedInterfaceTables`], [`SelectiveImportIndex`],
//!   [`LocaleWordTables`], [`DeclarationMetadata`], and [`AnalysisSideTables`] group independent
//!   analysis tables by domain without altering resolver contracts.
//!
//! None of these types perform I/O or emit diagnostics, so bounded model checks in
//! `scope_proof_test.rs` can verify their transitions directly.

use super::{
    BUILTIN_DEF_ID_BASE, BareVariantLookup, CallableQualifiers, CommuneField, ConversionPair,
    ConversionRow, ImportedAdRoute, ImportedEnumVariant, ImportedFileInterface, ImportedNominalKey,
    Scope, ScopeEntry, ScopeId, ScopeKind, Symbol, SymbolKind, USER_DEF_ID_BASE,
};
use crate::file_interface::{
    InterfaceBuiltinNominal, InterfaceLibraryIdentity, InterfaceNominalKind, InterfaceUnavailable,
};
use crate::passes::visibility_annotation::VisibilityTier;
use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::Symbol as LexSymbol;
use radix_types::TypeId;

/// Append-only lexical scope arena and its eager nearest-name lookup index.
#[derive(Clone)]
pub(super) struct LexicalScopes {
    /// Append-only frames; each resolver-created `Scope.id` equals its vector index.
    scopes: Vec<Scope>,
    /// Active chain endpoint; only entering and exiting scopes change it.
    current_scope: ScopeId,
    /// Nearest visible name -> `DefId` for the current scope chain (O(1) lookup).
    /// Maintained eagerly on bind and restored in LIFO order on `exit_scope`.
    lookup_shadow: FxHashMap<LexSymbol, DefId>,
    /// Active `apud` coordinate spelling -> owning `ScopeId`, restored in LIFO order on `exit_scope`.
    apud_shadow: FxHashMap<LexSymbol, ScopeId>,
}

impl LexicalScopes {
    pub(super) fn new() -> Self {
        let global = Scope::new(ScopeId(0), None, ScopeKind::Global);
        Self {
            scopes: vec![global],
            current_scope: ScopeId(0),
            lookup_shadow: FxHashMap::default(),
            apud_shadow: FxHashMap::default(),
        }
    }

    pub(super) fn current_scope_id(&self) -> ScopeId {
        self.current_scope
    }

    pub(super) fn current(&self) -> &Scope {
        &self.scopes[self.current_scope.0 as usize]
    }

    pub(super) fn root(&self) -> Option<&Scope> {
        self.scopes.first()
    }

    pub(super) fn parent_of(&self, scope_id: ScopeId) -> Option<ScopeId> {
        self.scopes[scope_id.0 as usize].parent
    }

    /// Push a fresh empty child frame inheriting the active shadow map.
    pub(super) fn enter_scope(&mut self, kind: ScopeKind) -> ScopeId {
        let id = ScopeId(u32::try_from(self.scopes.len()).expect("scope stack fits u32"));
        let scope = Scope::new(id, Some(self.current_scope), kind);
        self.scopes.push(scope);
        self.current_scope = id;
        // Shadow stays valid: the new frame is empty, so nearest bindings are unchanged.
        id
    }

    /// Pop the active frame (no-op at global) and replay its undo log in LIFO order.
    pub(super) fn exit_scope(&mut self) {
        let dropped_scope = self.current_scope;
        if let Some(parent) = self.scopes[dropped_scope.0 as usize].parent {
            self.current_scope = parent;
            let deltas = std::mem::take(&mut self.scopes[dropped_scope.0 as usize].shadow_deltas);
            // A type spelling can be replaced more than once in one frame. Undo must therefore
            // be LIFO: replaying forwards could leave an intermediate, now-exited binding visible.
            for (name, previous) in deltas.into_iter().rev() {
                match previous {
                    Some(def_id) => {
                        self.lookup_shadow.insert(name, def_id);
                    }
                    None => {
                        self.lookup_shadow.remove(&name);
                    }
                }
            }
            let apud_deltas =
                std::mem::take(&mut self.scopes[dropped_scope.0 as usize].apud_deltas);
            for (name, previous) in apud_deltas.into_iter().rev() {
                match previous {
                    Some(owner) => {
                        self.apud_shadow.insert(name, owner);
                    }
                    None => {
                        self.apud_shadow.remove(&name);
                    }
                }
            }
        }
    }

    pub(super) fn record_apud_coordinate(&mut self, name: LexSymbol) {
        let previous = self.apud_shadow.insert(name, self.current_scope);
        self.scopes[self.current_scope.0 as usize]
            .apud_deltas
            .push((name, previous));
    }

    pub(super) fn is_enclosing_apud_coordinate(&self, name: LexSymbol) -> bool {
        self.apud_shadow
            .get(&name)
            .is_some_and(|&owner| owner != self.current_scope)
    }

    /// Bind `name` in the active frame, honoring same-frame reader-pack and module replacement rules.
    pub(super) fn bind_name_in_current_scope(
        &mut self,
        name: LexSymbol,
        def_id: DefId,
        kind: SymbolKind,
        locale_pack_type_aliases: &FxHashMap<DefId, LexSymbol>,
    ) -> Result<(), LexSymbol> {
        let previous = self.lookup_shadow.get(&name).copied();
        let scope = &mut self.scopes[self.current_scope.0 as usize];
        if let Some(existing) = scope.symbols.get(&name).copied() {
            // A value binding (function or module-level value) may shadow a
            // reader-pack type spelling in the same frame: the pack words are
            // contextual, not reserved (`fn tensor(...)` under any locale).
            // The type spelling stays reachable from type syntax through
            // `shadowed_types`; a user-declared type of the same name is still
            // a duplicate.
            if matches!(kind, SymbolKind::Function | SymbolKind::Local)
                && existing.kind == SymbolKind::TypeAlias
                && locale_pack_type_aliases.contains_key(&existing.def_id)
            {
                scope.shadowed_types.insert(name, existing);
                scope.symbols.insert(name, ScopeEntry { def_id, kind });
                scope.shadow_deltas.push((name, previous));
                self.lookup_shadow.insert(name, def_id);
                return Ok(());
            }

            // Module bindings can replace type entries in this frame. Unlike the reader-pack
            // function/local case above, this does not save a displaced type here; builtin
            // type spelling recovery relies on the type resolver's separate registry fallback.
            if !(kind == SymbolKind::Module && existing.kind.is_type()) {
                return Err(name);
            }
        }
        scope.symbols.insert(name, ScopeEntry { def_id, kind });
        scope.shadow_deltas.push((name, previous));
        // Innermost binding wins for value lookup.
        self.lookup_shadow.insert(name, def_id);
        Ok(())
    }

    pub(super) fn lookup(&self, name: LexSymbol) -> Option<DefId> {
        self.lookup_shadow.get(&name).copied()
    }

    pub(super) fn lookup_type(&self, name: LexSymbol) -> Option<DefId> {
        let mut scope_id = Some(self.current_scope);
        while let Some(id) = scope_id {
            let scope = &self.scopes[id.0 as usize];
            if let Some(entry) = scope.symbols.get(&name)
                && entry.kind.is_type()
            {
                return Some(entry.def_id);
            }
            if let Some(entry) = scope.shadowed_types.get(&name) {
                return Some(entry.def_id);
            }
            scope_id = scope.parent;
        }
        None
    }

    pub(super) fn visible_value_names(&self, symbols: &FxHashMap<DefId, Symbol>) -> Vec<LexSymbol> {
        self.lookup_shadow
            .iter()
            .filter_map(|(&name, &def_id)| {
                symbols
                    .get(&def_id)
                    .is_some_and(|symbol| symbol.kind.is_value_name())
                    .then_some(name)
            })
            .collect()
    }

    pub(super) fn in_loop(&self) -> bool {
        let mut scope_id = Some(self.current_scope);
        while let Some(id) = scope_id {
            let scope = &self.scopes[id.0 as usize];
            if matches!(scope.kind, ScopeKind::Loop | ScopeKind::CarriedReduce) {
                return true;
            }
            if scope.kind == ScopeKind::Function {
                return false;
            }
            scope_id = scope.parent;
        }
        false
    }

    pub(super) fn in_breakable(&self) -> bool {
        let mut scope_id = Some(self.current_scope);
        while let Some(id) = scope_id {
            let scope = &self.scopes[id.0 as usize];
            if matches!(
                scope.kind,
                ScopeKind::Loop | ScopeKind::Breakable | ScopeKind::CarriedReduce
            ) {
                return true;
            }
            if scope.kind == ScopeKind::Function {
                return false;
            }
            scope_id = scope.parent;
        }
        false
    }

    pub(super) fn in_function(&self) -> bool {
        let mut scope_id = Some(self.current_scope);
        while let Some(id) = scope_id {
            let scope = &self.scopes[id.0 as usize];
            if matches!(scope.kind, ScopeKind::Function | ScopeKind::CarriedReduce) {
                return true;
            }
            scope_id = scope.parent;
        }
        false
    }

    #[cfg(test)]
    pub(super) fn scope_at(&self, id: ScopeId) -> &Scope {
        &self.scopes[id.0 as usize]
    }
}

/// Independent monotonic ID counters keeping builtin and user bands disjoint.
#[derive(Clone, Copy)]
pub(super) struct DefIdAllocator {
    next_user: u32,
    next_builtin: u32,
}

impl DefIdAllocator {
    pub(super) const fn new() -> Self {
        Self {
            next_user: USER_DEF_ID_BASE,
            next_builtin: BUILTIN_DEF_ID_BASE,
        }
    }

    pub(super) fn fresh_user(&mut self) -> DefId {
        let id = DefId(self.next_user);
        self.next_user += 1;
        id
    }

    pub(super) fn fresh_builtin(&mut self) -> DefId {
        let id = DefId(self.next_builtin);
        self.next_builtin += 1;
        id
    }
}

/// Coupled registration record for the builtin template (`forma`) genus and its two canonical fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BuiltinTemplate {
    pub(super) def_id: DefId,
    pub(super) template_field: LexSymbol,
    pub(super) params_field: LexSymbol,
}

/// Coupled registration record for the builtin envelope (`scrinium`) and its declaration-ordered fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct BuiltinEnvelope {
    pub(super) def_id: DefId,
    pub(super) field_symbols: Vec<LexSymbol>,
}

/// Pure four-state machine for builtin `trapped<R, T>` registration and monotonic application.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum BuiltinTrappedState {
    #[default]
    Unregistered,
    UnregisteredApplied,
    Registered(DefId),
    Applied(DefId),
}

impl BuiltinTrappedState {
    pub(super) fn register(&mut self, def_id: DefId) {
        *self = match *self {
            Self::Unregistered | Self::Registered(_) => Self::Registered(def_id),
            Self::UnregisteredApplied | Self::Applied(_) => Self::Applied(def_id),
        };
    }

    pub(super) fn mark_applied(&mut self) {
        *self = match *self {
            Self::Unregistered | Self::UnregisteredApplied => Self::UnregisteredApplied,
            Self::Registered(def_id) | Self::Applied(def_id) => Self::Applied(def_id),
        };
    }

    pub(super) const fn def_id(self) -> Option<DefId> {
        match self {
            Self::Unregistered | Self::UnregisteredApplied => None,
            Self::Registered(def_id) | Self::Applied(def_id) => Some(def_id),
        }
    }

    pub(super) const fn is_applied(self) -> bool {
        matches!(self, Self::UnregisteredApplied | Self::Applied(_))
    }
}

/// Coherent O(1) lookup table + first-registration-order slice for GPU kernel builtins.
#[derive(Clone, Default)]
pub(super) struct GpuBuiltinTable {
    by_def: FxHashMap<DefId, radix_types::MirKernelBuiltin>,
    in_order: Vec<(DefId, radix_types::MirKernelBuiltin)>,
}

impl GpuBuiltinTable {
    pub(super) fn register(&mut self, def_id: DefId, builtin: radix_types::MirKernelBuiltin) {
        if self.by_def.insert(def_id, builtin).is_none() {
            self.in_order.push((def_id, builtin));
        } else if let Some(slot) = self
            .in_order
            .iter_mut()
            .find(|(candidate, _)| *candidate == def_id)
        {
            slot.1 = builtin;
        }
    }

    pub(super) fn get(&self, def_id: DefId) -> Option<radix_types::MirKernelBuiltin> {
        self.by_def.get(&def_id).copied()
    }

    pub(super) fn as_slice(&self) -> &[(DefId, radix_types::MirKernelBuiltin)] {
        &self.in_order
    }
}

/// Fixed-slot storage for the four frame nominals without field-symbol payloads.
#[derive(Clone, Copy, Default)]
struct FrameNominalSlots {
    /// Indexed by [`Self::slot`] (`conversation`, `outbound_view`, `inbound_view`, `status`).
    slots: [Option<DefId>; 4],
}

impl FrameNominalSlots {
    const CONVERSATION: usize = 0;
    const OUTBOUND_VIEW: usize = 1;
    const INBOUND_VIEW: usize = 2;
    const STATUS: usize = 3;

    const fn get(&self, slot: usize) -> Option<DefId> {
        self.slots[slot]
    }

    fn set(&mut self, slot: usize, def_id: DefId) {
        self.slots[slot] = Some(def_id);
    }
}

/// Builtin nominal identities, status variants, `trapped` use mark, and GPU kernel builtins.
#[derive(Clone, Default)]
pub(super) struct BuiltinRegistry {
    template: Option<BuiltinTemplate>,
    envelope: Option<BuiltinEnvelope>,
    frame_nominals: FrameNominalSlots,
    /// Declaration-ordered status constructors; populated before or after `register_status`.
    status_variants: Vec<(DefId, LexSymbol)>,
    trapped: BuiltinTrappedState,
    gpu: GpuBuiltinTable,
}

impl BuiltinRegistry {
    pub(super) fn template(&self) -> Option<BuiltinTemplate> {
        self.template
    }

    pub(super) fn register_template(
        &mut self,
        def_id: DefId,
        template_field: LexSymbol,
        params_field: LexSymbol,
    ) {
        self.template = Some(BuiltinTemplate {
            def_id,
            template_field,
            params_field,
        });
    }

    pub(super) fn envelope_def_id(&self) -> Option<DefId> {
        self.envelope.as_ref().map(|entry| entry.def_id)
    }

    pub(super) fn envelope_field_symbols(&self) -> &[LexSymbol] {
        self.envelope
            .as_ref()
            .map_or(&[], |entry| entry.field_symbols.as_slice())
    }

    pub(super) fn register_envelope(&mut self, def_id: DefId, field_symbols: Vec<LexSymbol>) {
        self.envelope = Some(BuiltinEnvelope {
            def_id,
            field_symbols,
        });
    }

    pub(super) fn status_def_id(&self) -> Option<DefId> {
        self.frame_nominals.get(FrameNominalSlots::STATUS)
    }

    pub(super) fn conversation_def_id(&self) -> Option<DefId> {
        self.frame_nominals.get(FrameNominalSlots::CONVERSATION)
    }

    pub(super) fn outbound_view_def_id(&self) -> Option<DefId> {
        self.frame_nominals.get(FrameNominalSlots::OUTBOUND_VIEW)
    }

    pub(super) fn inbound_view_def_id(&self) -> Option<DefId> {
        self.frame_nominals.get(FrameNominalSlots::INBOUND_VIEW)
    }

    pub(super) fn register_status(&mut self, def_id: DefId) {
        self.frame_nominals.set(FrameNominalSlots::STATUS, def_id);
    }

    pub(super) fn register_conversation(&mut self, def_id: DefId) {
        self.frame_nominals
            .set(FrameNominalSlots::CONVERSATION, def_id);
    }

    pub(super) fn register_outbound_view(&mut self, def_id: DefId) {
        self.frame_nominals
            .set(FrameNominalSlots::OUTBOUND_VIEW, def_id);
    }

    pub(super) fn register_inbound_view(&mut self, def_id: DefId) {
        self.frame_nominals
            .set(FrameNominalSlots::INBOUND_VIEW, def_id);
    }

    pub(super) fn push_status_variant(&mut self, variant_def_id: DefId, variant_name: LexSymbol) {
        self.status_variants.push((variant_def_id, variant_name));
    }

    pub(super) fn status_variants(&self, enum_def_id: DefId) -> Vec<(DefId, LexSymbol)> {
        if self.status_def_id() == Some(enum_def_id) {
            self.status_variants.clone()
        } else {
            Vec::new()
        }
    }

    pub(super) fn status_variant_def_ids(&self) -> Option<(DefId, Vec<DefId>)> {
        let status = self.status_def_id()?;
        Some((
            status,
            self.status_variants
                .iter()
                .map(|(def_id, _)| *def_id)
                .collect(),
        ))
    }

    pub(super) fn nominal_def_id(&self, builtin: InterfaceBuiltinNominal) -> Option<DefId> {
        match builtin {
            InterfaceBuiltinNominal::Sermo => self.conversation_def_id(),
            InterfaceBuiltinNominal::Scrinium => self.envelope_def_id(),
            InterfaceBuiltinNominal::Meus => self.outbound_view_def_id(),
            InterfaceBuiltinNominal::Tuus => self.inbound_view_def_id(),
            InterfaceBuiltinNominal::Status => self.status_def_id(),
        }
    }

    pub(super) fn nominal_for_def_id(
        &self,
        kind: InterfaceNominalKind,
        def_id: DefId,
    ) -> Option<InterfaceBuiltinNominal> {
        let builtin = if Some(def_id) == self.conversation_def_id() {
            InterfaceBuiltinNominal::Sermo
        } else if Some(def_id) == self.envelope_def_id() {
            InterfaceBuiltinNominal::Scrinium
        } else if Some(def_id) == self.outbound_view_def_id() {
            InterfaceBuiltinNominal::Meus
        } else if Some(def_id) == self.inbound_view_def_id() {
            InterfaceBuiltinNominal::Tuus
        } else if Some(def_id) == self.status_def_id() {
            InterfaceBuiltinNominal::Status
        } else {
            return None;
        };
        (builtin.kind() == kind).then_some(builtin)
    }

    pub(super) fn trapped_def_id(&self) -> Option<DefId> {
        self.trapped.def_id()
    }

    pub(super) fn trapped_applied(&self) -> bool {
        self.trapped.is_applied()
    }

    pub(super) fn register_trapped(&mut self, def_id: DefId) {
        self.trapped.register(def_id);
    }

    pub(super) fn mark_trapped_applied(&mut self) {
        self.trapped.mark_applied();
    }

    pub(super) fn register_gpu(&mut self, def_id: DefId, builtin: radix_types::MirKernelBuiltin) {
        self.gpu.register(def_id, builtin);
    }

    pub(super) fn gpu(&self, def_id: DefId) -> Option<radix_types::MirKernelBuiltin> {
        self.gpu.get(def_id)
    }

    pub(super) fn gpu_slice(&self) -> &[(DefId, radix_types::MirKernelBuiltin)] {
        self.gpu.as_slice()
    }
}

/// Accumulator for bare-variant precedence buckets; eliminates illegal `(count, option)` pairs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum BareVariantBucket {
    #[default]
    Empty,
    Single(DefId),
    Ambiguous(usize),
}

impl BareVariantBucket {
    pub(super) fn record(&mut self, def_id: DefId) {
        *self = match *self {
            Self::Empty => Self::Single(def_id),
            Self::Single(_) => Self::Ambiguous(2),
            Self::Ambiguous(count) => Self::Ambiguous(count + 1),
        };
    }

    pub(super) const fn into_lookup(self) -> Option<BareVariantLookup> {
        match self {
            Self::Empty => None,
            Self::Single(def_id) => Some(BareVariantLookup::Single(def_id)),
            Self::Ambiguous(defining_unions) => {
                Some(BareVariantLookup::Ambiguous { defining_unions })
            }
        }
    }
}

/// Cohesive parent/name/bare variant lookup indexes.
#[derive(Clone, Default)]
pub(super) struct VariantRegistry {
    /// Parent links include imported variants whose payloads failed to remap.
    parents: FxHashMap<DefId, DefId>,
    /// First registered variant for each parent/name pair; imported admission uses payload rows.
    by_parent_name: FxHashMap<(DefId, LexSymbol), DefId>,
    /// Candidate lists preserve registration order and require once-per-variant insertion.
    by_name: FxHashMap<LexSymbol, Vec<DefId>>,
}

impl VariantRegistry {
    pub(super) fn insert_links(&mut self, def_id: DefId, parent_def_id: DefId, name: LexSymbol) {
        self.parents.insert(def_id, parent_def_id);
        self.by_parent_name
            .entry((parent_def_id, name))
            .or_insert(def_id);
        self.by_name.entry(name).or_default().push(def_id);
    }

    pub(super) fn register_parent(
        &mut self,
        variant_def_id: DefId,
        enum_def_id: DefId,
        symbol_name: Option<LexSymbol>,
    ) {
        self.parents.insert(variant_def_id, enum_def_id);
        if let Some(name) = symbol_name {
            self.by_parent_name
                .entry((enum_def_id, name))
                .or_insert(variant_def_id);
            self.by_name.entry(name).or_default().push(variant_def_id);
        }
    }

    pub(super) fn child_of(&self, enum_def_id: DefId, variant_name: LexSymbol) -> Option<DefId> {
        self.by_parent_name
            .get(&(enum_def_id, variant_name))
            .copied()
    }

    pub(super) fn parent_of(&self, variant_def_id: DefId) -> Option<DefId> {
        self.parents.get(&variant_def_id).copied()
    }

    pub(super) fn all_parents(&self) -> Vec<(DefId, DefId)> {
        self.parents
            .iter()
            .map(|(&variant, &parent)| (variant, parent))
            .collect()
    }

    pub(super) fn lookup_bare(
        &self,
        name: LexSymbol,
        symbols: &FxHashMap<DefId, Symbol>,
        imported_enum_variants: &FxHashMap<DefId, Vec<ImportedEnumVariant>>,
    ) -> BareVariantLookup {
        let mut user = BareVariantBucket::Empty;
        let mut imported = BareVariantBucket::Empty;
        let mut local = BareVariantBucket::Empty;
        let mut fallback = BareVariantBucket::Empty;

        for &variant_def_id in self.by_name.get(&name).into_iter().flatten() {
            let Some(symbol) = symbols.get(&variant_def_id) else {
                continue;
            };
            if symbol.kind != SymbolKind::Variant || symbol.name != name {
                continue;
            }
            fallback.record(variant_def_id);
            let Some(&parent_def_id) = self.parents.get(&variant_def_id) else {
                continue;
            };
            if imported_enum_variants.contains_key(&parent_def_id) {
                imported.record(variant_def_id);
            } else {
                local.record(variant_def_id);
                if !parent_def_id.is_builtin() {
                    user.record(variant_def_id);
                }
            }
        }

        // Precedence: user declarations > imported unions > builtin-local unions > unparented.
        user.into_lookup()
            .or_else(|| imported.into_lookup())
            .or_else(|| local.into_lookup())
            .or_else(|| fallback.into_lookup())
            .unwrap_or(BareVariantLookup::None)
    }
}

/// Legacy short-name nominal state; live registrations produce only `Unique` or `Ambiguous`.
///
/// Snapshot restoration retains `SnapshotAmbiguousWithType` when a caller-built wire snapshot
/// supplies the same key in both tables so `from_snapshot -> to_snapshot` stays lossless.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LegacyNominalEntry {
    Unique(TypeId),
    Ambiguous,
    #[cfg(any(feature = "hir-fhir", test))]
    SnapshotAmbiguousWithType(TypeId),
}

/// Coupled canonical consumer identity for an imported nominal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CanonicalImportedNominal {
    pub(super) ty: TypeId,
    pub(super) def_id: DefId,
}

/// Ownership, legacy short-name ambiguity guard, and canonical identity unification index.
#[derive(Clone, Default)]
pub(super) struct ImportedNominalIndex {
    /// Legacy name-keyed table (snapshot-serialized resolution surface).
    legacy_by_name: FxHashMap<(InterfaceNominalKind, LexSymbol), LegacyNominalEntry>,
    /// Canonical module-qualified table (runtime-only unification surface).
    canonical: FxHashMap<ImportedNominalKey, CanonicalImportedNominal>,
    /// `DefId`s of nominal types installed from imported file interfaces.
    foreign_defs: FxHashSet<DefId>,
}

// Only the two library provisioning spellings are interchangeable.
fn twin_identity(identity: &InterfaceLibraryIdentity) -> Option<InterfaceLibraryIdentity> {
    let (provider, package) = match (identity.provider.as_str(), identity.package.as_deref()) {
        ("package", Some(package)) => (package.to_owned(), None),
        (provider, None) => ("package".to_owned(), Some(provider.to_owned())),
        _ => return None,
    };
    Some(InterfaceLibraryIdentity {
        provider,
        package,
        module_path: identity.module_path.clone(),
    })
}

impl ImportedNominalIndex {
    #[cfg(test)]
    pub(super) fn note_foreign_def(&mut self, def_id: DefId) {
        self.foreign_defs.insert(def_id);
    }

    pub(super) fn is_foreign_def(&self, def_id: DefId) -> bool {
        self.foreign_defs.contains(&def_id)
    }

    /// Record ownership, legacy short-name collision state, and canonical `(TypeId, DefId)` together.
    pub(super) fn register(
        &mut self,
        kind: InterfaceNominalKind,
        identity: Option<&InterfaceLibraryIdentity>,
        name: LexSymbol,
        ty: TypeId,
        def_id: DefId,
    ) {
        self.foreign_defs.insert(def_id);
        let legacy_key = (kind, name);
        match self.legacy_by_name.get(&legacy_key).copied() {
            Some(LegacyNominalEntry::Ambiguous) => {}
            #[cfg(any(feature = "hir-fhir", test))]
            Some(LegacyNominalEntry::SnapshotAmbiguousWithType(_)) => {}
            Some(LegacyNominalEntry::Unique(existing)) if existing != ty => {
                self.legacy_by_name
                    .insert(legacy_key, LegacyNominalEntry::Ambiguous);
            }
            Some(LegacyNominalEntry::Unique(_)) | None => {
                self.legacy_by_name
                    .insert(legacy_key, LegacyNominalEntry::Unique(ty));
            }
        }
        let canonical_key = ImportedNominalKey {
            kind,
            identity: identity.cloned(),
            name,
        };
        self.canonical
            .insert(canonical_key, CanonicalImportedNominal { ty, def_id });
    }

    pub(super) fn legacy_type(
        &self,
        kind: InterfaceNominalKind,
        name: LexSymbol,
    ) -> Option<TypeId> {
        match self.legacy_by_name.get(&(kind, name)).copied() {
            Some(LegacyNominalEntry::Unique(ty)) => Some(ty),
            #[cfg(any(feature = "hir-fhir", test))]
            Some(LegacyNominalEntry::SnapshotAmbiguousWithType(ty)) => Some(ty),
            Some(LegacyNominalEntry::Ambiguous) | None => None,
        }
    }

    pub(super) fn legacy_is_ambiguous(&self, kind: InterfaceNominalKind, name: LexSymbol) -> bool {
        match self.legacy_by_name.get(&(kind, name)) {
            Some(LegacyNominalEntry::Ambiguous) => true,
            #[cfg(any(feature = "hir-fhir", test))]
            Some(LegacyNominalEntry::SnapshotAmbiguousWithType(_)) => true,
            Some(LegacyNominalEntry::Unique(_)) | None => false,
        }
    }

    pub(super) fn identity_entries(
        &self,
    ) -> impl Iterator<
        Item = (
            DefId,
            InterfaceNominalKind,
            &InterfaceLibraryIdentity,
            LexSymbol,
        ),
    > {
        self.canonical.iter().filter_map(|(key, entry)| {
            Some((entry.def_id, key.kind, key.identity.as_ref()?, key.name))
        })
    }

    pub(super) fn canonical_entry(
        &self,
        kind: InterfaceNominalKind,
        identity: Option<&InterfaceLibraryIdentity>,
        name: LexSymbol,
    ) -> Option<CanonicalImportedNominal> {
        let key = ImportedNominalKey {
            kind,
            identity: identity.cloned(),
            name,
        };
        self.canonical
            .get(&key)
            .or_else(|| {
                let twin = twin_identity(identity?)?;
                self.canonical.get(&ImportedNominalKey {
                    identity: Some(twin),
                    ..key
                })
            })
            .copied()
    }

    pub(super) fn canonical_def_id_by_name(
        &self,
        kind: InterfaceNominalKind,
        identity: Option<&InterfaceLibraryIdentity>,
        name: &str,
        interner: &radix_lexer::Interner,
    ) -> Option<DefId> {
        let find = |identity: Option<&InterfaceLibraryIdentity>| {
            self.canonical.iter().find_map(|(key, entry)| {
                (key.kind == kind
                    && key.identity.as_ref() == identity
                    && interner.resolve(key.name) == name)
                    .then_some(entry.def_id)
            })
        };
        find(identity).or_else(|| find(Some(&twin_identity(identity?)?)))
    }

    pub(super) fn canonical_identity_known(&self, identity: &InterfaceLibraryIdentity) -> bool {
        let known = |identity: &InterfaceLibraryIdentity| {
            self.canonical
                .keys()
                .any(|key| key.identity.as_ref() == Some(identity))
        };
        known(identity) || twin_identity(identity).is_some_and(|twin| known(&twin))
    }

    #[cfg(any(feature = "hir-fhir", test))]
    pub(super) fn from_legacy_snapshot(
        unique: impl IntoIterator<Item = ((InterfaceNominalKind, LexSymbol), TypeId)>,
        ambiguous: impl IntoIterator<Item = (InterfaceNominalKind, LexSymbol)>,
    ) -> Self {
        let mut legacy_by_name = FxHashMap::default();
        for (key, ty) in unique {
            legacy_by_name.insert(key, LegacyNominalEntry::Unique(ty));
        }
        for key in ambiguous {
            let entry = match legacy_by_name.get(&key).copied() {
                Some(
                    LegacyNominalEntry::Unique(ty)
                    | LegacyNominalEntry::SnapshotAmbiguousWithType(ty),
                ) => LegacyNominalEntry::SnapshotAmbiguousWithType(ty),
                Some(LegacyNominalEntry::Ambiguous) | None => LegacyNominalEntry::Ambiguous,
            };
            legacy_by_name.insert(key, entry);
        }
        Self {
            legacy_by_name,
            canonical: FxHashMap::default(),
            foreign_defs: FxHashSet::default(),
        }
    }

    #[cfg(any(feature = "hir-fhir", test))]
    pub(super) fn legacy_entries(
        &self,
    ) -> impl Iterator<Item = ((InterfaceNominalKind, LexSymbol), LegacyNominalEntry)> + '_ {
        self.legacy_by_name
            .iter()
            .map(|(&key, &entry)| (key, entry))
    }
}

/// Package-supplied namespace visibility tiers, seam flags, self-test import key, and usage marks.
#[derive(Clone, Default)]
pub(super) struct NamespacePolicy {
    pub(super) exports: FxHashMap<LexSymbol, FxHashMap<LexSymbol, VisibilityTier>>,
    pub(super) seams: FxHashMap<LexSymbol, bool>,
    pub(super) declarations: FxHashMap<LexSymbol, FxHashMap<LexSymbol, VisibilityTier>>,
    pub(super) self_test_import: Option<LexSymbol>,
    pub(super) used: FxHashSet<LexSymbol>,
}

/// Installed portable file interfaces and consumer-side imported nominal metadata.
#[derive(Clone, Default)]
pub(super) struct ImportedInterfaceTables {
    pub(super) file_interfaces: FxHashMap<LexSymbol, ImportedFileInterface>,
    pub(super) ad_routes: Vec<ImportedAdRoute>,
    pub(super) enum_variants: FxHashMap<DefId, Vec<ImportedEnumVariant>>,
    pub(super) contract_type_params: FxHashMap<DefId, Vec<LexSymbol>>,
    pub(super) contract_sizes: FxHashMap<DefId, Option<Vec<LexSymbol>>>,
    pub(super) comparable_nominals: FxHashMap<DefId, Vec<bool>>,
    pub(super) enum_type_params: FxHashMap<DefId, Vec<LexSymbol>>,
    pub(super) contract_roles: FxHashMap<DefId, String>,
}

/// Selective-import routing and availability gates keyed by caller-owned binding `DefId`.
#[derive(Clone, Default)]
pub(super) struct SelectiveImportIndex {
    pub(super) types: FxHashMap<DefId, (LexSymbol, LexSymbol)>,
    pub(super) functions: FxHashMap<DefId, (LexSymbol, LexSymbol)>,
    pub(super) constants: FxHashMap<DefId, (LexSymbol, LexSymbol)>,
    pub(super) source_helpers: FxHashMap<DefId, crate::file_interface::DeviceSourceHelper>,
    pub(super) field_walk_templates: FxHashMap<DefId, (LexSymbol, LexSymbol)>,
    pub(super) air_callables: FxHashMap<DefId, (LexSymbol, LexSymbol)>,
    pub(super) shader_contract_roles: FxHashMap<DefId, String>,
    pub(super) api_deprecations: FxHashMap<DefId, crate::file_interface::InterfaceDeprecation>,
    pub(super) unavailable_bindings: FxHashMap<DefId, Vec<InterfaceUnavailable>>,
}

/// Reader-locale pack word surfaces and builtin keyword spelling tables.
#[derive(Clone, Default)]
pub(super) struct LocaleWordTables {
    pub(super) pack_type_aliases: FxHashMap<DefId, LexSymbol>,
    pub(super) deferred_rationals: FxHashSet<DefId>,
    pub(super) used_rationals: std::cell::RefCell<FxHashSet<DefId>>,
    pub(super) width_markers: FxHashMap<DefId, radix_types::numeric_width::NumericWidth>,
    pub(super) scribe_family_surfaces: FxHashSet<String>,
    pub(super) retired_prefix_not_surfaces: FxHashSet<String>,
    pub(super) math_word_by_key: FxHashMap<&'static str, LexSymbol>,
    pub(super) siste_word_symbols: FxHashSet<LexSymbol>,
}

/// Semantic metadata retained for one computational space (`spatium`) declaration.
#[derive(Debug, Clone, Default)]
pub struct SpaceMetadata {
    /// Declared axes in declaration order (`(DefId, Name)`), empty for derived spaces.
    pub axes: Vec<(DefId, LexSymbol)>,
    /// Fast lookup from axis name to its resolved `DefId`.
    pub axis_lookup: FxHashMap<LexSymbol, DefId>,
    /// Declared methods in declaration order (`(DefId, Name)`), empty for derived spaces.
    pub methods: Vec<(DefId, LexSymbol)>,
    /// Fast lookup from method name to its resolved `DefId`.
    pub method_lookup: FxHashMap<LexSymbol, DefId>,
    /// True when the space is defined by a derived domain algebra expression (`= ...`).
    pub is_derived: bool,
    /// Direct space `DefId`s referenced by a derived space definition (for cycle detection and axis lookup).
    pub derived_deps: Vec<DefId>,
    /// Direct space `DefId`s referenced by named point-axis domains (`axis point<D> a ∈ S`).
    /// Kept separate from `derived_deps` so nested point axes are never flattened.
    pub axis_domain_deps: Vec<DefId>,
}

/// Declaration-level semantic metadata stored alongside the symbol table.
#[derive(Clone, Default)]
pub(super) struct DeclarationMetadata {
    pub(super) generic_param_kinds: FxHashMap<DefId, Vec<radix_syntax::GenericParamKind>>,
    pub(super) generic_param_descriptors:
        FxHashMap<DefId, Vec<radix_types::GenericParamDescriptor>>,
    pub(super) commune_fields: FxHashMap<DefId, Vec<CommuneField>>,
    pub(super) schemas: FxHashMap<DefId, crate::SchemaDef>,
    pub(super) spaces: FxHashMap<DefId, SpaceMetadata>,
    pub(super) conversion_rows: FxHashMap<ConversionPair, Vec<ConversionRow>>,
}

/// Runtime-only resolve/lowering/checker side tables excluded from snapshots.
#[derive(Clone, Default)]
pub(super) struct AnalysisSideTables {
    pub(super) mutable_payload_binds: FxHashSet<DefId>,
    pub(super) immutable_payload_binds: FxHashSet<DefId>,
    pub(super) clausura_qualifiers: FxHashMap<radix_hir::HirId, CallableQualifiers>,
    pub(super) readonly_callables: FxHashSet<DefId>,
    pub(super) module_static_sizes: FxHashMap<LexSymbol, u64>,
    pub(super) shadowed_builtins: FxHashMap<radix_syntax::NodeId, DefId>,
    pub(super) tuple_element_labels: FxHashMap<DefId, Vec<Option<LexSymbol>>>,
    pub(super) subject_member_sets: FxHashMap<DefId, Vec<String>>,
}
