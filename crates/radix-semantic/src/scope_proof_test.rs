//! Bounded BFS model checks for the pure [`super::Resolver`] state machines.
//!
//! Verifies invariants across all reachable transitions of [`LexicalScopes`],
//! [`ImportedNominalIndex`], [`BuiltinTrappedState`], [`GpuBuiltinTable`], and
//! [`BareVariantBucket`] / [`VariantRegistry`] without HIR, type tables, or I/O.

use super::state::{
    BareVariantBucket, BuiltinRegistry, BuiltinTrappedState, GpuBuiltinTable, ImportedNominalIndex,
    LegacyNominalEntry, LexicalScopes, VariantRegistry,
};
use super::{BareVariantLookup, ScopeKind, Symbol, SymbolKind};
use crate::file_interface::{
    InterfaceBuiltinNominal, InterfaceLibraryIdentity, InterfaceNominalKind,
};
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::{Span, Symbol as LexSymbol};
use radix_types::{MirKernelBuiltin, TypeId};
use std::collections::{BTreeSet, VecDeque};

// ---------------------------------------------------------------------------
// 1. LexicalScopes bounded BFS model check
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ScopeOp {
    Enter(ScopeKind),
    Exit,
    BindLocal(u8),
    BindFunction(u8),
    BindStruct(u8),
    BindPackTypeAlias(u8),
    BindModule(u8),
}

const SCOPE_OPS: [ScopeOp; 16] = [
    ScopeOp::Enter(ScopeKind::Block),
    ScopeOp::Enter(ScopeKind::Loop),
    ScopeOp::Enter(ScopeKind::Breakable),
    ScopeOp::Enter(ScopeKind::Function),
    ScopeOp::Enter(ScopeKind::CarriedReduce),
    ScopeOp::Exit,
    ScopeOp::BindLocal(0),
    ScopeOp::BindLocal(1),
    ScopeOp::BindFunction(0),
    ScopeOp::BindFunction(1),
    ScopeOp::BindStruct(0),
    ScopeOp::BindStruct(1),
    ScopeOp::BindPackTypeAlias(0),
    ScopeOp::BindPackTypeAlias(1),
    ScopeOp::BindModule(0),
    ScopeOp::BindModule(1),
];

/// Abstract active stack frame for bounded BFS deduplication.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct FrameSummary {
    kind: u8,
    bindings: Vec<(u8, u32, u8)>,
    shadowed_types: Vec<(u8, u32, u8)>,
}

fn scope_kind_tag(kind: ScopeKind) -> u8 {
    match kind {
        ScopeKind::Global => 0,
        ScopeKind::Function => 1,
        ScopeKind::Block => 2,
        ScopeKind::Loop => 3,
        ScopeKind::Breakable => 4,
        ScopeKind::CarriedReduce => 5,
        _ => 9,
    }
}

fn kind_tag(kind: SymbolKind) -> u8 {
    match kind {
        SymbolKind::Local => 0,
        SymbolKind::Function => 1,
        SymbolKind::Struct => 2,
        SymbolKind::TypeAlias => 3,
        SymbolKind::Module => 4,
        _ => 9,
    }
}

fn summarize_active_chain(lexical: &LexicalScopes) -> Vec<FrameSummary> {
    let mut chain = Vec::new();
    let mut cursor = Some(lexical.current_scope_id());
    while let Some(id) = cursor {
        let scope = lexical.scope_at(id);
        let mut bindings: Vec<_> = scope
            .symbols
            .iter()
            .map(|(sym, entry)| (sym.0 as u8, entry.def_id.0, kind_tag(entry.kind)))
            .collect();
        bindings.sort_unstable();
        let mut shadowed_types: Vec<_> = scope
            .shadowed_types
            .iter()
            .map(|(sym, entry)| (sym.0 as u8, entry.def_id.0, kind_tag(entry.kind)))
            .collect();
        shadowed_types.sort_unstable();
        chain.push(FrameSummary {
            kind: scope_kind_tag(scope.kind),
            bindings,
            shadowed_types,
        });
        cursor = scope.parent;
    }
    chain.reverse();
    chain
}

fn reference_lookup(lexical: &LexicalScopes, name: LexSymbol) -> Option<DefId> {
    let mut cursor = Some(lexical.current_scope_id());
    while let Some(id) = cursor {
        let scope = lexical.scope_at(id);
        if let Some(entry) = scope.symbols.get(&name) {
            return Some(entry.def_id);
        }
        cursor = scope.parent;
    }
    None
}

fn assert_lexical_invariants(lexical: &LexicalScopes) {
    // 1. Eager lookup_shadow agrees with a brute-force walk for every name in the domain.
    for raw in 0..2u32 {
        let sym = LexSymbol(raw);
        assert_eq!(
            lexical.lookup(sym),
            reference_lookup(lexical, sym),
            "lookup_shadow drifted from active scope stack for symbol {raw}"
        );
    }

    // 2. Control-flow scope invariants: every loop is also breakable, and a Function frame
    //    blocks outer Loop/Breakable frames.
    if lexical.in_loop() {
        assert!(
            lexical.in_breakable(),
            "every loop scope must also satisfy in_breakable"
        );
    }
    if lexical.current().kind == ScopeKind::Function {
        assert!(
            !lexical.in_loop() && !lexical.in_breakable(),
            "a fresh Function frame must block enclosing loop/breakable queries"
        );
        assert!(lexical.in_function());
    }

    // 3. `lookup_type` never returns a non-type primary entry; if a type binding exists in the
    //    active chain (or was displaced into shadowed_types), `lookup_type` must find one.
    for raw in 0..2u32 {
        let sym = LexSymbol(raw);
        let expected_type = {
            let mut cursor = Some(lexical.current_scope_id());
            let mut found = None;
            while let Some(id) = cursor {
                let scope = lexical.scope_at(id);
                if let Some(entry) = scope.symbols.get(&sym)
                    && entry.kind.is_type()
                {
                    found = Some(entry.def_id);
                    break;
                }
                if let Some(entry) = scope.shadowed_types.get(&sym) {
                    found = Some(entry.def_id);
                    break;
                }
                cursor = scope.parent;
            }
            found
        };
        assert_eq!(lexical.lookup_type(sym), expected_type);
    }
}

#[test]
fn lexical_scopes_bounded_bfs_shadow_and_control_invariants() {
    let mut pack_aliases: FxHashMap<DefId, LexSymbol> = FxHashMap::default();
    pack_aliases.insert(DefId(100), LexSymbol(0));
    pack_aliases.insert(DefId(101), LexSymbol(1));

    let initial = LexicalScopes::new();
    assert_lexical_invariants(&initial);

    let mut visited: BTreeSet<Vec<FrameSummary>> = BTreeSet::new();
    let mut queue: VecDeque<(LexicalScopes, u32, usize)> = VecDeque::new();
    visited.insert(summarize_active_chain(&initial));
    queue.push_back((initial, 10, 0));

    let mut transitions_checked = 0usize;
    while let Some((state, next_id, depth)) = queue.pop_front() {
        if depth >= 4 || visited.len() >= 1500 {
            continue;
        }
        for &op in &SCOPE_OPS {
            let mut next = state.clone();
            let mut id_counter = next_id;
            match op {
                ScopeOp::Enter(kind) => {
                    if summarize_active_chain(&next).len() >= 4 {
                        continue;
                    }
                    next.enter_scope(kind);
                }
                ScopeOp::Exit => {
                    next.exit_scope();
                }
                ScopeOp::BindLocal(slot) => {
                    let def_id = DefId(id_counter);
                    id_counter += 1;
                    let _ = next.bind_name_in_current_scope(
                        LexSymbol(u32::from(slot)),
                        def_id,
                        SymbolKind::Local,
                        &pack_aliases,
                    );
                }
                ScopeOp::BindFunction(slot) => {
                    let def_id = DefId(id_counter);
                    id_counter += 1;
                    let _ = next.bind_name_in_current_scope(
                        LexSymbol(u32::from(slot)),
                        def_id,
                        SymbolKind::Function,
                        &pack_aliases,
                    );
                }
                ScopeOp::BindStruct(slot) => {
                    let def_id = DefId(id_counter);
                    id_counter += 1;
                    let _ = next.bind_name_in_current_scope(
                        LexSymbol(u32::from(slot)),
                        def_id,
                        SymbolKind::Struct,
                        &pack_aliases,
                    );
                }
                ScopeOp::BindPackTypeAlias(slot) => {
                    let def_id = DefId(100 + u32::from(slot));
                    let _ = next.bind_name_in_current_scope(
                        LexSymbol(u32::from(slot)),
                        def_id,
                        SymbolKind::TypeAlias,
                        &pack_aliases,
                    );
                }
                ScopeOp::BindModule(slot) => {
                    let def_id = DefId(id_counter);
                    id_counter += 1;
                    let _ = next.bind_name_in_current_scope(
                        LexSymbol(u32::from(slot)),
                        def_id,
                        SymbolKind::Module,
                        &pack_aliases,
                    );
                }
            }

            assert_lexical_invariants(&next);
            transitions_checked += 1;

            // Verify unwinding all the way to global always restores exact global bindings.
            let mut unwound = next.clone();
            for _ in 0..5 {
                unwound.exit_scope();
                assert_lexical_invariants(&unwound);
            }
            assert_eq!(unwound.current().kind, ScopeKind::Global);

            let summary = summarize_active_chain(&next);
            if visited.insert(summary) {
                queue.push_back((next, id_counter, depth + 1));
            }
        }
    }

    assert!(
        transitions_checked > 500,
        "BFS should explore a meaningful transition space (checked {transitions_checked})"
    );
}

// ---------------------------------------------------------------------------
// 2. ImportedNominalIndex bounded BFS model check
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum NominalRegOp {
    ModAUnique,
    ModBConflicting,
    NoneSameAsA,
    NoneDistinct,
}

const NOMINAL_OPS: [NominalRegOp; 4] = [
    NominalRegOp::ModAUnique,
    NominalRegOp::ModBConflicting,
    NominalRegOp::NoneSameAsA,
    NominalRegOp::NoneDistinct,
];

fn mod_identity(tag: &str) -> InterfaceLibraryIdentity {
    InterfaceLibraryIdentity {
        provider: "pkg".to_owned(),
        package: Some("demo".to_owned()),
        module_path: vec![tag.to_owned()],
    }
}

#[test]
fn imported_nominal_index_bounded_bfs_monotonic_ambiguity_and_canonical_isolation() {
    let name = LexSymbol(7);
    let kind = InterfaceNominalKind::Struct;
    let mod_a = mod_identity("a");
    let mod_b = mod_identity("b");

    let mut visited: BTreeSet<(Option<u8>, Option<u32>, Option<u32>, Option<u32>)> =
        BTreeSet::new();
    let mut queue: VecDeque<(ImportedNominalIndex, bool)> = VecDeque::new();

    let encode = |idx: &ImportedNominalIndex| {
        let legacy = if idx.legacy_is_ambiguous(kind, name) {
            Some(255u8)
        } else {
            idx.legacy_type(kind, name).map(|ty| ty.0 as u8)
        };
        let ca = idx
            .canonical_entry(kind, Some(&mod_a), name)
            .map(|e| e.ty.0);
        let cb = idx
            .canonical_entry(kind, Some(&mod_b), name)
            .map(|e| e.ty.0);
        let cn = idx.canonical_entry(kind, None, name).map(|e| e.ty.0);
        (legacy, ca, cb, cn)
    };

    let init = ImportedNominalIndex::default();
    visited.insert(encode(&init));
    queue.push_back((init, false));

    while let Some((state, was_ambiguous)) = queue.pop_front() {
        for &op in &NOMINAL_OPS {
            let mut next = state.clone();
            let (id, ty, def_id) = match op {
                NominalRegOp::ModAUnique => (Some(&mod_a), TypeId(1), DefId(101)),
                NominalRegOp::ModBConflicting => (Some(&mod_b), TypeId(2), DefId(102)),
                NominalRegOp::NoneSameAsA => (None, TypeId(1), DefId(103)),
                NominalRegOp::NoneDistinct => (None, TypeId(3), DefId(104)),
            };
            next.register(kind, id, name, ty, def_id);

            // Invariant 1: ambiguity is monotonic — once ambiguous, never reverts to Unique.
            if was_ambiguous {
                assert!(next.legacy_is_ambiguous(kind, name));
                assert_eq!(next.legacy_type(kind, name), None);
            }
            // Invariant 2: illegal state (both unique and ambiguous) is unrepresentable.
            assert!(
                !(next.legacy_is_ambiguous(kind, name) && next.legacy_type(kind, name).is_some())
            );

            // Invariant 3: canonical lookup always pairs (ty, def_id) and stays isolated by module.
            let canonical = next
                .canonical_entry(kind, id, name)
                .expect("just registered canonical entry must exist");
            assert_eq!(canonical.ty, ty);
            assert_eq!(canonical.def_id, def_id);
            assert!(next.is_foreign_def(def_id));

            // Invariant 4: snapshot round-trip preserves exact legacy Unique / Ambiguous partition.
            let mut unique_rows = Vec::new();
            let mut ambiguous_rows = Vec::new();
            for (k, entry) in next.legacy_entries() {
                match entry {
                    LegacyNominalEntry::Unique(t) => unique_rows.push((k, t)),
                    LegacyNominalEntry::Ambiguous => ambiguous_rows.push(k),
                    LegacyNominalEntry::SnapshotAmbiguousWithType(_) => {
                        panic!("live registration must never produce SnapshotAmbiguousWithType");
                    }
                }
            }
            let restored = ImportedNominalIndex::from_legacy_snapshot(unique_rows, ambiguous_rows);
            assert_eq!(
                restored.legacy_type(kind, name),
                next.legacy_type(kind, name)
            );
            assert_eq!(
                restored.legacy_is_ambiguous(kind, name),
                next.legacy_is_ambiguous(kind, name)
            );

            let key = encode(&next);
            if visited.insert(key) {
                let now_ambiguous = next.legacy_is_ambiguous(kind, name);
                queue.push_back((next, now_ambiguous));
            }
        }
    }

    assert!(visited.len() >= 10);
}

#[test]
fn imported_nominal_snapshot_preserves_explicit_dual_entries_and_stays_ambiguous_on_register() {
    let key = (InterfaceNominalKind::Struct, LexSymbol(1));
    let mut restored = ImportedNominalIndex::from_legacy_snapshot([(key, TypeId(42))], [key]);
    assert!(restored.legacy_is_ambiguous(InterfaceNominalKind::Struct, LexSymbol(1)));
    assert_eq!(
        restored.legacy_type(InterfaceNominalKind::Struct, LexSymbol(1)),
        Some(TypeId(42))
    );
    // Subsequent registration must not overwrite or clear the ambiguity marker.
    restored.register(
        InterfaceNominalKind::Struct,
        None,
        LexSymbol(1),
        TypeId(99),
        DefId(500),
    );
    assert!(restored.legacy_is_ambiguous(InterfaceNominalKind::Struct, LexSymbol(1)));
    assert_eq!(
        restored.legacy_type(InterfaceNominalKind::Struct, LexSymbol(1)),
        Some(TypeId(42))
    );
}

// ---------------------------------------------------------------------------
// 3. BuiltinTrappedState & GpuBuiltinTable & BuiltinRegistry proofs
// ---------------------------------------------------------------------------

#[test]
fn builtin_trapped_state_exhaustive_isomorphism_with_option_bool_pair() {
    #[derive(Clone, Copy)]
    enum Op {
        Register(DefId),
        MarkApplied,
    }

    let ops = [
        Op::Register(DefId(1)),
        Op::Register(DefId(2)),
        Op::MarkApplied,
    ];
    let mut visited: BTreeSet<(Option<u32>, bool)> = BTreeSet::new();
    let mut queue: VecDeque<(BuiltinTrappedState, Option<DefId>, bool)> = VecDeque::new();

    visited.insert((None, false));
    queue.push_back((BuiltinTrappedState::default(), None, false));

    while let Some((state, ref_def, ref_applied)) = queue.pop_front() {
        assert_eq!(state.def_id(), ref_def);
        assert_eq!(state.is_applied(), ref_applied);

        for &op in &ops {
            let mut next_state = state;
            let (mut next_def, mut next_applied) = (ref_def, ref_applied);
            match op {
                Op::Register(def_id) => {
                    next_state.register(def_id);
                    next_def = Some(def_id);
                }
                Op::MarkApplied => {
                    next_state.mark_applied();
                    next_applied = true;
                }
            }
            assert_eq!(next_state.def_id(), next_def);
            assert_eq!(next_state.is_applied(), next_applied);
            if visited.insert((next_def.map(|d| d.0), next_applied)) {
                queue.push_back((next_state, next_def, next_applied));
            }
        }
    }

    // All 6 states over {None, Some(1), Some(2)} x {false, true} must be reached.
    assert_eq!(visited.len(), 6);
}

#[test]
fn gpu_builtin_table_bounded_bfs_map_and_order_coherence() {
    let ops = [
        (DefId(1), MirKernelBuiltin::GlobalInvocationX),
        (DefId(1), MirKernelBuiltin::GlobalInvocationY),
        (DefId(2), MirKernelBuiltin::GlobalInvocationX),
        (DefId(2), MirKernelBuiltin::WorkgroupIdX),
    ];

    let mut visited: BTreeSet<Vec<(u32, u8)>> = BTreeSet::new();
    let mut queue: VecDeque<GpuBuiltinTable> = VecDeque::new();

    let encode = |table: &GpuBuiltinTable| -> Vec<(u32, u8)> {
        table
            .as_slice()
            .iter()
            .map(|(d, b)| {
                let tag = match b {
                    MirKernelBuiltin::GlobalInvocationX => 1,
                    MirKernelBuiltin::GlobalInvocationY => 2,
                    MirKernelBuiltin::WorkgroupIdX => 3,
                    _ => 9,
                };
                (d.0, tag)
            })
            .collect()
    };

    let init = GpuBuiltinTable::default();
    visited.insert(encode(&init));
    queue.push_back(init);

    while let Some(table) = queue.pop_front() {
        for &(def_id, builtin) in &ops {
            let old_order: Vec<DefId> = table.as_slice().iter().map(|(d, _)| *d).collect();
            let mut next = table.clone();
            next.register(def_id, builtin);

            // Coherence: every slice entry matches O(1) lookup, with no duplicate DefIds.
            let mut seen_defs = BTreeSet::new();
            for &(d, b) in next.as_slice() {
                assert!(
                    seen_defs.insert(d.0),
                    "duplicate DefId in gpu_builtins_order"
                );
                assert_eq!(next.get(d), Some(b));
            }
            assert_eq!(next.get(def_id), Some(builtin));

            // First-registration order is preserved on update and appended on insert.
            let new_order: Vec<DefId> = next.as_slice().iter().map(|(d, _)| *d).collect();
            if old_order.contains(&def_id) {
                assert_eq!(new_order, old_order);
            } else {
                let mut expected = old_order;
                expected.push(def_id);
                assert_eq!(new_order, expected);
            }

            if visited.insert(encode(&next)) {
                queue.push_back(next);
            }
        }
    }

    assert!(visited.len() >= 10);
}

#[test]
fn builtin_registry_coupled_registrations_and_status_variant_order_independence() {
    let mut reg = BuiltinRegistry::default();
    assert_eq!(reg.template(), None);
    assert_eq!(reg.envelope_def_id(), None);
    assert!(reg.envelope_field_symbols().is_empty());

    reg.register_template(DefId(1), LexSymbol(10), LexSymbol(11));
    let template = reg.template().expect("template registered");
    assert_eq!(template.def_id, DefId(1));
    assert_eq!(template.template_field, LexSymbol(10));
    assert_eq!(template.params_field, LexSymbol(11));

    reg.register_envelope(DefId(2), vec![LexSymbol(20), LexSymbol(21)]);
    assert_eq!(reg.envelope_def_id(), Some(DefId(2)));
    assert_eq!(
        reg.envelope_field_symbols(),
        &[LexSymbol(20), LexSymbol(21)]
    );
    assert_eq!(
        reg.nominal_def_id(InterfaceBuiltinNominal::Scrinium),
        Some(DefId(2))
    );
    assert_eq!(
        reg.nominal_for_def_id(InterfaceNominalKind::Struct, DefId(2)),
        Some(InterfaceBuiltinNominal::Scrinium)
    );
    assert_eq!(
        reg.nominal_for_def_id(InterfaceNominalKind::Enum, DefId(2)),
        None
    );

    // Status variants may be pushed before `register_status` (matching `frame_types.rs`).
    reg.push_status_variant(DefId(10), LexSymbol(30));
    assert!(reg.status_variants(DefId(3)).is_empty());
    reg.register_status(DefId(3));
    assert_eq!(
        reg.status_variants(DefId(3)),
        vec![(DefId(10), LexSymbol(30))]
    );
    assert_eq!(reg.status_variants(DefId(99)), Vec::new());
}

// ---------------------------------------------------------------------------
// 4. BareVariantBucket & VariantRegistry exhaustive precedence check
// ---------------------------------------------------------------------------

#[test]
fn bare_variant_bucket_and_registry_exhaustive_precedence() {
    // Test BareVariantBucket transitions directly.
    let mut bucket = BareVariantBucket::Empty;
    assert_eq!(bucket.into_lookup(), None);
    bucket.record(DefId(1));
    assert_eq!(
        bucket.into_lookup(),
        Some(BareVariantLookup::Single(DefId(1)))
    );
    bucket.record(DefId(2));
    assert_eq!(
        bucket.into_lookup(),
        Some(BareVariantLookup::Ambiguous { defining_unions: 2 })
    );
    bucket.record(DefId(3));
    assert_eq!(
        bucket.into_lookup(),
        Some(BareVariantLookup::Ambiguous { defining_unions: 3 })
    );

    // Exhaustive precedence grid over (user, imported, builtin_local) counts in 0..=2.
    let name = LexSymbol(5);
    for user_n in 0..=2usize {
        for imported_n in 0..=2usize {
            for builtin_n in 0..=2usize {
                let mut variants = VariantRegistry::default();
                let mut symbols = FxHashMap::default();
                let mut imported_enums = FxHashMap::default();
                let mut next_var = 500u32;

                let mut add_variant = |parent: DefId, is_imported: bool| -> DefId {
                    let var_id = DefId(next_var);
                    next_var += 1;
                    symbols.insert(
                        var_id,
                        Symbol {
                            def_id: var_id,
                            name,
                            kind: SymbolKind::Variant,
                            ty: None,
                            mutable: false,
                            span: Span::default(),
                        },
                    );
                    if is_imported {
                        imported_enums.entry(parent).or_insert_with(Vec::new);
                    }
                    variants.insert_links(var_id, parent, name);
                    var_id
                };

                let mut user_ids = Vec::new();
                for i in 0..user_n {
                    user_ids.push(add_variant(
                        DefId(super::USER_DEF_ID_BASE + i as u32),
                        false,
                    ));
                }
                let mut imported_ids = Vec::new();
                for i in 0..imported_n {
                    imported_ids.push(add_variant(
                        DefId(super::USER_DEF_ID_BASE + 100 + i as u32),
                        true,
                    ));
                }
                let mut builtin_ids = Vec::new();
                for i in 0..builtin_n {
                    builtin_ids.push(add_variant(DefId(1 + i as u32), false));
                }

                let actual = variants.lookup_bare(name, &symbols, &imported_enums);
                let expected = if user_n == 1 {
                    BareVariantLookup::Single(user_ids[0])
                } else if user_n > 1 {
                    BareVariantLookup::Ambiguous {
                        defining_unions: user_n,
                    }
                } else if imported_n == 1 {
                    BareVariantLookup::Single(imported_ids[0])
                } else if imported_n > 1 {
                    BareVariantLookup::Ambiguous {
                        defining_unions: imported_n,
                    }
                } else if builtin_n == 1 {
                    BareVariantLookup::Single(builtin_ids[0])
                } else if builtin_n > 1 {
                    BareVariantLookup::Ambiguous {
                        defining_unions: builtin_n,
                    }
                } else {
                    BareVariantLookup::None
                };
                assert_eq!(
                    actual, expected,
                    "precedence mismatch for user={user_n}, imported={imported_n}, builtin={builtin_n}"
                );
            }
        }
    }
}
