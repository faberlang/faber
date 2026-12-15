//! Bounded BFS model checks and lockstep refinement proofs for [`TypingState`].
//!
//! Runs purely in memory over small integer IDs (no `Kernel`, `Program`, or I/O)
//! to verify:
//! - Lockstep observational equivalence against the original cloned-flat-map
//!   save/restore specification across both [`TypingMode::Raw`] and
//!   [`TypingMode::Legal`].
//! - Scope-stack safety (`depth >= 1` always; `exit_scope` at root returns
//!   `Err(ScopeUnderflow)` with zero torn-state mutation).
//! - Fragment binding consistency and shadowing/restoration across nested scopes.
//! - Coupled signed-64 arithmetic fault monotonicity (`has_signed_arithmetic_fault()
//!   == !signed_sites().is_empty()`, never rolled back on `exit_scope`).
//! - Liveness/termination: every reachable state unwinds cleanly to depth 1 in
//!   exactly `depth - 1` pops.

use super::{FragmentBindOutcome, ScopeUnderflow, TypingMode, TypingState, TypingStateSnapshot};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

type ProofState = TypingState<u8, u8, u8, u8, u8>;
type ProofSnapshot = TypingStateSnapshot<u8, u8, u8, u8, u8>;

/// Reference model matching the original save/restore cloned-flat-map semantics
/// plus the explicit `arithmetic_fault: bool` cache.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct RefTypingModel {
    mode: TypingMode,
    saved_scopes: Vec<(BTreeMap<u8, u8>, BTreeMap<u8, u8>)>,
    vars: BTreeMap<u8, u8>,
    frags: BTreeMap<u8, u8>,
    arithmetic_fault: bool,
    signed_sites: BTreeMap<u8, &'static str>,
}

impl RefTypingModel {
    fn new(mode: TypingMode) -> Self {
        Self {
            mode,
            saved_scopes: Vec::new(),
            vars: BTreeMap::new(),
            frags: BTreeMap::new(),
            arithmetic_fault: false,
            signed_sites: BTreeMap::new(),
        }
    }

    fn enter_scope(&mut self) {
        self.saved_scopes
            .push((self.vars.clone(), self.frags.clone()));
    }

    fn exit_scope(&mut self) -> Result<(), ScopeUnderflow> {
        let Some((vars, frags)) = self.saved_scopes.pop() else {
            return Err(ScopeUnderflow);
        };
        self.vars = vars;
        self.frags = frags;
        Ok(())
    }

    fn bind_var(&mut self, var: u8, ty: u8) {
        self.vars.insert(var, ty);
    }

    fn bind_frag(&mut self, frag: u8, spec: u8) -> FragmentBindOutcome<u8> {
        match self.frags.insert(frag, spec) {
            Some(previous) if previous != spec => FragmentBindOutcome::SpecChanged {
                previous,
                next: spec,
            },
            Some(_) | None => FragmentBindOutcome::Consistent,
        }
    }

    fn record_signed_site(&mut self, site: u8, detail: &'static str) {
        self.arithmetic_fault = true;
        self.signed_sites.insert(site, detail);
    }
}

#[derive(Debug, Clone, Copy)]
enum TypingAction {
    EnterScope,
    ExitScope,
    BindVar(u8, u8),
    BindFrag(u8, u8),
    RecordSignedSite(u8, &'static str),
}

fn assert_coupled_invariants(
    state: &TypingState<u8, u8, u8, u8, u8>,
    model: &RefTypingModel,
    vars: &[u8],
    frags: &[u8],
) {
    assert_eq!(state.mode(), model.mode);
    let is_legal = model.mode == TypingMode::Legal;
    assert_eq!(state.admits_legal_nodes(), is_legal);
    assert_eq!(state.widens_narrow_signed_neg(), is_legal);
    assert_eq!(state.widens_i32_div(), is_legal);

    assert!(state.depth() >= 1);
    assert_eq!(state.depth(), 1 + model.saved_scopes.len());

    for var in vars {
        assert_eq!(state.lookup_var(var), model.vars.get(var));
    }
    for frag in frags {
        assert_eq!(state.lookup_frag(frag), model.frags.get(frag));
    }

    assert_eq!(state.has_signed_arithmetic_fault(), model.arithmetic_fault);
    assert_eq!(
        state.has_signed_arithmetic_fault(),
        !state.signed_sites().is_empty()
    );
    assert_eq!(state.signed_sites(), &model.signed_sites);
}

fn assert_unwind_liveness(
    state: &TypingState<u8, u8, u8, u8, u8>,
    model: &RefTypingModel,
    vars: &[u8],
    frags: &[u8],
) {
    let mut unwound = state.clone();
    let mut unwound_model = model.clone();
    let expected_pops = state.depth() - 1;
    let initial_sites = state.signed_sites().clone();

    for _ in 0..expected_pops {
        assert_eq!(unwound.exit_scope(), Ok(()));
        assert_eq!(unwound_model.exit_scope(), Ok(()));
        assert_coupled_invariants(&unwound, &unwound_model, vars, frags);
    }

    assert_eq!(unwound.depth(), 1);
    let before_underflow = unwound.snapshot();
    assert_eq!(unwound.exit_scope(), Err(ScopeUnderflow));
    assert_eq!(unwound_model.exit_scope(), Err(ScopeUnderflow));
    assert_eq!(unwound.snapshot(), before_underflow);
    assert_eq!(unwound.signed_sites(), &initial_sites);
}

fn apply_action(
    state: &mut TypingState<u8, u8, u8, u8, u8>,
    model: &mut RefTypingModel,
    action: TypingAction,
    max_depth: usize,
) -> bool {
    let prior_sites = state.signed_sites().clone();
    let prior_fault = state.has_signed_arithmetic_fault();

    match action {
        TypingAction::EnterScope => {
            if state.depth() >= max_depth {
                return false;
            }
            state.enter_scope();
            model.enter_scope();
        }
        TypingAction::ExitScope => {
            let before = state.snapshot();
            let got = state.exit_scope();
            let expected = model.exit_scope();
            assert_eq!(got, expected);
            if got.is_err() {
                assert_eq!(state.snapshot(), before);
            }
        }
        TypingAction::BindVar(var, ty) => {
            state.bind_var(var, ty);
            model.bind_var(var, ty);
        }
        TypingAction::BindFrag(frag, spec) => {
            let got = state.bind_frag(frag, spec);
            let expected = model.bind_frag(frag, spec);
            assert_eq!(got, expected);
        }
        TypingAction::RecordSignedSite(site, detail) => {
            state.record_signed_site(site, detail);
            model.record_signed_site(site, detail);
        }
    }

    // Monotonicity: signed_sites keys and fault flag never regress.
    for (site, detail) in &prior_sites {
        assert_eq!(state.signed_sites().get(site), Some(detail));
    }
    if prior_fault {
        assert!(state.has_signed_arithmetic_fault());
    }
    true
}

fn run_bfs_proof(
    mode: TypingMode,
    max_depth: usize,
    actions: &[TypingAction],
    vars: &[u8],
    frags: &[u8],
) -> usize {
    let initial_state = TypingState::new(mode);
    let initial_model = RefTypingModel::new(mode);
    assert_coupled_invariants(&initial_state, &initial_model, vars, frags);

    let mut visited: BTreeSet<ProofSnapshot> = BTreeSet::new();
    let mut queue: VecDeque<(ProofState, RefTypingModel)> = VecDeque::new();
    visited.insert(initial_state.snapshot());
    queue.push_back((initial_state, initial_model));

    while let Some((state, model)) = queue.pop_front() {
        assert_coupled_invariants(&state, &model, vars, frags);
        assert_unwind_liveness(&state, &model, vars, frags);

        for &action in actions {
            let mut next_state = state.clone();
            let mut next_model = model.clone();
            if !apply_action(&mut next_state, &mut next_model, action, max_depth) {
                continue;
            }
            assert_coupled_invariants(&next_state, &next_model, vars, frags);
            if visited.insert(next_state.snapshot()) {
                queue.push_back((next_state, next_model));
            }
        }
    }
    visited.len()
}

#[test]
fn bfs_proves_nested_scope_shadowing_fragment_mismatch_and_signed_site_refinement() {
    const ACTIONS: [TypingAction; 7] = [
        TypingAction::EnterScope,
        TypingAction::ExitScope,
        TypingAction::BindVar(0, 0),
        TypingAction::BindVar(0, 1),
        TypingAction::BindFrag(0, 0),
        TypingAction::BindFrag(0, 1),
        TypingAction::RecordSignedSite(0, "i64 add"),
    ];
    for mode in [TypingMode::Raw, TypingMode::Legal] {
        let explored = run_bfs_proof(mode, 3, &ACTIONS, &[0], &[0]);
        // Exact reachable space: (9 + 81 + 729) scope stacks * 2 signed_site states = 1638.
        assert_eq!(explored, 1638, "mode={mode:?}");
    }
}

#[test]
fn bfs_proves_multi_binding_and_multi_site_non_interference() {
    const ACTIONS: [TypingAction; 10] = [
        TypingAction::EnterScope,
        TypingAction::ExitScope,
        TypingAction::BindVar(0, 0),
        TypingAction::BindVar(0, 1),
        TypingAction::BindVar(1, 0),
        TypingAction::BindFrag(0, 0),
        TypingAction::BindFrag(0, 1),
        TypingAction::BindFrag(1, 0),
        TypingAction::RecordSignedSite(0, "i64 add"),
        TypingAction::RecordSignedSite(1, "u32 mul"),
    ];
    let explored = run_bfs_proof(TypingMode::Legal, 2, &ACTIONS, &[0, 1], &[0, 1]);
    // Exact reachable space: (36 + 1296) scope stacks * 4 signed_site subsets = 5328.
    assert_eq!(explored, 5328);
}
