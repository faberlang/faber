//! Bounded BFS model checks and atomicity proofs for `SpecializationWorklist`
//! and transactional instance staging in `lower/monomorphize.rs`.
//!
//! Runs without HIR/MIR lowering, type-arena mutation, or I/O by instantiating
//! the pure `SpecializationWorklist<u8>` over a tiny key domain and small budget
//! and checking lockstep refinement against a reference model across every
//! reachable state.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::*;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct WorklistModel {
    budget_limit: usize,
    seeded: BTreeMap<u8, u32>,
    published: Vec<(u8, u32)>,
    queue: Vec<u32>,
    halted: bool,
    next_id: Option<u32>,
    seeds_added: u8,
}

impl WorklistModel {
    fn new(budget_limit: usize, next_id: Option<u32>) -> Self {
        Self {
            budget_limit,
            seeded: BTreeMap::new(),
            published: Vec::new(),
            queue: Vec::new(),
            halted: false,
            next_id,
            seeds_added: 0,
        }
    }

    fn lookup(&self, key: u8) -> Option<u32> {
        self.seeded.get(&key).copied().or_else(|| {
            self.published
                .iter()
                .find_map(|&(k, id)| (k == key).then_some(id))
        })
    }
}

#[derive(Debug, Clone, Copy)]
enum WorklistOp {
    SeedCaller(u32),
    AdmitCommit { key: u8, aux_count: u32 },
    AdmitAbort { key: u8, aux_count: u32 },
    PopWork,
    Halt,
}

const CORE_OPS: [WorklistOp; 11] = [
    WorklistOp::SeedCaller(0),
    WorklistOp::AdmitCommit { key: 0, aux_count: 0 },
    WorklistOp::AdmitCommit { key: 1, aux_count: 1 },
    WorklistOp::AdmitCommit { key: 2, aux_count: 2 },
    WorklistOp::AdmitAbort { key: 0, aux_count: 1 },
    WorklistOp::AdmitAbort { key: 1, aux_count: 2 },
    WorklistOp::AdmitAbort { key: 2, aux_count: 0 },
    WorklistOp::PopWork,
    WorklistOp::Halt,
    WorklistOp::AdmitCommit { key: 1, aux_count: 0 },
    WorklistOp::AdmitCommit { key: 2, aux_count: 0 },
];

fn reserve_aux_ids(staged: &mut StagedAllocation<u8>, aux_count: u32, start_id: u32) -> Option<Vec<u32>> {
    let mut ids = Vec::with_capacity(aux_count as usize);
    for offset in 0..aux_count {
        let id = staged.reserve_aux_id()?;
        assert_eq!(id.0, start_id + 1 + offset);
        ids.push(id.0);
    }
    assert_eq!(staged.aux_count(), aux_count);
    Some(ids)
}

fn apply_worklist_op(machine: &mut SpecializationWorklist<u8>, model: &mut WorklistModel, op: WorklistOp) {
    match op {
        WorklistOp::SeedCaller(id) => {
            if model.seeds_added >= 1 {
                return;
            }
            machine.seed_caller(MirFunctionId(id));
            if !model.halted {
                model.queue.push(id);
                model.seeds_added += 1;
            }
        }
        WorklistOp::AdmitCommit { key, aux_count } => {
            let plan = machine.begin_admission(&key);
            if let Some(existing) = model.lookup(key) {
                assert_eq!(plan, AdmissionPlan::Reuse(MirFunctionId(existing)));
                return;
            }
            if model.published.len() >= model.budget_limit {
                assert_eq!(plan, AdmissionPlan::BudgetExceeded { limit: model.budget_limit });
                return;
            }
            let Some(primary_id) = model.next_id else {
                assert_eq!(plan, AdmissionPlan::IdSpaceExhausted);
                return;
            };
            let AdmissionPlan::Stage(mut staged) = plan else {
                panic!("expected staged reservation, got {plan:?}");
            };
            assert_eq!(staged.primary_id(), MirFunctionId(primary_id));
            let expected_after_aux = primary_id
                .checked_add(aux_count)
                .map(|last_used| last_used.checked_add(1));
            let reserved = reserve_aux_ids(&mut staged, aux_count, primary_id);
            let Some(next_after_commit) = expected_after_aux else {
                assert!(reserved.is_none(), "aux reservation must fail cleanly on u32 overflow");
                // Dropping `staged` on aux overflow leaves machine untouched.
                return;
            };
            assert!(reserved.is_some());
            let commit_result = machine.commit_admission(staged);
            if model.halted {
                assert_eq!(commit_result, Err(CommitError::Halted));
                return;
            }
            assert_eq!(commit_result, Ok(MirFunctionId(primary_id)));
            model.next_id = next_after_commit;
            model.published.push((key, primary_id));
            model.queue.push(primary_id);
        }
        WorklistOp::AdmitAbort { key, aux_count } => {
            let before_next = machine.next_id();
            let before_published = machine.published().to_vec();
            let before_index_len = machine.instance_index_len();
            let before_pending = machine.pending_work().to_vec();
            let before_halted = machine.is_halted();

            if let AdmissionPlan::Stage(mut staged) = machine.begin_admission(&key) {
                for _ in 0..aux_count {
                    let _ = staged.reserve_aux_id();
                }
                drop(staged);
            }

            // Aborting a staged allocation must NEVER mutate any machine state.
            assert_eq!(machine.next_id(), before_next);
            assert_eq!(machine.published(), before_published.as_slice());
            assert_eq!(machine.instance_index_len(), before_index_len);
            assert_eq!(machine.pending_work(), before_pending.as_slice());
            assert_eq!(machine.is_halted(), before_halted);
        }
        WorklistOp::PopWork => {
            let got = machine.pop_work();
            let expected = if model.halted {
                None
            } else {
                model.queue.pop().map(MirFunctionId)
            };
            assert_eq!(got, expected);
        }
        WorklistOp::Halt => {
            machine.halt();
            model.halted = true;
            model.queue.clear();
        }
    }
}

fn assert_worklist_invariants(machine: &SpecializationWorklist<u8>, model: &WorklistModel) {
    assert_eq!(machine.is_halted(), model.halted);
    assert_eq!(machine.next_id(), model.next_id.map(MirFunctionId));
    assert_eq!(machine.seeded_count(), model.seeded.len());

    // Published order and bijection against instance_index.
    let expected_published: Vec<(u8, MirFunctionId)> = model
        .published
        .iter()
        .map(|&(k, id)| (k, MirFunctionId(id)))
        .collect();
    assert_eq!(machine.published(), expected_published.as_slice());
    assert_eq!(
        machine.instance_index_len(),
        model.seeded.len() + model.published.len(),
        "instance_index must stay in exact bijection with seeded + newly published keys"
    );
    assert!(
        machine.published().len() <= model.budget_limit,
        "newly published keys must never exceed budget_limit"
    );

    // Every seeded and published key resolves to a unique function ID.
    let mut seen_ids = BTreeSet::new();
    for (&k, &id) in &model.seeded {
        assert_eq!(machine.instance_for(&k), Some(MirFunctionId(id)));
        assert_eq!(machine.begin_admission(&k), AdmissionPlan::Reuse(MirFunctionId(id)));
        assert!(seen_ids.insert(id), "duplicate function ID {id}");
    }
    for &(k, id) in &model.published {
        assert!(!model.seeded.contains_key(&k), "published key {k} collided with seeded key");
        assert_eq!(machine.instance_for(&k), Some(MirFunctionId(id)));
        assert_eq!(machine.begin_admission(&k), AdmissionPlan::Reuse(MirFunctionId(id)));
        assert!(seen_ids.insert(id), "duplicate function ID {id}");
    }

    // Pending worklist matches model queue; halted machine has empty queue.
    let expected_queue: Vec<MirFunctionId> = model.queue.iter().copied().map(MirFunctionId).collect();
    assert_eq!(machine.pending_work(), expected_queue.as_slice());
    if model.halted {
        assert!(machine.pending_work().is_empty());
    }

    // Illegal-transition probes on a clone: must fail cleanly with zero state mutation.
    assert_illegal_commits_rejected(machine, model);

    // Liveness / termination probe: draining a clone via pop_work terminates in exact queue length.
    let mut drain = machine.clone();
    let mut pops = 0usize;
    while drain.pop_work().is_some() {
        pops += 1;
        assert!(pops <= model.budget_limit + usize::from(model.seeds_added) + 1);
    }
    assert_eq!(pops, model.queue.len());
}

fn assert_illegal_commits_rejected(machine: &SpecializationWorklist<u8>, model: &WorklistModel) {
    // 1. Double-committing any already-present key fails with DuplicateKey (or Halted) without mutation.
    if let Some((&existing_key, &existing_id)) = model
        .seeded
        .iter()
        .next()
        .or_else(|| model.published.first().map(|(k, id)| (k, id)))
    {
        let mut probe = machine.clone();
        let forged = StagedAllocation {
            key: existing_key,
            primary_id: MirFunctionId(existing_id),
            base_next_id: probe.next_id(),
            cursor_next_id: probe
                .next_id()
                .and_then(|id| id.0.checked_add(1).map(MirFunctionId)),
            aux_count: 0,
        };
        let err = probe
            .commit_admission(forged)
            .expect_err("duplicate key commit must fail");
        let expected = if model.halted {
            CommitError::Halted
        } else {
            CommitError::DuplicateKey
        };
        assert_eq!(err, expected);
        assert_eq!(probe.next_id(), machine.next_id());
        assert_eq!(probe.published(), machine.published());
    }

    // 2. Stale reservation (after another commit advanced next_id) fails with StaleAllocation.
    if !model.halted
        && model.published.len() + 1 < model.budget_limit
        && let AdmissionPlan::Stage(stale) = machine.begin_admission(&99)
        && let AdmissionPlan::Stage(winner) = machine.begin_admission(&98)
    {
        let mut probe = machine.clone();
        assert!(probe.commit_admission(winner).is_ok());
        let after_winner_next = probe.next_id();
        let after_winner_len = probe.published().len();
        assert_eq!(probe.commit_admission(stale), Err(CommitError::StaleAllocation));
        assert_eq!(probe.next_id(), after_winner_next);
        assert_eq!(probe.published().len(), after_winner_len);
    }

    // 3. Forged fresh-key reservation when at budget fails with BudgetExceeded (or Halted).
    if model.published.len() >= model.budget_limit {
        let mut probe = machine.clone();
        let forged = StagedAllocation {
            key: 200,
            primary_id: MirFunctionId(999),
            base_next_id: probe.next_id(),
            cursor_next_id: probe
                .next_id()
                .and_then(|id| id.0.checked_add(1).map(MirFunctionId)),
            aux_count: 0,
        };
        let err = probe
            .commit_admission(forged)
            .expect_err("over-budget commit must fail");
        let expected = if model.halted {
            CommitError::Halted
        } else {
            CommitError::BudgetExceeded
        };
        assert_eq!(err, expected);
        assert_eq!(probe.published().len(), model.budget_limit);
    }
}

fn run_worklist_bfs(
    initial_machine: SpecializationWorklist<u8>,
    initial_model: WorklistModel,
    ops: &[WorklistOp],
) -> BTreeSet<WorklistModel> {
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(initial_model.clone());
    queue.push_back((initial_machine, initial_model));

    while let Some((machine, model)) = queue.pop_front() {
        assert_worklist_invariants(&machine, &model);
        for &op in ops {
            let mut next_machine = machine.clone();
            let mut next_model = model.clone();
            apply_worklist_op(&mut next_machine, &mut next_model, op);
            assert_worklist_invariants(&next_machine, &next_model);
            if visited.insert(next_model.clone()) {
                queue.push_back((next_machine, next_model));
            }
        }
    }
    visited
}

#[test]
fn specialization_worklist_bfs_lockstep_refinement_proof() {
    // 1. Unseeded local monomorphization with budget = 2 across 3 distinct keys.
    let unseeded = run_worklist_bfs(
        SpecializationWorklist::new(2, Some(MirFunctionId(10))),
        WorklistModel::new(2, Some(10)),
        &CORE_OPS,
    );
    assert!(
        unseeded.len() >= 40,
        "expected rich unseeded state space, got {}",
        unseeded.len()
    );
    assert!(unseeded.iter().any(|m| m.published.len() == 2), "must reach budget saturation");
    assert!(unseeded.iter().any(|m| m.halted), "must reach halted state");

    // 2. Pre-seeded specialization (key 0 already exists with ID 5): proves
    // seeded instances never consume budget_limit and remain free to reuse
    // even after 2 new keys saturate budget_limit = 2.
    let mut seeded_machine = SpecializationWorklist::new(2, Some(MirFunctionId(10)));
    assert!(seeded_machine.seed_existing(0, MirFunctionId(5)));
    assert!(!seeded_machine.seed_existing(0, MirFunctionId(6)));
    let mut seeded_model = WorklistModel::new(2, Some(10));
    seeded_model.seeded.insert(0, 5);

    let seeded = run_worklist_bfs(seeded_machine, seeded_model, &CORE_OPS);
    assert!(seeded.len() >= 30, "expected rich pre-seeded state space, got {}", seeded.len());
    assert!(
        seeded
            .iter()
            .any(|m| m.seeded.len() == 1 && m.published.len() == 2),
        "must reach full new-instance budget alongside pre-seeded key"
    );
}

#[test]
fn specialization_worklist_id_space_exhaustion_bfs_proof() {
    // Start 2 IDs below u32::MAX so u32::MAX-2, u32::MAX-1, u32::MAX, and None
    // are all exercised across primary + auxiliary helper reservations.
    let near_max = u32::MAX - 2;
    let ops = [
        WorklistOp::AdmitCommit { key: 0, aux_count: 0 },
        WorklistOp::AdmitCommit { key: 1, aux_count: 1 },
        WorklistOp::AdmitCommit { key: 2, aux_count: 2 },
        WorklistOp::AdmitAbort { key: 0, aux_count: 2 },
        WorklistOp::AdmitAbort { key: 2, aux_count: 3 },
        WorklistOp::PopWork,
    ];
    let visited = run_worklist_bfs(
        SpecializationWorklist::new(3, Some(MirFunctionId(near_max))),
        WorklistModel::new(3, Some(near_max)),
        &ops,
    );
    assert!(visited.iter().any(|m| m.next_id.is_none()), "must exhaust u32::MAX ID space");
    assert!(
        visited
            .iter()
            .any(|m| m.published.iter().any(|&(_, id)| id == u32::MAX)),
        "must cleanly allocate u32::MAX as a valid primary ID"
    );
    assert!(
        visited
            .iter()
            .any(|m| m.next_id.is_none() && m.published.len() == 1),
        "must reach exhaustion via single primary + 2 auxiliary helper IDs"
    );
}

#[test]
fn ensure_instance_failed_specialization_leaves_zero_torn_state() {
    use radix_hir::LibraryRegistry;
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::analyzed_application::AnalysisStamp;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{
        FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
    };
    use radix_target::Target;

    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack("main {}", &pack));
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    assert!(analysis.success());

    let libraries = LibraryRegistry::default();
    let facts = FunctionFactTable::default();
    let uses = ResolvedUseIndex::default();
    let identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display = DisplayTokens::latin();
    let unit = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().unwrap(),
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &facts,
        resolved_uses: &uses,
        qualified_identities: &identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display,
        interner: &parsed.interner,
    };

    let mut types = analysis.types.clone();
    let mut interner = parsed.interner.clone();
    let param_name = interner.intern("T");
    let param_ty = types.intern(Type::Param(param_name));
    let concrete_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();
    let source = DefId(77);

    // Synthetic helper (source == None) whose declaration carries T so
    // `specialize_synthetic_callees` clones it before deferred tensor-limes
    // resolution fails.
    let helper = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: MirType::semantic(param_ty),
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![MirLocalDecl {
            id: MirLocalId(0),
            name: None,
            ty: MirType::semantic(param_ty),
            mutable: false,
            span,
        }],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            span,
            statements: vec![],
            terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span },
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    // Template calls the synthetic helper (which succeeds in staging) and has a
    // deferred tensor-limes row whose placeholder is absent (so specialization
    // fails AFTER helper cloning).
    let template = MirFunction {
        id: MirFunctionId(2),
        source: Some(source),
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            span,
            statements: vec![MirStatement {
                kind: MirStatementKind::Call {
                    destination: None,
                    callee: MirCallee::Function(helper.id),
                    args: vec![],
                },
                span,
            }],
            terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span },
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let s = Symbol(0);
    let diagnostics = DiagnosticSymbols {
        format_template: s,
        nihil: s,
        lockstep_length_mismatch: s,
        ordo_no_member: s,
        potentia_negative_exponent: s,
        numerus_division_failed: s,
        modulus_division_failed: s,
        numerus_overflow: s,
        negative_shift_count: s,
        range_step_not_positive: s,
        map_changed_size: s,
        ponde_invalid_index: s,
        accipe_invalid_index: s,
        at_out_of_range: s,
        insert_out_of_range: s,
        swap_out_of_range: s,
        slice_out_of_range: s,
        slice_view_out_of_range: s,
        take_out_of_range: s,
        take_last_out_of_range: s,
        drop_out_of_range: s,
        ranged_push_past_maximum: s,
        ranged_remove_below_minimum: s,
        bounded_push_past_capacity: s,
        point_membership_failed: s,
        space_enumeration_budget: s,
        space_axis_duplicate_coordinate: s,
        mapping_small_ordinal_budget: s,
        mapping_inverse_budget: s,
        rounding_hints: [s; 4],
    };

    let mut lowerer = MirLowerer {
        unit,
        shape_obligations: unit.shape_obligations,
        types: &types,
        interner: &interner,
        options: MirLoweringOptions::default(),
        empty_textus: s,
        diagnostics,
        errors: vec![],
        functions: vec![helper, template.clone()],
        closure_environments: vec![],
        device_function_metadata: Default::default(),
        carried_ranges: Vec::new(),
        proven_int_ranges: FxHashMap::default(),
        carried_seeds: Default::default(),
        kernel_eligibility_rejections: vec![],
        grid_reduction_launch_bodies: vec![],
        pending_tensor_limes: Arc::new(Mutex::new(vec![])),
        deferred_tensor_limes: vec![PendingTensorLimes {
            function: template.id,
            destination: MirTempId(99),
            dispatch: PendingTensorLimesDispatch::Deferred { policy_type: param_ty },
            span,
        }],
        pending_sort_directions: Arc::new(Mutex::new(vec![])),
        deferred_sort_directions: vec![],
        pending_tensor_policies: Arc::new(Mutex::new(vec![])),
        deferred_tensor_policies: vec![],
        struct_field_types: None,
        struct_type_params: Default::default(),
    };

    let initial_function_count = lowerer.functions.len();
    let index = MirFunctionIndex::for_functions(&lowerer.functions);
    let mut state = MonomorphizationState {
        lowerer: &mut lowerer,
        templates: TemplateTables {
            templates: FxHashMap::from_iter([(source, template.clone())]),
            prelaunch_templates: Default::default(),
            generic_param_order: FxHashMap::from_iter([(
                source,
                vec![OrderedParam { name: param_name, kind: ParamKind::Typus, runtime_witness: None }],
            )]),
        },
        field_types: FieldTypeIndex {
            struct_fields: Arc::new(FxHashMap::default()),
            type_index: ExistingTypeIndex::build(&types),
        },
        contracts: ContractDispatchTables { contract_methods: Default::default(), genus_methods: Default::default() },
        worklist: SpecializationWorklist::new(MAX_MONOMORPHIZATIONS, Some(MirFunctionId(3))),
        function_index: index,
        helper_seed_clones: Vec::new(),
    };

    let key = MirMonomorphizationKey {
        source,
        type_args: vec![MirType::semantic(concrete_ty)],
        shape_args: vec![],
        policy_args: vec![],
    };
    assert_eq!(state.ensure_instance(&template, &key, span), None);

    // Error was recorded, and ZERO state was torn:
    // - No orphaned synthetic helper clone pushed to `lowerer.functions`
    // - No consumed function IDs (`next_id` remains 3)
    // - No partial registry or worklist entries
    assert!(!state.lowerer.errors.is_empty());
    assert_eq!(state.lowerer.functions.len(), initial_function_count);
    assert!(state.helper_seed_clones.is_empty(), "a failed staging records no seed copy");
    assert_eq!(state.worklist.next_id(), Some(MirFunctionId(3)));
    assert!(state.worklist.published().is_empty());
    assert_eq!(state.worklist.instance_index_len(), 0);
    assert!(state.worklist.pending_work().is_empty());
    assert!(state.lowerer.device_function_metadata.is_empty());
}
