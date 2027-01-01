use super::*;

// Library reachability: lower first, then retain bodies reachable from synthetic references.

/// Collect package-synthetic path targets from every retained package unit's rewritten HIR.
///
/// These include namespace calls and linked constant reads. Scanning all bodies, rather than
/// following execution from the entry, deliberately overapproximates the library pruning seeds;
/// unused package-unit functions can keep referenced library bodies alive.
pub(crate) fn collect_package_synthetic_references(package: &AnalyzedProgram) -> HashSet<DefId> {
    let mut references = HashSet::new();
    for unit in package.nodes.values() {
        let mut collector = SyntheticReferenceCollector::default();
        radix_module::hir::visit::walk_program(&mut collector, &unit.analysis.hir);
        references.extend(collector.references);
    }
    references
}

/// Keep linked sinking methods called implicitly by sink-into expressions.
pub(super) fn collect_sink_method_references(
    package: &AnalyzedProgram,
    method_targets: &HashMap<PathBuf, HashMap<(DefId, String), DefId>>,
    references: &mut HashSet<DefId>,
) {
    for unit in package.nodes.values() {
        let Some(methods) = method_targets.get(&unit.path) else {
            continue;
        };
        struct Collector<'a> {
            types: &'a TypeTable,
            methods: &'a HashMap<(DefId, String), DefId>,
            references: &'a mut HashSet<DefId>,
        }
        impl radix_module::hir::visit::HirVisitor for Collector<'_> {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if let HirExpressionKind::SinkInto { sink, .. } = &expr.kind
                    && let Some(ty) = sink.ty
                {
                    let payload = self.types.peel_access_marker(ty).1;
                    let nominal = match self.types.get(payload) {
                        Type::Struct(def) => Some(*def),
                        Type::Applied(base, _) => match self.types.get(*base) {
                            Type::Struct(def) => Some(*def),
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some(def) = nominal
                        && let Some(target) = self.methods.get(&(
                            def,
                            radix_semantic::radix_contract::SINKING_METHOD.to_owned(),
                        ))
                    {
                        self.references.insert(*target);
                    }
                }
                radix_module::hir::visit::walk_expr(self, expr);
            }
        }
        radix_module::hir::visit::walk_program(
            &mut Collector {
                types: &unit.analysis.types,
                methods,
                references,
            },
            &unit.analysis.hir,
        );
    }
}

/// Collect static custom edge-policy callbacks as package reachability edges.
/// A generic `limes<P>()` template has only a Deferred policy at this stage,
/// so the ordinary MIR reference scan cannot see the callback that will be
/// installed after cross-unit specialization. Resolve imported methods through
/// the caller's canonical nominal map, matching the later sidecar rewrite.
pub(super) fn collect_tensor_edge_policy_callback_references(
    package: &AnalyzedProgram,
    method_targets: &HashMap<PathBuf, HashMap<(DefId, String), DefId>>,
    references: &mut HashSet<DefId>,
) {
    for unit in package.nodes.values() {
        let methods = method_targets.get(&unit.path);
        for provider in &unit.analysis.tensor_edge_policies.provider_impls {
            let radix_module::semantic::ResolvedTensorEdgePolicy::Custom {
                policy_def,
                remap,
                transform,
            } = provider.policy
            else {
                continue;
            };
            let callback = |name: &str, source: DefId| {
                methods
                    .and_then(|targets| targets.get(&(policy_def, name.to_owned())).copied())
                    .unwrap_or(source)
            };
            references.insert(callback("remap", remap));
            if let Some(transform) = transform {
                references.insert(callback("transform", transform));
            }
        }
    }
}

/// HIR visitor retaining only package-synthetic path targets for library reachability seeds.
///
/// The set deduplicates repeated uses; ordinary source-local definitions are not package seeds.
#[derive(Default)]
struct SyntheticReferenceCollector {
    /// Distinct package-synthetic paths observed anywhere in the visited HIR.
    references: HashSet<DefId>,
}

impl radix_module::hir::visit::HirVisitor for SyntheticReferenceCollector {
    /// Retain synthetic path edges and continue into children so nested uses also seed pruning.
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Path(def_id) = &expr.kind
            && def_id.is_package_mir_synthetic()
        {
            self.references.insert(*def_id);
        }
        radix_module::hir::visit::walk_expr(self, expr);
    }
}

/// Owned executable and template parts staged for pruning and package append.
///
/// Program/environment vectors can be drained independently of the source validation token.
/// Templates and device rows may reserve IDs absent from the executable vector. All semantic
/// identities and text must already be remapped before append; MIR IDs still use local numbering.
pub(super) struct LibraryMirParts {
    /// Executable bodies in this library's MIR function-ID space.
    pub(super) program: MirProgram,
    /// Live closure capture metadata using the same local function/environment numbering.
    pub(super) environments: Vec<MirClosureEnvironment>,
    /// Extracted generic bodies, absent from the executable function vector.
    pub(super) templates: Vec<MirFunction>,
    /// Parameter/witness metadata keyed by the templates' merged source definitions.
    pub(super) generic_params: Vec<(DefId, Vec<radix_mir_lower::lower::MirGenericParam>)>,
    /// Portable policy/provider facts needed before cross-library specialization.
    pub(super) tensor_edge_policy_metadata: MirTensorEdgePolicyMetadata,
    /// Synthetic-kernel metadata carried from the lowered unit; merged with
    /// the same ID shift as the program.
    pub(super) device_function_metadata: MirDeviceFunctionMetadataMap,
    /// The unit's display-token table, keyed by the unit's own function ids
    /// (absorbed with the merge shift like the program itself).
    pub(super) display_tokens: radix_mir::MirDisplayTokens,
    /// Single-unit generic instances recorded before package linking.
    pub(super) monomorphizations: Vec<radix_mir::MirMonomorphization>,
    /// Carried-reduction markers in this library's local function numbering, each keeping
    /// its private step function when it has one.
    pub(super) carried_ranges: Vec<radix_mir::validate::MirCarriedRange>,
    /// In-memory proven integer intervals keyed by this library's local function numbering.
    pub(super) proven_int_ranges:
        handroll::FxHashMap<MirFunctionId, radix_mir::MirFunctionIntRanges>,
}

/// Prune library bodies using a global fixpoint over linked definition-source edges.
///
/// `reachable_seed` starts with package synthetic uses and static policy callbacks; it is extended
/// in place with discovered cross-library sources. Per-library walks follow function constants,
/// direct/closure calls, and reachable template bodies. All blocks are scanned, not only
/// control-flow-reachable blocks. An empty library slice is a no-op.
///
/// At the fixpoint, drop unkept executable functions and their device/display rows, retain closure
/// environments referenced by kept bodies, compact executable IDs, and keep only seeded generic
/// templates plus their parameter records. Metadata rows outside the executable vector survive
/// as template rows. This transforms bare parts; append-time validation supplies the next proof.
/// The seed only grows, and a finite collection of definition edges bounds the fixpoint. Do not
/// prune per library after one walk: a later library can discover an edge back into an earlier one.
pub(super) fn prune_unreachable_library_functions(
    library_parts: &mut [LibraryMirParts],
    reachable_seed: &mut HashSet<DefId>,
) {
    if library_parts.is_empty() {
        return;
    }
    loop {
        let mut new_seed = HashSet::new();
        let mut keep_sets = Vec::with_capacity(library_parts.len());
        for library in library_parts.iter() {
            let (reachable, definitions) = reachable_library_function_set(
                &library.program,
                &library.templates,
                &library.device_function_metadata,
                &library.carried_ranges,
                reachable_seed,
            );
            keep_sets.push(reachable);
            new_seed.extend(definitions);
        }
        let grew = new_seed
            .iter()
            .any(|definition| !reachable_seed.contains(definition));
        reachable_seed.extend(new_seed);
        if grew {
            continue;
        }
        // Final keep sets (computed against the settled seed): filter each
        // library program to its reachable functions and keep only the
        // closure environments those functions or retained templates reference.
        for (library, keep) in library_parts.iter_mut().zip(keep_sets.iter()) {
            let retained_prelaunch_templates: HashSet<MirFunctionId> = library
                .templates
                .iter()
                .filter(|template| {
                    template
                        .source
                        .is_some_and(|source| reachable_seed.contains(&source))
                })
                .filter_map(|template| {
                    library
                        .device_function_metadata
                        .get(&template.id)
                        .and_then(|row| row.prelaunch)
                })
                .collect();
            let mut referenced_environments = HashSet::new();
            for function_id in keep.iter().copied() {
                referenced_environments.extend(
                    scan_mir_function_references(&library.program, function_id).environments,
                );
            }
            for template in &library.templates {
                if template
                    .source
                    .is_some_and(|source| reachable_seed.contains(&source))
                    || retained_prelaunch_templates.contains(&template.id)
                {
                    referenced_environments
                        .extend(scan_mir_function_body_references(template).environments);
                }
            }
            // Rows keyed by a pruned program function go with it. A key that
            // names no program function at all is a generic template's row
            // (templates have no `program.functions` entry) and stays.
            let program_ids: HashSet<MirFunctionId> = library
                .program
                .functions
                .iter()
                .map(|function| function.id)
                .collect();
            library
                .device_function_metadata
                .retain(|key, _| keep.contains(key) || !program_ids.contains(key));
            library
                .display_tokens
                .by_function
                .retain(|function, _| keep.contains(function));
            library
                .program
                .functions
                .retain(|function| keep.contains(&function.id));
            library
                .environments
                .retain(|environment| referenced_environments.contains(&environment.id));
            library
                .monomorphizations
                .retain(|mono| keep.contains(&mono.function));
            // A marker goes with its entry function and its private step.
            library.carried_ranges.retain(|range| {
                keep.contains(&range.entry)
                    && range
                        .step
                        .as_ref()
                        .is_none_or(|step| keep.contains(&step.function))
            });
            library
                .proven_int_ranges
                .retain(|function, _| keep.contains(function));
            // Keep retained program IDs dense for subsequent package transformations. The
            // append offset itself uses the maximum reserved ID, not the function count.
            reindex_function_ids(
                &mut library.program,
                &mut library.templates,
                &mut library.environments,
                &mut library.device_function_metadata,
                &mut library.display_tokens,
                &mut library.monomorphizations,
                &mut library.carried_ranges,
                &mut library.proven_int_ranges,
            );
            library.templates.retain(|template| {
                template
                    .source
                    .is_some_and(|source| reachable_seed.contains(&source))
                    || retained_prelaunch_templates.contains(&template.id)
            });
            library.generic_params.retain(|(source, _)| {
                library
                    .templates
                    .iter()
                    .any(|template| template.source == Some(*source))
                    || library
                        .monomorphizations
                        .iter()
                        .any(|mono| mono.key.source == *source)
            });
        }
        break;
    }
}

/// Compact kept executable function IDs to vector-order `0..K` and rewrite handled references.
///
/// The caller must already have pruned device rows belonging to discarded functions. Metadata
/// keys/parents and display-token keys follow the map; absent keys keep their IDs. Template IDs
/// remain outside the executable mapping, but their body references are visited. Block/local/temp
/// and closure-environment IDs are unchanged; carried-range markers follow their entry and
/// private step functions. If program IDs are already contiguous in vector order, metadata is
/// still remapped before returning early. Template calls to retained local
/// helpers must follow the executable map or risk naming an unrelated compacted function.
///
/// # Panics
///
/// When compaction is needed, panics if a retained closure environment's body function is not a
/// retained program function; pruning must preserve that relationship before calling.
fn reindex_function_ids(
    program: &mut MirProgram,
    templates: &mut [MirFunction],
    environments: &mut [MirClosureEnvironment],
    device_function_metadata: &mut MirDeviceFunctionMetadataMap,
    display_tokens: &mut radix_mir::MirDisplayTokens,
    monomorphizations: &mut Vec<radix_mir::MirMonomorphization>,
    carried_ranges: &mut [radix_mir::validate::MirCarriedRange],
    proven_int_ranges: &mut handroll::FxHashMap<MirFunctionId, radix_mir::MirFunctionIntRanges>,
) {
    let mut remap = HashMap::new();
    for (function, index) in program.functions.iter().zip(0_u32..) {
        remap.insert(function.id, MirFunctionId(index));
    }
    remap_device_function_metadata(device_function_metadata, &remap);
    display_tokens.by_function = std::mem::take(&mut display_tokens.by_function)
        .into_iter()
        .map(|(function, id)| (remap.get(&function).copied().unwrap_or(function), id))
        .collect();
    monomorphizations.retain(|mono| remap.contains_key(&mono.function));
    for range in carried_ranges {
        remap_function_id(&mut range.entry, &remap);
        if let Some(step) = range.step.as_mut() {
            remap_function_id(&mut step.entry, &remap);
            remap_function_id(&mut step.function, &remap);
        }
    }
    *proven_int_ranges = std::mem::take(proven_int_ranges)
        .into_iter()
        .filter_map(|(function, ranges)| remap.get(&function).copied().map(|id| (id, ranges)))
        .collect();
    let contiguous = program
        .functions
        .iter()
        .zip(0_u32..)
        .all(|(function, index)| function.id.0 == index);
    if contiguous {
        return;
    }
    for mono in monomorphizations {
        mono.function = remap[&mono.function];
    }
    for function in &mut program.functions {
        function.id = remap[&function.id];
        for block in &mut function.blocks {
            for statement in &mut block.statements {
                remap_statement_function_ids(statement, &remap);
            }
            remap_terminator_function_ids(&mut block.terminator, &remap);
        }
    }
    for template in templates {
        for block in &mut template.blocks {
            for statement in &mut block.statements {
                remap_statement_function_ids(statement, &remap);
            }
            remap_terminator_function_ids(&mut block.terminator, &remap);
        }
    }
    for environment in environments {
        environment.function = remap[&environment.function];
    }
}

/// Re-key device metadata rows through an old-to-new function-id map. A row
/// keyed outside the map (a generic template) keeps its key; a kept row's
/// parent follows the map too (a parent outside the map keeps its id).
fn remap_device_function_metadata(
    metadata: &mut MirDeviceFunctionMetadataMap,
    remap: &HashMap<MirFunctionId, MirFunctionId>,
) {
    let rows = std::mem::take(metadata);
    for (key, mut row) in rows {
        remap_function_id(&mut row.identity.parent, remap);
        if let Some(prelaunch) = row.prelaunch.as_mut() {
            remap_function_id(prelaunch, remap);
        }
        let mut key = key;
        remap_function_id(&mut key, remap);
        metadata.insert(key, row);
    }
}

/// Replace a mapped function ID; absence means the current identity is retained.
fn remap_function_id(id: &mut MirFunctionId, remap: &HashMap<MirFunctionId, MirFunctionId>) {
    if let Some(next) = remap.get(id) {
        *id = *next;
    }
}

/// Remap a function constant through a compaction map; other payloads are unchanged.
fn remap_constant_function_ids(
    constant: &mut MirConstant,
    remap: &HashMap<MirFunctionId, MirFunctionId>,
) {
    if let MirConstant::Function(id) = constant {
        remap_function_id(id, remap);
    }
}

/// Remap direct and closure body IDs or a value callee's function constant.
///
/// Definition identities and closure-environment operands are not traversed here.
fn remap_callee_function_ids(
    callee: &mut MirCallee,
    remap: &HashMap<MirFunctionId, MirFunctionId>,
) {
    match callee {
        MirCallee::Function(id) => remap_function_id(id, remap),
        MirCallee::Closure(closure) => remap_function_id(&mut closure.function, remap),
        MirCallee::Value(operand) => remap_operand_function_ids(operand, remap),
        MirCallee::Definition { .. } => {}
    }
}

/// Remap function constants only; place/temp/value operands retain their contents.
/// Remap function constants inside an operand, including index projections on places.
fn remap_operand_function_ids(
    operand: &mut MirOperand,
    remap: &HashMap<MirFunctionId, MirFunctionId>,
) {
    match operand {
        MirOperand::Constant(constant) => remap_constant_function_ids(constant, remap),
        MirOperand::Place(place) => remap_place_function_ids(place, remap),
        MirOperand::Temp(_) | MirOperand::Value(_) => {}
    }
}

/// Remap function constants embedded in place index projections.
fn remap_place_function_ids(place: &mut MirPlace, remap: &HashMap<MirFunctionId, MirFunctionId>) {
    for projection in &mut place.projections {
        if let MirProjection::Index(operand) | MirProjection::ProvenIndex(operand) = projection {
            remap_operand_function_ids(operand, remap);
        }
    }
}

/// Remap function references in handled computation operands and closure body targets.
///
/// Closure-environment operands are not traversed by the closure arm.
fn remap_value_function_ids(value: &mut MirValue, remap: &HashMap<MirFunctionId, MirFunctionId>) {
    match &mut value.kind {
        MirValueKind::Operand(operand) | MirValueKind::Unary { operand, .. } => {
            remap_operand_function_ids(operand, remap);
        }
        MirValueKind::Closure(closure) => remap_function_id(&mut closure.function, remap),
        MirValueKind::Binary { lhs, rhs, .. } => {
            remap_operand_function_ids(lhs, remap);
            remap_operand_function_ids(rhs, remap);
        }
        MirValueKind::Option(op) => remap_option_function_ids(op, remap),
        MirValueKind::TensorExtent { tensor, .. } => remap_operand_function_ids(tensor, remap),
    }
}

/// Remap function constants/callees through option operations and both coalesce operands.
fn remap_option_function_ids(op: &mut MirOptionOp, remap: &HashMap<MirFunctionId, MirFunctionId>) {
    match op {
        MirOptionOp::Some(operand)
        | MirOptionOp::IsNil(operand)
        | MirOptionOp::IsNotNil(operand)
        | MirOptionOp::Unwrap { value: operand, .. } => remap_operand_function_ids(operand, remap),
        MirOptionOp::Coalesce { value, fallback } => {
            remap_operand_function_ids(value, remap);
            remap_operand_function_ids(fallback, remap);
        }
        MirOptionOp::Chain { base, link } => {
            remap_operand_function_ids(base, remap);
            remap_option_chain_link_function_ids(link, remap);
        }
        MirOptionOp::None => {}
    }
}

/// Remap index operands and optional-call callees/arguments, not nominal field identities.
fn remap_option_chain_link_function_ids(
    link: &mut MirOptionChainLink,
    remap: &HashMap<MirFunctionId, MirFunctionId>,
) {
    match link {
        MirOptionChainLink::Field(_) | MirOptionChainLink::VariantField { .. } => {}
        MirOptionChainLink::Index(operand) => remap_operand_function_ids(operand, remap),
        MirOptionChainLink::Call { callee, args } => {
            remap_callee_function_ids(callee, remap);
            for arg in args {
                remap_operand_function_ids(arg, remap);
            }
        }
    }
}

/// Remap function constants in ordered, named, and keyed aggregate inputs.
fn remap_aggregate_function_ids(
    aggregate: &mut MirAggregate,
    remap: &HashMap<MirFunctionId, MirFunctionId>,
) {
    match &mut aggregate.fields {
        MirAggregateFields::Ordered(items) => {
            for item in items {
                match item {
                    MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand) => {
                        remap_operand_function_ids(operand, remap);
                    }
                }
            }
        }
        MirAggregateFields::Named(items) => {
            for item in items {
                remap_operand_function_ids(&mut item.value, remap);
            }
        }
        MirAggregateFields::Keyed(items) => {
            for item in items {
                remap_operand_function_ids(&mut item.key, remap);
                remap_operand_function_ids(&mut item.value, remap);
            }
        }
    }
}

/// Remap a function-constant case value without changing the branch target.
fn remap_switch_case_function_ids(
    case: &mut MirSwitchCase,
    remap: &HashMap<MirFunctionId, MirFunctionId>,
) {
    remap_constant_function_ids(&mut case.value, remap);
}

/// Remap handled function references in statement places, inputs, callbacks, and term bodies.
fn remap_statement_function_ids(
    statement: &mut MirStatement,
    remap: &HashMap<MirFunctionId, MirFunctionId>,
) {
    match &mut statement.kind {
        MirStatementKind::Assign { place, value } => {
            remap_place_function_ids(place, remap);
            remap_value_function_ids(value, remap);
        }
        MirStatementKind::Call {
            destination,
            callee,
            args,
        } => {
            if let Some(destination) = destination {
                remap_place_function_ids(destination, remap);
            }
            remap_callee_function_ids(callee, remap);
            for arg in args {
                remap_operand_function_ids(arg, remap);
            }
        }
        MirStatementKind::RuntimeCall { destination, call } => {
            if let Some(destination) = destination {
                remap_place_function_ids(destination, remap);
            }
            for arg in &mut call.args {
                remap_operand_function_ids(arg, remap);
            }
            if let MirIntrinsic::HostLaneLaunch(launch) = &mut call.intrinsic {
                remap_function_id(&mut launch.body, remap);
            }
            if let MirIntrinsic::TensorEdgePolicy(radix_mir::MirEdgePolicy::Custom {
                remap: callback,
                transform,
                ..
            }) = &mut call.intrinsic
            {
                remap_function_id(callback, remap);
                if let Some(transform) = transform {
                    remap_function_id(transform, remap);
                }
            }
            if let MirIntrinsic::ThreadReduce(reduce_op) = &mut call.intrinsic {
                for stmt in &mut reduce_op.term_body {
                    remap_statement_function_ids(stmt, remap);
                }
            }
            // Conversion-owned fallbacks live outside `args` and are scanned as observable
            // dependencies, so they must compact with every other handled reference.
            if let MirIntrinsic::Convert(conversion) = &mut call.intrinsic {
                if let Some(recovery) = &mut conversion.recovery {
                    remap_operand_function_ids(recovery, remap);
                }
                for defaults in &mut conversion.struct_defaults {
                    for field in &mut defaults.fields {
                        remap_operand_function_ids(&mut field.value, remap);
                    }
                }
            }
        }
        MirStatementKind::Construct {
            destination,
            aggregate,
        } => {
            remap_place_function_ids(destination, remap);
            remap_aggregate_function_ids(aggregate, remap);
        }
    }
}

/// Remap function constants and callees in return, call, branch, switch, and place inputs.
fn remap_terminator_function_ids(
    terminator: &mut MirTerminator,
    remap: &HashMap<MirFunctionId, MirFunctionId>,
) {
    match &mut terminator.kind {
        MirTerminatorKind::Return(Some(operand)) | MirTerminatorKind::ReturnError(operand) => {
            remap_operand_function_ids(operand, remap);
        }
        MirTerminatorKind::TryCall {
            destination,
            callee,
            args,
            error_place,
            ..
        } => {
            if let Some(destination) = destination {
                remap_place_function_ids(destination, remap);
            }
            remap_callee_function_ids(callee, remap);
            for arg in args {
                remap_operand_function_ids(arg, remap);
            }
            remap_place_function_ids(error_place, remap);
        }
        MirTerminatorKind::Branch { condition, .. } => remap_operand_function_ids(condition, remap),
        MirTerminatorKind::Switch { value, cases, .. } => {
            remap_operand_function_ids(value, remap);
            for case in cases {
                remap_switch_case_function_ids(case, remap);
            }
        }
        MirTerminatorKind::Return(None)
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => {}
    }
}

/// Find per-library reachable function IDs and outgoing definition sources from a shared seed.
///
/// Seed executable functions by source definition, and also inspect seeded templates outside the
/// program vector. Follow discovered function IDs until each has been visited. Definition sources
/// are deduplicated in encounter order and returned for the outer cross-library fixpoint. The
/// function-ID set can include dangling targets; missing bodies yield empty scans, not errors.
fn reachable_library_function_set(
    program: &MirProgram,
    templates: &[MirFunction],
    device_function_metadata: &MirDeviceFunctionMetadataMap,
    carried_ranges: &[radix_mir::validate::MirCarriedRange],
    reachable_seed: &HashSet<DefId>,
) -> (HashSet<MirFunctionId>, Vec<DefId>) {
    let mut work: Vec<MirFunctionId> = Vec::new();
    for function in &program.functions {
        if let Some(source) = function.source
            && reachable_seed.contains(&source)
        {
            work.push(function.id);
        }
    }
    let mut reachable = HashSet::new();
    let mut definitions = Vec::new();
    let mut seen_definitions = HashSet::new();
    // A generic template has no row in `program.functions`, so its body is
    // invisible to the function walk below. A reachable template still calls
    // sibling-library functions (`Definition` edges) and local helpers
    // (`Function` edges), and those must stay reachable too.
    for template in templates {
        if template
            .source
            .is_some_and(|source| reachable_seed.contains(&source))
        {
            let scan = scan_mir_function_body_references(template);
            work.extend(scan.functions);
            for definition in scan.definitions {
                if seen_definitions.insert(definition) {
                    definitions.push(definition);
                }
            }
            if let Some(prelaunch_id) = device_function_metadata
                .get(&template.id)
                .and_then(|row| row.prelaunch)
                && let Some(prelaunch) = templates
                    .iter()
                    .find(|candidate| candidate.id == prelaunch_id)
            {
                let scan = scan_mir_function_body_references(prelaunch);
                work.extend(scan.functions);
                for definition in scan.definitions {
                    if seen_definitions.insert(definition) {
                        definitions.push(definition);
                    }
                }
            }
        }
    }
    while let Some(function_id) = work.pop() {
        if !reachable.insert(function_id) {
            continue;
        }
        if let Some(prelaunch) = device_function_metadata
            .get(&function_id)
            .and_then(|row| row.prelaunch)
        {
            work.push(prelaunch);
        }
        // A kept fold keeps the private step extracted from its body.
        for step in carried_ranges
            .iter()
            .filter(|range| range.entry == function_id)
            .filter_map(|range| range.step.as_ref())
        {
            work.push(step.function);
        }
        let scan = scan_mir_function_references(program, function_id);
        work.extend(scan.functions);
        for definition in scan.definitions {
            if seen_definitions.insert(definition) {
                definitions.push(definition);
            }
        }
    }
    (reachable, definitions)
}

/// References observed by a body scan for conservative library reachability.
///
/// Vectors retain duplicates and encounter order; consumers perform their own set/fixpoint work.
/// This is not a validator or a control-flow reachability result.
#[derive(Default)]
pub(super) struct MirReferenceScan {
    /// Direct, closure-body, callback, and function-constant targets in the local MIR program.
    pub(super) functions: Vec<MirFunctionId>,
    /// Source definitions to propagate as seeds into sibling library programs/templates.
    pub(super) definitions: Vec<DefId>,
    /// Environment IDs used by closure construction, calls, values, or projections.
    pub(super) environments: Vec<MirClosureEnvironmentId>,
}

/// Scan a function by ID, returning empty vectors if no executable body has that ID.
///
/// Templates require `scan_mir_function_body_references` because they are not in this vector.
fn scan_mir_function_references(
    program: &MirProgram,
    function_id: MirFunctionId,
) -> MirReferenceScan {
    let Some(function) = program
        .functions
        .iter()
        .find(|function| function.id == function_id)
    else {
        return MirReferenceScan::default();
    };
    scan_mir_function_body_references(function)
}

/// Scan every block for referenced functions, definition sources, and closure environments.
pub(super) fn scan_mir_function_body_references(function: &MirFunction) -> MirReferenceScan {
    let mut scan = MirReferenceScan::default();
    for block in &function.blocks {
        for statement in &block.statements {
            scan_statement_references(statement, &mut scan);
        }
        scan_terminator_references(&block.terminator, &mut scan);
    }
    scan
}

/// Collect references in statement places, values, arguments, aggregates, intrinsics, and term bodies.
fn scan_statement_references(statement: &MirStatement, scan: &mut MirReferenceScan) {
    match &statement.kind {
        MirStatementKind::Assign { place, value } => {
            scan_place_references(place, scan);
            scan_value_references(value, scan);
        }
        MirStatementKind::Call {
            destination,
            callee,
            args,
        } => {
            if let Some(destination) = destination {
                scan_place_references(destination, scan);
            }
            scan_callee_references(callee, scan);
            for arg in args {
                scan_operand_references(arg, scan);
            }
        }
        MirStatementKind::RuntimeCall { destination, call } => {
            if let Some(destination) = destination {
                scan_place_references(destination, scan);
            }
            for arg in &call.args {
                scan_operand_references(arg, scan);
            }
            // Conversion-owned fallbacks live outside `args`: a recovery handler runs on the
            // failure path and struct defaults are implicit lowering-supplied operands, so both
            // are observable dependencies this scan must keep.
            if let MirIntrinsic::Convert(conversion) = &call.intrinsic {
                if let Some(recovery) = &conversion.recovery {
                    scan_operand_references(recovery, scan);
                }
                for defaults in &conversion.struct_defaults {
                    for field in &defaults.fields {
                        scan_operand_references(&field.value, scan);
                    }
                }
            }
            if let MirIntrinsic::HostLaneLaunch(launch) = &call.intrinsic {
                scan.functions.push(launch.body);
            }
            if let MirIntrinsic::TensorEdgePolicy(radix_mir::MirEdgePolicy::Custom {
                remap,
                transform,
                ..
            }) = &call.intrinsic
            {
                scan.functions.push(*remap);
                scan.functions.extend(*transform);
            }
            if let MirIntrinsic::CursorStream(stream) = &call.intrinsic {
                scan.definitions.push(stream.callee);
            }
            if let MirIntrinsic::ThreadReduce(reduce_op) = &call.intrinsic {
                for stmt in &reduce_op.term_body {
                    scan_statement_references(stmt, scan);
                }
            }
        }
        MirStatementKind::Construct {
            destination,
            aggregate,
        } => {
            scan_place_references(destination, scan);
            scan_aggregate_references(aggregate, scan);
        }
    }
}

/// Collect references in return/call/branch/switch inputs and try-call places, not CFG targets.
fn scan_terminator_references(terminator: &MirTerminator, scan: &mut MirReferenceScan) {
    match &terminator.kind {
        MirTerminatorKind::Return(Some(operand)) | MirTerminatorKind::ReturnError(operand) => {
            scan_operand_references(operand, scan);
        }
        MirTerminatorKind::TryCall {
            destination,
            callee,
            args,
            error_place,
            ..
        } => {
            if let Some(destination) = destination {
                scan_place_references(destination, scan);
            }
            scan_callee_references(callee, scan);
            for arg in args {
                scan_operand_references(arg, scan);
            }
            scan_place_references(error_place, scan);
        }
        MirTerminatorKind::Branch { condition, .. } => {
            scan_operand_references(condition, scan);
        }
        MirTerminatorKind::Switch { value, cases, .. } => {
            scan_operand_references(value, scan);
            for case in cases {
                scan_constant_references(&case.value, scan);
            }
        }
        MirTerminatorKind::Return(None)
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => {}
    }
}

/// Collect operand references and explicit closure body/environment identities from computations.
fn scan_value_references(value: &MirValue, scan: &mut MirReferenceScan) {
    match &value.kind {
        MirValueKind::Operand(operand) | MirValueKind::Unary { operand, .. } => {
            scan_operand_references(operand, scan);
        }
        MirValueKind::Closure(closure) => {
            scan.functions.push(closure.function);
            scan.environments.push(closure.environment_id);
            scan_operand_references(&closure.environment, scan);
        }
        MirValueKind::Binary { lhs, rhs, .. } => {
            scan_operand_references(lhs, scan);
            scan_operand_references(rhs, scan);
        }
        MirValueKind::Option(op) => scan_option_references(op, scan),
        MirValueKind::TensorExtent { tensor, .. } => scan_operand_references(tensor, scan),
    }
}

/// Inspect place projections or constants; local temp/value IDs add no call-graph edges.
fn scan_operand_references(operand: &MirOperand, scan: &mut MirReferenceScan) {
    match operand {
        MirOperand::Place(place) => scan_place_references(place, scan),
        MirOperand::Constant(constant) => scan_constant_references(constant, scan),
        MirOperand::Temp(_) | MirOperand::Value(_) => {}
    }
}

/// Record closure-capture environments and recurse into index-expression operands.
fn scan_place_references(place: &MirPlace, scan: &mut MirReferenceScan) {
    for projection in &place.projections {
        match projection {
            MirProjection::ClosureCapture { environment, .. } => {
                scan.environments.push(*environment);
            }
            MirProjection::Index(operand) | MirProjection::ProvenIndex(operand) => {
                scan_operand_references(operand, scan);
            }
            MirProjection::Field(_)
            | MirProjection::VariantField { .. }
            | MirProjection::VectorLane(_)
            | MirProjection::MatrixCell { .. }
            | MirProjection::ComplexPart(_)
            | MirProjection::SharedCell => {}
        }
    }
}

/// Record function constants as call-graph edges even when no direct call uses them.
fn scan_constant_references(constant: &MirConstant, scan: &mut MirReferenceScan) {
    if let MirConstant::Function(function_id) = constant {
        scan.functions.push(*function_id);
    }
}

/// Record direct, closure, value, or unresolved definition call targets.
///
/// Definition sources feed the cross-library fixpoint; closure calls also keep their environment.
fn scan_callee_references(callee: &MirCallee, scan: &mut MirReferenceScan) {
    match callee {
        MirCallee::Function(function_id) => scan.functions.push(*function_id),
        MirCallee::Closure(closure) => {
            scan.functions.push(closure.function);
            scan.environments.push(closure.environment_id);
            scan_operand_references(&closure.environment, scan);
        }
        MirCallee::Value(operand) => scan_operand_references(operand, scan),
        MirCallee::Definition { source, .. } => scan.definitions.push(*source),
    }
}

/// Record closure-environment constructors and references in all constructor field representations.
fn scan_aggregate_references(aggregate: &MirAggregate, scan: &mut MirReferenceScan) {
    if let MirAggregateKind::ClosureEnvironment(environment_id) = &aggregate.kind {
        scan.environments.push(*environment_id);
    }
    match &aggregate.fields {
        MirAggregateFields::Ordered(items) => {
            for item in items {
                match item {
                    MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand) => {
                        scan_operand_references(operand, scan);
                    }
                }
            }
        }
        MirAggregateFields::Named(items) => {
            for item in items {
                scan_operand_references(&item.value, scan);
            }
        }
        MirAggregateFields::Keyed(items) => {
            for item in items {
                scan_operand_references(&item.key, scan);
                scan_operand_references(&item.value, scan);
            }
        }
    }
}

/// Collect references through option computations, including chain links and fallback operands.
fn scan_option_references(op: &MirOptionOp, scan: &mut MirReferenceScan) {
    match op {
        MirOptionOp::Some(operand)
        | MirOptionOp::IsNil(operand)
        | MirOptionOp::IsNotNil(operand)
        | MirOptionOp::Unwrap { value: operand, .. } => scan_operand_references(operand, scan),
        MirOptionOp::Coalesce { value, fallback } => {
            scan_operand_references(value, scan);
            scan_operand_references(fallback, scan);
        }
        MirOptionOp::Chain { base, link } => {
            scan_operand_references(base, scan);
            scan_option_chain_references(link, scan);
        }
        MirOptionOp::None => {}
    }
}

/// Collect optional-call targets/arguments and index operands; field links add no function edges.
fn scan_option_chain_references(link: &MirOptionChainLink, scan: &mut MirReferenceScan) {
    match link {
        MirOptionChainLink::Field(_) | MirOptionChainLink::VariantField { .. } => {}
        MirOptionChainLink::Index(operand) => scan_operand_references(operand, scan),
        MirOptionChainLink::Call { callee, args } => {
            scan_callee_references(callee, scan);
            for arg in args {
                scan_operand_references(arg, scan);
            }
        }
    }
}

#[cfg(test)]
#[path = "lower_library_prune_test.rs"]
mod tests;

#[cfg(test)]
#[path = "prune_device_metadata_test.rs"]
mod prune_device_metadata_tests;

#[cfg(test)]
#[path = "display_tokens_clone_test.rs"]
mod display_tokens_clone_tests;

#[cfg(test)]
#[path = "carried_reduce_package_test.rs"]
mod carried_reduce_package_tests;
