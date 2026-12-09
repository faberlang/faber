//! Specialize dual-called helpers so host callers keep host `f64` widening while device
//! callers keep per-operation declared-width rounding.
//!
//! Operator ruling 2026-11-21 separates host floating-point arithmetic (compute in `f64`, round
//! once at the store) from kernel floating-point arithmetic (round per operation at the declared
//! width). Calling an ordinary `fn` helper from a `kernel` must never silently disable host `f64`
//! widening for host callers of that helper or its transitive callees.
//!
//! This pass runs immediately before [`super::float_widen::widen`]. Given the module's explicit
//! device roots (kernels, AIR-lane bodies, graphics stages, external device demands) and proven
//! eligible helpers:
//!
//! 1. Find ordinary eligible helpers demanded in device context (`demanded_helpers`).
//! 2. Find ordinary helpers reachable in host context (`host_reachable`), excluding `do eligible`
//!    region bodies and kernel launches.
//! 3. Among dual-called helpers (`demanded_helpers ∩ host_reachable`) whose device calls can be
//!    retargeted, compute the backward transitive closure of helpers whose body would actually
//!    be rewritten by [`super::float_widen`].
//! 4. Clone each such helper to a private `<name>__device` item with fresh `DefId` and `HirId`s,
//!    retarget all device-context call sites (kernels, kernel-only helpers, cloned device helpers,
//!    and lexically-active `do eligible` regions) to the device clones, and mirror semantic side
//!    tables (`kernel_eligibility`, `shape_obligations`, `tensor_edge_policies`, `provenance`).
//! 5. Return the final `device_callables` set for [`super::float_widen::widen`]: explicit device
//!    roots, uncloned device-only helpers, and the newly cloned device specializations — leaving
//!    the original dual-called helpers outside `device_callables` so host widening rewrites them.

use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{
    HirVisitor, HirVisitorMut, walk_block, walk_block_mut, walk_expr, walk_expr_mut, walk_item,
    walk_stmt_mut,
};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirModule, HirStatement, TensorEdgePolicyTable,
};
use radix_lexer::{Interner, Symbol};
use radix_types::{CLOSURE_LIFT_DEF_ID_BASE, TypeTable, USER_DEF_ID_BASE};

use crate::ShapeObligationTable;

use crate::capability::FunctionProvenanceTable;
use crate::passes::float_widen;
use crate::passes::helper_demand;
use crate::passes::kernel_eligibility::KernelEligibilityReport;

/// Ids at or above this value are HIR sentinels, never produced by the lowering counter.
const SENTINEL_FLOOR: u32 = 0xF000_0000;

/// Mutable HIR and semantic side tables updated when dual-called helpers are specialized.
pub struct SpecializeTables<'a> {
    /// Typed HIR module whose dual-called helpers may be cloned and device calls retargeted.
    pub hir: &'a mut HirModule,
    /// Type table matching `hir`.
    pub types: &'a TypeTable,
    /// Interner matching `hir`, extended with unique `<name>__device` names when cloning.
    pub interner: &'a mut Interner,
    /// Eligibility proof report updated with cloned rows and remapped device-side dependencies.
    pub kernel_eligibility: &'a mut KernelEligibilityReport,
    /// Optional shape obligations copied for cloned functions and expressions.
    pub shape_obligations: Option<&'a mut ShapeObligationTable>,
    /// Optional tensor edge policies copied for cloned expressions.
    pub tensor_edge_policies: Option<&'a mut TensorEdgePolicyTable>,
    /// Optional borrow-provenance table copied for cloned functions.
    pub provenance: Option<&'a mut FunctionProvenanceTable>,
}

/// Demand context for specializing dual-called helpers prior to host float widening.
pub struct SpecializeContext<'a> {
    /// Unretargetable caller-supplied device roots (AIR-lane bodies, graphics stages,
    /// or unretargetable external device demands). Never cloned or widened.
    pub device_roots: &'a FxHashSet<DefId>,
    /// Exported local regular functions demanded in device context by an importing module
    /// whose cross-module device calls will be retargeted to any synthesized `<name>__device` clone.
    pub external_device_helpers: &'a FxHashSet<DefId>,
    /// Proven eligible local helpers admitted by the active device mode.
    pub eligible_helpers: &'a FxHashSet<DefId>,
    /// Exported local functions known to have external host callers (empty in single-unit mode).
    pub external_host_roots: &'a FxHashSet<DefId>,
    /// Local functions that directly call an already-cloned imported helper and therefore must
    /// themselves be cloned whenever dual-called (even if they contain no narrow-float ops).
    pub force_clone_seeds: &'a FxHashSet<DefId>,
    /// When `true` and the unit has no entry/tests/external host roots, keep all eligible helpers
    /// at declared device width conservatively.
    pub preserve_entryless_helpers: bool,
}

/// Outcome of specializing dual-called helpers for host-vs-device float widening.
#[derive(Debug, Default)]
pub struct DeviceHelperSpecialization {
    /// Original host helper `DefId` paired with its synthesized device specialization `DefId`,
    /// in deterministic source item order.
    pub clones: Vec<(DefId, DefId)>,
    /// Complete set of definitions that [`float_widen::widen`] must keep at declared width.
    pub device_callables: FxHashSet<DefId>,
}

/// Return local functions and imported references reachable from host execution contexts in `hir`
/// (excluding `do eligible` regions and kernel bodies).
///
/// Each imported reference is `(import_def_id, Option<member_symbol>)`:
/// - `None` for a selective import binding (`Path(import_item_def)`)
/// - `Some(member)` for a namespace-qualified access (`MethodCall(Path(ns_def), member, ..)`
///   or `Field(Path(ns_def), member)`).
#[must_use]
pub fn host_demanded_with_imports(
    hir: &HirModule,
    device_roots: &FxHashSet<DefId>,
    external_host_roots: &FxHashSet<DefId>,
) -> (FxHashSet<DefId>, Vec<(DefId, Option<Symbol>)>) {
    let explicit_device_roots = collect_explicit_device_roots(hir, device_roots);
    let functions = index_functions(hir);
    let (selective_imports, namespace_imports) = collect_import_def_sets(hir);
    let mut pending = Vec::new();
    let mut imports = Vec::new();

    if let Some(entry) = &hir.entry {
        collect_host_refs_and_imports_in_block(
            entry,
            &functions,
            &selective_imports,
            &namespace_imports,
            &mut pending,
            &mut imports,
        );
    }
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Constant(konst) => {
                collect_host_refs_and_imports_in_expr(
                    &konst.value,
                    &functions,
                    &selective_imports,
                    &namespace_imports,
                    &mut pending,
                    &mut imports,
                );
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    if !method.func.is_kernel
                        && let Some(body) = &method.func.body
                    {
                        collect_host_refs_and_imports_in_block(
                            body,
                            &functions,
                            &selective_imports,
                            &namespace_imports,
                            &mut pending,
                            &mut imports,
                        );
                    }
                }
            }
            HirItemKind::Function(function)
                if function.test.is_some() && !explicit_device_roots.contains(&item.def_id) =>
            {
                pending.push(item.def_id);
            }
            _ => {}
        }
    }
    for &id in external_host_roots {
        if functions.contains_key(&id) && !explicit_device_roots.contains(&id) {
            pending.push(id);
        }
    }

    let mut reachable = FxHashSet::default();
    while let Some(id) = pending.pop() {
        if explicit_device_roots.contains(&id) || !reachable.insert(id) {
            continue;
        }
        if let Some(function) = functions.get(&id)
            && let Some(body) = &function.body
        {
            collect_host_refs_and_imports_in_block(
                body,
                &functions,
                &selective_imports,
                &namespace_imports,
                &mut pending,
                &mut imports,
            );
        }
    }
    (reachable, imports)
}

/// Specialize dual-called eligible helpers so host callers keep host `f64` widening while device
/// callers keep per-operation declared-width rounding.
#[must_use]
pub fn specialize_for_host_widen(
    tables: &mut SpecializeTables<'_>,
    context: &SpecializeContext<'_>,
) -> DeviceHelperSpecialization {
    let explicit_device_roots = collect_explicit_device_roots(tables.hir, context.device_roots);
    let has_test_functions = tables.hir.items.iter().any(
        |item| matches!(&item.kind, HirItemKind::Function(function) if function.test.is_some()),
    );
    let has_host_entry =
        tables.hir.entry.is_some() || has_test_functions || !context.external_host_roots.is_empty();

    if context.preserve_entryless_helpers && !has_host_entry {
        let mut device_callables = context.eligible_helpers.clone();
        device_callables.extend(explicit_device_roots);
        return DeviceHelperSpecialization {
            clones: Vec::new(),
            device_callables,
        };
    }

    let mut all_device_seeds = context.device_roots.clone();
    all_device_seeds.extend(context.external_device_helpers.iter().copied());
    let demanded = helper_demand::demanded(tables.hir, &all_device_seeds);
    let relay_admitted = collect_relay_admitted(
        tables.hir,
        &demanded,
        context.force_clone_seeds,
        &explicit_device_roots,
    );
    let demanded_helpers: FxHashSet<DefId> = demanded
        .iter()
        .copied()
        .filter(|id| {
            !explicit_device_roots.contains(id)
                && (context.eligible_helpers.contains(id) || relay_admitted.contains(id))
        })
        .collect();

    if demanded_helpers.is_empty() {
        return DeviceHelperSpecialization {
            clones: Vec::new(),
            device_callables: explicit_device_roots,
        };
    }

    let retargetable = collect_retargetable_demanded(
        tables.hir,
        &explicit_device_roots,
        context.external_device_helpers,
        &demanded_helpers,
    );
    let host_reachable = collect_host_reachable(
        tables.hir,
        &explicit_device_roots,
        &demanded_helpers,
        context.external_host_roots,
    );
    let dual_called: FxHashSet<DefId> = retargetable
        .intersection(&host_reachable)
        .copied()
        .collect();
    let to_clone = collect_helpers_needing_clone(
        tables.hir,
        tables.types,
        tables.interner,
        &demanded_helpers,
        &dual_called,
        context.force_clone_seeds,
    );

    if to_clone.is_empty() {
        let mut device_callables = explicit_device_roots;
        device_callables.extend(demanded_helpers);
        return DeviceHelperSpecialization {
            clones: Vec::new(),
            device_callables,
        };
    }

    let mut ids =
        IdAllocator::from_module(tables.hir, tables.kernel_eligibility, &all_device_seeds);
    let mut existing_names = collect_function_names(tables.hir);
    let mut clone_map: FxHashMap<DefId, DefId> = FxHashMap::default();
    let mut clones = Vec::new();
    let mut new_items = Vec::new();
    let mut per_clone_expr_maps: Vec<(DefId, DefId, FxHashMap<HirId, HirId>)> = Vec::new();

    for item in &tables.hir.items {
        if !to_clone.contains(&item.def_id) {
            continue;
        }
        let HirItemKind::Function(function) = &item.kind else {
            continue;
        };
        let new_def_id = ids.next_def();
        let new_name =
            unique_device_helper_name(function.name, &mut existing_names, tables.interner);
        let mut cloned_function = function.as_ref().clone();
        cloned_function.name = new_name;
        cloned_function.test = None;
        let mut refresher = HirIdRefresher {
            ids: &mut ids,
            expr_id_map: FxHashMap::default(),
        };
        refresher.visit_function_mut(&mut cloned_function);
        let expr_id_map = refresher.expr_id_map;

        let annotations = if context.external_device_helpers.contains(&item.def_id) {
            item.annotations
                .iter()
                .filter(|ann| {
                    radix_syntax::AnnotationFamily::from_symbol(ann.family, tables.interner)
                        == Some(radix_syntax::AnnotationFamily::Public)
                })
                .cloned()
                .collect()
        } else {
            Vec::new()
        };

        let new_item = HirItem {
            id: ids.next_hir(),
            def_id: new_def_id,
            annotations,
            kind: HirItemKind::Function(Box::new(cloned_function)),
            span: item.span,
        };
        clone_map.insert(item.def_id, new_def_id);
        clones.push((item.def_id, new_def_id));
        per_clone_expr_maps.push((item.def_id, new_def_id, expr_id_map));
        new_items.push(new_item);
    }

    tables.hir.items.extend(new_items);

    let cloned_ids: FxHashSet<DefId> = clone_map.values().copied().collect();
    let device_only_helpers: FxHashSet<DefId> = demanded_helpers
        .iter()
        .copied()
        .filter(|id| !to_clone.contains(id) && !host_reachable.contains(id))
        .collect();
    let uncloned_demanded: FxHashSet<DefId> = demanded_helpers
        .iter()
        .copied()
        .filter(|id| !to_clone.contains(id))
        .collect();

    retarget_device_calls(
        tables.hir,
        &explicit_device_roots,
        &device_only_helpers,
        &cloned_ids,
        &clone_map,
    );

    update_kernel_eligibility(
        tables.kernel_eligibility,
        &explicit_device_roots,
        &device_only_helpers,
        &clones,
        &clone_map,
    );

    for (orig_id, dev_id, expr_id_map) in &per_clone_expr_maps {
        if let Some(obligations) = tables.shape_obligations.as_deref_mut() {
            copy_shape_obligations(obligations, *orig_id, *dev_id, expr_id_map);
        }
        if let Some(edge_policies) = tables.tensor_edge_policies.as_deref_mut() {
            copy_tensor_edge_policies(edge_policies, expr_id_map);
        }
        if let Some(provenance) = tables.provenance.as_deref_mut() {
            provenance.clone_function_row(*orig_id, *dev_id, expr_id_map);
        }
    }

    let mut device_callables = explicit_device_roots;
    device_callables.extend(uncloned_demanded);
    device_callables.extend(cloned_ids);

    DeviceHelperSpecialization {
        clones,
        device_callables,
    }
}

/// Admit `force_clone_seeds` (and local functions in `demanded` transitively calling them)
/// even when cross-module calls kept `kernel_eligibility` from proving them locally.
fn collect_relay_admitted(
    hir: &HirModule,
    demanded: &FxHashSet<DefId>,
    force_clone_seeds: &FxHashSet<DefId>,
    explicit_device_roots: &FxHashSet<DefId>,
) -> FxHashSet<DefId> {
    if force_clone_seeds.is_empty() {
        return FxHashSet::default();
    }
    let functions = index_functions(hir);
    let mut admitted = FxHashSet::default();
    let mut pending = Vec::new();
    for &id in force_clone_seeds {
        if demanded.contains(&id) && !explicit_device_roots.contains(&id) && admitted.insert(id) {
            pending.push(id);
        }
    }
    if pending.is_empty() {
        return admitted;
    }
    let mut reverse: FxHashMap<DefId, Vec<DefId>> = FxHashMap::default();
    for &caller in demanded {
        if explicit_device_roots.contains(&caller) {
            continue;
        }
        let Some(function) = functions.get(&caller) else {
            continue;
        };
        let Some(body) = &function.body else {
            continue;
        };
        let mut callees = Vec::new();
        collect_active_direct_calls(body, true, &mut callees);
        for callee in callees {
            if demanded.contains(&callee) {
                reverse.entry(callee).or_default().push(caller);
            }
        }
    }
    while let Some(callee) = pending.pop() {
        if let Some(callers) = reverse.get(&callee) {
            for &caller in callers {
                if admitted.insert(caller) {
                    pending.push(caller);
                }
            }
        }
    }
    admitted
}

fn collect_import_def_sets(hir: &HirModule) -> (FxHashSet<DefId>, FxHashSet<DefId>) {
    let mut selective = FxHashSet::default();
    let mut namespace = FxHashSet::default();
    for item in &hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        for entry in &import.items {
            if import.selective {
                selective.insert(entry.def_id);
            } else {
                namespace.insert(entry.def_id);
            }
        }
    }
    (selective, namespace)
}

fn collect_host_refs_and_imports_in_block(
    block: &HirBlock,
    functions: &FxHashMap<DefId, &HirFunction>,
    selective_imports: &FxHashSet<DefId>,
    namespace_imports: &FxHashSet<DefId>,
    out_local: &mut Vec<DefId>,
    out_imports: &mut Vec<(DefId, Option<Symbol>)>,
) {
    let mut scan = HostImportScan {
        functions,
        selective_imports,
        namespace_imports,
        out_local,
        out_imports,
    };
    scan.visit_block(block);
}

fn collect_host_refs_and_imports_in_expr(
    expr: &HirExpression,
    functions: &FxHashMap<DefId, &HirFunction>,
    selective_imports: &FxHashSet<DefId>,
    namespace_imports: &FxHashSet<DefId>,
    out_local: &mut Vec<DefId>,
    out_imports: &mut Vec<(DefId, Option<Symbol>)>,
) {
    let mut scan = HostImportScan {
        functions,
        selective_imports,
        namespace_imports,
        out_local,
        out_imports,
    };
    scan.visit_expr(expr);
}

struct HostImportScan<'a, 'b> {
    functions: &'a FxHashMap<DefId, &'b HirFunction>,
    selective_imports: &'a FxHashSet<DefId>,
    namespace_imports: &'a FxHashSet<DefId>,
    out_local: &'a mut Vec<DefId>,
    out_imports: &'a mut Vec<(DefId, Option<Symbol>)>,
}

impl HirVisitor for HostImportScan<'_, '_> {
    fn visit_block(&mut self, block: &HirBlock) {
        if block
            .breakable
            .is_some_and(radix_hir::HirBreakableKind::is_eligibility_region)
        {
            return;
        }
        walk_block(self, block);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Block(block) | HirExpressionKind::Loop(block)
                if block
                    .breakable
                    .is_some_and(radix_hir::HirBreakableKind::is_eligibility_region) =>
            {
                if block
                    .breakable
                    .is_some_and(radix_hir::HirBreakableKind::is_loop_marker)
                    && let Some((_, test, _)) = block.fac_dum_parts()
                {
                    self.visit_stmt(test);
                }
            }
            HirExpressionKind::MethodCall(receiver, member, _, _, _) => {
                if let HirExpressionKind::Path(id) = receiver.kind
                    && self.namespace_imports.contains(&id)
                {
                    self.out_imports.push((id, Some(*member)));
                }
                walk_expr(self, expr);
            }
            HirExpressionKind::Field(receiver, member) => {
                if let HirExpressionKind::Path(id) = receiver.kind
                    && self.namespace_imports.contains(&id)
                {
                    self.out_imports.push((id, Some(*member)));
                }
                walk_expr(self, expr);
            }
            HirExpressionKind::Path(id) => {
                if self.functions.contains_key(id) {
                    self.out_local.push(*id);
                } else if self.selective_imports.contains(id) {
                    self.out_imports.push((*id, None));
                }
            }
            _ => walk_expr(self, expr),
        }
    }
}

fn collect_explicit_device_roots(
    hir: &HirModule,
    caller_device_roots: &FxHashSet<DefId>,
) -> FxHashSet<DefId> {
    let mut roots = caller_device_roots.clone();
    for item in &hir.items {
        if let HirItemKind::Function(function) = &item.kind
            && function.is_kernel
        {
            roots.insert(item.def_id);
        }
    }
    roots
}

fn index_functions(hir: &HirModule) -> FxHashMap<DefId, &HirFunction> {
    hir.items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(function) => Some((item.def_id, function.as_ref())),
            _ => None,
        })
        .collect()
}

/// Ordinary helpers in `demanded_helpers` reachable from explicit device roots, retargetable
/// external device helper demands, or lexically-active `do eligible` regions (i.e., whose device
/// call sites can be retargeted in HIR).
fn collect_retargetable_demanded(
    hir: &HirModule,
    explicit_device_roots: &FxHashSet<DefId>,
    external_device_helpers: &FxHashSet<DefId>,
    demanded_helpers: &FxHashSet<DefId>,
) -> FxHashSet<DefId> {
    let functions = index_functions(hir);
    let mut pending = Vec::new();

    for id in explicit_device_roots {
        if let Some(function) = functions.get(id)
            && let Some(body) = &function.body
        {
            collect_active_direct_calls(body, true, &mut pending);
        }
    }
    for &id in external_device_helpers {
        pending.push(id);
    }
    if let Some(entry) = &hir.entry {
        collect_active_direct_calls(entry, false, &mut pending);
    }
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) if !explicit_device_roots.contains(&item.def_id) => {
                if let Some(body) = &function.body {
                    collect_active_direct_calls(body, false, &mut pending);
                }
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    if let Some(body) = &method.func.body {
                        collect_active_direct_calls(body, method.func.is_kernel, &mut pending);
                    }
                }
            }
            HirItemKind::Constant(konst) => {
                collect_active_direct_calls_in_expr(&konst.value, false, &mut pending);
            }
            _ => {}
        }
    }

    let mut reachable = FxHashSet::default();
    while let Some(callee) = pending.pop() {
        if !demanded_helpers.contains(&callee) || !reachable.insert(callee) {
            continue;
        }
        if let Some(function) = functions.get(&callee)
            && let Some(body) = &function.body
        {
            collect_active_direct_calls(body, true, &mut pending);
        }
    }
    reachable
}

/// Collect direct `Call(Path(id), ..)` targets appearing in lexically-active device positions.
fn collect_active_direct_calls(block: &HirBlock, active: bool, out: &mut Vec<DefId>) {
    let mut scan = ActiveDirectCallScan { active, out };
    scan.visit_block(block);
}

fn collect_active_direct_calls_in_expr(expr: &HirExpression, active: bool, out: &mut Vec<DefId>) {
    let mut scan = ActiveDirectCallScan { active, out };
    scan.visit_expr(expr);
}

struct ActiveDirectCallScan<'a> {
    active: bool,
    out: &'a mut Vec<DefId>,
}

impl HirVisitor for ActiveDirectCallScan<'_> {
    fn visit_block(&mut self, block: &HirBlock) {
        let before = self.active;
        if block
            .breakable
            .is_some_and(radix_hir::HirBreakableKind::is_eligibility_region)
        {
            self.active = true;
        }
        walk_block(self, block);
        self.active = before;
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Block(block) | HirExpressionKind::Loop(block)
                if block
                    .breakable
                    .is_some_and(radix_hir::HirBreakableKind::is_eligibility_region) =>
            {
                let before = self.active;
                self.active = true;
                if block
                    .breakable
                    .is_some_and(radix_hir::HirBreakableKind::is_loop_marker)
                {
                    if let Some((body, test, _)) = block.fac_dum_parts() {
                        for stmt in body {
                            self.visit_stmt(stmt);
                        }
                        self.active = before;
                        self.visit_stmt(test);
                    }
                } else {
                    self.visit_block(block);
                }
                self.active = before;
            }
            HirExpressionKind::Call(callee, _, _, _) => {
                if self.active
                    && let HirExpressionKind::Path(id) = callee.kind
                {
                    self.out.push(id);
                }
                walk_expr(self, expr);
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// Collect ordinary top-level functions reachable from host execution contexts.
///
/// Host roots are: `hir.entry` (outside `do eligible` regions), module constants, non-kernel
/// struct methods, external host roots, and every top-level non-device-root function not in
/// `demanded_helpers`. Reaching a kernel or device root is a device launch and stops traversal.
fn collect_host_reachable(
    hir: &HirModule,
    explicit_device_roots: &FxHashSet<DefId>,
    demanded_helpers: &FxHashSet<DefId>,
    external_host_roots: &FxHashSet<DefId>,
) -> FxHashSet<DefId> {
    let functions = index_functions(hir);
    let mut pending = Vec::new();

    if let Some(entry) = &hir.entry {
        collect_host_refs_in_block(entry, &functions, &mut pending);
    }
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Constant(konst) => {
                collect_host_refs_in_expr(&konst.value, &functions, &mut pending);
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    if !method.func.is_kernel
                        && let Some(body) = &method.func.body
                    {
                        collect_host_refs_in_block(body, &functions, &mut pending);
                    }
                }
            }
            HirItemKind::Function(function)
                if !explicit_device_roots.contains(&item.def_id)
                    && !demanded_helpers.contains(&item.def_id) =>
            {
                if let Some(body) = &function.body {
                    collect_host_refs_in_block(body, &functions, &mut pending);
                }
            }
            _ => {}
        }
    }
    for &id in external_host_roots {
        if functions.contains_key(&id) && !explicit_device_roots.contains(&id) {
            pending.push(id);
        }
    }

    let mut reachable = FxHashSet::default();
    while let Some(id) = pending.pop() {
        if explicit_device_roots.contains(&id) || !reachable.insert(id) {
            continue;
        }
        if let Some(function) = functions.get(&id)
            && let Some(body) = &function.body
        {
            collect_host_refs_in_block(body, &functions, &mut pending);
        }
    }
    reachable
}

/// Collect references to top-level functions occurring in host positions (outside `do eligible`).
fn collect_host_refs_in_block(
    block: &HirBlock,
    functions: &FxHashMap<DefId, &HirFunction>,
    out: &mut Vec<DefId>,
) {
    let mut scan = HostRefScan { functions, out };
    scan.visit_block(block);
}

fn collect_host_refs_in_expr(
    expr: &HirExpression,
    functions: &FxHashMap<DefId, &HirFunction>,
    out: &mut Vec<DefId>,
) {
    let mut scan = HostRefScan { functions, out };
    scan.visit_expr(expr);
}

struct HostRefScan<'a, 'b> {
    functions: &'a FxHashMap<DefId, &'b HirFunction>,
    out: &'a mut Vec<DefId>,
}

impl HirVisitor for HostRefScan<'_, '_> {
    fn visit_block(&mut self, block: &HirBlock) {
        if block
            .breakable
            .is_some_and(radix_hir::HirBreakableKind::is_eligibility_region)
        {
            return;
        }
        walk_block(self, block);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Block(block) | HirExpressionKind::Loop(block)
                if block
                    .breakable
                    .is_some_and(radix_hir::HirBreakableKind::is_eligibility_region) =>
            {
                if block
                    .breakable
                    .is_some_and(radix_hir::HirBreakableKind::is_loop_marker)
                    && let Some((_, test, _)) = block.fac_dum_parts()
                {
                    self.visit_stmt(test);
                }
            }
            HirExpressionKind::Path(id) => {
                if self.functions.contains_key(id) {
                    self.out.push(*id);
                }
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// Compute the minimal subset of `dual_called` helpers that need separate device specializations:
/// any helper directly rewritten by `float_widen`, plus any dual-called helper that transitively
/// calls one.
fn collect_helpers_needing_clone(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    demanded_helpers: &FxHashSet<DefId>,
    dual_called: &FxHashSet<DefId>,
    force_clone_seeds: &FxHashSet<DefId>,
) -> FxHashSet<DefId> {
    if dual_called.is_empty() {
        return FxHashSet::default();
    }
    let functions = index_functions(hir);

    // Seed with dual-called helpers whose own body changes under host float widening
    // or that directly call an already-cloned imported helper.
    let mut to_clone = FxHashSet::default();
    let mut pending = Vec::new();
    for &id in dual_called {
        if let Some(function) = functions.get(&id)
            && (force_clone_seeds.contains(&id)
                || float_widen::would_rewrite_function(function, types, interner))
            && to_clone.insert(id)
        {
            pending.push(id);
        }
    }
    if pending.is_empty() {
        return to_clone;
    }

    // Reverse call edges within `demanded_helpers` so a dual-called wrapper (even with zero
    // float ops of its own) is cloned whenever it transitively calls a cloned helper.
    let mut reverse_edges: FxHashMap<DefId, Vec<DefId>> = FxHashMap::default();
    for &caller in demanded_helpers {
        let Some(function) = functions.get(&caller) else {
            continue;
        };
        let Some(body) = &function.body else {
            continue;
        };
        let mut callees = Vec::new();
        collect_active_direct_calls(body, true, &mut callees);
        for callee in callees {
            if demanded_helpers.contains(&callee) {
                reverse_edges.entry(callee).or_default().push(caller);
            }
        }
    }

    // Walk backward across `demanded_helpers` so a chain `dual_a -> dev_only -> dual_b`
    // cannot occur (if `dual_a` is host-reachable then `dev_only` is also host-reachable),
    // while keeping closure general over arbitrary call graphs.
    let mut visited = to_clone.clone();
    while let Some(callee) = pending.pop() {
        if let Some(callers) = reverse_edges.get(&callee) {
            for &caller in callers {
                if !visited.insert(caller) {
                    continue;
                }
                if dual_called.contains(&caller) {
                    to_clone.insert(caller);
                }
                pending.push(caller);
            }
        }
    }
    to_clone
}

fn collect_function_names(hir: &HirModule) -> FxHashSet<Symbol> {
    hir.items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(function) => Some(function.name),
            _ => None,
        })
        .collect()
}

fn unique_device_helper_name(
    original: Symbol,
    existing: &mut FxHashSet<Symbol>,
    interner: &mut Interner,
) -> Symbol {
    let base = format!("{}__device", interner.resolve(original));
    let base_sym = interner.intern(&base);
    if existing.insert(base_sym) {
        return base_sym;
    }
    let mut suffix: u32 = 1;
    loop {
        let candidate = interner.intern(&format!("{base}__{suffix}"));
        if existing.insert(candidate) {
            return candidate;
        }
        suffix = suffix.saturating_add(1);
    }
}

/// Retarget device-context call sites from original helpers to their cloned device variants.
fn retarget_device_calls(
    hir: &mut HirModule,
    explicit_device_roots: &FxHashSet<DefId>,
    device_only_helpers: &FxHashSet<DefId>,
    cloned_ids: &FxHashSet<DefId>,
    clone_map: &FxHashMap<DefId, DefId>,
) {
    for item in &mut hir.items {
        match &mut item.kind {
            HirItemKind::Function(function) => {
                let Some(body) = &mut function.body else {
                    continue;
                };
                let always_active = explicit_device_roots.contains(&item.def_id)
                    || device_only_helpers.contains(&item.def_id)
                    || cloned_ids.contains(&item.def_id);
                let mut retarget = RetargetDeviceCalls {
                    active: always_active,
                    clone_map,
                };
                retarget.visit_block_mut(body);
            }
            HirItemKind::Struct(strukt) => {
                for method in &mut strukt.methods {
                    let Some(body) = &mut method.func.body else {
                        continue;
                    };
                    let mut retarget = RetargetDeviceCalls {
                        active: method.func.is_kernel,
                        clone_map,
                    };
                    retarget.visit_block_mut(body);
                }
            }
            HirItemKind::Constant(konst) => {
                let mut retarget = RetargetDeviceCalls {
                    active: false,
                    clone_map,
                };
                retarget.visit_expr_mut(&mut konst.value);
            }
            _ => {}
        }
    }
    if let Some(entry) = &mut hir.entry {
        let mut retarget = RetargetDeviceCalls {
            active: false,
            clone_map,
        };
        retarget.visit_block_mut(entry);
    }
}

struct RetargetDeviceCalls<'a> {
    active: bool,
    clone_map: &'a FxHashMap<DefId, DefId>,
}

impl HirVisitorMut for RetargetDeviceCalls<'_> {
    fn visit_block_mut(&mut self, block: &mut HirBlock) {
        let before = self.active;
        if block
            .breakable
            .is_some_and(radix_hir::HirBreakableKind::is_eligibility_region)
        {
            self.active = true;
        }
        walk_block_mut(self, block);
        self.active = before;
    }

    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        match &mut expr.kind {
            HirExpressionKind::Block(block) | HirExpressionKind::Loop(block)
                if block
                    .breakable
                    .is_some_and(radix_hir::HirBreakableKind::is_eligibility_region) =>
            {
                let before = self.active;
                self.active = true;
                if block
                    .breakable
                    .is_some_and(radix_hir::HirBreakableKind::is_loop_marker)
                {
                    // `fac_dum_parts` is read-only; handle post-test loop statements in place:
                    // all statements except the trailing loop-test `if` belong to the eligible body.
                    if let Some((body_len, has_post_test)) = post_test_split(block)
                        && has_post_test
                    {
                        for stmt in &mut block.statements[..body_len] {
                            self.visit_stmt_mut(stmt);
                        }
                        self.active = before;
                        if let Some(test) = block.statements.get_mut(body_len) {
                            self.visit_stmt_mut(test);
                        }
                    } else {
                        self.visit_block_mut(block);
                    }
                } else {
                    self.visit_block_mut(block);
                }
                self.active = before;
            }
            HirExpressionKind::Call(callee, _, _, _) => {
                if self.active
                    && let HirExpressionKind::Path(def_id) = &mut callee.kind
                    && let Some(&cloned) = self.clone_map.get(def_id)
                {
                    *def_id = cloned;
                }
                walk_expr_mut(self, expr);
            }
            _ => walk_expr_mut(self, expr),
        }
    }
}

/// Split index matching `HirBlock::fac_dum_parts` for mutable traversal.
fn post_test_split(block: &HirBlock) -> Option<(usize, bool)> {
    let (body, _, _) = block.fac_dum_parts()?;
    Some((body.len(), true))
}

fn update_kernel_eligibility(
    report: &mut KernelEligibilityReport,
    explicit_device_roots: &FxHashSet<DefId>,
    device_only_helpers: &FxHashSet<DefId>,
    clones: &[(DefId, DefId)],
    clone_map: &FxHashMap<DefId, DefId>,
) {
    let remap_deps = |deps: &mut Vec<DefId>| {
        for dep in deps.iter_mut() {
            if let Some(&cloned) = clone_map.get(dep) {
                *dep = cloned;
            }
        }
        deps.sort_unstable_by_key(|id| id.0);
        deps.dedup();
    };

    for &(orig_id, dev_id) in clones {
        if let Some(mut row) = report.functions.get(&orig_id).cloned() {
            remap_deps(&mut row.dependencies);
            report.functions.insert(dev_id, row);
        }
    }
    for id in explicit_device_roots
        .iter()
        .chain(device_only_helpers.iter())
    {
        if let Some(row) = report.functions.get_mut(id) {
            remap_deps(&mut row.dependencies);
        }
    }
}

fn copy_shape_obligations(
    obligations: &mut ShapeObligationTable,
    orig_id: DefId,
    dev_id: DefId,
    expr_id_map: &FxHashMap<HirId, HirId>,
) {
    if let Some(relations) = obligations.functions.get(&orig_id).cloned() {
        obligations.functions.insert(dev_id, relations);
    }
    if let Some(bindings) = obligations.function_size_bindings.get(&orig_id).cloned() {
        obligations.function_size_bindings.insert(dev_id, bindings);
    }
    let mut new_calls = Vec::new();
    let mut new_call_size_bindings = Vec::new();
    let mut new_stores = Vec::new();
    let mut new_proven_indexes = Vec::new();
    for (&old_id, &new_id) in expr_id_map {
        if let Some(relations) = obligations.calls.get(&old_id).cloned() {
            new_calls.push((new_id, relations));
        }
        if let Some(bindings) = obligations.call_size_bindings.get(&old_id).cloned() {
            new_call_size_bindings.push((new_id, bindings));
        }
        if let Some(relations) = obligations.stores.get(&old_id).cloned() {
            new_stores.push((new_id, relations));
        }
        if obligations.proven_indexes.contains(&old_id) {
            new_proven_indexes.push(new_id);
        }
    }
    obligations.calls.extend(new_calls);
    obligations
        .call_size_bindings
        .extend(new_call_size_bindings);
    obligations.stores.extend(new_stores);
    obligations.proven_indexes.extend(new_proven_indexes);
}

fn copy_tensor_edge_policies(
    edge_policies: &mut TensorEdgePolicyTable,
    expr_id_map: &FxHashMap<HirId, HirId>,
) {
    let mut new_calls = Vec::new();
    let mut new_shifted = Vec::new();
    let mut new_shifted_views = Vec::new();
    for (&old_id, &new_id) in expr_id_map {
        if let Some(policy) = edge_policies.calls.get(&old_id).cloned() {
            new_calls.push((new_id, policy));
        }
        if edge_policies.shifted_expressions.contains(&old_id) {
            new_shifted.push(new_id);
        }
        if let Some(ctx) = edge_policies.shifted_view_expressions.get(&old_id).cloned() {
            new_shifted_views.push((new_id, ctx));
        }
    }
    edge_policies.calls.extend(new_calls);
    edge_policies.shifted_expressions.extend(new_shifted);
    edge_policies
        .shifted_view_expressions
        .extend(new_shifted_views);
}

/// Allocator for fresh module-local `DefId`s and `HirId`s above all existing IDs.
struct IdAllocator {
    next_def_id: u32,
    next_hir_id: u32,
}

impl IdAllocator {
    fn from_module(
        hir: &HirModule,
        eligibility: &KernelEligibilityReport,
        device_roots: &FxHashSet<DefId>,
    ) -> Self {
        let mut scan = IdScan {
            max_def: USER_DEF_ID_BASE,
            max_hir: 0,
        };
        scan.visit_program(hir);
        for item in &hir.items {
            scan.note_hir(item.id);
            scan.note_def(item.def_id);
        }
        for &id in eligibility.functions.keys().chain(device_roots.iter()) {
            scan.note_def(id);
        }
        Self {
            next_def_id: scan.max_def.saturating_add(1),
            next_hir_id: scan.max_hir.saturating_add(1),
        }
    }

    fn next_def(&mut self) -> DefId {
        let id = DefId(self.next_def_id);
        self.next_def_id = self.next_def_id.saturating_add(1);
        id
    }

    fn next_hir(&mut self) -> HirId {
        let id = HirId(self.next_hir_id);
        self.next_hir_id = self.next_hir_id.saturating_add(1);
        id
    }
}

struct IdScan {
    max_def: u32,
    max_hir: u32,
}

impl IdScan {
    fn note_def(&mut self, id: DefId) {
        if id.0 < CLOSURE_LIFT_DEF_ID_BASE {
            self.max_def = self.max_def.max(id.0);
        }
    }

    fn note_hir(&mut self, id: HirId) {
        if id.0 < SENTINEL_FLOOR {
            self.max_hir = self.max_hir.max(id.0);
        }
    }
}

impl HirVisitor for IdScan {
    fn visit_item(&mut self, item: &HirItem) {
        self.note_hir(item.id);
        self.note_def(item.def_id);
        walk_item(self, item);
    }

    fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
        self.note_def(def_id);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        self.note_hir(stmt.id);
        radix_hir::visit::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        self.note_hir(expr.id);
        walk_expr(self, expr);
    }
}

/// Assign fresh `HirId`s to every cloned statement and expression while preserving sentinels.
struct HirIdRefresher<'a> {
    ids: &'a mut IdAllocator,
    expr_id_map: FxHashMap<HirId, HirId>,
}

impl HirVisitorMut for HirIdRefresher<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut HirStatement) {
        if stmt.id.0 < SENTINEL_FLOOR {
            stmt.id = self.ids.next_hir();
        }
        walk_stmt_mut(self, stmt);
    }

    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        if expr.id.0 < SENTINEL_FLOOR {
            let old = expr.id;
            let new = self.ids.next_hir();
            expr.id = new;
            self.expr_id_map.insert(old, new);
        }
        walk_expr_mut(self, expr);
    }
}

#[cfg(test)]
#[path = "device_helper_specialize_test.rs"]
mod tests;
