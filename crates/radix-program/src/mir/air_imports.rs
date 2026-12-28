//! Discover and rehome transitive imported `RadixLane::Air` callees for cross-package AD.
//!
//! When a unit with `@ radix backward` calls an imported AIR-lane callable in a sibling or
//! linked-library module (including transitive callees and module-private AIR helpers inside
//! dependencies), `crate::air::lower_program_with_imports` and `build_call_graph` need those
//! dependency bodies inside the caller's `AirProgram`. This module discovers the transitive
//! AIR call closure across units, assigns synthetic `DefId`s for any unexported private AIR
//! helpers before provider MIR lowering, and rehomes the cloned concrete `HirFunction`s into
//! each caller unit's type/symbol/definition namespaces.

use crate::mir::cli_plan::{
    NominalImportContext, SharedNominalKey, build_nominal_remap, declared_nominal_defs,
    exported_nominal_names, import_semantic_type_with_nominal, intern_param_symbols,
    intern_record_field_symbols, source_nominal_names,
};
use crate::mir::{
    AnalyzedProgramNode, BTreeMap, DefId, HashMap, HashSet, HirId, LibraryInterfaceCache,
    LibraryResolver, ModuleId, PACKAGE_MIR_SYNTHETIC_DEF_BASE, PackageMirLinks, Path, PathBuf,
    SourceRewrites, Symbol, TypeId, library_cached_analysis, library_cached_file_interface,
};
use radix_module::driver::AnalyzedModule;
use radix_module::file_interface::{FileInterface, InterfaceNominalKind};
use radix_module::hir::visit::{
    HirVisitor, HirVisitorMut, walk_block, walk_cape_mut, walk_expr, walk_expr_mut,
    walk_function_mut, walk_local_mut, walk_pattern_mut,
};
use radix_module::hir::{
    HirCatch, HirConversionTarget, HirExpression, HirExpressionKind, HirFunction, HirItemKind,
    HirLiteral, HirLocal, HirParam, HirPattern,
};
use radix_module::lexer::Interner;
use radix_module::semantic::RadixLane;
use std::collections::VecDeque;

#[cfg(test)]
#[path = "air_import_origins_test.rs"]
mod air_import_origins_test;

/// Snapshot of a provider module retained for read-only cloning into callers.
pub(in crate::mir) struct AirProviderSnapshot {
    pub(in crate::mir) analysis: AnalyzedModule,
    pub(in crate::mir) file_interface: FileInterface,
    pub(in crate::mir) concrete_air_defs: HashSet<DefId>,
}

/// One imported concrete AIR callee required by a caller unit's AD call graph.
#[derive(Clone)]
pub(in crate::mir) struct ImportedAirTarget {
    pub(in crate::mir) synthetic_def: DefId,
    pub(in crate::mir) provider_path: PathBuf,
    pub(in crate::mir) provider_def: DefId,
}

/// Package-wide discovery plan for imported differentiable AIR callees.
#[derive(Default)]
pub(in crate::mir) struct AirImportPlan {
    pub(in crate::mir) targets_by_caller: HashMap<PathBuf, Vec<ImportedAirTarget>>,
    pub(in crate::mir) providers: HashMap<PathBuf, AirProviderSnapshot>,
    pub(in crate::mir) reachable_library_defs: HashSet<DefId>,
}

/// Return whether any node in the package or its linked libraries declares `@ radix backward`.
pub(in crate::mir) fn any_unit_has_backward(
    entry: &AnalyzedModule,
    others: &BTreeMap<ModuleId, AnalyzedProgramNode>,
    links: &PackageMirLinks,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> bool {
    if entry.radix_lanes.has_backward()
        || others
            .values()
            .any(|unit| unit.analysis.radix_lanes.has_backward())
    {
        return true;
    }
    let libraries: Vec<_> = links
        .libraries
        .iter()
        .map(|lib| lib.import.clone())
        .collect();
    libraries.into_iter().any(|import| {
        library_cached_analysis(&import, library_resolver, library_cache)
            .is_ok_and(|analysis| analysis.radix_lanes.has_backward())
    })
}

/// Collect transitive imported AIR callees across `entry`, `siblings`, and linked `libraries`,
/// assigning synthetic `DefId`s in `source_rewrites` for private AIR helpers inside providers.
pub(in crate::mir) fn collect_air_import_plan(
    entry_path: &Path,
    entry_analysis: &AnalyzedModule,
    entry_interface: &FileInterface,
    others: &BTreeMap<ModuleId, AnalyzedProgramNode>,
    links: &PackageMirLinks,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    source_rewrites: &mut SourceRewrites,
    next_synthetic: &mut u32,
) -> AirImportPlan {
    let mut plan = AirImportPlan::default();
    let mut unit_interfaces: HashMap<PathBuf, FileInterface> = HashMap::new();
    let mut unit_analyses: HashMap<PathBuf, AnalyzedModule> = HashMap::new();

    unit_interfaces.insert(entry_path.to_path_buf(), entry_interface.clone());
    unit_analyses.insert(entry_path.to_path_buf(), entry_analysis.clone());
    for unit in others.values() {
        unit_interfaces.insert(unit.path.clone(), unit.file_interface.clone());
        unit_analyses.insert(unit.path.clone(), unit.analysis.clone());
    }
    for library in &links.libraries {
        if unit_analyses.contains_key(&library.path) {
            continue;
        }
        let Ok(analysis) =
            library_cached_analysis(&library.import, library_resolver, library_cache)
                .map(Clone::clone)
        else {
            continue;
        };
        let interface =
            library_cached_file_interface(&library.import, library_resolver, library_cache)
                .unwrap_or_default();
        unit_interfaces.insert(library.path.clone(), interface);
        unit_analyses.insert(library.path.clone(), analysis);
    }

    let mut air_defs_by_unit: HashMap<PathBuf, HashSet<DefId>> = HashMap::new();
    for (path, analysis) in &unit_analyses {
        air_defs_by_unit.insert(path.clone(), concrete_air_defs(analysis));
    }

    let mut inverse_sources: HashMap<DefId, (PathBuf, DefId)> = source_rewrites
        .iter()
        .map(|((path, def_id), synthetic)| (*synthetic, (path.clone(), *def_id)))
        .collect();

    let caller_paths: Vec<PathBuf> = unit_analyses
        .iter()
        .filter(|(_, analysis)| analysis.radix_lanes.has_backward())
        .map(|(path, _)| path.clone())
        .collect();

    let mut needed_providers = HashSet::new();
    for caller_path in caller_paths {
        let mut queue: VecDeque<(PathBuf, Option<DefId>)> = VecDeque::new();
        let mut seen_providers: HashSet<(PathBuf, DefId)> = HashSet::new();
        let mut targets: Vec<ImportedAirTarget> = Vec::new();
        queue.push_back((caller_path.clone(), None));

        while let Some((curr_path, curr_fn_opt)) = queue.pop_front() {
            let Some(curr_analysis) = unit_analyses.get(&curr_path) else {
                continue;
            };
            let refs = match curr_fn_opt {
                None => collect_caller_air_callee_refs(curr_analysis),
                Some(def_id) => collect_function_air_callee_refs(curr_analysis, def_id),
            };
            for callee_def in refs {
                if let Some((prov_path, prov_def)) = inverse_sources.get(&callee_def).cloned() {
                    if prov_path == caller_path {
                        continue;
                    }
                    if !air_defs_by_unit
                        .get(&prov_path)
                        .is_some_and(|defs| defs.contains(&prov_def))
                    {
                        continue;
                    }
                    if seen_providers.insert((prov_path.clone(), prov_def)) {
                        needed_providers.insert(prov_path.clone());
                        plan.reachable_library_defs.insert(callee_def);
                        targets.push(ImportedAirTarget {
                            synthetic_def: callee_def,
                            provider_path: prov_path.clone(),
                            provider_def: prov_def,
                        });
                        queue.push_back((prov_path, Some(prov_def)));
                    }
                } else if curr_path != caller_path
                    && air_defs_by_unit
                        .get(&curr_path)
                        .is_some_and(|defs| defs.contains(&callee_def))
                {
                    let synthetic = if let Some(&existing) =
                        source_rewrites.get(&(curr_path.clone(), callee_def))
                    {
                        existing
                    } else {
                        let id = DefId(*next_synthetic);
                        *next_synthetic += 1;
                        source_rewrites.insert((curr_path.clone(), callee_def), id);
                        inverse_sources.insert(id, (curr_path.clone(), callee_def));
                        id
                    };
                    if seen_providers.insert((curr_path.clone(), callee_def)) {
                        needed_providers.insert(curr_path.clone());
                        plan.reachable_library_defs.insert(synthetic);
                        targets.push(ImportedAirTarget {
                            synthetic_def: synthetic,
                            provider_path: curr_path.clone(),
                            provider_def: callee_def,
                        });
                        queue.push_back((curr_path.clone(), Some(callee_def)));
                    }
                }
            }
        }

        if !targets.is_empty() {
            plan.targets_by_caller.insert(caller_path, targets);
        }
    }

    for provider_path in needed_providers {
        if let (Some(analysis), Some(file_interface), Some(concrete_air_defs)) = (
            unit_analyses.remove(&provider_path),
            unit_interfaces.remove(&provider_path),
            air_defs_by_unit.remove(&provider_path),
        ) {
            plan.providers.insert(
                provider_path,
                AirProviderSnapshot {
                    analysis,
                    file_interface,
                    concrete_air_defs,
                },
            );
        }
    }

    plan
}

/// Rehome all concrete imported AIR functions reachable from `caller_path` into `caller_analysis`'s
/// type, symbol, and local-definition namespaces.
pub(in crate::mir) fn materialize_for_caller(
    caller_path: &Path,
    caller_analysis: &mut AnalyzedModule,
    plan: &AirImportPlan,
    source_rewrites: &SourceRewrites,
) -> Result<Vec<super::ImportedAirFunction>, String> {
    let Some(targets) = plan.targets_by_caller.get(caller_path) else {
        return Ok(Vec::new());
    };
    let reverse_caller_sources: HashMap<DefId, DefId> = source_rewrites
        .iter()
        .filter(|((path, _), _)| path == caller_path)
        .map(|((_, local_def), synthetic)| (*synthetic, *local_def))
        .collect();

    let shared_nominals = caller_shared_nominals(caller_analysis);
    let mut next_local_def = max_hir_def_id(caller_analysis) + 1;
    let mut next_hir_id = max_hir_node_id(caller_analysis) + 1;
    let mut next_nominal_def = next_synthetic_def_base(source_rewrites, next_local_def);

    let mut result = Vec::with_capacity(targets.len());
    for target in targets {
        let Some(provider) = plan.providers.get(&target.provider_path) else {
            continue;
        };
        let Some((item_span, function)) = provider.analysis.hir.items.iter().find_map(|item| {
            if item.def_id != target.provider_def {
                return None;
            }
            let HirItemKind::Function(func) = &item.kind else {
                return None;
            };
            Some((item.span, (*func).clone()))
        }) else {
            continue;
        };
        if !function.type_params.is_empty() {
            continue;
        }

        let source_exports = exported_nominal_names(&provider.file_interface);
        let source_declared = declared_nominal_defs(&provider.analysis.hir);
        let nominal_map = build_nominal_remap(
            &provider.analysis.types,
            &provider.analysis.interner,
            &provider.analysis.resolver,
            provider.file_interface.identity.as_ref(),
            &source_exports,
            &source_declared,
            caller_analysis,
            &shared_nominals,
        )
        .unwrap_or_default();
        let source_names = source_nominal_names(
            &provider.analysis.types,
            &provider.analysis.interner,
            &provider.analysis.resolver,
            provider.file_interface.identity.as_ref(),
            &source_declared,
            &source_exports,
        );
        let mut def_remap = HashMap::new();
        for (&src_def, &target_ty) in &nominal_map {
            match caller_analysis.types.get(target_ty) {
                radix_module::semantic::Type::Struct(dest)
                | radix_module::semantic::Type::Enum(dest)
                | radix_module::semantic::Type::Interface(dest) => {
                    def_remap.insert(src_def, *dest);
                }
                _ => {}
            }
        }
        for &src_def in &source_declared {
            if !def_remap.contains_key(&src_def) {
                let synth = DefId(next_nominal_def);
                next_nominal_def += 1;
                def_remap.insert(src_def, synth);
            }
        }

        let param_symbols = intern_param_symbols(
            &provider.analysis.types,
            &provider.analysis.interner,
            &mut caller_analysis.interner,
        );
        let record_field_symbols = intern_record_field_symbols(
            &provider.analysis.types,
            &provider.analysis.interner,
            &mut caller_analysis.interner,
        );

        let mut rehomed = function;
        let mut type_cache = HashMap::new();
        let unmapped_space_refinement = std::cell::Cell::new(false);
        let mut visitor = RehomeAirVisitor {
            provider_path: &target.provider_path,
            provider,
            caller_analysis,
            source_rewrites,
            reverse_caller_sources: &reverse_caller_sources,
            nominal_map: &nominal_map,
            def_remap: &def_remap,
            source_names: &source_names,
            shared_nominals: &shared_nominals,
            param_symbols: &param_symbols,
            record_field_symbols: &record_field_symbols,
            unmapped_space_refinement: &unmapped_space_refinement,
            type_cache: &mut type_cache,
            local_defs: HashMap::new(),
            next_local_def: &mut next_local_def,
            next_hir_id: &mut next_hir_id,
        };
        visitor.visit_function_mut(&mut rehomed);
        if unmapped_space_refinement.get() {
            return Err("imported AIR function contains a refined point without a checked refinement mapping".to_owned());
        }
        let mut origins = radix_module::air::AirForwardOriginFacts::new();
        for (old, fresh) in &visitor.local_defs {
            if let Some(origin) = provider.analysis.air_forward_origins.unroll_of(*old) {
                origins.record_unroll(*fresh, origin.loop_span_start, origin.iter);
            }
        }

        result.push(super::ImportedAirFunction {
            def_id: target.synthetic_def,
            function: *rehomed,
            span: item_span,
            origins,
        });
    }
    Ok(result)
}

/// Provider-local definitions whose forward bodies participate in a backward graph.
pub(in crate::mir) fn forward_roots(
    path: &Path,
    plan: &AirImportPlan,
) -> handroll::FxHashSet<DefId> {
    plan.targets_by_caller
        .values()
        .flatten()
        .filter(|target| target.provider_path == path)
        .map(|target| target.provider_def)
        .collect()
}

/// Rewrite duplicate auto-generated `__backward_callee_*` function names in a merged program so
/// no two units emit the same unannotated companion symbol.
pub(in crate::mir) fn disambiguate_merged_companion_names(
    program: &mut radix_mir::MirProgram,
    interner: &mut Interner,
) {
    let mut existing_all: HashSet<String> = program
        .functions
        .iter()
        .filter_map(|function| function.name.map(|sym| interner.resolve(sym).to_owned()))
        .collect();
    let mut seen: HashSet<String> = HashSet::new();
    let mut next_index = 1usize;
    for function in &mut program.functions {
        let Some(sym) = function.name else {
            continue;
        };
        let current = interner.resolve(sym).to_owned();
        if !current.starts_with("__backward_callee_") {
            continue;
        }
        if seen.insert(current) {
            continue;
        }
        let fresh_name = loop {
            let candidate = format!("__backward_callee_{next_index}");
            next_index += 1;
            if !existing_all.contains(&candidate) && !seen.contains(&candidate) {
                break candidate;
            }
        };
        let fresh_sym = interner.intern(&fresh_name);
        existing_all.insert(fresh_name.clone());
        seen.insert(fresh_name);
        function.name = Some(fresh_sym);
    }
}

fn concrete_air_defs(analysis: &AnalyzedModule) -> HashSet<DefId> {
    analysis
        .hir
        .items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Function(function) = &item.kind else {
                return None;
            };
            (function.type_params.is_empty()
                && analysis.radix_lanes.lane_for(item.def_id) == Some(RadixLane::Air))
            .then_some(item.def_id)
        })
        .collect()
}

fn collect_caller_air_callee_refs(analysis: &AnalyzedModule) -> Vec<DefId> {
    let mut collector = AirCalleeRefCollector::default();
    for item in &analysis.hir.items {
        if analysis.radix_lanes.lane_for(item.def_id) != Some(RadixLane::Air) {
            continue;
        }
        let HirItemKind::Function(function) = &item.kind else {
            continue;
        };
        if !function.type_params.is_empty() {
            continue;
        }
        if let Some(body) = &function.body {
            walk_block(&mut collector, body);
        }
    }
    collector.defs
}

fn collect_function_air_callee_refs(analysis: &AnalyzedModule, def_id: DefId) -> Vec<DefId> {
    let mut collector = AirCalleeRefCollector::default();
    for item in &analysis.hir.items {
        if item.def_id != def_id {
            continue;
        }
        let HirItemKind::Function(function) = &item.kind else {
            continue;
        };
        if let Some(body) = &function.body {
            walk_block(&mut collector, body);
        }
    }
    collector.defs
}

#[derive(Default)]
struct AirCalleeRefCollector {
    defs: Vec<DefId>,
}

impl HirVisitor for AirCalleeRefCollector {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Call(callee, _, _, _) => {
                if let HirExpressionKind::Path(def_id) = callee.kind {
                    self.defs.push(def_id);
                }
            }
            HirExpressionKind::MethodCall(_, _, _, args, _) => {
                if let Some(first) = args.first()
                    && let HirExpressionKind::Path(def_id) = first.expr.kind
                {
                    self.defs.push(def_id);
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

fn caller_shared_nominals(caller: &AnalyzedModule) -> HashMap<SharedNominalKey, TypeId> {
    let mut names_by_def = HashMap::new();
    for item in &caller.hir.items {
        let (kind, name_sym) = match &item.kind {
            HirItemKind::Struct(s) => (InterfaceNominalKind::Struct, s.name),
            HirItemKind::Enum(e) => (InterfaceNominalKind::Enum, e.name),
            HirItemKind::Interface(i) => (InterfaceNominalKind::Interface, i.name),
            _ => continue,
        };
        names_by_def.insert(
            item.def_id,
            (kind, caller.interner.resolve(name_sym).to_owned()),
        );
    }
    let mut map = HashMap::new();
    for index in 0..caller.types.type_count() {
        let Ok(raw) = u32::try_from(index) else {
            continue;
        };
        let ty = TypeId(raw);
        let (kind, def_id) = match caller.types.get(ty) {
            radix_module::semantic::Type::Struct(def_id) => (InterfaceNominalKind::Struct, *def_id),
            radix_module::semantic::Type::Enum(def_id) => (InterfaceNominalKind::Enum, *def_id),
            radix_module::semantic::Type::Interface(def_id) => {
                (InterfaceNominalKind::Interface, *def_id)
            }
            _ => continue,
        };
        if let Some((item_kind, name)) = names_by_def.get(&def_id)
            && *item_kind == kind
        {
            map.entry((caller.module_identity.clone(), kind, name.clone()))
                .or_insert(ty);
        }
    }
    map
}

fn next_synthetic_def_base(source_rewrites: &SourceRewrites, fallback: u32) -> u32 {
    source_rewrites
        .values()
        .map(|def| def.0)
        .max()
        .unwrap_or(fallback)
        .max(fallback)
        + 1
}

fn max_hir_def_id(analysis: &AnalyzedModule) -> u32 {
    #[derive(Default)]
    struct MaxDefCollector(u32);
    impl HirVisitor for MaxDefCollector {
        fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
            if !def_id.is_companion() {
                self.0 = self.0.max(def_id.0);
            }
        }
    }
    let mut visitor = MaxDefCollector(PACKAGE_MIR_SYNTHETIC_DEF_BASE / 2);
    radix_module::hir::visit::walk_program(&mut visitor, &analysis.hir);
    visitor.0.min(PACKAGE_MIR_SYNTHETIC_DEF_BASE / 2)
}

fn max_hir_node_id(analysis: &AnalyzedModule) -> u32 {
    #[derive(Default)]
    struct MaxIdCollector(u32);
    impl HirVisitor for MaxIdCollector {
        fn visit_expr(&mut self, expr: &HirExpression) {
            self.0 = self.0.max(expr.id.0);
            walk_expr(self, expr);
        }
    }
    let mut visitor = MaxIdCollector(1);
    radix_module::hir::visit::walk_program(&mut visitor, &analysis.hir);
    visitor.0
}

struct RehomeAirVisitor<'a> {
    provider_path: &'a Path,
    provider: &'a AirProviderSnapshot,
    caller_analysis: &'a mut AnalyzedModule,
    source_rewrites: &'a SourceRewrites,
    reverse_caller_sources: &'a HashMap<DefId, DefId>,
    nominal_map: &'a HashMap<DefId, TypeId>,
    def_remap: &'a HashMap<DefId, DefId>,
    source_names: &'a HashMap<DefId, SharedNominalKey>,
    shared_nominals: &'a HashMap<SharedNominalKey, TypeId>,
    param_symbols: &'a HashMap<Symbol, Symbol>,
    record_field_symbols: &'a HashMap<Symbol, Symbol>,
    unmapped_space_refinement: &'a std::cell::Cell<bool>,
    type_cache: &'a mut HashMap<TypeId, TypeId>,
    local_defs: HashMap<DefId, DefId>,
    next_local_def: &'a mut u32,
    next_hir_id: &'a mut u32,
}

impl RehomeAirVisitor<'_> {
    fn sym(&mut self, symbol: Symbol) -> Symbol {
        self.caller_analysis
            .interner
            .intern(self.provider.analysis.interner.resolve(symbol))
    }

    fn ty(&mut self, ty: TypeId) -> TypeId {
        let nominal = NominalImportContext {
            nominal_map: self.nominal_map,
            def_remap: self.def_remap,
            source_names: self.source_names,
            shared_nominals: self.shared_nominals,
            param_symbols: self.param_symbols,
            record_field_symbols: self.record_field_symbols,
            space_refinement_spans: None,
            unmapped_space_refinement: self.unmapped_space_refinement,
        };
        import_semantic_type_with_nominal(
            &self.provider.analysis.types,
            &mut self.caller_analysis.types,
            ty,
            self.type_cache,
            Some(&nominal),
        )
    }

    fn alloc_local_def(&mut self, old: DefId) -> DefId {
        if let Some(&mapped) = self.local_defs.get(&old) {
            return mapped;
        }
        let fresh = DefId(*self.next_local_def);
        *self.next_local_def += 1;
        self.local_defs.insert(old, fresh);
        fresh
    }

    fn remap_path_def(&self, old: DefId) -> DefId {
        if let Some(&local) = self.local_defs.get(&old) {
            return local;
        }
        if let Some(&caller_local) = self.reverse_caller_sources.get(&old) {
            return caller_local;
        }
        if self.provider.concrete_air_defs.contains(&old)
            && let Some(&synthetic) = self
                .source_rewrites
                .get(&(self.provider_path.to_path_buf(), old))
        {
            return synthetic;
        }
        old
    }

    fn remap_literal(&mut self, literal: &mut HirLiteral) {
        match literal {
            HirLiteral::IntText { text, .. }
            | HirLiteral::FloatText { text, .. }
            | HirLiteral::String(text)
            | HirLiteral::Ascii(text)
            | HirLiteral::Bytes(text) => {
                *text = self.sym(*text);
            }
            HirLiteral::Regex(pat, flags) => {
                *pat = self.sym(*pat);
                *flags = flags.map(|flag| self.sym(flag));
            }
            _ => {}
        }
    }

    fn remap_param(&mut self, param: &mut HirParam) {
        param.def_id = self.alloc_local_def(param.def_id);
        param.name = self.sym(param.name);
        param.ty = self.ty(param.ty);
        if let Some(default) = &mut param.default {
            self.visit_expr_mut(default);
        }
    }
}

impl HirVisitorMut for RehomeAirVisitor<'_> {
    fn visit_function_mut(&mut self, function: &mut HirFunction) {
        function.name = self.sym(function.name);
        function.ret_ty = function.ret_ty.map(|ty| self.ty(ty));
        function.err_ty = function.err_ty.map(|ty| self.ty(ty));
        for param in &mut function.params {
            self.remap_param(param);
        }
        if let Some(cli_args) = &mut function.cli_args {
            self.remap_param(cli_args);
        }
        walk_function_mut(self, function);
    }

    fn visit_local_mut(&mut self, local: &mut HirLocal) {
        local.def_id = self.alloc_local_def(local.def_id);
        local.name = self.sym(local.name);
        local.ty = local.ty.map(|ty| self.ty(ty));
        walk_local_mut(self, local);
    }

    fn visit_cape_mut(&mut self, cape: &mut HirCatch) {
        cape.binding_def_id = self.alloc_local_def(cape.binding_def_id);
        cape.binding_name = self.sym(cape.binding_name);
        cape.binding_ty = cape.binding_ty.map(|ty| self.ty(ty));
        walk_cape_mut(self, cape);
    }

    fn visit_pattern_mut(&mut self, pattern: &mut HirPattern) {
        match pattern {
            HirPattern::Binding(def_id, sym) => {
                *def_id = self.alloc_local_def(*def_id);
                *sym = self.sym(*sym);
            }
            HirPattern::Alias(def_id, sym, _) => {
                *def_id = self.alloc_local_def(*def_id);
                *sym = self.sym(*sym);
            }
            HirPattern::Variant(def_id, _) => {
                *def_id = self.def_remap.get(def_id).copied().unwrap_or(*def_id);
            }
            HirPattern::TypeTest {
                ty,
                candidate,
                binding,
            } => {
                *ty = self.ty(*ty);
                *candidate = candidate.map(|def| self.def_remap.get(&def).copied().unwrap_or(def));
                if let Some((def_id, sym)) = binding {
                    *def_id = self.alloc_local_def(*def_id);
                    *sym = self.sym(*sym);
                }
            }
            HirPattern::Family {
                binding, resolved, ..
            } => {
                *resolved = resolved.map(|ty| self.ty(ty));
                if let Some((def_id, sym)) = binding {
                    *def_id = self.alloc_local_def(*def_id);
                    *sym = self.sym(*sym);
                }
            }
            HirPattern::Literal(lit) | HirPattern::NegatedLiteral(lit) => {
                self.remap_literal(lit);
            }
            HirPattern::Wildcard | HirPattern::Or(_) => {}
        }
        walk_pattern_mut(self, pattern);
    }

    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        expr.id = HirId(*self.next_hir_id);
        *self.next_hir_id += 1;
        expr.ty = expr.ty.map(|ty| self.ty(ty));

        match &mut expr.kind {
            HirExpressionKind::Path(def_id) => {
                *def_id = self.remap_path_def(*def_id);
            }
            HirExpressionKind::Literal(lit) => self.remap_literal(lit),
            HirExpressionKind::Call(_, explicit_args, _, _) => {
                for ty in explicit_args {
                    *ty = self.ty(*ty);
                }
            }
            HirExpressionKind::MethodCall(_, method, explicit_args, _, _) => {
                *method = self.sym(*method);
                for ty in explicit_args {
                    *ty = self.ty(*ty);
                }
            }
            HirExpressionKind::Field(_, field) => {
                *field = self.sym(*field);
            }
            HirExpressionKind::Struct(def_id, fields) => {
                *def_id = self.def_remap.get(def_id).copied().unwrap_or(*def_id);
                for (field, _) in fields {
                    *field = self.sym(*field);
                }
            }
            HirExpressionKind::Tuple(_, Some(explicit_tys)) => {
                for ty in explicit_tys {
                    *ty = self.ty(*ty);
                }
            }
            HirExpressionKind::Closure(params, ret_ty, err_ty, _) => {
                for param in params {
                    self.remap_param(param);
                }
                *ret_ty = ret_ty.map(|ty| self.ty(ty));
                *err_ty = err_ty.map(|ty| self.ty(ty));
            }
            HirExpressionKind::Ascribe { target, .. } => {
                *target = self.ty(*target);
            }
            HirExpressionKind::Conversion {
                target: HirConversionTarget::Type(ty),
                params,
                ..
            } => {
                *ty = self.ty(*ty);
                for param in params {
                    *param = self.sym(*param);
                }
            }
            HirExpressionKind::Widen { from, to, .. } => {
                *from = self.ty(*from);
                *to = self.ty(*to);
            }
            HirExpressionKind::TypeCheck { ty, .. } => {
                *ty = self.ty(*ty);
            }
            HirExpressionKind::For {
                coordinates,
                binding,
                binding_name,
                binding_ty,
                ..
            } => {
                for (def_id, sym) in coordinates {
                    *def_id = self.alloc_local_def(*def_id);
                    *sym = self.sym(*sym);
                }
                *binding = self.alloc_local_def(*binding);
                *binding_name = self.sym(*binding_name);
                *binding_ty = binding_ty.map(|ty| self.ty(ty));
            }
            HirExpressionKind::ForLockstep {
                coordinates,
                bindings,
                ..
            } => {
                for (def_id, sym) in coordinates {
                    *def_id = self.alloc_local_def(*def_id);
                    *sym = self.sym(*sym);
                }
                for (def_id, sym) in bindings {
                    *def_id = self.alloc_local_def(*def_id);
                    *sym = self.sym(*sym);
                }
            }
            HirExpressionKind::ForRange { bindings, .. } => {
                for (def_id, sym) in bindings {
                    *def_id = self.alloc_local_def(*def_id);
                    *sym = self.sym(*sym);
                }
            }
            HirExpressionKind::Reduction {
                coordinates,
                walk_coordinates,
                binding,
                ..
            } => {
                for (def_id, sym) in coordinates {
                    *def_id = self.alloc_local_def(*def_id);
                    *sym = self.sym(*sym);
                }
                for (def_id, sym) in walk_coordinates {
                    *def_id = self.alloc_local_def(*def_id);
                    *sym = self.sym(*sym);
                }
                if let Some((def_id, sym)) = binding {
                    *def_id = self.alloc_local_def(*def_id);
                    *sym = self.sym(*sym);
                }
            }
            HirExpressionKind::CarriedReduce { carry, .. } => {
                *carry = (self.alloc_local_def(carry.0), self.sym(carry.1));
            }
            HirExpressionKind::Scan {
                coordinates,
                binding,
                ..
            } => {
                for (def_id, sym) in coordinates {
                    *def_id = self.alloc_local_def(*def_id);
                    *sym = self.sym(*sym);
                }
                *binding = (self.alloc_local_def(binding.0), self.sym(binding.1));
            }
            _ => {}
        }

        walk_expr_mut(self, expr);
    }
}
