use crate::{ConsoleSink, GoCodegen, GoOutput, ImportedSelectiveBinding, StdioWriteShim};
use handroll::FxHashMap;
use radix_codegen_shared::{Codegen, CodegenError};
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirItemKind,
    visit::{HirVisitor, walk_expr, walk_program},
};
use radix_hir_fhir::artifact::FileExportSnapshot;
use radix_hir_fhir::loaded::{LoadedProviderEntry, LoadedUnit};
use radix_lexer::Symbol;
use radix_types::{BitsWidth, Primitive, Type, TypeId};

#[derive(Default)]
pub struct EmitOptions {
    pub private_nominal_prefix: Option<String>,
    pub allow_local_imports: bool,
}

pub(crate) fn unsupported(message: &str) -> CodegenError {
    CodegenError {
        message: message.into(),
        args: vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "go_standalone_import_unsupported",
        )],
    }
}

fn is_local_specifier(specifier: &str) -> bool {
    specifier.starts_with("./") || specifier.starts_with("../")
}

fn is_norma_console_identity(iface: &radix_hir_fhir::artifact::FileInterfaceSnapshot) -> bool {
    iface.identity.as_ref().is_some_and(|id| {
        (id.provider == "norma"
            || (id.provider == "package" && id.package.as_deref() == Some("norma")))
            && id.module_path == ["console"]
    })
}

fn console_write_shim(
    unit: &LoadedUnit,
    iface: &radix_hir_fhir::artifact::FileInterfaceSnapshot,
    member: Symbol,
) -> Option<StdioWriteShim> {
    if !is_norma_console_identity(iface) {
        return None;
    }
    let canonical = iface
        .canonical_exports
        .iter()
        .find(|(_, visible)| *visible == member)
        .map_or(member, |(canonical, _)| *canonical);
    let shim = match unit.interner.resolve(canonical) {
        "print" | "write_line" => StdioWriteShim::Line,
        "write_partial" => StdioWriteShim::Partial,
        "write_bytes" => StdioWriteShim::Bytes,
        _ => return None,
    };
    let sig = iface.exports.iter().find_map(|(name, export)| {
        if *name == member {
            if let FileExportSnapshot::Function(sig) = export {
                Some(sig)
            } else {
                None
            }
        } else {
            None
        }
    })?;
    if !sig.type_params.is_empty()
        || sig.is_async
        || sig.is_generator
        || sig.err.is_none()
        || !matches!(unit.types.get(sig.ret), Type::Primitive(Primitive::Void))
    {
        return None;
    }
    let [param] = sig.params.as_slice() else {
        return None;
    };
    let valid = match unit.types.get(param.ty) {
        Type::Primitive(Primitive::String) => {
            matches!(shim, StdioWriteShim::Line | StdioWriteShim::Partial)
        }
        Type::Array(element) => {
            matches!(unit.types.get(*element), Type::Bits(BitsWidth::B8))
                && matches!(shim, StdioWriteShim::Bytes)
        }
        _ => false,
    };
    valid.then_some(shim)
}

struct ImportFacts {
    sinks: FxHashMap<(DefId, Symbol), ConsoleSink>,
    selective: FxHashMap<DefId, ImportedSelectiveBinding>,
    writes: FxHashMap<(DefId, Symbol), StdioWriteShim>,
    failable: FxHashMap<(DefId, Symbol), TypeId>,
    function_sigs: FxHashMap<(DefId, Symbol), radix_types::FuncSig>,
}

/// Recognize supported console sinks/write shims and, in package mode, local sibling module imports.
fn collect_import_facts(
    unit: &LoadedUnit,
    allow_local_imports: bool,
) -> Result<ImportFacts, CodegenError> {
    for (name, provider) in &unit.provider_units {
        if matches!(name.as_str(), "norma:console" | "faber:console")
            || (allow_local_imports && is_local_specifier(name))
        {
            if let LoadedProviderEntry::Failed { message } = provider {
                return Err(unsupported(&format!("provider `{name}` failed: {message}")));
            }
            continue;
        }
        return Err(unsupported(
            "standalone Go does not yet support this provider",
        ));
    }
    let hir = &unit.artifact.hir;
    let mut console_modules = FxHashMap::default();
    let mut local_modules = FxHashMap::default();
    let mut selective = FxHashMap::default();
    let mut failable = FxHashMap::default();
    let mut function_sigs = FxHashMap::default();

    for item in &hir.items {
        if let HirItemKind::Import(import) = &item.kind {
            if import.target.is_some() {
                continue;
            }
            let path = unit.interner.resolve(import.path);
            if matches!(path, "norma:console" | "faber:console") {
                if import.selective {
                    let iface = unit
                        .artifact
                        .resolver
                        .file_interfaces
                        .iter()
                        .find(|(name, _)| *name == import.path)
                        .map(|(_, iface)| iface)
                        .ok_or_else(|| unsupported("missing console interface"))?;
                    if !is_norma_console_identity(iface) {
                        return Err(unsupported("unexpected console interface identity"));
                    }
                    for binding in &import.items {
                        let shim =
                            console_write_shim(unit, iface, binding.name).ok_or_else(|| {
                                unsupported("unsupported selective console function or signature")
                            })?;
                        selective
                            .insert(binding.def_id, ImportedSelectiveBinding::StdioWrite(shim));
                    }
                } else {
                    for binding in &import.items {
                        console_modules.insert(binding.def_id, ());
                    }
                }
            } else if allow_local_imports && is_local_specifier(path) {
                for binding in &import.items {
                    local_modules.insert(binding.def_id, import.path);
                    if let Some((_, ns)) = unit
                        .artifact
                        .resolver
                        .module_bindings
                        .iter()
                        .find(|(id, _)| *id == binding.def_id)
                        && let Some((_, iface)) = unit
                            .artifact
                            .resolver
                            .file_interfaces
                            .iter()
                            .find(|(name, _)| name == ns)
                    {
                        for (member, export) in &iface.exports {
                            if let FileExportSnapshot::Function(sig) = export {
                                if let Some(err) = sig.err {
                                    failable.insert((binding.def_id, *member), err);
                                }
                                function_sigs.insert((binding.def_id, *member), sig.clone());
                            }
                        }
                    }
                }
            } else {
                return Err(unsupported(
                    "standalone Go does not yet support this import",
                ));
            }
        }
    }

    struct Reads<'a> {
        unit: &'a LoadedUnit,
        console_modules: FxHashMap<DefId, ()>,
        sinks: FxHashMap<(DefId, Symbol), ConsoleSink>,
        writes: FxHashMap<(DefId, Symbol), StdioWriteShim>,
        failable: FxHashMap<(DefId, Symbol), TypeId>,
        unsupported: bool,
    }
    impl HirVisitor for Reads<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::SinkInto { sink, item } = &expr.kind
                && let HirExpressionKind::Field(object, member) = &sink.kind
                && let HirExpressionKind::Path(module) = &object.kind
                && self.console_modules.contains_key(module)
                && let Some((_, ns)) = self
                    .unit
                    .artifact
                    .resolver
                    .module_bindings
                    .iter()
                    .find(|(id, _)| id == module)
                && let Some((_, iface)) = self
                    .unit
                    .artifact
                    .resolver
                    .file_interfaces
                    .iter()
                    .find(|(name, _)| name == ns)
                && is_norma_console_identity(iface)
                && iface.const_members.contains(member)
            {
                let canonical = iface
                    .canonical_exports
                    .iter()
                    .find(|(_, visible)| visible == member)
                    .map_or(*member, |(canonical, _)| *canonical);
                let kind = match self.unit.interner.resolve(canonical) {
                    "out" => Some(ConsoleSink::Out),
                    "err" => Some(ConsoleSink::Err),
                    _ => None,
                };
                if let Some(kind) = kind {
                    self.sinks.insert((*module, *member), kind);
                    self.visit_expr(item);
                    return;
                }
            }
            let write = match &expr.kind {
                HirExpressionKind::Field(object, member) => Some((object.as_ref(), *member, None)),
                HirExpressionKind::MethodCall(object, member, _, args, _) => {
                    Some((object.as_ref(), *member, Some(args)))
                }
                _ => None,
            };
            if let Some((object, member, args)) = write
                && let HirExpressionKind::Path(module) = &object.kind
                && self.console_modules.contains_key(module)
                && let Some((_, namespace)) = self
                    .unit
                    .artifact
                    .resolver
                    .module_bindings
                    .iter()
                    .find(|(id, _)| id == module)
                && let Some((_, iface)) = self
                    .unit
                    .artifact
                    .resolver
                    .file_interfaces
                    .iter()
                    .find(|(name, _)| name == namespace)
                && let Some(shim) = console_write_shim(self.unit, iface, member)
            {
                self.writes.insert((*module, member), shim);
                if let Some(err) = iface.exports.iter().find_map(|(name, export)| {
                    if *name == member {
                        if let FileExportSnapshot::Function(sig) = export {
                            sig.err
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }) {
                    self.failable.insert((*module, member), err);
                }
                if let Some(args) = args {
                    for arg in args {
                        self.visit_expr(&arg.expr);
                    }
                }
                return;
            }
            if let HirExpressionKind::Path(id) = expr.kind
                && self.console_modules.contains_key(&id)
            {
                self.unsupported = true;
            }
            walk_expr(self, expr);
        }
    }

    if unit
        .artifact
        .resolver
        .module_bindings
        .iter()
        .any(|(id, _)| !console_modules.contains_key(id) && !local_modules.contains_key(id))
    {
        return Err(unsupported(
            "standalone Go does not yet support this import binding",
        ));
    }

    let mut reads = Reads {
        unit,
        console_modules,
        sinks: FxHashMap::default(),
        writes: FxHashMap::default(),
        failable,
        unsupported: false,
    };
    walk_program(&mut reads, hir);
    if reads.unsupported {
        return Err(unsupported(
            "standalone Go does not support this console member",
        ));
    }
    Ok(ImportFacts {
        sinks: reads.sinks,
        selective,
        writes: reads.writes,
        failable: reads.failable,
        function_sigs,
    })
}

pub fn emit_loaded_unit(
    unit: &LoadedUnit,
    options: &EmitOptions,
) -> Result<GoOutput, CodegenError> {
    let hir = &unit.artifact.hir;
    radix_codegen_shared::reject_hir_errors(hir)?;
    radix_codegen_shared::reject_unbounded_integer(
        &unit.types,
        radix_codegen_shared::unsupported::Target::HirGo,
    )?;
    let target = radix_target::Target::HirGo;
    if unit.cli_program.is_some() {
        radix_codegen_shared::reject_unlowered_value_types(&unit.types, target)?;
    } else {
        radix_codegen_shared::reject_rational_type(&unit.types, target)?;
        radix_codegen_shared::reject_bits_type(&unit.types, target)?;
        radix_codegen_shared::reject_pages_type(&unit.types, target)?;
        radix_codegen_shared::reject_non_native_int_type(&unit.types, target)?;
        radix_codegen_shared::reject_complex_type(&unit.types, target)?;
        radix_codegen_shared::reject_param_float_type(&unit.types, target)?;
        radix_codegen_shared::reject_param_decimal_type(&unit.types, target)?;
        radix_codegen_shared::reject_ledger_type(&unit.types, target)?;
        radix_codegen_shared::reject_ranged_int_type(&unit.types, target)?;
        radix_codegen_shared::reject_ranged_float_type(&unit.types, target)?;
        radix_codegen_shared::reject_ranged_list_type(&unit.types, target)?;
        radix_codegen_shared::reject_carried_reduce(hir, target)?;
        radix_codegen_shared::reject_reduction_binder_conversion(hir, target)?;
        radix_codegen_shared::reject_unbounded_range_loop(hir, target)?;
    }
    let mut routes = Vec::new();
    radix_codegen_shared::collect_ad_routes(hir, &unit.interner, &mut routes);
    radix_codegen_shared::reject_unsupported_leaf(&routes, target)?;
    let facts = collect_import_facts(unit, options.allow_local_imports)?;
    let mut codegen = GoCodegen::new(hir, &unit.types, &unit.interner);
    if let Some(prefix) = options.private_nominal_prefix.as_deref() {
        codegen.set_private_nominal_prefix(prefix, hir);
    }
    codegen.set_display_tokens(unit.display_tokens.clone());
    codegen.set_failable_facts(&unit.failable_facts);
    codegen.set_ordo_order_rows(&unit.tensor_edge_policies.ordo_order.comparisons);
    codegen.set_library_registry(&unit.artifact.libraries);
    codegen.set_console_sinks(facts.sinks);
    codegen.set_console_writes(facts.writes);
    codegen.set_imported_failable_members(facts.failable);
    codegen.set_imported_function_sigs(facts.function_sigs);
    codegen.set_imported_selective_bindings(facts.selective);
    let mut out = if let Some(cli) = &unit.cli_program {
        GoOutput {
            code: crate::cli_emission::generate_cli_program(&codegen, hir, cli)?,
        }
    } else {
        codegen.generate(hir, &unit.types, &unit.interner)?
    };
    if crate::module_has_lane_launch(hir) {
        out.code = crate::with_host_worker_count(
            out.code,
            radix_codegen_shared::HostWorkerCount::RuntimeDefault,
        );
    }
    Ok(out)
}
