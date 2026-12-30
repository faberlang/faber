use crate::{SwiftCodegen, SwiftOutput};
use radix_codegen_shared::{Codegen, CodegenError};
use radix_hir_fhir::loaded::LoadedUnit;

#[derive(Default, Clone, Copy)]
pub struct EmitOptions {
    /// Emit public library declarations without an executable entry point.
    pub library: bool,
}

pub fn emit_loaded_unit(
    unit: &LoadedUnit,
    options: &EmitOptions,
) -> Result<SwiftOutput, CodegenError> {
    emit_configured(
        unit,
        None,
        &std::collections::HashMap::new(),
        None,
        options.library,
        (Vec::new(), Vec::new()),
        &[],
    )
}

pub(crate) fn is_inline_runtime_provider(path: &str) -> bool {
    matches!(
        path,
        "norma:console"
            | "norma/console"
            | "faber:console"
            | "norma:time"
            | "norma/time"
            | "faber:time"
    )
}

pub(crate) struct EmitInput<'a> {
    pub(crate) hir: &'a radix_hir::HirModule,
    pub(crate) resolver: &'a radix_hir_fhir::artifact::ResolverSnapshot,
    pub(crate) types: &'a radix_types::TypeTable,
    pub(crate) interner: &'a radix_lexer::Interner,
    pub(crate) tensor_edge_policies: &'a radix_hir::TensorEdgePolicyTable,
    pub(crate) shape_obligations: &'a radix_hir::shape_obligations::ShapeObligationTable,
    pub(crate) discard_binding_exprs: &'a [radix_hir::HirId],
    pub(crate) failable_facts: Option<&'a radix_hir::FailableFacts>,
    pub(crate) cli_program: Option<&'a radix_codegen_shared::cli_ir::CliProgram>,
    pub(crate) display_tokens: &'a radix_runtime_contract::display_tokens::DisplayTokens,
}

impl<'a> EmitInput<'a> {
    fn from_unit(unit: &'a LoadedUnit) -> Self {
        Self {
            hir: &unit.artifact.hir,
            resolver: &unit.artifact.resolver,
            types: &unit.types,
            interner: &unit.interner,
            tensor_edge_policies: &unit.tensor_edge_policies,
            shape_obligations: &unit.shape_obligations,
            discard_binding_exprs: &unit.artifact.discard_binding_exprs,
            failable_facts: Some(&unit.failable_facts),
            cli_program: unit.cli_program.as_ref(),
            display_tokens: &unit.display_tokens,
        }
    }

    fn from_provider(
        provider: &'a radix_hir_fhir::loaded::LoadedProvider,
        display_tokens: &'a radix_runtime_contract::display_tokens::DisplayTokens,
    ) -> Self {
        Self {
            hir: &provider.artifact.hir,
            resolver: &provider.artifact.resolver,
            types: &provider.types,
            interner: &provider.interner,
            tensor_edge_policies: &provider.tensor_edge_policies,
            shape_obligations: &provider.shape_obligations,
            discard_binding_exprs: &[],
            failable_facts: None,
            cli_program: None,
            display_tokens,
        }
    }
}

pub(crate) fn emit_provider_configured(
    provider: &radix_hir_fhir::loaded::LoadedProvider,
    display_tokens: &radix_runtime_contract::display_tokens::DisplayTokens,
    namespace: &str,
    aliases: &std::collections::HashMap<String, String>,
    seed: Option<(&crate::SwiftNeeds, crate::RuntimeHelpers)>,
    library_mode: bool,
    failable_namespace_methods: &[(String, String)],
) -> Result<SwiftOutput, CodegenError> {
    let input = EmitInput::from_provider(provider, display_tokens);
    emit_input_configured(
        &input,
        Some(namespace),
        aliases,
        seed,
        library_mode,
        (Vec::new(), Vec::new()),
        failable_namespace_methods,
    )
}

pub fn emit_configured(
    unit: &LoadedUnit,
    namespace: Option<&str>,
    aliases: &std::collections::HashMap<String, String>,
    seed: Option<(&crate::SwiftNeeds, crate::RuntimeHelpers)>,
    library_mode: bool,
    imported_routes: (
        Vec<crate::sermo::ServedRouteInfo>,
        Vec<crate::sermo::ExternalRouteInfo>,
    ),
    failable_namespace_methods: &[(String, String)],
) -> Result<SwiftOutput, CodegenError> {
    let input = EmitInput::from_unit(unit);
    emit_input_configured(
        &input,
        namespace,
        aliases,
        seed,
        library_mode,
        imported_routes,
        failable_namespace_methods,
    )
}

fn emit_input_configured(
    input: &EmitInput<'_>,
    namespace: Option<&str>,
    aliases: &std::collections::HashMap<String, String>,
    seed: Option<(&crate::SwiftNeeds, crate::RuntimeHelpers)>,
    library_mode: bool,
    imported_routes: (
        Vec<crate::sermo::ServedRouteInfo>,
        Vec<crate::sermo::ExternalRouteInfo>,
    ),
    failable_namespace_methods: &[(String, String)],
) -> Result<SwiftOutput, CodegenError> {
    let hir = input.hir;
    for item in &hir.items {
        if let radix_hir::HirItemKind::Import(import) = &item.kind {
            let path = input.interner.resolve(import.path);
            let carried_in_package = if import.selective {
                aliases.contains_key(path)
            } else {
                !import.items.is_empty()
                    && import.items.iter().all(|entry| {
                        let binding = entry.alias.unwrap_or(entry.name);
                        aliases.contains_key(input.interner.resolve(binding))
                    })
            };
            if import.target.is_none()
                && !carried_in_package
                && !is_inline_runtime_provider(path)
                && path.contains(':')
            {
                return Err(CodegenError::not_yet(
                    format!("Swift carried provider `{path}` is not yet supported"),
                    vec![radix_diagnostics::DiagnosticArg::new(
                        "issue",
                        "swift_carried_provider_unsupported",
                    )],
                ));
            }
        }
    }
    radix_codegen_shared::reject_hir_errors(hir)?;
    radix_codegen_shared::reject_rational_route(input.types, "swift", false)?;
    radix_codegen_shared::reject_reduction_binder_conversion(hir, radix_target::Target::HirSwift)?;
    let mut generator = SwiftCodegen::new(hir, input.types, input.interner);
    generator.set_discard_bindings(input.discard_binding_exprs.iter().copied());
    generator.set_display_tokens(input.display_tokens.clone());
    generator.set_ordo_order_rows(&input.tensor_edge_policies.ordo_order.comparisons);
    generator.set_word_routes(&input.tensor_edge_policies.word_routes);
    if let Some(failable_facts) = input.failable_facts {
        generator.set_failable_facts(failable_facts);
    }
    generator.strip_recovered_route_only_failables(hir);
    generator.set_shape_obligations(map_shapes(input.shape_obligations));
    generator.set_imported_routes(imported_routes.0, imported_routes.1);
    generator.set_failable_namespace_methods(failable_namespace_methods.iter().cloned());
    install_console(&mut generator, input);
    install_clock(&mut generator, input);
    if let Some((needs, helpers)) = seed {
        generator.set_runtime_helper_seed(needs, helpers);
    }
    if let Some(namespace) = namespace {
        generator.set_output_mode(crate::OutputMode::PackageMember, Some(namespace));
        if library_mode {
            generator.set_library_exports(true);
        }
    } else {
        if library_mode {
            generator.set_output_mode(crate::OutputMode::Library, None);
        }
        if !aliases.is_empty() {
            generator.set_package_imports_elided(true);
        }
    }
    install_aliases(&mut generator, input, aliases);
    let mut output = if let Some(cli) = input.cli_program {
        generator.generate_cli(hir, input.types, input.interner, cli)?
    } else {
        generator.generate(hir, input.types, input.interner)?
    };
    if namespace.is_none() && output.needs.helpers.lane_launch {
        output.code = crate::with_host_worker_count(
            output.code,
            radix_codegen_shared::HostWorkerCount::RuntimeDefault,
        );
    }
    Ok(output)
}

fn map_shapes(
    source: &radix_hir::shape_obligations::ShapeObligationTable,
) -> crate::shape_boundary::SwiftShapeObligations {
    use crate::shape_boundary::{
        RuntimeSizeBinding, ShapeRelation, ShapeRelationBoundary, SwiftShapeObligations,
    };
    use radix_hir::shape_obligations::ShapeRelationBoundary as B;
    fn relation(r: &radix_hir::shape_obligations::ShapeRelation) -> ShapeRelation {
        ShapeRelation {
            left: r.left,
            right: r.right,
            span: r.span,
            boundary: match r.boundary {
                B::Call => ShapeRelationBoundary::Call,
                B::FunctionEntry => ShapeRelationBoundary::FunctionEntry,
                B::FunctionReturn | B::Store => ShapeRelationBoundary::FunctionReturn,
            },
        }
    }
    fn binding(r: &radix_hir::shape_obligations::RuntimeSizeBinding) -> RuntimeSizeBinding {
        RuntimeSizeBinding {
            parameter: r.parameter,
            witness: r.witness,
            span: r.span,
        }
    }
    SwiftShapeObligations {
        calls: source
            .calls
            .iter()
            .map(|(k, v)| (*k, v.iter().map(relation).collect()))
            .collect(),
        call_size_bindings: source
            .call_size_bindings
            .iter()
            .map(|(k, v)| (*k, v.iter().map(binding).collect()))
            .collect(),
        functions: source
            .functions
            .iter()
            .map(|(k, v)| (*k, v.iter().map(relation).collect()))
            .collect(),
        function_size_bindings: source
            .function_size_bindings
            .iter()
            .map(|(k, v)| (*k, v.iter().map(binding).collect()))
            .collect(),
    }
}

fn install_console(generator: &mut SwiftCodegen<'_>, input: &EmitInput<'_>) {
    use crate::{ConsoleOperation, SelectiveBinding};
    use handroll::{FxHashMap, FxHashSet};
    use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
    use radix_hir::{HirExpression, HirExpressionKind, HirItemKind};
    fn op(s: &str) -> Option<ConsoleOperation> {
        match s {
            "read_line" => Some(ConsoleOperation::ReadLine),
            "print" | "write_line" => Some(ConsoleOperation::Print),
            "out" => Some(ConsoleOperation::Out),
            "err" => Some(ConsoleOperation::Err),
            _ => None,
        }
    }
    let resolver = input.resolver;
    let mut modules = FxHashSet::default();
    let mut selective = Vec::new();
    for (def, ns) in &resolver.module_bindings {
        let name = input.interner.resolve(*ns);
        if name == "norma:console#deprecated-io"
            && resolver
                .file_interfaces
                .iter()
                .find(|(s, _)| s == ns)
                .and_then(|(_, i)| i.identity.as_ref())
                .is_some_and(|id| {
                    id.module_path == ["console"]
                        && (id.provider == "norma" || id.package.as_deref() == Some("norma"))
                })
        {
            modules.insert(*def);
        }
    }
    for item in &input.hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let path = input.interner.resolve(import.path);
        if !matches!(path, "norma:console" | "norma/console" | "faber:console")
            || import.target.is_some()
        {
            continue;
        }
        if import.selective {
            if let Some((_, iface)) = resolver
                .file_interfaces
                .iter()
                .find(|(s, _)| *s == import.path)
            {
                if !iface.identity.as_ref().is_some_and(|id| {
                    id.module_path == ["console"]
                        && (matches!(id.provider.as_str(), "norma" | "faber")
                            || matches!(id.package.as_deref(), Some("norma" | "faber")))
                }) {
                    continue;
                }
                for entry in &import.items {
                    let canonical = iface
                        .canonical_exports
                        .iter()
                        .find_map(|(c, v)| (*v == entry.name).then_some(*c))
                        .unwrap_or(entry.name);
                    if let Some(operation) = op(input.interner.resolve(canonical)) {
                        selective.push((entry.def_id, SelectiveBinding::Console(operation)));
                    }
                }
            }
        } else {
            for entry in &import.items {
                let Some((_, ns)) = resolver
                    .module_bindings
                    .iter()
                    .find(|(id, _)| *id == entry.def_id)
                else {
                    continue;
                };
                if resolver
                    .file_interfaces
                    .iter()
                    .find(|(s, _)| s == ns)
                    .and_then(|(_, i)| i.identity.as_ref())
                    .is_some_and(|id| {
                        id.module_path == ["console"]
                            && (matches!(id.provider.as_str(), "norma" | "faber")
                                || matches!(id.package.as_deref(), Some("norma" | "faber")))
                    })
                {
                    modules.insert(entry.def_id);
                }
            }
        }
    }
    struct Reads<'a> {
        input: &'a EmitInput<'a>,
        modules: &'a FxHashSet<radix_hir::DefId>,
        found: FxHashMap<(radix_hir::DefId, radix_lexer::Symbol), ConsoleOperation>,
    }
    impl HirVisitor for Reads<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Field(receiver, member)
            | HirExpressionKind::MethodCall(receiver, member, ..) = &expr.kind
                && let HirExpressionKind::Path(module) = receiver.kind
                && self.modules.contains(&module)
                && let Some((_, ns)) = self
                    .input
                    .resolver
                    .module_bindings
                    .iter()
                    .find(|(d, _)| *d == module)
                && let Some((_, iface)) = self
                    .input
                    .resolver
                    .file_interfaces
                    .iter()
                    .find(|(s, _)| s == ns)
            {
                let canonical = iface
                    .canonical_exports
                    .iter()
                    .find_map(|(c, v)| (*v == *member).then_some(*c))
                    .unwrap_or(*member);
                if let Some(operation) = op(self.input.interner.resolve(canonical)) {
                    self.found.insert((module, *member), operation);
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut reads = Reads {
        input,
        modules: &modules,
        found: FxHashMap::default(),
    };
    walk_program(&mut reads, input.hir);
    generator.set_console_bindings(modules.iter().copied(), reads.found);
    generator.extend_selective_bindings(selective);
}

fn install_aliases(
    generator: &mut SwiftCodegen<'_>,
    input: &EmitInput<'_>,
    aliases: &std::collections::HashMap<String, String>,
) {
    use radix_hir::HirItemKind;
    use radix_hir_fhir::artifact::FileExportSnapshot;
    let mut routes = std::collections::HashMap::new();
    let mut selective = Vec::new();
    for item in &input.hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.target.is_some() {
            continue;
        }
        if import.selective {
            let Some(namespace) = aliases.get(input.interner.resolve(import.path)) else {
                continue;
            };
            let Some((_, iface)) = input
                .resolver
                .file_interfaces
                .iter()
                .find(|(s, _)| *s == import.path)
            else {
                continue;
            };
            for entry in &import.items {
                let canonical = iface
                    .canonical_exports
                    .iter()
                    .find_map(|(c, v)| (*v == entry.name).then_some(*c))
                    .unwrap_or(entry.name);
                let is_type = iface.exports.iter().any(|(name, export)| {
                    *name == entry.name
                        && !matches!(export, FileExportSnapshot::Function(_))
                        && !iface.const_members.contains(name)
                });
                let binding = if is_type {
                    crate::SelectiveBinding::TypeMember
                } else {
                    crate::SelectiveBinding::NamespaceMember {
                        namespace: namespace.clone(),
                        member: input.interner.resolve(canonical).to_owned(),
                    }
                };
                selective.push((entry.def_id, binding));
            }
        } else {
            for entry in &import.items {
                let binding = entry.alias.unwrap_or(entry.name);
                if let Some(namespace) = aliases.get(input.interner.resolve(binding)) {
                    routes.insert(entry.def_id, namespace.clone());
                }
            }
        }
    }
    generator.set_alias_namespaces(&routes);
    generator.extend_selective_bindings(selective);
    for (ns, iface) in &input.resolver.file_interfaces {
        let namespace = aliases.get(input.interner.resolve(*ns));
        for (name, export) in &iface.exports {
            let canonical = iface
                .canonical_exports
                .iter()
                .find_map(|(c, v)| (*v == *name).then_some(*c))
                .unwrap_or(*name);
            let def = match export {
                FileExportSnapshot::Type { def_id, .. } => *def_id,
                FileExportSnapshot::Struct { def_id, .. }
                | FileExportSnapshot::Enum { def_id, .. } => Some(*def_id),
                _ => None,
            };
            if let Some(def) = def {
                generator.register_external_def(def, canonical);
                if let Some(namespace) = namespace {
                    generator.register_external_namespace(def, namespace);
                }
                if let FileExportSnapshot::Enum {
                    variants,
                    shared_fields,
                    ..
                } = export
                {
                    for variant in variants {
                        generator.register_external_def(variant.def_id, variant.name);
                        generator.register_external_variant(
                            variant.def_id,
                            def,
                            shared_fields
                                .iter()
                                .chain(variant.fields.iter())
                                .map(|f| f.name)
                                .collect(),
                        );
                    }
                }
            }
        }
    }
}

fn install_clock(generator: &mut SwiftCodegen<'_>, input: &EmitInput<'_>) {
    use crate::{ClockSleep, SelectiveBinding};
    use handroll::{FxHashMap, FxHashSet};
    use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
    use radix_hir::{DefId, HirExpression, HirExpressionKind, HirItemKind};
    use radix_hir_fhir::artifact::{FileExportSnapshot, FileInterfaceSnapshot};
    use radix_lexer::Symbol;
    use radix_types::{Primitive, Type};

    fn operation(
        input: &EmitInput<'_>,
        iface: &FileInterfaceSnapshot,
        member: Symbol,
    ) -> Option<ClockSleep> {
        let canonical = iface
            .canonical_exports
            .iter()
            .find_map(|(c, v)| (*v == member).then_some(*c))
            .unwrap_or(member);
        let name = input.interner.resolve(canonical);
        let sleep = match name {
            "sleep" => ClockSleep::Sync,
            "sleep_async" => ClockSleep::Async,
            _ => return None,
        };
        let (_, FileExportSnapshot::Function(sig)) =
            iface.exports.iter().find(|(key, _)| *key == member)?
        else {
            return None;
        };
        let returns_void = match input.types.get(sig.ret) {
            Type::Primitive(Primitive::Void) => !sig.is_async,
            Type::Promise(inner) => {
                sig.is_async && matches!(input.types.get(*inner), Type::Primitive(Primitive::Void))
            }
            _ => false,
        };
        (sig.type_params.is_empty() && !sig.is_generator && sig.err.is_none() && sig.is_async == (name == "sleep_async") && returns_void && matches!(sig.params.as_slice(), [p] if matches!(input.types.get(p.ty), Type::Primitive(Primitive::Int)))).then_some(sleep)
    }
    fn identity(iface: &FileInterfaceSnapshot) -> bool {
        iface.identity.as_ref().is_some_and(|id| {
            id.module_path == ["time"]
                && (matches!(id.provider.as_str(), "norma" | "faber")
                    || matches!(id.package.as_deref(), Some("norma" | "faber")))
        })
    }
    let mut modules = FxHashMap::default();
    let mut selective = Vec::new();
    for item in &input.hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.target.is_some()
            || !matches!(
                input.interner.resolve(import.path),
                "norma:time" | "norma/time" | "faber:time"
            )
        {
            continue;
        }
        if import.selective {
            let Some((_, iface)) = input
                .resolver
                .file_interfaces
                .iter()
                .find(|(s, _)| *s == import.path)
            else {
                continue;
            };
            if !identity(iface) {
                continue;
            }
            for entry in &import.items {
                if let Some(op) = operation(input, iface, entry.name) {
                    selective.push((entry.def_id, SelectiveBinding::Clock(op)));
                }
            }
        } else {
            for entry in &import.items {
                let Some((_, ns)) = input
                    .resolver
                    .module_bindings
                    .iter()
                    .find(|(d, _)| *d == entry.def_id)
                else {
                    continue;
                };
                let Some((_, iface)) = input.resolver.file_interfaces.iter().find(|(s, _)| s == ns)
                else {
                    continue;
                };
                if identity(iface) {
                    modules.insert(entry.def_id, iface);
                }
            }
        }
    }
    struct Reads<'a> {
        input: &'a EmitInput<'a>,
        modules: &'a FxHashMap<DefId, &'a FileInterfaceSnapshot>,
        sleeps: FxHashMap<(DefId, Symbol), ClockSleep>,
        other: FxHashSet<DefId>,
    }
    impl HirVisitor for Reads<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Field(receiver, member)
            | HirExpressionKind::MethodCall(receiver, member, ..) = &expr.kind
                && let HirExpressionKind::Path(module) = receiver.kind
                && let Some(iface) = self.modules.get(&module)
            {
                if let Some(op) = operation(self.input, iface, *member) {
                    self.sleeps.insert((module, *member), op);
                } else {
                    self.other.insert(module);
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut reads = Reads {
        input,
        modules: &modules,
        sleeps: FxHashMap::default(),
        other: FxHashSet::default(),
    };
    walk_program(&mut reads, input.hir);
    let elided: Vec<_> = reads
        .sleeps
        .keys()
        .map(|(m, _)| *m)
        .filter(|m| !reads.other.contains(m))
        .collect();
    generator.set_clock_sleeps(elided, reads.sleeps);
    generator.extend_selective_bindings(selective);
}
