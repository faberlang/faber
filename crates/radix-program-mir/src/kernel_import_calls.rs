//! Check that ordinary helper admission survives actual package link discovery.
//!
//! The resolver's live proof identifies a producer definition, not a synthetic package ID.
//! Join those identities before rewriting HIR (and before MIR/KIR can see the call).

use super::{
    AnalyzedProgram, DefId, Diagnostic, HirItemKind, LibraryInterfaceCache, LibraryResolver,
    PackageMirLinks, library_cached_analysis,
};
use radix_module::driver::AnalyzedModule;
use radix_module::file_interface::DeviceSourceHelper;
use radix_module::hir::visit::{HirVisitor, walk_expr};
use radix_module::hir::{HirExpression, HirExpressionKind, HirFunction, HirModule};
use radix_module::lexer::{Span, Symbol};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Recheck imported device calls before an original binding is rewritten to a linked target.
/// Missing or different source providers for ordinary helpers are a named semantic refusal.
pub(super) fn check_kernel_import_calls(
    package: &AnalyzedProgram,
    links: &PackageMirLinks,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<(), Vec<Diagnostic>> {
    let mut errors = Vec::new();
    let sources: HashMap<_, _> = links
        .sources
        .iter()
        .map(|((path, def), id)| (*id, (path, *def)))
        .collect();
    for unit in package.nodes.values() {
        let mut walk = ImportWalk {
            analysis: &unit.analysis,
            device: false,
            lane: false,
            visited: HashSet::new(),
            locals: unit
                .analysis
                .hir
                .items
                .iter()
                .filter_map(|item| match &item.kind {
                    HirItemKind::Function(function) => Some((item.def_id, function.as_ref())),
                    _ => None,
                })
                .collect(),
            calls: Vec::new(),
        };
        walk.visit_program(&unit.analysis.hir);
        for call in walk.calls {
            let name = unit.analysis.interner.resolve(call.member);
            let target = links
                .calls
                .get(&(unit.path.clone(), call.binding, name.to_owned()));
            let source = target.and_then(|target| sources.get(target));
            let mut producer = None;
            if let Some((path, def)) = source {
                if let Some((_, node)) = package.node_by_path(path) {
                    producer = Some((&node.analysis, *def));
                } else if let Some(library) = links
                    .libraries
                    .iter()
                    .find(|library| library.path == **path)
                    && let Ok(analysis) =
                        library_cached_analysis(&library.import, library_resolver, library_cache)
                {
                    producer = Some((analysis, *def));
                }
            }
            let valid = match call.helper {
                Some(helper) => producer.is_some_and(|(analysis, def)| {
                    helper.matches(analysis.module_identity.as_ref(), def)
                        && function(&analysis.hir, def)
                            .is_some_and(|callee| !callee.is_kernel && callee.body.is_some())
                }),
                // A missing package target for an authored device route is handled by the
                // device-body linker (e.g. a canonical template); never treat its role as a helper.
                None => {
                    call.kernel
                        && producer.is_none_or(|(analysis, def)| {
                            function(&analysis.hir, def).is_none_or(|callee| callee.is_kernel)
                        })
                }
            };
            if !valid {
                errors.push(refused_helper_diagnostic(
                    &unit.path, call.span, name, call.lane,
                ));
            }
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn function(hir: &HirModule, def: DefId) -> Option<&HirFunction> {
    hir.items.iter().find_map(|item| match &item.kind {
        HirItemKind::Function(function) if item.def_id == def => Some(function.as_ref()),
        _ => None,
    })
}

struct ImportedCall<'a> {
    binding: DefId,
    member: Symbol,
    span: Span,
    lane: bool,
    kernel: bool,
    helper: Option<&'a DeviceSourceHelper>,
}

struct ImportWalk<'a> {
    analysis: &'a AnalyzedModule,
    locals: HashMap<DefId, &'a HirFunction>,
    visited: HashSet<(DefId, bool)>,
    device: bool,
    lane: bool,
    calls: Vec<ImportedCall<'a>>,
}

impl<'a> ImportWalk<'a> {
    fn lane_body(
        &mut self,
        guard: Option<&HirExpression>,
        filter: Option<&HirExpression>,
        body: &radix_module::hir::HirBlock,
    ) {
        let enclosing = (self.device, self.lane);
        self.device = true;
        self.lane = true;
        if let Some(guard) = guard {
            self.visit_expr(guard);
        }
        if let Some(filter) = filter {
            self.visit_expr(filter);
        }
        self.visit_block(body);
        (self.device, self.lane) = enclosing;
    }

    fn qualified(&mut self, receiver: &HirExpression, member: Symbol, span: Span) {
        let resolver = &self.analysis.resolver;
        if let HirExpressionKind::Path(binding) = receiver.kind
            && let Some(namespace) = resolver.call_namespace(receiver)
        {
            self.calls.push(ImportedCall {
                binding,
                member,
                span,
                lane: self.lane,
                kernel: is_kernel(resolver, namespace, member),
                helper: resolver.namespace_source_helper(namespace, member),
            });
        }
    }
}

impl HirVisitor for ImportWalk<'_> {
    fn visit_function(&mut self, function: &HirFunction) {
        let enclosing = self.device;
        self.device |= function.is_kernel;
        if let Some(body) = &function.body {
            self.visit_block(body);
        }
        self.device = enclosing;
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::For {
                filum: Some(_),
                iter,
                guard,
                filter,
                body,
                ..
            } => {
                self.visit_expr(iter);
                self.lane_body(
                    guard.as_ref().map(|guard| guard.cond.as_ref()),
                    filter.as_deref(),
                    body,
                );
                return;
            }
            HirExpressionKind::ForLockstep {
                thread: Some(_),
                sources,
                guard,
                filter,
                body,
                ..
            } => {
                for source in sources {
                    self.visit_expr(source);
                }
                self.lane_body(
                    guard.as_ref().map(|guard| guard.cond.as_ref()),
                    filter.as_deref(),
                    body,
                );
                return;
            }
            HirExpressionKind::MethodCall(receiver, member, ..) if self.device => {
                self.qualified(receiver, *member, expr.span)
            }
            HirExpressionKind::Call(callee, ..) if self.device => match &callee.kind {
                HirExpressionKind::Path(binding) => {
                    let resolver = &self.analysis.resolver;
                    if let Some((namespace, member)) = resolver.selective_function_import(*binding)
                    {
                        self.calls.push(ImportedCall {
                            binding: *binding,
                            member,
                            span: expr.span,
                            lane: self.lane,
                            kernel: is_kernel(resolver, namespace, member),
                            helper: resolver.selective_source_helper(*binding),
                        });
                    } else if let Some(function) = self.locals.get(binding).copied()
                        && self.visited.insert((*binding, self.lane))
                        && let Some(body) = &function.body
                    {
                        self.visit_block(body);
                    }
                }
                HirExpressionKind::Field(receiver, member) => {
                    self.qualified(receiver, *member, expr.span)
                }
                _ => {}
            },
            _ => {}
        }
        walk_expr(self, expr);
    }
}

fn is_kernel(
    resolver: &radix_module::semantic::Resolver,
    namespace: Symbol,
    member: Symbol,
) -> bool {
    resolver
        .namespace_file_device_contract_canonical(namespace, member)
        .is_some_and(|contract| {
            contract.role == radix_module::file_interface::InterfaceDeviceRole::Kernel
        })
}

fn refused_helper_diagnostic(path: &Path, span: Span, callee: &str, lane: bool) -> Diagnostic {
    use radix_module::diagnostics::{DiagnosticId, DiagnosticPhase};
    super::diag::mir_error_diag(
        path,
        radix_mir_lower::lower::MirError {
            message: format!("imported helper `{callee}` has no supported linked body"),
            issue: String::new(),
            span,
            definition_span: None,
        },
    )
    .with_phase(DiagnosticPhase::Analysis)
    .with_bridged_id(if lane {
        DiagnosticId::LaneIndependenceUnproven
    } else {
        DiagnosticId::KernelHostCall
    })
    .with_arg("callee", callee)
    .with_arg("reason", "imported_helper_not_inlinable")
}
