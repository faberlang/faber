//! Entry-point (`incipit`) emission and function-index collection helpers.
//!
//! Extracted from `module.rs` to keep individual source files compact.

#![allow(clippy::too_many_lines, clippy::unused_self)]

use super::{GeneratorMethod, RustCodegen};
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirModule,
    HirReceiver,
};
use radix_lexer::{Interner, Symbol};
use radix_types::TypeTable;
use std::borrow::Cow;

/// Module-level consts whose initializer is not const-callable in Rust
/// (calls, method calls, or conversions that lower to runtime helpers —
/// E0015); they emit as `LazyLock` statics. Literal-only initializers
/// (scalars and literal lists) stay `const`.
pub(super) fn collect_lazy_const_defs(hir: &HirModule) -> FxHashSet<DefId> {
    fn expr_is_const_literal(expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Literal(_) => true,
            HirExpressionKind::Array(elements) => elements.iter().all(|element| {
                matches!(element, radix_hir::HirArrayElement::Expr(elem) if expr_is_const_literal(elem))
            }),
            HirExpressionKind::Unary(_, operand) => expr_is_const_literal(operand),
            // Literal arithmetic and string concat fold in Rust const items.
            HirExpressionKind::Binary(_, lhs, rhs) => {
                expr_is_const_literal(lhs) && expr_is_const_literal(rhs)
            }
            _ => false,
        }
    }
    let mut lazy = FxHashSet::default();
    for item in &hir.items {
        if let radix_hir::HirItemKind::Constant(c) = &item.kind
            && !expr_is_const_literal(&c.value)
        {
            lazy.insert(item.def_id);
        }
    }
    lazy
}

/// Visit every free function and struct method in codegen order.
pub(crate) fn for_each_hir_function<'a, F>(hir: &'a HirModule, mut visit: F)
where
    F: FnMut(DefId, &'a HirFunction),
{
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => visit(item.def_id, func),
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    visit(method.def_id, &method.func);
                }
            }
            _ => {}
        }
    }
}

/// Index size generic parameters of free functions and methods once per module.
pub(super) fn collect_size_param_defs(hir: &HirModule) -> FxHashSet<DefId> {
    let mut defs = FxHashSet::default();
    for_each_hir_function(hir, |_, function| {
        defs.extend(
            function
                .type_params
                .iter()
                .filter(|param| param.kind == radix_syntax::GenericParamKind::Size)
                .map(|param| param.def_id),
        );
    });
    defs
}

/// Exported provider function names whose emitted Rust signature is
/// `Result`-shaped even though the Faber declaration carries no `⇥` channel
/// (direct `ad` verb use — `radix_hir::failable::derive_failable_defs`
/// includes it).
///
/// The provider module is emitted in-crate by the caller; importers must
/// unwrap these call sites (fac match / `?` / default-abort `.expect`), so
/// the caller widens its namespace effects with this set.
#[must_use]
pub fn provider_failable_export_names(
    hir: &HirModule,
    interner: &Interner,
) -> std::collections::BTreeSet<String> {
    let codegen = RustCodegen::new(hir, interner);
    let mut names = std::collections::BTreeSet::new();
    for_each_hir_function(hir, |def_id, func| {
        if codegen.is_failable_def(def_id) {
            names.insert(interner.resolve(func.name).to_owned());
        }
    });
    names
}

/// Conservatively excludes duplicate Rust identifiers across the whole function rather than
/// tracking declaration order and lexical scopes. This protects a root redirect from resolving
/// to a later same-scope binding; sibling-block duplicates are excluded as a safe over-approximation.
pub(super) fn collect_shadowed_binding_defs(
    codegen: &RustCodegen<'_>,
    hir: &HirModule,
) -> FxHashSet<DefId> {
    struct Names<'a, 'c> {
        codegen: &'a RustCodegen<'c>,
        defs_by_ident: FxHashMap<String, FxHashSet<DefId>>,
    }

    impl radix_hir::visit::HirVisitor for Names<'_, '_> {
        fn visit_def(&mut self, def_id: DefId, name: radix_lexer::Symbol) {
            let ident = self.codegen.rust_binding_ident(def_id, name).into_owned();
            self.defs_by_ident.entry(ident).or_default().insert(def_id);
        }
    }

    fn duplicates(
        codegen: &RustCodegen<'_>,
        visit: impl FnOnce(&mut Names<'_, '_>),
    ) -> FxHashSet<DefId> {
        let mut names = Names {
            codegen,
            defs_by_ident: FxHashMap::default(),
        };
        visit(&mut names);
        names
            .defs_by_ident
            .into_values()
            .filter(|defs| defs.len() > 1)
            .flatten()
            .collect()
    }

    let mut shadowed = FxHashSet::default();
    for item in &hir.items {
        match &item.kind {
            radix_hir::HirItemKind::Function(function) => {
                shadowed.extend(duplicates(codegen, |visitor| {
                    radix_hir::visit::HirVisitor::visit_function(visitor, function);
                }));
            }
            radix_hir::HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    shadowed.extend(duplicates(codegen, |visitor| {
                        radix_hir::visit::HirVisitor::visit_function(visitor, &method.func);
                    }));
                }
            }
            _ => {}
        }
    }
    if let Some(entry) = &hir.entry {
        shadowed.extend(duplicates(codegen, |visitor| {
            radix_hir::visit::HirVisitor::visit_block(visitor, entry);
        }));
    }
    shadowed
}

pub(super) fn root_place_def_id(expr: &HirExpression) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        HirExpressionKind::Field(base, _)
        | HirExpressionKind::Index(base, _)
        | HirExpressionKind::Deref(base) => root_place_def_id(base),
        _ => None,
    }
}

pub(super) fn collect_local_function_defs(hir: &HirModule) -> FxHashSet<DefId> {
    let mut defs = FxHashSet::default();
    for_each_hir_function(hir, |def_id, _| {
        defs.insert(def_id);
    });
    defs
}

pub(super) fn collect_async_defs(hir: &HirModule) -> FxHashSet<DefId> {
    let mut async_defs = FxHashSet::default();
    for_each_hir_function(hir, |def_id, function| {
        if function.is_async {
            async_defs.insert(def_id);
        }
    });
    async_defs
}

pub(super) fn collect_sync_generator_defs(hir: &HirModule) -> FxHashSet<DefId> {
    hir.items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(func) if func.is_generator && !func.is_async => Some(item.def_id),
            _ => None,
        })
        .collect()
}

impl RustCodegen<'_> {
    /// Index the sync generator methods with a borrowed receiver that may
    /// split into a lazy item plus an eager wrapper. Owned-receiver methods
    /// are excluded: their lazy item would need an untested
    /// `where Self: 'lt` bound, and no source lowering produces them.
    pub(super) fn collect_generator_methods(
        &self,
        hir: &HirModule,
    ) -> FxHashMap<DefId, GeneratorMethod> {
        let mut map = FxHashMap::default();
        for item in &hir.items {
            let HirItemKind::Struct(strukt) = &item.kind else {
                continue;
            };
            for method in &strukt.methods {
                if method.func.is_generator
                    && !method.func.is_async
                    && method.receiver != HirReceiver::Owned
                {
                    map.insert(
                        method.def_id,
                        GeneratorMethod {
                            owner: item.def_id,
                            name: self.resolve_symbol(method.func.name).to_owned(),
                        },
                    );
                }
            }
        }
        map
    }

    /// Whether this genus method emits a lazy `name__faber_lazy` inherent item
    /// beside its eager wrapper. Requires the borrowed sync generator entry
    /// (`generator_methods`), a non-failable definition, and a name outside
    /// every contract surface the genus implements — a trait impl cannot name
    /// a lazy item, so the inherent copy must not disagree with it.
    pub(crate) fn is_lazy_generator_method(&self, def_id: DefId) -> bool {
        let Some(method) = self.generator_methods.get(&def_id) else {
            return false;
        };
        if self.is_failable_def(def_id) {
            return false;
        }
        let Some(surface) = crate::heritage::contract_surface_names(self, method.owner) else {
            return false;
        };
        !surface.contains(&method.name)
    }
}

pub(super) fn collect_async_stream_defs(hir: &HirModule) -> FxHashSet<DefId> {
    let mut async_stream_defs = FxHashSet::default();
    for_each_hir_function(hir, |def_id, function| {
        if function.is_async && function.is_generator {
            async_stream_defs.insert(def_id);
        }
    });
    async_stream_defs
}

fn entry_local_rust_binding<'a>(
    codegen: &'a RustCodegen<'_>,
    entry: &HirBlock,
    name: &str,
    require_uninitialized: bool,
) -> Option<Cow<'a, str>> {
    entry.statements.iter().find_map(|stmt| match &stmt.kind {
        radix_hir::HirStatementKind::Local(local)
            if (!require_uninitialized || local.init.is_none())
                && codegen.resolve_symbol(local.name) == name =>
        {
            Some(codegen.rust_binding_ident(local.def_id, local.name))
        }
        _ => None,
    })
}

fn is_cli_args_local(
    stmt: &radix_hir::HirStatement,
    entry_args: &str,
    codegen: &RustCodegen<'_>,
) -> bool {
    let radix_hir::HirStatementKind::Local(local) = &stmt.kind else {
        return false;
    };
    local.init.is_none() && codegen.resolve_symbol(local.name) == entry_args
}

fn generate_entry_body(
    codegen: &RustCodegen<'_>,
    entry: &HirBlock,
    types: &TypeTable,
    cli_program: Option<&radix_codegen_shared::cli_ir::CliProgram>,
    entry_args_name: Option<&str>,
    writer: &mut CodeWriter,
    entry_is_async: bool,
    entry_result: &mut Result<(), CodegenError>,
) {
    let previous_temps = codegen.begin_temp_scope(codegen.block_temp_scope(entry));
    generate_entry_statements(
        codegen,
        entry,
        types,
        cli_program,
        entry_args_name,
        writer,
        entry_is_async,
        entry_result,
    );
    codegen.end_temp_scope(previous_temps);
}

fn generate_entry_statements(
    codegen: &RustCodegen<'_>,
    entry: &HirBlock,
    types: &TypeTable,
    cli_program: Option<&radix_codegen_shared::cli_ir::CliProgram>,
    entry_args_name: Option<&str>,
    writer: &mut CodeWriter,
    entry_is_async: bool,
    entry_result: &mut Result<(), CodegenError>,
) {
    if let Some(cli_program) = cli_program
        && cli_program.mode == radix_codegen_shared::cli_ir::CliMode::Subcommand
    {
        crate::cli::generate_command_dispatch(cli_program, writer);
        return;
    }
    let emitted_args_name = cli_program
        .map(|cli| cli.entry_args.as_str())
        .or(entry_args_name);
    let cli_entry_binding =
        cli_program.and_then(|cli| entry_local_rust_binding(codegen, entry, &cli.entry_args, true));
    if let Some(cli_program) = cli_program {
        let binding = cli_entry_binding.unwrap_or_else(|| cli_program.entry_args.as_str().into());
        writer.write("let ");
        writer.write(&binding);
        writer.writeln(" = parse_cli_args_or_exit();");
    } else if let Some(entry_args_name) = entry_args_name {
        // The body reads the binding through its prefixed spelling, so the
        // declaration comes from the runtime-provided local, not the bare name.
        let binding = entry_local_rust_binding(codegen, entry, entry_args_name, true)
            .unwrap_or_else(|| entry_args_name.to_owned().into());
        writer.write("let ");
        writer.write(&binding);
        writer.writeln(": Vec<String> = std::env::args().skip(1).collect();");
    }
    // SCR-09P-04 wiring (deviation note in the unit receipt): the entry body
    // is a whole-body view, so binding sites get local hygiene facts here.
    let hygiene =
        crate::stmt::LocalUseFacts::collect(&entry.statements, entry.expr.as_deref(), types);
    for stmt in &entry.statements {
        if entry_result.is_err() {
            return;
        }
        if emitted_args_name.is_some_and(|name| is_cli_args_local(stmt, name, codegen)) {
            continue;
        }
        *entry_result = crate::stmt::generate_stmt_with_hygiene(
            codegen,
            stmt,
            types,
            writer,
            false,
            true,
            false,
            entry_is_async,
            &hygiene,
        );
    }
    if let Some(expr) = &entry.expr {
        if entry_result.is_err() {
            return;
        }
        let ends_process = cli_program.is_none_or(|cli| cli.exit.is_none())
            && radix_codegen_shared::entry_exit::entry_exit_expr(entry, types).is_some();
        if ends_process {
            let status = codegen.temp_name('e', expr.id.0);
            writer.write("let ");
            writer.write(&status);
            writer.write(" = ");
        }
        *entry_result = crate::expr::generate_expr_with_async_materialization(
            codegen,
            expr,
            types,
            writer,
            false,
            true,
            false,
            entry_is_async,
        );
        if ends_process {
            let status = codegen.temp_name('e', expr.id.0);
            writer.writeln(";");
            writer.writeln(&format!("if ! (0..=255).contains(&{status}) {{"));
            writer.indented(|writer| {
                writer.writeln("faber::trap::fail(\"main exit code outside 0..255\");");
            });
            writer.writeln("}");
            writer.write(crate::expr::trap_form::STDOUT_FLUSH_SLOT);
            writer.newline();
            writer.writeln(&format!("std::process::exit({status} as i32);"));
        } else {
            writer.writeln(";");
        }
    }
    if let Some(cli_program) = cli_program
        && let Some(exit) = &cli_program.exit
    {
        let exit = match exit {
            radix_codegen_shared::cli_ir::CliExit::Binding(binding) => {
                entry_local_rust_binding(codegen, entry, binding, false).map_or_else(
                    || exit.clone(),
                    |binding| radix_codegen_shared::cli_ir::CliExit::Binding(binding.into_owned()),
                )
            }
            radix_codegen_shared::cli_ir::CliExit::Field { object, field } => {
                entry_local_rust_binding(codegen, entry, object, false).map_or_else(
                    || exit.clone(),
                    |object| radix_codegen_shared::cli_ir::CliExit::Field {
                        object: object.into_owned(),
                        field: field.clone(),
                    },
                )
            }
            _ => exit.clone(),
        };
        crate::cli::generate_cli_exit(&exit, writer);
    }
}

pub(super) fn write_entry_body(
    codegen: &RustCodegen<'_>,
    entry: &HirBlock,
    types: &TypeTable,
    cli_program: Option<&radix_codegen_shared::cli_ir::CliProgram>,
    entry_args_name: Option<&str>,
    entry_is_async: bool,
    entry_needs_block_on: bool,
    writer: &mut CodeWriter,
    entry_result: &mut Result<(), CodegenError>,
) {
    if entry_needs_block_on {
        writer.writeln(&format!("{}(async {{", codegen.block_on_spelling()));
        writer.indented(|writer| {
            generate_entry_body(
                codegen,
                entry,
                types,
                cli_program,
                entry_args_name,
                writer,
                entry_is_async,
                entry_result,
            );
        });
    } else {
        generate_entry_body(
            codegen,
            entry,
            types,
            cli_program,
            entry_args_name,
            writer,
            entry_is_async,
            entry_result,
        );
    }
    if entry_needs_block_on {
        writer.writeln("});");
    }
}

/// Every name a function, block or item uses: declared bindings (locals,
/// parameters, patterns, `cape` bindings) and referenced paths (parameters and
/// module-level names). A [`TempScope`] built from it never hands out one of
/// them as a compiler temporary.
pub(super) struct UserNames<'c, 'a> {
    codegen: &'c RustCodegen<'a>,
    pub(super) names: Vec<String>,
}

impl<'c, 'a> UserNames<'c, 'a> {
    pub(super) fn new(codegen: &'c RustCodegen<'a>) -> Self {
        Self {
            codegen,
            names: Vec::new(),
        }
    }
}

impl HirVisitor for UserNames<'_, '_> {
    fn visit_def(&mut self, def_id: DefId, name: Symbol) {
        self.names.push(
            self.codegen
                .known_def_name(def_id)
                .unwrap_or_else(|| self.codegen.rust_ident(name).into_owned()),
        );
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Path(def_id) = &expr.kind
            && let Some(name) = self.codegen.known_def_name(*def_id)
        {
            self.names.push(name);
        }
        walk_expr(self, expr);
    }
}

pub(super) fn trim_trailing_blank_lines(mut code: String) -> String {
    while code.ends_with("\n\n") {
        code.pop();
    }
    if !code.is_empty() && !code.ends_with('\n') {
        code.push('\n');
    }
    code
}

pub(super) fn rust_snake_case_ident(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut previous_was_separator = true;
    let mut previous_was_lower_or_digit = false;

    for ch in source.chars() {
        if ch == '_' || ch == '-' || ch.is_whitespace() {
            if !previous_was_separator && !out.is_empty() {
                out.push('_');
            }
            previous_was_separator = true;
            previous_was_lower_or_digit = false;
            continue;
        }

        if ch.is_ascii_uppercase() {
            if previous_was_lower_or_digit && !previous_was_separator {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
            previous_was_separator = false;
            previous_was_lower_or_digit = false;
        } else if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            previous_was_separator = false;
            previous_was_lower_or_digit = ch.is_ascii_lowercase() || ch.is_ascii_digit();
        } else {
            if !previous_was_separator && !out.is_empty() {
                out.push('_');
            }
            previous_was_separator = true;
            previous_was_lower_or_digit = false;
        }
    }

    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() {
        "field".to_owned()
    } else if out.chars().next().is_some_and(|ch| ch.is_ascii_digit()) {
        format!("field_{out}")
    } else {
        out
    }
}
