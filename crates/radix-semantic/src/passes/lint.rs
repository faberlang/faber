//! Identity, mutation, reachability, and style diagnostics over analyzed HIR.
//!
//! `lint` reads the retained post-typecheck tree, resolver, type arena, interner,
//! and optional reader-locale pack from one analysis. It builds transient
//! definition/use, lexical-scope, mutation-family, and method-write summaries;
//! it returns diagnostics without rewriting HIR or semantic tables. AST spelling
//! warnings live in `leading_underscore`, complexity measurement in `complexity`,
//! and initialization/write legality in `definite_assignment`.
//!
//! The semantic coordinator calls this suite after flow, coverage, return-path,
//! and cursor checks, even if earlier diagnostics remain. With lint disabled,
//! only dropped-failable-promise admission errors are retained. Missing optional
//! expression types skip type-dependent checks. This pass does not select a
//! target or apply warning promotion itself. Ordinary
//! binding shadowing is a hard `ShadowedVariable` error; unused declarations,
//! keyword-shadowing findings, redundant casts, and style advice use warning
//! kinds. Callers must inspect diagnostic severity rather than vector emptiness.
//!
//! Usage is keyed by `DefId`, not spelling; spelling is used for the local
//! scope stack and suggestions. Reachability is a statement-sequence heuristic,
//! not the MIR CFG: unreachable statements after a recognized terminator are
//! warned about but not inspected for uses. Mutation tracking follows selected
//! place roots and plain-bind aliases, not arbitrary interprocedural effects.
//! Empty findings are therefore not a global liveness or purity proof. No files
//! are read, no tools are launched, and no side table leaves the pass.

use super::method_receiver_mutation::{self, MutatingMethods};
use crate::{
    Primitive, Resolver, SemanticError, SemanticErrorKind, SemanticParamMode, Type, TypeTable,
    error::WarningKind, locale::LocalePack, scope::BuiltinWord,
};
use handroll::FxHashSet;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    HirAnnotation, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirImport,
    HirItem, HirItemKind, HirLiteral, HirLocal, HirModule, HirParam, HirStatement,
    HirStatementKind,
};
use radix_intrinsics::{is_mutating_receiver, lookup_method_for_type_id};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, RuntimeExtentId};
use std::collections::{BTreeMap, BTreeSet};

use radix_diagnostics::DiagnosticId;

const ISSUE_EMPTY_MARKER_SHADOWING: DiagnosticId = DiagnosticId::WarnEmptyMarkerShadowing021;
const ISSUE_EXPLICIT_IGNOTUM_ANNOTATION: DiagnosticId =
    DiagnosticId::WarnExplicitUnknownAnnotation010;
const ISSUE_PREFER_GUILLEMET_FOR_QUOTE: DiagnosticId = DiagnosticId::PreferGuillemetForQuote;
const ISSUE_PREFER_STRING_TEMPLATE: DiagnosticId = DiagnosticId::WarnPreferStringTemplate018;
const ISSUE_SHADOWED_VARIABLE: DiagnosticId = DiagnosticId::ShadowedVariable;
const ISSUE_UNNECESSARY_CAST: DiagnosticId = DiagnosticId::WarnUnnecessaryCast005;
const ISSUE_UNNECESSARY_VARIA: DiagnosticId = DiagnosticId::WarnUnnecessaryMut013;
const ISSUE_UNREACHABLE_CODE: DiagnosticId = DiagnosticId::WarnUnreachableCode004;
const ISSUE_UNUSED_BINDING: DiagnosticId = DiagnosticId::UnusedBinding;
const ISSUE_UNUSED_FUNCTION: DiagnosticId = DiagnosticId::WarnUnusedFunction003;
const ISSUE_UNUSED_IMPORT: DiagnosticId = DiagnosticId::WarnUnusedImport002;
const ISSUE_UNUSED_VARIABLE: DiagnosticId = DiagnosticId::WarnUnusedVariable001;
const ISSUE_VALUE_LITERAL_SHADOWING: DiagnosticId = DiagnosticId::ValueLiteralShadowing;
const ISSUE_BUILTIN_WORD_SHADOWED: DiagnosticId = DiagnosticId::BuiltinWordShadowed;

/// Latin registry keys of the value-literal keywords a binding may shadow.
/// `nihil` is the transitional alias of the `nulla` null literal.
const VALUE_LITERAL_KEYS: [&str; 5] = ["verum", "falsum", "nulla", "nihil", "nonnumerus"];

/// Run the HIR lint suite using the caller's coherent analysis state.
///
/// `hir` should have passed through typechecking and the earlier semantic
/// analyses; `resolver`, `types`, and `interner` must describe that same tree.
/// Type/index wrapper chains must be valid and acyclic. `locale_pack` controls
/// reader-keyword shadowing, not diagnostic message translation; `None` uses
/// canonical Latin keyword spellings. A target-native import suppresses the
/// `ignotum` slot warning because inferred foreign values use that type too.
///
/// Returns findings for shadowing, unused bindings/imports/functions, unnecessary
/// mutability/casts, unreachable statements, and string style. Warning findings
/// carry `SemanticErrorKind::Warning`; ordinary binding shadowing remains a hard
/// error. Callers use `SemanticError::is_error` and their own warning policy to
/// decide admission. Findings accumulated in the error vector precede converted
/// warnings; output is not globally source-sorted. Empty output means no finding
/// under this traversal's heuristics, not whole-program absence of dead code.
/// All inputs remain unchanged, and the function does not check `PassConfig`.
///
/// # Panics
///
/// Panics if a traversed type/index ID or resolved symbol is outside its arena,
/// or if the runtime-index arena cannot be enumerated with `u32` IDs.
pub fn lint(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    locale_pack: Option<&LocalePack>,
) -> Vec<SemanticError> {
    lint_with_context(
        hir,
        resolver,
        types,
        interner,
        locale_pack,
        &FxHashSet::default(),
        &BTreeMap::new(),
    )
}

/// Run the HIR lint suite with caller-supplied imported annotation-contract bindings.
///
/// `annotation_bindings` maps `<import specifier>.<exported contract name>` to
/// its active target-binding spelling(s) (for example `"vertex"` or `"fragment"`).
/// Top-level functions carrying a resolved imported contract bound to a graphics
/// stage are treated as entry points and excluded from `WARN003:unused_function`;
/// other annotations leave dead-function detection active.
///
/// # Panics
///
/// Panics under the same arena/symbol preconditions as [`lint`].
pub fn lint_with_annotation_bindings(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    locale_pack: Option<&LocalePack>,
    annotation_bindings: &BTreeMap<String, BTreeSet<String>>,
) -> Vec<SemanticError> {
    lint_with_context(
        hir,
        resolver,
        types,
        interner,
        locale_pack,
        &FxHashSet::default(),
        annotation_bindings,
    )
}

/// Run the HIR lint suite while exempting compiler-synthesized locals (such as
/// range `apud` coordinate locals) and applying caller-supplied imported
/// annotation-contract bindings.
pub(crate) fn lint_with_context(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    locale_pack: Option<&LocalePack>,
    synthesized_locals: &FxHashSet<radix_hir::DefId>,
    annotation_bindings: &BTreeMap<String, BTreeSet<String>>,
) -> Vec<SemanticError> {
    let mut ctx = LintContext::new(resolver, types, interner, locale_pack);
    ctx.synthesized_locals.clone_from(synthesized_locals);
    // A program bound to a target by a target-native import holds foreign
    // values as inferred `ignotum`: that is the design, not an annotation.
    ctx.target_bound = hir.items.iter().any(|item| {
        matches!(&item.kind, radix_hir::HirItemKind::Import(import) if import.target.is_some())
    });
    ctx.mutating_methods = method_receiver_mutation::collect(hir, types, interner);
    ctx.stage_entry_contracts =
        collect_stage_entry_contracts(hir, resolver, types, interner, annotation_bindings);
    ctx.collect_items(hir);
    ctx.mark_type_extent_uses();
    ctx.mark_annotation_contract_uses(hir);
    ctx.check_program(hir);

    let mut errors = ctx.errors;

    // Convert warnings to findings (with warning kind). They are non-fatal by
    // kind; fatality is decided downstream via `SemanticError::is_error`.
    errors.extend(ctx.warnings.into_iter().map(
        |(kind, id, span, suggestion): (WarningKind, DiagnosticId, Span, Option<String>)| {
            let error = SemanticError::from_id(id, SemanticErrorKind::Warning(kind), span);
            match suggestion {
                Some(text) => error.with_arg("suggestion", text),
                None => error,
            }
        },
    ));

    errors
}

/// Spellings the active reader surface claims as value-literal keywords.
///
/// Mirrors the parser's keyword claim: with a pack, only spellings the pack
/// declares for one of `VALUE_LITERAL_KEYS` claim; without one, the Latin
/// registry spellings do (the `nihil` alias is a type row there, so it is out).
fn value_literal_spellings(locale_pack: Option<&LocalePack>) -> FxHashSet<String> {
    let Some(pack) = locale_pack else {
        return ["verum", "falsum", "nulla", "NaN"]
            .into_iter()
            .map(str::to_owned)
            .collect();
    };
    let mut spellings = FxHashSet::default();
    spellings.insert("NaN".to_owned());
    for key in VALUE_LITERAL_KEYS {
        let candidates = std::iter::once(pack.contextual_keyword_surface(key)).chain(
            pack.contextual_keyword_aliases(key)
                .iter()
                .map(String::as_str),
        );
        for candidate in candidates {
            if pack
                .keyword_latin_key(candidate)
                .is_some_and(|latin| VALUE_LITERAL_KEYS.contains(&latin))
            {
                spellings.insert(candidate.to_owned());
            }
        }
    }
    spellings
}

/// Per-invocation diagnostic buffers and structural approximations of uses/writes.
///
/// Module-wide identity sets coexist with a lexical name stack: scope exit drops
/// shadowing state, not accumulated use/mutation evidence. No resolver scope is
/// entered or mutated by these helpers.
struct LintContext<'a> {
    /// Whether the module has a target-native import.
    target_bound: bool,
    /// Import namespace-use facts established during resolution.
    resolver: &'a Resolver,
    /// Read-only semantic type facts for lints that need more than identity,
    /// such as redundant casts and explicit `ignotum` annotations.
    types: &'a TypeTable,
    /// Companion spellings for names, literals, and canonical intrinsic lookup.
    interner: &'a Interner,
    /// Kind, issue, source span, and optional approximate source suggestion.
    warnings: Vec<(WarningKind, DiagnosticId, Span, Option<String>)>,
    /// Already-built findings, including the warning-kind value-literal case.
    errors: Vec<SemanticError>,
    /// Observed path, namespace, conversion-route, and type-extent references.
    used: FxHashSet<radix_hir::DefId>,
    /// Written family roots, normalized through `alias_of` when recorded.
    mutated: FxHashSet<radix_hir::DefId>,
    /// Declaration-order candidates for unused-binding findings.
    defs: Vec<(radix_hir::DefId, Span, WarningKind)>,
    /// Failable promise bindings, with whether they start initialized.
    failable_promise_defs: Vec<(radix_hir::DefId, Span, bool)>,
    /// Value reads, excluding a plain assignment target.
    promise_reads: FxHashSet<radix_hir::DefId>,
    /// Bindings assigned after their declaration.
    promise_assignments: FxHashSet<radix_hir::DefId>,
    /// Mutable declarations eligible for unnecessary-mutability advice.
    mutable_locals: Vec<(radix_hir::DefId, Span)>,
    /// All mutable locals, including ref slots excluded from that advice.
    mutable_local_defs: FxHashSet<radix_hir::DefId>,
    /// Class methods whose body changes the receiver in place.
    mutating_methods: MutatingMethods,
    /// Per declared function: which parameter positions are `mut` (`in`).
    mut_param_positions: handroll::FxHashMap<radix_hir::DefId, Vec<bool>>,
    /// Imported member candidates, each anchored at its import statement.
    imports: Vec<(radix_hir::DefId, Span)>,
    /// Local function candidates after route/export/unavailable exemptions.
    functions: Vec<(radix_hir::DefId, Span)>,
    /// Outermost-to-innermost maps for names introduced by checked bindings.
    scope: Vec<handroll::FxHashMap<radix_lexer::Symbol, radix_hir::DefId>>,
    /// Declaration names by `DefId`, so suggestions can render path operands
    /// back to their source spellings.
    def_names: handroll::FxHashMap<radix_hir::DefId, radix_lexer::Symbol>,
    /// Active reader-locale spellings that claim the empty-collection marker.
    marker_spellings: FxHashSet<String>,
    /// Active reader-locale spellings that claim a value-literal keyword.
    value_literal_spellings: FxHashSet<String>,
    /// True while the visitor descends into the left operand of a `+`: that
    /// operand belongs to the enclosing `+` chain and must not evaluate the
    /// chain itself.
    inside_add_left_child: bool,
    /// Whether bare break/continue terminate the current statement sequence.
    in_loop: bool,
    /// A binding whose plain bind initialized it from another place's state:
    /// `varia T b ← a` over a shareable `T` shares `a`'s object, so a write
    /// through `b` writes what `a` names. Keyed to the ultimate source,
    /// following chains (`c ← b ← a` maps `c` to `a`).
    alias_of: handroll::FxHashMap<radix_hir::DefId, radix_hir::DefId>,
    /// Active `page P` generic type parameter names in the current function.
    page_params: FxHashSet<radix_lexer::Symbol>,
    /// Bindings whose state some `varia` cell shares: WARN013's `let` advice
    /// would turn that bind into SEM065 (`const_shared_into_var`), so the
    /// source keeps `varia` without a warning. Every hop of a chain is
    /// recorded — immediate source and family root alike — because SEM065
    /// reads the initializer's immediate place root.
    shared_into_var: FxHashSet<radix_hir::DefId>,
    /// Imported annotation-contract `DefId`s bound to a graphics stage
    /// (`vertex` or `fragment`) in the caller-supplied target bindings.
    /// Top-level functions annotated with one of these are entry points.
    stage_entry_contracts: FxHashSet<radix_hir::DefId>,
    /// Compiler-synthesized locals (such as range `apud` coordinates) that do
    /// not emit unused-variable or shadowed-variable findings.
    synthesized_locals: FxHashSet<radix_hir::DefId>,
}

impl<'a> LintContext<'a> {
    /// Select reader keyword spellings and start with no inferred use/write facts.
    fn new(
        resolver: &'a Resolver,
        types: &'a TypeTable,
        interner: &'a Interner,
        locale_pack: Option<&LocalePack>,
    ) -> Self {
        let mut marker_spellings = FxHashSet::default();
        if let Some(pack) = locale_pack {
            marker_spellings.insert(pack.contextual_keyword_surface("vacua").to_owned());
            marker_spellings.extend(pack.contextual_keyword_aliases("vacua").iter().cloned());
        } else {
            marker_spellings.insert("vacua".to_owned());
        }
        let value_literal_spellings = value_literal_spellings(locale_pack);
        Self {
            target_bound: false,
            resolver,
            types,
            interner,
            warnings: Vec::new(),
            errors: Vec::new(),
            used: FxHashSet::default(),
            mutated: FxHashSet::default(),
            defs: Vec::new(),
            failable_promise_defs: Vec::new(),
            promise_reads: FxHashSet::default(),
            promise_assignments: FxHashSet::default(),
            mutable_locals: Vec::new(),
            mutable_local_defs: FxHashSet::default(),
            mutating_methods: MutatingMethods::default(),
            mut_param_positions: handroll::FxHashMap::default(),
            imports: Vec::new(),
            functions: Vec::new(),
            scope: Vec::new(),
            def_names: handroll::FxHashMap::default(),
            marker_spellings,
            value_literal_spellings,
            inside_add_left_child: false,
            in_loop: false,
            alias_of: handroll::FxHashMap::default(),
            page_params: FxHashSet::default(),
            shared_into_var: FxHashSet::default(),
            stage_entry_contracts: FxHashSet::default(),
            synthesized_locals: FxHashSet::default(),
        }
    }

    /// Collect callable/import candidates before bodies so forward references count.
    /// Exported, route-bound, unavailable, and synthetic functions are not unused
    /// candidates; top-level function parameter modes support later call tracking.
    fn collect_items(&mut self, hir: &HirModule) {
        for item in &hir.items {
            if let HirItemKind::Function(func) = &item.kind {
                self.mut_param_positions.insert(
                    item.def_id,
                    func.params
                        .iter()
                        .map(|param| param.mode == radix_hir::HirParamMode::Mut)
                        .collect(),
                );
            }
            match &item.kind {
                HirItemKind::Import(import) => self.collect_import(import, item.span),
                // A `@ ad` handler is used by its route, not by name.
                HirItemKind::Function(_)
                    if item
                        .annotations
                        .iter()
                        .any(|annotation| annotation.ad_route(self.interner).is_some()) => {}
                // WHY: Reader-locale `public`/`publica` spellings normalize to family `publica`,
                // as in `is_public_entry`; an export is a use this per-module lint cannot observe.
                HirItemKind::Function(_)
                    if item.annotations.iter().any(|annotation| {
                        radix_syntax::AnnotationFamily::from_symbol(
                            annotation.family,
                            self.interner,
                        ) == Some(radix_syntax::AnnotationFamily::Public)
                    }) => {}
                // An `@ nondum` function is declared to be unavailable; the
                // semantic pass refuses every use, so "unused" is the point.
                HirItemKind::Function(_)
                    if item.annotations.iter().any(|annotation| {
                        radix_syntax::AnnotationFamily::from_symbol(
                            annotation.family,
                            self.interner,
                        ) == Some(radix_syntax::AnnotationFamily::Unimplemented)
                    }) => {}
                // A function carrying an imported annotation contract bound to a
                // graphics stage (`vertex` / `fragment`) is an entry point, not
                // unused local dead code.
                HirItemKind::Function(_)
                    if item.annotations.iter().any(|annotation| {
                        annotation
                            .contract_id
                            .is_some_and(|id| self.stage_entry_contracts.contains(&id))
                    }) => {}
                HirItemKind::Function(func) if !item.def_id.is_hir_synthetic() => {
                    self.functions.push((
                        item.def_id,
                        func.body.as_ref().map_or(item.span, |b| b.span),
                    ));
                }
                _ => {}
            }
        }
    }

    /// `span` is the import statement's: HIR import members carry no span of
    /// their own, so each unused member's warning anchors at its statement.
    fn collect_import(&mut self, import: &HirImport, span: Span) {
        for item in &import.items {
            let binding = item.alias.unwrap_or(item.name);
            self.warn_on_shadowed_keyword(binding, span);
            if self.resolver.namespace_used(binding) {
                self.used.insert(item.def_id);
            }
            self.imports.push((item.def_id, span));
        }
    }

    /// A scalar binding named in a type's extent (`tf32[size (n - 1)]`) is read
    /// when the shape is evaluated, but the name lives in the type, not in a
    /// `Path` expression. Every such extent is interned as a runtime index
    /// term, so reading those terms is the use.
    fn mark_type_extent_uses(&mut self) {
        for raw in 0..self.types.index_count() {
            let id = radix_types::IndexId(u32::try_from(raw).expect("index arena fits u32"));
            if let IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(def_id)) =
                self.types.get_index(id)
            {
                self.used.insert(*def_id);
            }
        }
    }

    /// Annotation applications that resolved to an imported contract count as
    /// uses of the import that brought that contract into scope.
    fn mark_annotation_contract_uses(&mut self, hir: &HirModule) {
        let mut used_contracts = FxHashSet::default();
        collect_annotation_contract_ids(&hir.entry_annotations, &mut used_contracts);
        for item in &hir.items {
            collect_annotation_contract_ids(&item.annotations, &mut used_contracts);
            if let HirItemKind::Struct(strukt) = &item.kind {
                for field in &strukt.fields {
                    collect_annotation_contract_ids(&field.annotations, &mut used_contracts);
                }
                for method in &strukt.methods {
                    collect_annotation_contract_ids(&method.annotations, &mut used_contracts);
                }
            }
        }
        if used_contracts.is_empty() {
            return;
        }
        for contract_id in &used_contracts {
            self.used.insert(*contract_id);
        }
        for item in &hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            for import_item in &import.items {
                if import.selective {
                    if self
                        .resolver
                        .selective_import_type(import_item.def_id)
                        .and_then(|ty| struct_def_of_type(self.types, ty))
                        .is_some_and(|struct_def| used_contracts.contains(&struct_def))
                    {
                        self.used.insert(import_item.def_id);
                    }
                    continue;
                }
                let binding = import_item.alias.unwrap_or(import_item.name);
                if self
                    .resolver
                    .imported_file_type_exports(binding)
                    .iter()
                    .any(|export| used_contracts.contains(&export.def_id))
                {
                    self.used.insert(import_item.def_id);
                }
            }
        }
    }

    /// Visit selected item bodies and entry, then diagnose missing uses/writes.
    /// Delaying findings until after traversal lets later references satisfy
    /// earlier declarations and lets alias-family writes affect every candidate.
    fn check_program(&mut self, hir: &HirModule) {
        for item in &hir.items {
            self.check_item(item);
        }

        if let Some(entry) = &hir.entry {
            self.check_block(entry, false);
        }

        for (def_id, span, initialized) in &self.failable_promise_defs {
            if (*initialized || self.promise_assignments.contains(def_id))
                && !self.promise_reads.contains(def_id)
            {
                self.errors.push(SemanticError::from_id(
                    DiagnosticId::FailablePromiseDropped,
                    SemanticErrorKind::TypeMismatch,
                    *span,
                ));
            }
        }

        for (def_id, span, kind) in &self.defs {
            if !self.used.contains(def_id) {
                let issue = match kind {
                    WarningKind::UnusedVariable => ISSUE_UNUSED_VARIABLE,
                    _ => ISSUE_UNUSED_BINDING,
                };
                self.warnings.push((*kind, issue, *span, None));
            }
        }

        for (def_id, span) in &self.mutable_locals {
            // WARN013 counts a write to any family member as a write to this
            // binding; `alias_of` maps straight to the family root, so one
            // lookup resolves the membership here instead of per write.
            let root = self.alias_of.get(def_id).copied().unwrap_or(*def_id);
            if self.used.contains(def_id)
                && !self.mutated.contains(&root)
                && !self.shared_into_var.contains(def_id)
            {
                self.warnings.push((
                    WarningKind::UnnecessaryVaria,
                    ISSUE_UNNECESSARY_VARIA,
                    *span,
                    None,
                ));
            }
        }

        for (def_id, span) in &self.imports {
            if !self.used.contains(def_id) {
                self.warnings
                    .push((WarningKind::UnusedImport, ISSUE_UNUSED_IMPORT, *span, None));
            }
        }

        for (def_id, span) in &self.functions {
            if !self.used.contains(def_id) {
                self.warnings.push((
                    WarningKind::UnusedFunction,
                    ISSUE_UNUSED_FUNCTION,
                    *span,
                    None,
                ));
            }
        }
    }

    /// Inspect functions, methods, and constant initializers; other item payloads
    /// are outside this lint entry path rather than implicitly proven clean.
    fn check_item(&mut self, item: &HirItem) {
        match &item.kind {
            HirItemKind::Function(func) => {
                self.warn_on_shadowed_builtin_word(func.name, item.span);
                self.check_function(func);
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    self.check_function(&method.func);
                }
            }
            HirItemKind::Constant(const_item) => {
                self.warn_on_shadowed_keyword(const_item.name, item.span);
                self.check_expr(&const_item.value, false);
            }
            _ => {}
        }
    }

    /// Introduce parameters in their own scope, then check the optional body.
    /// Bodyless signatures still check names/types but cannot use their parameters,
    /// so those parameters are excluded from unused-variable candidates.
    fn check_function(&mut self, func: &HirFunction) {
        if func.field_walk_template {
            return;
        }
        let saved_page_params = self.page_params.clone();
        for tp in &func.type_params {
            if tp.constraint == radix_hir::HirTypeParamConstraint::Page {
                self.page_params.insert(tp.name);
            }
        }
        self.push_scope();
        for param in &func.params {
            if !self.is_name_hole(param.name) {
                self.declare_binding(param.name, param.def_id, param.span, func.body.is_some());
            }
            if func.body.is_some()
                && matches!(
                    param.mode,
                    radix_hir::HirParamMode::Owned | radix_hir::HirParamMode::From
                )
                && matches!(self.types.get(param.ty), Type::PromiseFailable(..))
            {
                self.failable_promise_defs
                    .push((param.def_id, param.span, true));
            }
            self.warn_on_explicit_ignotum(param.ty, param.span);
        }
        if let Some(body) = &func.body {
            self.check_block(body, false);
            // A final one-armed conditional cannot consume a newly initialized
            // promise on its false path. Limit this to a plain condition so
            // evaluating it cannot itself pass the promise on.
            if body.expr.is_none()
                && let [.., local_stmt, conditional] = body.statements.as_slice()
                && let HirStatementKind::Local(local) = &local_stmt.kind
                && local.init.is_some()
                && !local.is_await
                && let HirStatementKind::Expr(expr) = &conditional.kind
                && let HirExpressionKind::If {
                    cond,
                    else_block: None,
                    then_catch: None,
                    ..
                } = &expr.kind
                && matches!(cond.kind, HirExpressionKind::Path(_))
                && self
                    .failable_promise_defs
                    .iter()
                    .any(|(id, _, _)| *id == local.def_id)
                && self.promise_reads.contains(&local.def_id)
            {
                self.errors.push(SemanticError::from_id(
                    DiagnosticId::FailablePromiseDropped,
                    SemanticErrorKind::TypeMismatch,
                    local_stmt.span,
                ));
            }
        }
        self.pop_scope();
        self.page_params = saved_page_params;
    }

    /// Give a block its own shadowing scope while retaining module-wide use facts.
    /// A tail expression is checked even after a terminating statement sequence.
    fn check_block(&mut self, block: &HirBlock, in_loop: bool) {
        self.push_scope();
        self.check_statements(&block.statements, in_loop);
        if let Some(expr) = &block.expr {
            self.check_expr(expr, in_loop);
        }
        self.pop_scope();
    }

    /// Check a statement run, warning on every statement after the first
    /// terminator. Returns the terminator's index, if any.
    fn check_statements(&mut self, statements: &[HirStatement], in_loop: bool) -> Option<usize> {
        let mut terminator = None;
        for (index, stmt) in statements.iter().enumerate() {
            if terminator.is_some() {
                self.warnings.push((
                    WarningKind::UnreachableCode,
                    ISSUE_UNREACHABLE_CODE,
                    stmt.span,
                    None,
                ));
                continue;
            }
            self.check_stmt(stmt, in_loop);
            if matches!(stmt.kind, HirStatementKind::Return(_))
                || (in_loop
                    && matches!(
                        stmt.kind,
                        HirStatementKind::Break | HirStatementKind::Continue
                    ))
            {
                terminator = Some(index);
            }
        }
        terminator
    }

    /// Preserve reachability of the synthesized test in a trailing-condition loop.
    ///
    /// `perge` in a `fac … dum` body lands on its synthesized `si non c { rumpe }`
    /// test. A terminated body therefore leaves that test reachable when a
    /// preceding `perge` targets this loop, including one in a nested branch.
    fn check_fac_dum(&mut self, body: &[HirStatement], test: &HirStatement) {
        self.push_scope();
        let terminator = self.check_statements(body, true);
        let test_reachable = terminator.is_none_or(|index| {
            let mut perge = PergeFinder::default();
            body[..=index]
                .iter()
                .for_each(|stmt| perge.visit_stmt(stmt));
            perge.found
        });
        if test_reachable {
            self.check_stmt(test, true);
        } else {
            self.warnings.push((
                WarningKind::UnreachableCode,
                ISSUE_UNREACHABLE_CODE,
                test.span,
                None,
            ));
        }
        self.pop_scope();
    }

    /// Dispatch statement-specific effects without walking unreachable siblings.
    /// Only the terminators recognized by `check_statements` cut off a sequence.
    fn check_stmt(&mut self, stmt: &HirStatement, in_loop: bool) {
        match &stmt.kind {
            HirStatementKind::Local(local) => self.check_local(local, stmt.span),
            HirStatementKind::Expr(expr) => self.check_expr(expr, in_loop),
            HirStatementKind::Return(value) | HirStatementKind::ReturnThread(value) => {
                if let Some(expr) = value {
                    self.check_expr(expr, in_loop);
                }
            }
            HirStatementKind::ReduceNext(expr) => self.check_expr(expr, in_loop),
            HirStatementKind::ReduceStop
            | HirStatementKind::UnsupportedReduceStop
            | HirStatementKind::Break
            | HirStatementKind::Continue
            | HirStatementKind::Pass => {}
            HirStatementKind::IncDec(inc_dec) => {
                self.mark_place_mutated(&inc_dec.target);
                self.check_expr(&inc_dec.target, in_loop);
            }
            HirStatementKind::Guard(custodi) => {
                for clause in &custodi.clauses {
                    self.check_expr(&clause.cond, in_loop);
                    self.check_block(&clause.body, in_loop);
                }
            }
        }
    }

    /// Register the declared name before its initializer and record mutation/alias
    /// candidates. Ref slots can be repointed, but are excluded from `varia` advice.
    fn check_local(&mut self, local: &HirLocal, span: Span) {
        if !self.is_name_hole(local.name) && !self.synthesized_locals.contains(&local.def_id) {
            self.declare_binding(local.name, local.def_id, span, true);
            let ty = local
                .ty
                .or_else(|| local.init.as_ref().and_then(|init| init.ty));
            if !local.is_await
                && ty.is_some_and(|ty| matches!(self.types.get(ty), Type::PromiseFailable(..)))
            {
                self.failable_promise_defs
                    .push((local.def_id, span, local.init.is_some()));
            }
        }
        if let Some(ty) = local.ty {
            self.warn_on_explicit_ignotum(ty, span);
        }
        if local.mutable {
            // A `ref` local is writable only as a name (it may be re-pointed),
            // so a ref local that is never re-pointed is not an unneeded `mut`.
            let ref_local = local.ty.is_some_and(|ty| self.types.is_ref_view(ty));
            if !ref_local {
                self.mutable_locals.push((local.def_id, span));
            }
            self.mutable_local_defs.insert(local.def_id);
        }
        if let Some(init) = &local.init {
            self.note_local_alias(local.def_id, local.mutable, local.ty, init);
            self.check_expr(init, false);
        }
    }

    /// Record what a plain bind aliases. A marker-free read of a shareable
    /// place (`varia T b ← a`, `T` a container or genus) shares the source's
    /// state; `copy`/`own` acquire an independent value and record nothing.
    /// A `varia` cell sharing the source also marks its sources
    /// `shared_into_var`: advising `let` on the source — the immediate name
    /// or the family root behind it — would turn this bind into SEM065.
    fn note_local_alias(
        &mut self,
        def_id: radix_hir::DefId,
        mutable: bool,
        slot_ty: Option<crate::TypeId>,
        init: &HirExpression,
    ) {
        // An explicit view bind (`ref T r ← & a`) names the source's storage:
        // writes through the view are writes to the source object.
        let (root, value_ty) = match &init.kind {
            HirExpressionKind::Ref(_, inner) => (root_place_def_id(inner), inner.ty.or(init.ty)),
            _ => (root_place_def_id(init), init.ty),
        };
        let Some(root) = root else {
            return;
        };
        // `copy`/`own` acquire an independent value and share nothing: the
        // acquisition marker rides the declared slot's mode (the parser moves
        // `← copy a` onto the binding's type), so both the slot and the value
        // type must be marker-free for a plain alias. `mut`/`ref` views name
        // the source's storage, so they stay aliases.
        for ty in slot_ty.into_iter().chain(value_ty) {
            if matches!(
                self.types.peel_access_marker(ty).0,
                Some(crate::AccessMarker::Own | crate::AccessMarker::Copy)
            ) {
                return;
            }
        }
        let Some(ty) = value_ty.or(slot_ty) else {
            return;
        };
        let (_, payload) = self.types.peel_access_marker(ty);
        if !self.is_shareable_payload(payload) {
            return;
        }
        let source = self.alias_of.get(&root).copied().unwrap_or(root);
        if source == def_id {
            // A bind from its own name shares nothing new; recording it would
            // make the alias walk cycle.
            return;
        }
        self.alias_of.insert(def_id, source);
        if mutable {
            // Both ends of the hop go into `shared_into_var`: SEM065 reads
            // the initializer's immediate place root, so in a chain
            // (`varia T c ← b ← a`) the intermediate source `b` needs the
            // same protection as the ultimate source `a`, or WARN013's
            // advice on `b` would turn this bind into SEM065.
            self.shared_into_var.insert(root);
            self.shared_into_var.insert(source);
        }
    }

    /// A container or genus instance: a value a plain bind shares rather than
    /// copies (`const` is deep, so SEM065 fires on exactly these sources).
    fn is_shareable_payload(&self, ty: crate::TypeId) -> bool {
        if self.types.binds_by_sharing_through_option(ty) {
            return true;
        }
        match self.types.get(ty) {
            Type::Struct(_) | Type::Interface(_) => true,
            Type::Param(sym) if self.page_params.contains(sym) => true,
            Type::Option(inner) | Type::Alias(_, inner) => self.is_shareable_payload(*inner),
            // A tuple or union holding a shareable member aliases that
            // member's state; a scalar-only aggregate still copies.
            Type::Tuple(members) | Type::Union(members) => members
                .iter()
                .any(|member| self.is_shareable_payload(*member)),
            _ => false,
        }
    }

    /// Temporarily set loop posture for visitor-driven recursive descent.
    fn check_expr(&mut self, expr: &HirExpression, in_loop: bool) {
        let previous = self.in_loop;
        self.in_loop = in_loop;
        self.visit_expr(expr);
        self.in_loop = previous;
    }

    /// Warn at active reader-keyword bindings without changing lexical resolution.
    /// An unavailable symbol spelling is skipped here; other lint paths still
    /// require a coherent interner. Value-literal findings add the keyword argument.
    fn warn_on_shadowed_keyword(&mut self, name: radix_lexer::Symbol, span: Span) {
        let Some(spelling) = self.interner.strings().get(name.0 as usize) else {
            return;
        };
        if self.marker_spellings.contains(spelling) {
            self.warnings.push((
                WarningKind::EmptyMarkerShadowing,
                ISSUE_EMPTY_MARKER_SHADOWING,
                span,
                None,
            ));
        } else if self.value_literal_spellings.contains(spelling) {
            self.errors.push(
                SemanticError::from_id(
                    ISSUE_VALUE_LITERAL_SHADOWING,
                    SemanticErrorKind::Warning(WarningKind::EmptyMarkerShadowing),
                    span,
                )
                .with_arg("keyword", spelling.clone()),
            );
        } else {
            self.warn_on_shadowed_builtin_word(name, span);
        }
    }

    /// Warn for a built-in word binding. Function declarations use this directly so
    /// marker and value-literal declaration checks remain limited to their prior sites.
    fn warn_on_shadowed_builtin_word(&mut self, name: radix_lexer::Symbol, span: Span) {
        let Some(spelling) = self.interner.strings().get(name.0 as usize) else {
            return;
        };
        if let Some(builtin) = self.resolver.builtin_word(name) {
            let (form, target) = match builtin {
                BuiltinWord::Math(_) => ("method", spelling.as_str()),
                BuiltinWord::Output(key) if key == radix_lexer::KeywordId::Nota.canonical_key() => {
                    ("console", "print")
                }
                BuiltinWord::Output(_) => ("rename", ""),
            };
            self.errors.push(
                SemanticError::from_id(
                    ISSUE_BUILTIN_WORD_SHADOWED,
                    SemanticErrorKind::Warning(WarningKind::EmptyMarkerShadowing),
                    span,
                )
                .with_arg("word", spelling.clone())
                .with_arg(form, target),
            );
        }
    }

    /// Reject a distinct definition with the same spelling in any active scope.
    /// Reobserving the same `DefId` is not a new shadowing declaration.
    fn check_shadowing(&mut self, name: radix_lexer::Symbol, def_id: radix_hir::DefId, span: Span) {
        for scope in self.scope.iter().rev() {
            if let Some(existing) = scope.get(&name) {
                if existing != &def_id {
                    self.errors.push(SemanticError::from_id(
                        ISSUE_SHADOWED_VARIABLE,
                        SemanticErrorKind::ShadowedVariable,
                        span,
                    ));
                }
                break;
            }
        }
    }

    /// Record a name only when a checked lexical scope is active.
    fn insert_name(&mut self, name: radix_lexer::Symbol, def_id: radix_hir::DefId) {
        if let Some(scope) = self.scope.last_mut() {
            scope.insert(name, def_id);
        }
    }

    /// Whether a syntax-carried name is the reserved name-hole sentinel.
    ///
    /// Test HIR may contain symbols unrelated to this interner; an absent entry is
    /// therefore not a name hole and must not panic during linting.
    fn is_name_hole(&self, name: radix_lexer::Symbol) -> bool {
        self.interner
            .strings()
            .get(name.0 as usize)
            .is_some_and(|spelling| spelling == "?")
    }

    /// Record a source binding for shadowing, `DefId` spelling, unused
    /// tracking, and scope insertion — the preamble shared by parameters and
    /// locals. `record_unused` is false for a signature-only parameter, which
    /// has no body that could read it.
    fn declare_binding(
        &mut self,
        name: radix_lexer::Symbol,
        def_id: radix_hir::DefId,
        span: Span,
        record_unused: bool,
    ) {
        self.warn_on_shadowed_keyword(name, span);
        self.def_names.insert(def_id, name);
        if record_unused {
            self.defs.push((def_id, span, WarningKind::UnusedVariable));
        }
        self.check_shadowing(name, def_id, span);
        self.insert_name(name, def_id);
    }

    fn push_scope(&mut self) {
        self.scope.push(handroll::FxHashMap::default());
    }

    fn pop_scope(&mut self) {
        self.scope.pop();
    }

    /// Check the exact resolved slot type, not an authored-annotation witness.
    /// Target-native imports suppress this check for the entire module; aliases
    /// and access wrappers are not peeled by this predicate.
    fn warn_on_explicit_ignotum(&mut self, ty: crate::TypeId, span: Span) {
        if !self.target_bound && matches!(self.types.get(ty), Type::Primitive(Primitive::Unknown)) {
            self.warnings.push((
                WarningKind::ExplicitIgnotumAnnotation,
                ISSUE_EXPLICIT_IGNOTUM_ANNOTATION,
                span,
                None,
            ));
        }
    }

    /// A `mut` (`in`) parameter is the in-place-mutation mode: the callee may
    /// rewrite the argument's contents and the argument must be mutable, so an
    /// argument place passed to one is mutated like an assignment target. A
    /// `ref`/owned/`ex` position reads (or moves) and does not count.
    fn mark_mut_param_args(&mut self, callee: &HirExpression, args: &[radix_hir::HirCallArg]) {
        let modes: Vec<bool> = match (callee.ty.map(|ty| self.types.get(ty)), &callee.kind) {
            (Some(Type::Func(sig)), _) => sig
                .params
                .iter()
                .map(|param| param.mode == SemanticParamMode::MutRef)
                .collect(),
            (_, HirExpressionKind::Path(def_id)) => self
                .mut_param_positions
                .get(def_id)
                .cloned()
                .unwrap_or_default(),
            _ => return,
        };
        for (arg, is_mut) in args.iter().zip(modes) {
            if is_mut {
                self.mark_place_mutated(&arg.expr);
            }
        }
    }

    /// Attribute a projected write to its structural root, if recognizable.
    fn mark_place_mutated(&mut self, expr: &HirExpression) {
        if let Some(def_id) = root_place_def_id(expr) {
            self.mark_mutated(def_id);
        }
    }

    /// Record a write. `alias_of` maps each member straight to its family
    /// root, so storing the root once records the whole family: a plain bind
    /// of a shareable value aliases, so after `varia T b ← a` a write through
    /// `b` is a write to what `a` names, and the other way around. Which
    /// members a root covers is resolved at warning generation, not per
    /// write.
    fn mark_mutated(&mut self, def_id: radix_hir::DefId) {
        let root = self.alias_of.get(&def_id).copied().unwrap_or(def_id);
        self.mutated.insert(root);
    }

    /// WARN013 means "never modified". A mutating call is a write to its
    /// receiver binding, so it counts: a mutating intrinsic
    /// (`is_mutating_receiver`: `n.adde(1)`, `xs.appende(3)`, `xs.ordina()`) and
    /// a user method whose body changes `ego` both need a `varia` binding, and
    /// the checker rejects either on an immutable one.
    fn mark_receiver_reassigned_if_needed(
        &mut self,
        receiver: &HirExpression,
        method: radix_lexer::Symbol,
        arg_count: usize,
    ) {
        let Some(def_id) = root_place_def_id(receiver) else {
            return;
        };
        if !self.mutable_local_defs.contains(&def_id) {
            return;
        }

        // Keyed on the same registry predicate typecheck rejects with, so the
        // lint never suggests a `fixum` the typechecker would refuse. The
        // lookup peels access markers: a `varia T b ← copy a` binding carries
        // the `copy` wrapper on its type, and its in-place `ordina` still
        // mutates `b`.
        let method_name = self.interner.resolve(method);
        let reassigns = receiver
            .ty
            .and_then(|ty| lookup_method_for_type_id(ty, self.types, method_name, arg_count))
            .is_some_and(is_mutating_receiver);
        let user_mutator = receiver
            .ty
            .and_then(|ty| method_receiver_mutation::class_def(self.types, ty))
            .is_some_and(|class| self.mutating_methods.contains(&(class, method)));
        if reassigns || user_mutator {
            self.mark_mutated(def_id);
        }
    }

    /// Flag a string-typed `+` chain of 3+ operands that contains at least one
    /// string-literal operand. The outermost node of the chain
    /// evaluates it once; left-child nodes of a `+` defer to their enclosing
    /// node via `is_add_left_child`.
    fn check_string_concat_chain(&mut self, expr: &HirExpression, is_add_left_child: bool) {
        if is_add_left_child {
            return;
        }
        let Some(ty) = expr.ty else {
            return;
        };
        if !matches!(self.types.get(ty), Type::Primitive(Primitive::String)) {
            return;
        }
        let mut operands = Vec::new();
        add_chain_operands(expr, &mut operands);
        if operands.len() < 3 {
            return;
        }
        if !operands.iter().any(|op| is_string_literal(op)) {
            return;
        }
        let suggestion = self.render_template_suggestion(&operands);
        self.warnings.push((
            WarningKind::PreferStringTemplate,
            ISSUE_PREFER_STRING_TEMPLATE,
            expr.span,
            Some(suggestion),
        ));
    }

    /// Render the `"…§…"(args)` template rewrite of a chain, folding literal
    /// text into the template body and turning every other operand into a `§`
    /// hole.
    fn render_template_suggestion(&self, operands: &[&HirExpression]) -> String {
        let mut body = String::new();
        let mut args: Vec<String> = Vec::new();
        for operand in operands {
            if let HirExpressionKind::Literal(
                HirLiteral::String(symbol) | HirLiteral::Ascii(symbol),
            ) = &operand.kind
            {
                let text = self.interner.resolve(*symbol);
                if text.contains('"') || text.contains('§') || text.contains('\\') {
                    // Literal text would corrupt the template rendering;
                    // degrade the segment to a hole.
                    body.push('§');
                    args.push(self.render_operand(operand));
                } else {
                    body.push_str(text);
                }
            } else {
                body.push('§');
                args.push(self.render_operand(operand));
            }
        }
        if args.is_empty() {
            format!("\"{body}\"")
        } else {
            format!("\"{body}\"({})", args.join(", "))
        }
    }

    /// WARN034: a `"…"` literal whose raw payload escapes a quote (`\"`)
    /// reads better as a guillemet block, which needs no escape for `"` or
    /// `'`. HIR cannot distinguish `"…"` from `«…»`; a guillemet literal
    /// that still escapes a quote warns too.
    fn check_guillemet_quote(&mut self, symbol: radix_lexer::Symbol, span: Span) {
        if !has_escaped_quote(self.interner.resolve(symbol)) {
            return;
        }
        self.warnings.push((
            WarningKind::PreferGuillemetQuote,
            ISSUE_PREFER_GUILLEMET_FOR_QUOTE,
            span,
            None,
        ));
    }

    /// Render an operand approximately; unknown definitions and unsupported
    /// expression shapes become `_`, so this is advice, not a source rewrite.
    fn render_operand(&self, expr: &HirExpression) -> String {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.def_names.get(def_id).map_or_else(
                || "_".to_owned(),
                |symbol| self.interner.resolve(*symbol).to_owned(),
            ),
            HirExpressionKind::Field(base, name) => {
                format!(
                    "{}.{}",
                    self.render_operand(base),
                    self.interner.resolve(*name)
                )
            }
            HirExpressionKind::Literal(HirLiteral::String(symbol) | HirLiteral::Ascii(symbol)) => {
                format!("\"{}\"", self.interner.resolve(*symbol))
            }
            _ => "_".to_owned(),
        }
    }
}

/// Flatten only the left spine of a `+` chain in source order.
/// A right-hand nested addition remains one operand and can receive its own advice.
fn add_chain_operands<'x>(expr: &'x HirExpression, operands: &mut Vec<&'x HirExpression>) {
    match &expr.kind {
        HirExpressionKind::Binary(HirBinOp::Add, lhs, rhs) => {
            add_chain_operands(lhs, operands);
            operands.push(rhs);
        }
        _ => operands.push(expr),
    }
}

/// Whether a raw text payload contains a `\"` escape. A backslash consumes
/// the character that follows it, so `\\` stays a bare backslash and the quote
/// after it is unescaped.
fn has_escaped_quote(raw: &str) -> bool {
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            continue;
        }
        if chars.next() == Some('"') {
            return true;
        }
    }
    false
}

/// Whether an operand can trigger concatenation advice and fold into its template body.
fn is_string_literal(expr: &HirExpression) -> bool {
    matches!(
        &expr.kind,
        HirExpressionKind::Literal(HirLiteral::String(_) | HirLiteral::Ascii(_))
    )
}

impl HirVisitor for LintContext<'_> {
    fn visit_param(&mut self, param: &HirParam) {
        self.warn_on_shadowed_keyword(param.name, param.span);
        // Visitor-reached parameters (for example closure parameters) still
        // contribute default-expression uses even without `check_function`.
        if let Some(default) = &param.default {
            self.visit_expr(default);
        }
    }

    fn visit_block(&mut self, block: &HirBlock) {
        self.check_block(block, self.in_loop);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        // Namespace functions use MethodCall HIR and have no local method
        // entry. Their checked call-site markers still prove a mutable borrow.
        if let HirExpressionKind::Call(_, _, args, _)
        | HirExpressionKind::MethodCall(_, _, _, args, _) = &expr.kind
        {
            for arg in args {
                if arg.marker == Some(radix_hir::HirArgMarker::Mut) {
                    self.mark_place_mutated(&arg.expr);
                }
            }
        }
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                self.used.insert(*def_id);
                self.promise_reads.insert(*def_id);
            }
            // An explicit conversion through a registered function is a use
            // even though its HIR node is not an ordinary call expression.
            HirExpressionKind::Conversion {
                route: Some(radix_hir::HirConversionRoute::Function { def_id, .. }),
                ..
            } => {
                self.used.insert(*def_id);
                walk_expr(self, expr);
            }
            HirExpressionKind::Loop(block) => match block.fac_dum_parts() {
                Some((body, test, _)) => self.check_fac_dum(body, test),
                None => self.check_block(block, true),
            },
            HirExpressionKind::While(cond, block) => {
                self.visit_expr(cond);
                self.check_block(block, true);
            }
            HirExpressionKind::For {
                iter,
                guard,
                filter,
                body: block,
                ..
            } => {
                self.visit_expr(iter);
                if let Some(guard) = guard {
                    self.visit_expr(&guard.cond);
                }
                if let Some(filter) = filter {
                    self.visit_expr(filter);
                }
                self.check_block(block, true);
            }
            HirExpressionKind::Ascribe {
                source,
                target,
                entries,
            } => {
                if entries.is_none()
                    && let Some(inner_ty) = source.ty
                    && self.types.equals(inner_ty, *target)
                {
                    self.warnings.push((
                        WarningKind::UnnecessaryCast,
                        ISSUE_UNNECESSARY_CAST,
                        expr.span,
                        None,
                    ));
                }
                walk_expr(self, expr);
            }
            // A plain assignment writes its binding without reading its value.
            HirExpressionKind::Assign(target, value) => {
                self.mark_place_mutated(target);
                if let HirExpressionKind::Path(def_id) = &target.kind {
                    self.promise_assignments.insert(*def_id);
                    self.used.insert(*def_id);
                } else {
                    self.visit_expr(target);
                }
                self.visit_expr(value);
            }
            // `⇇` writes through the existing target storage.
            HirExpressionKind::CopyInto { target, value } => {
                self.mark_place_mutated(target);
                self.visit_expr(target);
                self.visit_expr(value);
            }
            // `sink ⇇ item` writes through the sink: a mutation of its place.
            HirExpressionKind::SinkInto { sink, item } => {
                self.mark_place_mutated(sink);
                self.visit_expr(sink);
                self.visit_expr(item);
            }
            HirExpressionKind::Literal(HirLiteral::String(symbol)) => {
                self.check_guillemet_quote(*symbol, expr.span);
                walk_expr(self, expr);
            }
            // String-typed `+` chains: the outermost node of a left-spine run
            // evaluates the whole chain once; nested nodes defer to it.
            HirExpressionKind::Binary(HirBinOp::Add, lhs, rhs) => {
                let was_add_left_child = self.inside_add_left_child;
                self.inside_add_left_child = false;
                self.check_string_concat_chain(expr, was_add_left_child);
                self.inside_add_left_child = true;
                self.visit_expr(lhs);
                self.inside_add_left_child = false;
                self.visit_expr(rhs);
                self.inside_add_left_child = was_add_left_child;
            }
            // `↤` mutates its target place exactly like ordinary assignment:
            // lint's mutation tracking must see the store.
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                ..
            } => {
                self.mark_place_mutated(target);
                self.visit_expr(target);
                self.visit_expr(source);
                if let Some(recovery) = recovery {
                    self.visit_expr(recovery);
                }
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                self.mark_receiver_reassigned_if_needed(receiver, *method, args.len());
                self.visit_expr(receiver);
                for arg in args {
                    self.visit_expr(&arg.expr);
                }
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                self.mark_mut_param_args(callee, args);
                walk_expr(self, expr);
            }
            HirExpressionKind::Assert(cond, message) => {
                self.visit_expr(cond);
                if let Some(message) = message {
                    self.visit_expr(message);
                }
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// Finds a `perge` that continues the enclosing loop: nested loops and
/// closures own their own `perge`, so the search stops at them.
#[derive(Default)]
struct PergeFinder {
    found: bool,
}

impl HirVisitor for PergeFinder {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if matches!(stmt.kind, HirStatementKind::Continue) {
            self.found = true;
        }
        radix_hir::visit::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if !matches!(
            expr.kind,
            HirExpressionKind::Loop(_)
                | HirExpressionKind::While(..)
                | HirExpressionKind::For { .. }
                | HirExpressionKind::ForLockstep { .. }
                | HirExpressionKind::ForRange { .. }
                | HirExpressionKind::Closure(..)
        ) {
            walk_expr(self, expr);
        }
    }
}

/// Find a name under supported place projections, or `None` for a computed value.
/// Optional/non-null projections preserve roots here; aliases are resolved later
/// through `alias_of`, not by following definition initializers recursively.
fn root_place_def_id(expr: &HirExpression) -> Option<radix_hir::DefId> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        HirExpressionKind::Field(base, _)
        | HirExpressionKind::Deref(base)
        | HirExpressionKind::Index(base, _)
        | HirExpressionKind::OptionalChain(base, _)
        | HirExpressionKind::NonNull(base, _) => root_place_def_id(base),
        _ => None,
    }
}

/// Record every resolved user annotation-contract `DefId` attached to a node.
fn collect_annotation_contract_ids(
    annotations: &[HirAnnotation],
    out: &mut FxHashSet<radix_hir::DefId>,
) {
    for annotation in annotations {
        if let Some(contract_id) = annotation.contract_id {
            out.insert(contract_id);
        }
    }
}

/// Unwrap aliases to reach an imported nominal struct `DefId`, if any.
fn struct_def_of_type(types: &TypeTable, ty: crate::TypeId) -> Option<radix_hir::DefId> {
    let mut current = ty;
    loop {
        match types.get(current) {
            Type::Struct(def_id) => return Some(*def_id),
            Type::Alias(_, inner) => current = *inner,
            _ => return None,
        }
    }
}

/// Whether a target annotation-binding spelling marks a graphics stage entry point.
///
/// Field attributes such as `builtin(position)` and arbitrary non-stage bindings
/// return false so dead-function detection stays active for non-entry contracts.
fn is_stage_entry_binding(spelling: &str) -> bool {
    matches!(spelling, "vertex" | "fragment")
}

/// Resolve imported contract `DefId`s whose library route (`<specifier>.<name>`)
/// is bound to a graphics stage (`vertex` / `fragment`) in `annotation_bindings`.
///
/// Keying on imported export `DefId`s ensures a same-spelled local annotation
/// class never inherits an imported contract's stage entry-point status.
fn collect_stage_entry_contracts(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    annotation_bindings: &BTreeMap<String, BTreeSet<String>>,
) -> FxHashSet<radix_hir::DefId> {
    let mut stage_contracts = FxHashSet::default();
    if annotation_bindings.is_empty() {
        return stage_contracts;
    }
    for item in &hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let Some(specifier) = interner.strings().get(import.path.0 as usize) else {
            continue;
        };
        for import_item in &import.items {
            if import.selective {
                let canonical =
                    resolver.imported_export_canonical_name(import.path, import_item.name);
                let Some(member_name) = interner.strings().get(canonical.0 as usize) else {
                    continue;
                };
                if annotation_bindings
                    .get(&format!("{specifier}.{member_name}"))
                    .is_some_and(|spellings| {
                        spellings
                            .iter()
                            .any(|spelling| is_stage_entry_binding(spelling))
                    })
                {
                    stage_contracts.insert(import_item.def_id);
                    if let Some(struct_def) = resolver
                        .selective_import_type(import_item.def_id)
                        .and_then(|ty| struct_def_of_type(types, ty))
                    {
                        stage_contracts.insert(struct_def);
                    }
                }
                continue;
            }
            let namespace = import_item.alias.unwrap_or(import_item.name);
            for export in resolver.imported_file_type_exports(namespace) {
                let canonical = resolver.imported_export_canonical_name(namespace, export.member);
                let Some(member_name) = interner.strings().get(canonical.0 as usize) else {
                    continue;
                };
                if annotation_bindings
                    .get(&format!("{specifier}.{member_name}"))
                    .is_some_and(|spellings| {
                        spellings
                            .iter()
                            .any(|spelling| is_stage_entry_binding(spelling))
                    })
                {
                    stage_contracts.insert(export.def_id);
                }
            }
        }
    }
    stage_contracts
}
