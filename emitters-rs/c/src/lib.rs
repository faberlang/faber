//! HIR-to-C source emission for one analyzed module at a time.
//!
//! This leaf owns C naming, type representations, runtime requirements, and translation-unit
//! assembly. It consumes analyzed HIR directly, not MIR: a traversable HIR tree alone does not
//! establish the semantic facts required here. It does not analyze source, resolve package imports,
//! write files, or invoke a C compiler. `radix-module` codegen dispatch supplies checked HIR and
//! display tokens; the C builder in `radix-program/src/c.rs` supplies cross-module call facts and
//! coordinates package emission.
//!
//! HIR, type IDs, definition IDs, symbols, and installed import facts must belong to the same
//! analysis and its matching arenas. Construction does not certify that invariant. The entry
//! points reject recovery expressions, and unsupported forms return structured `CodegenError`
//! values rather than partial output; diagnostic rendering belongs to the caller. This is not a
//! complete HIR validator or a replacement for the driver's shared target gates.
//!
//! Emission first collects declarations, then writes bodies and discovers synthesized helpers.
//! Fixed-lane vector typedefs are collected before lane helpers; vector values are inline C structs
//! and need no arena. Allocation discovered in a first pass makes `Codegen::generate` repeat
//! emission with a hidden arena parameter. Package callers must coordinate that decision across all
//! translation units; `generate_package_unit` exposes the discovery result without automatically
//! repeating the pass.
//!
//! When the module or package uses an arena, per-function arena elision omits the hidden
//! `faber_arena *faber_a` parameter from every settled-static same-module function and method
//! (both explicitly authored `static` and same-module inferred `static`) and from their direct
//! call sites. Cross-module exports and imports decide strictly from the explicit
//! `InterfaceCallable.is_static` signature flag (never cross-module body inference): an unmarked
//! `@ public` export inferred `static` emits an internal arena-elided `static` implementation and
//! a thin external-linkage wrapper that discards `faber_a`, while same-module direct calls and
//! thunks target the internal arena-elided body. The first-class function-value ABI
//! (`func_code_type`, closure signatures, and `function_thunk` signatures) stays module-uniform
//! and retains the `faber_arena *` parameter whenever the module enables the arena; settled-static
//! closures and thunks targeting static functions discard `faber_a` and never dereference it, so
//! indirect calls from a static body safely pass `NULL` in that uniform slot. Per-value static
//! function-pointer ABI specialization is a deliberate limitation kept out of this module-uniform
//! value carrier.
//!
//! A library module omits `main` and rejects constants needing run-time initialization. Otherwise
//! `main` owns the root arena when one is required; absent entry HIR emits a program that traps.
//!
//! Output uses the header-only runtime in `runtime/c/faber.h`, selected by `helpers`, plus
//! program-specific declarations and synthesized functions. Reached imports receive `extern`
//! prototypes; non-exported source functions have internal linkage. Downstream builds must provide
//! the runtime include directory and support GNU statement expressions and `__int128`; successful
//! emission is not a host-compilation or execution proof. Exact integer intermediates and checked
//! stores are implemented jointly by `numeric`, `expr`, and that runtime. `items` and `genus` own
//! declarations; `expr` and `stmt` own executable text. All emitter state is in memory and fresh
//! for each emission pass.

mod borrow;
mod cli;
mod closure;
mod conversio;
mod copy;
mod display;
mod enumeration;
mod error;
mod expr;
mod float;
mod generator;
mod genus;
mod grid;
mod helpers;
mod host_worker_count;
mod instance;
mod interval;
mod items;
mod lane_kernel;
mod leaf_routes;
mod list;
mod map;
mod matrix;
mod names;
mod numeric;
mod option;
mod range;
mod record_tensor;
mod regex;
mod set;
mod static_stack;
mod stmt;
mod switch;
mod tensor;
mod valor;
mod vector;

pub use cli::{CliPlan, build_cli_plan};
pub use host_worker_count::with_host_worker_count;

/// Shared C export-symbol spelling, also used by package import resolution.
///
/// See `sanitize_export_name` in `items.rs` for the prefix and replacement policy. This re-export
/// does not add collision detection; exporters and importers must agree on the resulting symbol.
pub use items::sanitize_export_name;
mod text;
mod textops;
mod trap;
mod ty;

use crate::error::{not_yet, unsupported};
use crate::helpers::Support;
use crate::items::{Function, Returns};
use crate::names::Namer;
use crate::ty::{Elem, Ty, classify};
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::names::{DisplayTokens, NameCatalog};
use radix_codegen_shared::{Codegen, CodegenError};
use radix_hir::{
    DefId, HirBinOp, HirExpression, HirExpressionKind, HirFunction, HirId, HirModule, HirUnOp,
};
use radix_lexer::Interner;
use radix_types::TypeTable;
use std::fmt::Write as _;

impl Emitter<'_> {
    pub(crate) fn type_view(&self) -> crate::ty::TypeView<'_> {
        let view = crate::ty::TypeView::new(self.types, self.instances);
        match self.subst.as_deref() {
            Some(subst) => view.substituted(subst),
            None => view,
        }
    }

    /// Install the substitution of an instance method's layout, or clear it.
    /// The enclosing pass aborts on emission errors, so no later pass sees it.
    /// A call-discovered generic function instance carries its own substitution,
    /// keyed by the same synthetic identity space.
    pub(crate) fn enter_instance(&mut self, instance: Option<DefId>) {
        self.subst = instance.and_then(|id| {
            self.function_substs
                .get(&id)
                .cloned()
                .or_else(|| self.instances.subst(id).map(<[_]>::to_vec))
        });
    }
}

/// Owned source artifact from the C implementation of `Codegen`.
///
/// Carries source only, not a compiled program or a copy of the runtime header.
#[derive(Debug, Clone)]
pub struct COutput {
    /// Complete generated C translation unit, including any runtime include directives.
    ///
    /// The consumer must make the referenced runtime headers available to its C compiler.
    pub code: String,
}

/// One parameter of an imported namespace function, expressed in the importer's type arena.
///
/// The package caller must preserve declaration order and translate exported type identities into
/// this arena. These facts are classified when a call is emitted, not when they are installed.
#[derive(Debug, Clone)]
pub struct CImportedParam {
    /// Resolved parameter type in the `TypeTable` supplied for the importing module.
    /// Borrowed scalar parameters must retain the reference type used by `classify_ref`.
    pub ty: radix_types::TypeId,
    /// Declared access mode. `Ref` and `MutRef` pass scalar references by cell address;
    /// already-shared tensor/list/text handles retain their ordinary carrier.
    pub mode: radix_types::SemanticParamMode,
    /// Whether the declaration permits omission. Currently `true` rejects every imported call,
    /// even one supplying the argument: cross-module defaults and optional slots are not emitted.
    pub optional: bool,
}

/// Resolved call surface of a namespace function defined in another translation unit.
///
/// The package caller resolves the use site and supplies types in the importer's arena. The C
/// symbol must agree with the exporting definition and be unique across the linked program.
/// Installation does not validate or resolve these facts. Facts sharing a C symbol must describe
/// the same signature: prototypes are deduplicated by symbol and keep the first reached signature,
/// without comparing later facts. At a reached call, the leaf rejects unsupported signatures,
/// including error channels, optional parameters, and genus-bearing parameter or return classes;
/// unused facts do not undergo those signature checks.
#[derive(Debug, Clone)]
pub struct CImportedFunction {
    /// Exact C symbol of the exporting definition, normally produced by `sanitize_export_name`.
    /// Used verbatim in calls and prototypes; the caller must supply a valid C identifier.
    pub c_name: String,
    /// Parameters in declaration order; empty means no source arguments.
    pub params: Vec<CImportedParam>,
    /// Resolved return type in the importer's arena, or `None` for no result.
    /// `Some` of a void, none, or never type is also classified as no C result.
    pub ret: Option<radix_types::TypeId>,
    /// Declared alternate-exit payload in the importer's arena; `None` means no error channel.
    /// Any `Some` currently rejects a reached imported call.
    pub err: Option<radix_types::TypeId>,
    /// Explicit cross-module `static` (`generis`) flag from `InterfaceCallable.is_static`.
    /// When `true`, the exporting definition omits `faber_arena *` and direct calls omit `faber_a`.
    pub is_static: bool,
    /// Named rejection to return before signature classification, for example an async,
    /// generator, or generic export. `None` permits the remaining subset checks, not all calls.
    pub unsupported_reason: Option<&'static str>,
}

/// Source and allocation discovery from one package emission pass.
///
/// This can be provisional source: when emitted with `arena = false` and allocation is discovered,
/// the caller must discard it and repeat emission with the arena enabled across the package.
#[derive(Debug, Clone)]
pub struct CPackageUnit {
    /// Generated translation-unit text for the arena choice supplied to this pass.
    /// It is not ready for compilation if allocation was discovered with the arena disabled.
    pub code: String,
    /// Whether any requested runtime facility is classified as allocating.
    /// This is discovery, not the chosen signature shape: it can be `false` even when the caller
    /// forced arena parameters, or `true` while a discovery pass has not yet added them.
    pub allocates: bool,
}

/// Reusable C emission configuration for one coherent analyzed module.
///
/// Retains the name catalog and package facts, not generated text or typechecking results. Each
/// emission creates fresh mutable state, so discovery passes do not leak names or requirements
/// into later passes. Use the same HIR identities and interner used by `new` on every call.
/// The name catalog is a construction-time snapshot: rebuild this context if declaration symbols
/// or binding kinds change. The borrowed interner must outlive this context; setters replace facts
/// without validating them.
pub struct CCodegen<'a> {
    /// Declaration spellings, lexical binding kinds, and installed runtime display words.
    names: NameCatalog<'a>,
    /// Namespace call facts keyed by importer-local receiver definition and member symbol.
    /// Empty by default; even installing an empty map turns package mode on.
    imported_functions: handroll::FxHashMap<(DefId, radix_lexer::Symbol), CImportedFunction>,
    /// Import bindings whose member reads must refuse by name (constants,
    /// classes, anything this subset does not carry across units).
    module_bindings: handroll::FxHashSet<DefId>,
    /// This unit's exported function spellings; they define with external
    /// linkage so importer translation units can call them.
    exported_functions: handroll::FxHashSet<String>,
    /// Emit a library unit: no entry, no `main`, nothing to run.
    module_only: bool,
    /// Package admission rules are enabled, independently of whether the fact tables are empty.
    package_mode: bool,
    /// The analyzed CLI program's plan, when emission drives a CLI entry.
    cli: Option<crate::cli::CliPlan>,
    /// Expression IDs whose values are discarded by authored wildcard/name-hole bindings.
    discard_binding_exprs: FxHashSet<HirId>,
    /// Semantic word-division route rows keyed by binary-expression identity.
    word_routes: FxHashMap<HirId, radix_hir::WordRouteFact>,
    /// Same-module function and struct-method `DefId`s settled as `static` (`generis`)
    /// by `radix_semantic::passes::callable_discipline`.
    static_functions: FxHashSet<DefId>,
    /// Closure expression `HirId`s settled as `static` (`generis`) by
    /// `radix_semantic::passes::callable_discipline`.
    static_closures: FxHashSet<HirId>,
}

impl<'a> CCodegen<'a> {
    /// Collect declaration names and binding kinds from one analyzed module and its interner.
    ///
    /// HIR symbols must belong to `interner`. This does not typecheck or validate the module.
    /// Package facts start empty, package/module-only modes start disabled, and display tokens
    /// start as Latin until `set_display_tokens` replaces them. No files or locale packs are read.
    #[must_use]
    pub fn new(hir: &'a HirModule, interner: &'a Interner) -> Self {
        Self {
            names: NameCatalog::new(hir, interner),
            imported_functions: handroll::FxHashMap::default(),
            module_bindings: handroll::FxHashSet::default(),
            exported_functions: handroll::FxHashSet::default(),
            module_only: false,
            package_mode: false,
            cli: None,
            discard_binding_exprs: FxHashSet::default(),
            word_routes: FxHashMap::default(),
            static_functions: FxHashSet::default(),
            static_closures: FxHashSet::default(),
        }
    }

    /// Replace the words used to display booleans and none values at run time.
    ///
    /// Supply the analyzed module's `DisplayTokens`; no locale selection or consistency check
    /// happens here. Source identifier spellings and package mode are unchanged. Tokens are escaped
    /// when used in generated literals, so an unsupported payload can fail emission later.
    pub fn set_display_tokens(&mut self, tokens: DisplayTokens) {
        self.names.set_display_tokens(tokens);
    }

    /// Install expression IDs for authored wildcard/name-hole bindings.
    ///
    /// The lowering sidecar records these expressions outside executable HIR. C effect-position
    /// emission uses the IDs to evaluate and discard the initializer instead of rejecting it as
    /// an unsupported bare value expression. IDs must belong to this codegen module's HIR.
    pub fn set_discard_binding_exprs(&mut self, exprs: impl IntoIterator<Item = HirId>) {
        self.discard_binding_exprs = exprs.into_iter().collect();
    }

    /// Install semantic word-division routes for this module's typed HIR.
    ///
    /// The IDs and facts must belong to the HIR and type arena used for emission. This method
    /// copies only the rows supplied; it does not infer a route from operand types or validate
    /// that a row names a division expression.
    pub fn set_word_routes(
        &mut self,
        routes: impl IntoIterator<Item = (HirId, radix_hir::WordRouteFact)>,
    ) {
        self.word_routes = routes.into_iter().collect();
    }

    /// Install settled same-module `static` (`generis`) function and method `DefId`s.
    ///
    /// IDs must belong to this module's HIR. Under the arena ABI, matching callables emit
    /// arena-free bodies with no `faber_arena *faber_a` parameter. Exported callables follow
    /// their authored `is_static` flag on the external C symbol so they agree with
    /// `InterfaceCallable.is_static`; unmarked exports inferred `static` emit an internal
    /// arena-elided body plus a thin external wrapper that discards `faber_a`.
    pub fn set_static_functions(&mut self, defs: impl IntoIterator<Item = DefId>) {
        self.static_functions = defs.into_iter().collect();
    }

    /// Install settled `static` (`generis`) closure expression `HirId`s.
    ///
    /// Matching closures retain the module-uniform function-value signature (`faber_arena *faber_a`)
    /// but emit arena-free bodies that discard `faber_a` so indirect calls from static callers
    /// safely pass `NULL`.
    pub fn set_static_closures(&mut self, closures: impl IntoIterator<Item = HirId>) {
        self.static_closures = closures.into_iter().collect();
    }

    /// Replace namespace call facts keyed by receiver `DefId` and member `Symbol` in this module.
    ///
    /// The caller must resolve imports, translate signature types into the importing arena, and
    /// agree on C symbols with exporters. No filesystem lookup or signature validation occurs.
    /// Even an empty map enables package mode, admitting relative local import declarations;
    /// library and target-native imports remain unsupported. All supplied C symbols are reserved
    /// before local names are claimed, including symbols of facts no emitted call reaches.
    pub fn set_imported_functions(
        &mut self,
        imports: handroll::FxHashMap<(DefId, radix_lexer::Symbol), CImportedFunction>,
    ) {
        self.package_mode = true;
        self.imported_functions = imports;
    }

    /// Replace the set of importer-local namespace bindings whose members must be rejected.
    ///
    /// Use this for namespaces whose members are not supported cross-module functions, such as
    /// exported constants or classes. Enables package mode even for an empty set. An installed
    /// function fact is checked before this fallback refusal at a namespace method call.
    pub fn set_module_bindings(&mut self, bindings: handroll::FxHashSet<DefId>) {
        self.package_mode = true;
        self.module_bindings = bindings;
    }

    /// Replace this module's exported function names using their exact source spellings.
    ///
    /// Enables package mode even for an empty set. Matching top-level functions use external
    /// linkage and the fixed `sanitize_export_name` spelling; non-exported bodies remain `static`.
    /// Unknown spellings are not diagnosed. The caller must prevent cross-module symbol
    /// collisions; a collision while claiming a fixed local export symbol rejects emission.
    pub fn set_exported_functions(&mut self, exports: handroll::FxHashSet<String>) {
        self.package_mode = true;
        self.exported_functions = exports;
    }

    /// Choose whether subsequent passes emit a library translation unit without `main`.
    ///
    /// When enabled, entry execution is skipped and run-time constant initializers are rejected
    /// because this file has no entry in which to run them. Entry annotation checks still apply;
    /// async entries use the normal C `main` ABI when an entry is emitted. Setting `true` enables
    /// package mode; setting `false` does not reset package mode.
    pub fn set_module_only(&mut self, module_only: bool) {
        if module_only {
            self.package_mode = true;
        }
        self.module_only = module_only;
    }

    /// Enable package admission rules without installing imports or exports.
    ///
    /// This admits relative imports on an entry module with no package facts of its own.
    /// It does not enable module-only mode, resolve imports, or choose an arena ABI.
    pub fn set_package_emission(&mut self) {
        self.package_mode = true;
    }

    /// Emit one translation unit using the caller's package-wide arena choice.
    ///
    /// `hir` and `types` must match the catalog and importer-local facts installed on this context.
    /// Semantic checking and shared target admission must already have succeeded. This entry
    /// point rejects recovery HIR but does not run the driver's other shared gates or enable
    /// package mode automatically. It borrows inputs and returns owned source without I/O.
    ///
    /// `arena = true` adds the hidden arena parameter even if this module does not allocate.
    /// With `false`, inspect [`CPackageUnit::allocates`]: if any package module reports `true`,
    /// discard discovery output and re-emit every module with `true` so cross-module ABIs agree.
    /// This method does not repeat emission or check agreement with other modules itself. The
    /// allocation flag is conservative helper discovery, not a reachability analysis: even an
    /// uncalled emitted body can require the arena. A failed pass leaves this configuration usable
    /// for another call, because its mutable emitter state is discarded.
    ///
    /// # Errors
    ///
    /// Returns `CodegenError` for recovery expressions, unsupported HIR or types, missing required
    /// semantic facts, invalid call surfaces, or run-time initializers in module-only mode. Leaf
    /// subset errors carry `c_target_unsupported`; shared recovery errors retain their own facts.
    /// No partial source is returned and diagnostics are not rendered here.
    ///
    /// # Panics
    ///
    /// Symbol or type lookup can panic for IDs outside the originating interner or type arena.
    /// Arena coherence is a caller precondition, not established by the recovery-expression check.
    pub fn generate_package_unit(
        &self,
        hir: &HirModule,
        types: &TypeTable,
        arena: bool,
    ) -> Result<CPackageUnit, CodegenError> {
        radix_codegen_shared::reject_hir_errors(hir)?;
        let (code, allocates) = self.emit(hir, types, arena)?;
        Ok(CPackageUnit { code, allocates })
    }

    /// Install the CLI plan subsequent passes emit around.
    ///
    /// The plan's def ids and field classes come from the caller, which
    /// resolves commands against this module's own items and classifies the
    /// CLI value vocabulary. Emission then always runs with the arena ABI:
    /// the generated parsers allocate.
    pub fn set_cli_plan(&mut self, plan: cli::CliPlan) {
        self.cli = Some(plan);
    }

    /// Emit a CLI entry translation unit with the arena ABI the generated
    /// parsers rely on.
    ///
    /// # Errors
    ///
    /// Propagates the emission errors of the single pass; no partial source.
    ///
    /// # Panics
    ///
    /// Symbol or type lookup can panic for IDs outside the originating
    /// interner or type arena.
    pub fn generate_cli_unit(
        &self,
        hir: &HirModule,
        types: &TypeTable,
    ) -> Result<COutput, CodegenError> {
        radix_codegen_shared::reject_hir_errors(hir)?;
        let (code, _) = self.emit(hir, types, true)?;
        Ok(COutput { code })
    }
}

impl Codegen for CCodegen<'_> {
    /// Owned C source after automatic single-module arena discovery.
    type Output = COutput;

    /// Emit the configured module, repeating with arena parameters if allocation is discovered.
    ///
    /// Uses the interner retained by `new`, not the trait's interner argument. All arguments must
    /// still describe that same analysis. Package callers coordinating several files should use
    /// `generate_package_unit` instead of making independent ABI decisions through this method.
    ///
    /// # Errors
    ///
    /// Propagates the recovery and subset errors of either emission pass without partial output.
    ///
    /// # Panics
    ///
    /// Out-of-range symbols or type IDs can panic during lookup in the retained interner or
    /// supplied type arena.
    fn generate(
        &self,
        hir: &HirModule,
        types: &TypeTable,
        _interner: &Interner,
    ) -> Result<COutput, CodegenError> {
        // A program that never allocates keeps signatures without the arena.
        // Whether it allocates is known only after emission, so a program
        // that does is emitted a second time with the arena threaded through.
        let unit = self.generate_package_unit(hir, types, false)?;
        let code = if unit.allocates {
            self.generate_package_unit(hir, types, true)?.code
        } else {
            unit.code
        };
        Ok(COutput { code })
    }
}

/// Whether the C leaf has a lowering for one form recognized by the shared
/// shaped-lift policy. Float tensor arithmetic, integer-element lifts under the
/// store-time range rule, numeric comparisons, elementwise extrema, fixed-vector operators, boolean-mask tensor select with
/// numeric or boolean results, `vel` over a nullable-element tensor, and whole
/// numeric and boolean tensor and matrix equality fit the current C carrier
/// operations; every other classified shape remains a shared-issue refusal at
/// the emitter boundary.
fn c_supports_shaped_lift(types: &TypeTable, interner: &Interner, expr: &HirExpression) -> bool {
    let class = |expr: &HirExpression| expr.ty.and_then(|ty| classify(types, ty).ok());
    let is_float_tensor = |element: crate::ty::TensorElem| {
        matches!(
            element,
            crate::ty::TensorElem::Float | crate::ty::TensorElem::Float32
        )
    };
    let is_integer_tensor = |element: crate::ty::TensorElem| {
        matches!(
            element,
            crate::ty::TensorElem::Int
                | crate::ty::TensorElem::Sized(_)
                | crate::ty::TensorElem::Modular(_)
        )
    };
    let is_integer_scalar = |scalar: Ty| matches!(scalar, Ty::Int | Ty::Sized(_) | Ty::Modular(_));
    let is_lift_arithmetic = |op: &HirBinOp| {
        matches!(
            op,
            HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::Mul
                | HirBinOp::Div
                | HirBinOp::Mod
                | HirBinOp::TrueDiv
                | HirBinOp::Hadamard
                | HirBinOp::HadamardDiv
        )
    };
    let is_comparison = |op: &HirBinOp| {
        matches!(
            op,
            HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
        )
    };
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs) => {
            let (left, right) = (class(lhs), class(rhs));
            match (left, right) {
                (Some(Ty::Tensor(crate::ty::TensorElem::Opt)), Some(scalar)) => {
                    // `vel singula` over a nullable-element tensor fills every
                    // none cell with an integer scalar; the result is a tensor
                    // of that payload class. A float payload stays a refusal.
                    matches!(op, HirBinOp::Coalesce)
                        && scalar == Ty::Int
                        && matches!(class(expr), Some(Ty::Tensor(crate::ty::TensorElem::Int)))
                }
                (Some(Ty::Tensor(a)), Some(Ty::Tensor(b))) => {
                    (a == b
                        && (is_float_tensor(a)
                            || is_integer_tensor(a)
                            || a == crate::ty::TensorElem::Bool)
                        && matches!(
                            op,
                            HirBinOp::Eq
                                | HirBinOp::StrictEq
                                | HirBinOp::NotEq
                                | HirBinOp::StrictNotEq
                        ))
                        || (a == crate::ty::TensorElem::Bool
                            && b == a
                            && matches!(op, HirBinOp::And | HirBinOp::Or))
                        || (a == b
                            && is_float_tensor(a)
                            && (is_comparison(op)
                                || matches!(
                                    op,
                                    HirBinOp::Add
                                        | HirBinOp::Sub
                                        | HirBinOp::Hadamard
                                        | HirBinOp::HadamardDiv
                                )))
                        || (is_integer_tensor(a)
                            && is_integer_tensor(b)
                            && (is_lift_arithmetic(op) || is_comparison(op)))
                }
                (Some(Ty::Tensor(element)), Some(scalar))
                | (Some(scalar), Some(Ty::Tensor(element))) => {
                    (element == crate::ty::TensorElem::Bool
                        && scalar == Ty::Bool
                        && matches!(op, HirBinOp::And | HirBinOp::Or))
                        || (is_float_tensor(element)
                            && matches!(
                                (element, scalar),
                                (crate::ty::TensorElem::Float, Ty::Float)
                                    | (crate::ty::TensorElem::Float32, Ty::Float32)
                            )
                            && (is_comparison(op)
                                || matches!(
                                    op,
                                    HirBinOp::Add
                                        | HirBinOp::Sub
                                        | HirBinOp::Mul
                                        | HirBinOp::Div
                                        | HirBinOp::TrueDiv
                                )))
                        || (is_integer_tensor(element)
                            && is_integer_scalar(scalar)
                            && (is_lift_arithmetic(op) || is_comparison(op)))
                }
                (
                    Some(Ty::Matrix(a, rows, columns)),
                    Some(Ty::Matrix(b, other_rows, other_columns)),
                ) => {
                    a == b
                        && rows == other_rows
                        && columns == other_columns
                        && matches!(
                            op,
                            HirBinOp::Eq
                                | HirBinOp::StrictEq
                                | HirBinOp::NotEq
                                | HirBinOp::StrictNotEq
                        )
                }
                (Some(Ty::Vector(..)), _) | (_, Some(Ty::Vector(..))) => matches!(
                    op,
                    HirBinOp::Add
                        | HirBinOp::Sub
                        | HirBinOp::Mul
                        | HirBinOp::Div
                        | HirBinOp::Mod
                        | HirBinOp::TrueDiv
                        | HirBinOp::Hadamard
                        | HirBinOp::HadamardDiv
                        | HirBinOp::ApproxEq
                        | HirBinOp::ApproxNotEq
                        | HirBinOp::Lt
                        | HirBinOp::Gt
                        | HirBinOp::LtEq
                        | HirBinOp::GtEq
                        | HirBinOp::And
                        | HirBinOp::Or
                ),
                _ => false,
            }
        }
        HirExpressionKind::Unary(op, operand) => match class(operand) {
            Some(Ty::Tensor(element)) => {
                (*op == HirUnOp::Neg && is_integer_tensor(element))
                    || (*op == HirUnOp::Not && element == crate::ty::TensorElem::Bool)
            }
            Some(Ty::Vector(element, _)) => match op {
                HirUnOp::Neg => true,
                HirUnOp::Not => element == crate::ty::TensorElem::Bool,
                HirUnOp::BitNot => false,
            },
            _ => false,
        },
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch: None,
            else_block: Some(else_block),
        } => {
            let statements_free =
                |block: &radix_hir::HirBlock| block.statements.is_empty() && block.expr.is_some();
            match class(cond) {
                Some(Ty::Vector(crate::ty::TensorElem::Bool, width)) => {
                    let Some(Ty::Vector(_, result_width)) = class(expr) else {
                        return false;
                    };
                    width == result_width
                        && statements_free(then_block)
                        && statements_free(else_block)
                }
                Some(Ty::Tensor(crate::ty::TensorElem::Bool)) => {
                    // Elementwise select: a float or integer result tensor with
                    // tensor branches of the same element, or element scalars;
                    // a boolean result with boolean branches lifts the same way.
                    let Some(Ty::Tensor(result)) = class(expr) else {
                        return false;
                    };
                    let numeric_result = matches!(
                        result,
                        crate::ty::TensorElem::Float | crate::ty::TensorElem::Float32
                    ) || is_integer_tensor(result);
                    let bool_result = result == crate::ty::TensorElem::Bool;
                    let branch = |arm: Option<&HirExpression>| match arm.and_then(class) {
                        Some(Ty::Tensor(element)) => element == result,
                        Some(scalar) if bool_result => scalar == Ty::Bool,
                        Some(scalar)
                            if matches!(
                                result,
                                crate::ty::TensorElem::Float | crate::ty::TensorElem::Float32
                            ) =>
                        {
                            scalar == result.ty()
                        }
                        Some(scalar) => is_integer_scalar(scalar),
                        None => false,
                    };
                    (numeric_result || bool_result)
                        && branch(then_block.expr.as_deref())
                        && branch(else_block.expr.as_deref())
                        && statements_free(then_block)
                        && statements_free(else_block)
                }
                _ => false,
            }
        }
        HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
            matches!(interner.resolve(*method), "maximus" | "minimus")
                && args.len() == 1
                && (matches!(class(receiver), Some(Ty::Vector(..))) || {
                    // Elementwise tensor extrema: an integer tensor against an integer
                    // tensor of any width or an integer scalar, or a float tensor
                    // against its own element or a scalar of that width; the result
                    // stays a tensor of the same family.
                    match (class(receiver), class(expr), class(&args[0].expr)) {
                        (
                            Some(Ty::Tensor(element)),
                            Some(Ty::Tensor(result)),
                            Some(Ty::Tensor(peer)),
                        ) => {
                            (is_integer_tensor(element)
                                && is_integer_tensor(result)
                                && is_integer_tensor(peer))
                                || (is_float_tensor(element)
                                    && element == result
                                    && peer == element)
                        }
                        (Some(Ty::Tensor(element)), Some(Ty::Tensor(result)), Some(scalar)) => {
                            (is_integer_tensor(element)
                                && is_integer_tensor(result)
                                && is_integer_scalar(scalar))
                                || (is_float_tensor(element)
                                    && element == result
                                    && matches!(
                                        (element, scalar),
                                        (crate::ty::TensorElem::Float, Ty::Float)
                                            | (crate::ty::TensorElem::Float32, Ty::Float32)
                                    ))
                        }
                        _ => false,
                    }
                })
        }
        _ => false,
    }
}

/// Collect candidate namespace function calls for package import resolution.
///
/// Reports every HIR method call whose receiver is a bare `Path`, including paths to ordinary
/// locals and parameters, not only import bindings. The caller's resolver must filter candidates
/// and construct [`CImportedFunction`] facts; this walk performs no name or type lookup.
///
/// Pairs are receiver `DefId` and member `Symbol` in `hir`'s identity space. Results follow first
/// encounter in HIR visitor order, with duplicate pairs removed; an empty vector means there were
/// no matching call shapes. Field reads and calls through more complex receivers are not reported.
/// The visitor descends into nested bodies, including uncalled functions and closure bodies; the
/// result is a syntactic candidate set, not a set of runtime-reachable imports. The HIR is borrowed
/// and no I/O occurs.
#[must_use]
pub fn namespace_function_uses(hir: &HirModule) -> Vec<(DefId, radix_lexer::Symbol)> {
    use radix_hir::{
        HirExpressionKind,
        visit::{HirVisitor, walk_program},
    };
    // Keep encounter order separately from membership: package resolution needs one row per
    // candidate without depending on hash iteration order.
    #[derive(Default)]
    struct Reads {
        uses: Vec<(DefId, radix_lexer::Symbol)>,
        seen: handroll::FxHashSet<(DefId, radix_lexer::Symbol)>,
    }
    impl HirVisitor for Reads {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if let HirExpressionKind::MethodCall(receiver, method, ..) = &expr.kind
                && let HirExpressionKind::Path(binding) = receiver.kind
                && self.seen.insert((binding, *method))
            {
                self.uses.push((binding, *method));
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut reads = Reads::default();
    walk_program(&mut reads, hir);
    reads.uses
}

impl CCodegen<'_> {
    /// Run emission with fresh names, support requirements, and synthesized-function queues.
    /// Configuration is copied into pass-local state; errors discard that state's partial text.
    fn emit(
        &self,
        hir: &HirModule,
        types: &TypeTable,
        arena: bool,
    ) -> Result<(String, bool), CodegenError> {
        radix_codegen_shared::reject_space_loop(hir, types, radix_target::Target::HirC)?;
        radix_codegen_shared::reject_complex_type(
            types,
            radix_codegen_shared::unsupported::Target::HirC,
        )?;
        radix_codegen_shared::reject_param_float_type(
            types,
            radix_codegen_shared::unsupported::Target::HirC,
        )?;
        radix_codegen_shared::reject_param_decimal_type(
            types,
            radix_codegen_shared::unsupported::Target::HirC,
        )?;
        radix_codegen_shared::reject_emitter_owned_tensor_lift(
            hir,
            types,
            self.names.interner(),
            radix_codegen_shared::unsupported::Target::HirC,
            |expr| c_supports_shaped_lift(types, self.names.interner(), expr),
        )?;
        // The instance arena is complete before declaration collection or expression typing.
        let instances = instance::InstanceTable::collect(hir, types)?;
        self.build_emitter(hir, types, &instances, arena)
            .program(hir)
    }

    pub(crate) fn build_emitter<'b>(
        &'b self,
        hir: &HirModule,
        types: &'b TypeTable,
        instances: &'b instance::InstanceTable,
        arena: bool,
    ) -> Emitter<'b> {
        let function_instance_floor = hir
            .items
            .iter()
            .map(|item| item.def_id.0)
            .max()
            .unwrap_or(0);
        // Boxing a captured `mut` local changes its declaration, so the decision is made
        // before any body (and therefore any declaration) is emitted.
        let captured_cells = closure::closure_captured_defs(hir);
        Emitter {
            names: &self.names,
            types,
            instances,
            subst: None,
            scope: Namer::program_scope(),
            items_scope: Namer::program_scope(),
            locals: FxHashMap::default(),
            async_arg_overrides: FxHashMap::default(),
            range_bounds: FxHashMap::default(),
            functions: FxHashMap::default(),
            scalar_helpers: FxHashMap::default(),
            generator_functions: hir
                .items
                .iter()
                .filter_map(|item| match &item.kind {
                    radix_hir::HirItemKind::Function(function) if function.is_generator => {
                        Some(item.def_id)
                    }
                    _ => None,
                })
                .collect(),
            called: FxHashSet::default(),
            current: None,
            entry_args: None,
            uses_args: false,
            fac_exits: Vec::new(),
            carried: Vec::new(),
            unbounded_literals: false,
            support: Support::default(),
            depth: 0,
            loops: 0,
            returns: Returns::Main,
            temps: 0,
            grid_reduction_seq: 0,
            lane_kernel_seq: 0,
            lane_exit: None,
            lane_exit_seq: 0,
            lane_store_log: None,
            lane_slice_views: FxHashMap::default(),
            lane_fault_class: None,
            lane_kernel_helpers: Vec::new(),
            arena,
            static_functions: self.static_functions.clone(),
            static_closures: self.static_closures.clone(),
            in_static_closure: false,
            allow_static_stack: false,
            current_sret: None,
            fn_stack_decls: Vec::new(),
            stmt_stack_decls: Vec::new(),
            sret_decls: Vec::new(),
            uses_sret_entry: false,
            uses_borrow_free: false,
            genera: FxHashMap::default(),
            genus_list_elements: FxHashSet::default(),
            vectors: std::collections::BTreeSet::new(),
            vector_shows: std::collections::BTreeSet::new(),
            matrices: std::collections::BTreeSet::new(),
            matrix_shows: std::collections::BTreeSet::new(),
            shows: Vec::new(),
            fprints: Vec::new(),
            copies: Vec::new(),
            generics: FxHashSet::default(),
            generic_functions: FxHashMap::default(),
            size_param_axes: FxHashMap::default(),
            creator_sizes: FxHashMap::default(),
            generic_instances: Vec::new(),
            generic_instance_names: FxHashMap::default(),
            function_substs: FxHashMap::default(),
            pending_function_instances: Vec::new(),
            function_instances: FxHashMap::default(),
            next_function_instance: instances.next_free().saturating_sub(1),
            function_instance_floor,
            variants: FxHashMap::default(),
            equals: Vec::new(),
            ref_params: FxHashSet::default(),
            closures: Vec::new(),
            grid_reduction_helpers: Vec::new(),
            thunks: Vec::new(),
            thunk_names: FxHashMap::default(),
            mutable_defs: FxHashSet::default(),
            captured_cells,
            captured_values: radix_hir::capture::CaptureFacts::for_module(hir).captured,
            text_literals: Vec::new(),
            text_literal_index: FxHashMap::default(),
            conversio_fault_statics: Vec::new(),
            conversio_fault_static_index: FxHashMap::default(),
            modular_mode: crate::expr::ModularMode::Plain,
            closure_seq: 0,
            channels: Vec::new(),
            channel_types: FxHashMap::default(),
            channel_handlers: FxHashSet::default(),
            imported_functions: self.imported_functions.clone(),
            module_bindings: self.module_bindings.clone(),
            exported_functions: self.exported_functions.clone(),
            module_only: self.module_only,
            package_mode: self.package_mode,
            console_bindings: FxHashSet::default(),
            used_imports: Vec::new(),
            used_import_names: FxHashSet::default(),
            cli: self.cli.clone(),
            discard_binding_exprs: self.discard_binding_exprs.clone(),
            word_routes: self.word_routes.clone(),
            cli_bindings: FxHashMap::default(),
            cli_entry_var: None,
            awaiting_async_function: None,
            frame: None,
            generator_frames: Vec::new(),
        }
    }
}

/// One imported function a written call reached, with its signature resolved
/// to this unit's C classes: the `extern` prototype the unit declares.
pub(crate) struct UsedImport {
    /// Exact external symbol, also used to deduplicate prototypes.
    pub(crate) c_name: String,
    /// Resolved class and whether the C storage is a pointer (a `ref`/`mut`
    /// scalar parameter).
    pub(crate) params: Vec<(Ty, bool)>,
    /// Classified C result, or `None` for `void`.
    pub(crate) ret: Option<Ty>,
    /// Whether this import's C ABI takes a leading `faber_arena *` parameter.
    pub(crate) takes_arena: bool,
    /// Caller-owned out-storage layout when an imported `static` function returns a pointer-backed aggregate.
    pub(crate) sret: Option<crate::static_stack::StaticSret>,
}

/// Mutable state owned by one emission pass, shared by the focused emitter modules.
///
/// Definition-keyed tables use module-local HIR identities; type classification uses the matching
/// arena. Text and helper queues are discarded on failure, never reused by another pass.
pub(crate) struct Emitter<'a> {
    /// Source spellings and runtime display tokens from the configured module.
    names: &'a NameCatalog<'a>,
    /// Semantic types referenced by this pass's HIR and imported signatures.
    types: &'a TypeTable,
    /// Concrete generic genus applications reached in the module's type arena.
    instances: &'a instance::InstanceTable,
    /// Substitution installed while an instance method's signature or body is
    /// classified; `None` outside one.
    subst: Option<Vec<(radix_lexer::Symbol, radix_types::TypeId)>>,
    /// Names claimed in the function being written; reset per function.
    scope: Namer,
    /// File-scope names: functions (`f_`) and constants (`k_`).
    items_scope: Namer,
    /// Locals, parameters and module constants, by definition. Definition
    /// ids are unique across the module, so one table serves every function.
    locals: FxHashMap<DefId, Local>,
    async_arg_overrides: FxHashMap<HirId, String>,
    /// Conservative `[lo, hi]` intervals for immutable range and wide inferred binders.
    range_bounds: FxHashMap<DefId, (i128, i128)>,
    /// All accepted same-module signatures, collected before constants and bodies are emitted.
    functions: FxHashMap<DefId, Function>,
    /// Verified scalar helper kernels, with whether each has a failure channel.
    scalar_helpers: FxHashMap<DefId, bool>,
    /// Same-module generator function identities, collected before signatures for body checks.
    generator_functions: FxHashSet<DefId>,
    /// Functions and methods some written call reaches; the rest are marked
    /// unused so `-Wunused-function` stays quiet.
    called: FxHashSet<DefId>,
    /// The function or method whose body is being written; `None` in `main`.
    current: Option<DefId>,
    /// The name the entry gives the program's arguments (`main args xs`).
    entry_args: Option<radix_lexer::Symbol>,
    /// The entry reads its arguments, so `main` takes `argc` and `argv`.
    uses_args: bool,
    /// Plain `fac` blocks being written: the loop depth they opened at, the
    /// label `rumpe` jumps to, and whether any `rumpe` did.
    fac_exits: Vec<(usize, String, bool)>,
    /// Carried-state reductions being written, innermost last.
    carried: Vec<crate::expr::carried::CarriedFrame>,
    /// A list literal is being written under `∷ list<T>`: it is growable
    /// whatever length its own type has.
    unbounded_literals: bool,
    /// Runtime includes and allocating facilities requested by declarations or generated bodies.
    support: Support,
    /// Nesting depth of the statement being written (a function body is 1).
    depth: usize,
    /// Enclosing loops of the statement being written.
    loops: usize,
    /// What `return` means in the body being written.
    returns: Returns,
    /// Sequencing temporaries claimed so far (`faber_t<n>`).
    temps: u32,
    /// Translation-unit-unique names for synthesized grid-term callbacks.
    grid_reduction_seq: u32,
    /// The chosen ABI includes hidden first parameter `faber_a` on generated program functions
    /// unless a callable is settled `static` and elides it. When `main` is emitted it owns the
    /// root arena; actual allocation discovery is in `support`.
    arena: bool,
    /// Same-module function and struct-method `DefId`s settled as `static` (`generis`).
    static_functions: FxHashSet<DefId>,
    /// Closure expression `HirId`s settled as `static` (`generis`).
    static_closures: FxHashSet<HirId>,
    /// `true` while emitting the body of a settled-static closure so `faber_a` is never used.
    in_static_closure: bool,
    /// The genera the program declares.
    genera: FxHashMap<DefId, crate::genus::Class>,
    /// The genera whose list families are required by a concrete list type.
    genus_list_elements: FxHashSet<DefId>,
    /// Synthesized callbacks for independently evaluated grid-reduction terms.
    grid_reduction_helpers: Vec<String>,
    /// Synthesized context typedefs and chunk callbacks for lane kernels on the chunk pool.
    lane_kernel_helpers: Vec<String>,
    /// While a lane-kernel callback is being written: the mutable tensor parameters the
    /// launch writes, each with its launch-local buffer ordinal. `None` outside one, so a
    /// nested function body never inherits the launch protocol.
    lane_store_log: Option<FxHashMap<DefId, u32>>,
    /// While a lane-kernel callback is being written: the range-bracket aliases its
    /// body binds, each with the base parameter and the coordinates its reads fold into.
    /// A view never outlives its callback.
    lane_slice_views: FxHashMap<DefId, crate::lane_kernel::LaneSliceView>,
    /// Error carrier expected by a lane callback while its body is emitted.
    lane_fault_class: Option<Ty>,
    /// Translation-unit-unique names for synthesized lane-kernel callbacks.
    lane_kernel_seq: u32,
    /// Active lane body, its unique exit label, and whether that label is used.
    lane_exit: Option<(*const radix_hir::HirBlock, u32, bool)>,
    lane_exit_seq: u32,
    /// The concrete fixed-lane vector struct families reached by signatures and expressions.
    pub(crate) vectors: std::collections::BTreeSet<(crate::ty::TensorElem, u8)>,
    /// Vector carrier families whose runner-style display helpers are needed.
    pub(crate) vector_shows: std::collections::BTreeSet<(crate::ty::TensorElem, u8)>,
    /// Fixed-shape floating matrix carrier families used by signatures and expressions.
    pub(crate) matrices: std::collections::BTreeSet<(crate::ty::TensorElem, u8, u8)>,
    /// Matrix carrier families whose runner-style display helpers are needed.
    pub(crate) matrix_shows: std::collections::BTreeSet<(crate::ty::TensorElem, u8, u8)>,
    /// Genera whose show function the program asked for, in request order.
    shows: Vec<DefId>,
    /// Genera whose arena-free `FILE *` streaming print helper was requested.
    fprints: Vec<DefId>,
    /// Genera whose copy function was requested; nested fields can append duplicate requests.
    copies: Vec<DefId>,
    /// Whether the current arena-elided body permits non-escaping stack-backed aggregates.
    allow_static_stack: bool,
    /// Caller-owned out-storage layout for the active settled-static function or closure return.
    current_sret: Option<crate::static_stack::StaticSret>,
    /// Function-frame automatic storage declarations hoisted above non-loop branches.
    fn_stack_decls: Vec<String>,
    /// Block-scoped automatic storage declarations collected while lowering the current statement.
    stmt_stack_decls: Vec<String>,
    /// Topological post-order list of `faber_sret_*` storage typedefs/helpers needed by this unit.
    sret_decls: Vec<crate::static_stack::SretDecl>,
    /// Whether any emitted body referenced `faber_sret_entry`/`faber_sret_find`/`faber_sret_is_borrowed`.
    pub(crate) uses_sret_entry: bool,
    /// Whether any emitted body attached `__attribute__((cleanup(faber_borrow_free)))`.
    pub(crate) uses_borrow_free: bool,
    /// Generic functions, skipped until a supported concrete instance is reached. Calls to
    /// declarations outside that subset are refused by name.
    generics: FxHashSet<DefId>,
    /// Generic declarations available for supported concrete call-site specialization.
    generic_functions: FxHashMap<DefId, HirFunction>,
    /// Per size-generic function, the `(argument, axis)` places that bind each
    /// size parameter; a call compares their run-time extents before it runs.
    size_param_axes: FxHashMap<DefId, Vec<Vec<(usize, usize)>>>,
    /// Size names for creators whose extents have no tensor argument witness.
    creator_sizes: FxHashMap<DefId, Vec<radix_lexer::Symbol>>,
    /// Prototypes and bodies of concrete generic instances discovered while writing calls.
    generic_instances: Vec<GenericInstance>,
    /// First generated C symbol for each declaration and concrete call type.
    generic_instance_names: FxHashMap<(DefId, radix_types::TypeId), String>,
    /// Substitution of each call-discovered generic function instance, by synthetic id.
    function_substs: FxHashMap<DefId, Vec<(radix_lexer::Symbol, radix_types::TypeId)>>,
    /// Generic function copies with a recorded signature whose bodies are still unwritten:
    /// `(synthetic identity, source declaration)`, drained after body emission.
    pending_function_instances: Vec<(DefId, DefId)>,
    /// Synthetic identity already claimed for each source function and concrete
    /// type-argument list, so repeated calls share one C copy.
    function_instances: FxHashMap<(DefId, Vec<radix_types::TypeId>), DefId>,
    /// Next free synthetic identity for call-discovered function instances, allocated downward.
    next_function_instance: u32,
    /// Largest real definition identity; synthetic function-instance allocation stays above it.
    function_instance_floor: u32,
    /// Each enumeration variant: the enumeration and its position.
    variants: FxHashMap<DefId, (DefId, usize)>,
    /// Enumerations whose structural equality function was asked for.
    equals: Vec<DefId>,
    /// `ref`/`mut` scalar parameters and arena-boxed captured bindings: the C
    /// storage is a pointer to the cell, so a body read and a body store go
    /// through it, and a matching call-site marker passes the caller's address.
    /// Definition ids are unique, so the set never needs clearing.
    ref_params: FxHashSet<DefId>,
    /// Non-capturing closures discovered while writing bodies, each waiting for
    /// its synthesized top-level C function (`closure::PendingClosure`).
    closures: Vec<closure::PendingClosure>,
    /// Prototype and definition of each thunk that lets a named function be a function value.
    thunks: Vec<(String, String)>,
    /// The thunk already synthesized for each named function used as a value.
    thunk_names: FxHashMap<DefId, String>,
    /// Locals declared `mut`: a closure only shares these through an arena cell, so the
    /// unconverted mutable capture (a loop binder) is refused. Definition ids are unique,
    /// so the set never needs clearing.
    mutable_defs: FxHashSet<DefId>,
    /// `mut` locals some closure captures, collected before any body is emitted. Their C
    /// declaration is an arena-allocated pointer cell and they join `ref_params`.
    captured_cells: FxHashSet<DefId>,
    /// All closure-captured definitions, including immutable values.
    captured_values: FxHashSet<DefId>,
    /// Text literals interned as they are met: the escaped C source, the
    /// byte count, and the code-point count of each.
    text_literals: Vec<(String, i64, i64)>,
    /// First index of each distinct literal source in `text_literals`, so a
    /// repeated literal reuses one static instead of adding another.
    text_literal_index: FxHashMap<String, usize>,
    /// Static `ConversioFault` payloads interned for conversion error channels,
    /// emitted right after genus struct definitions so pointers outlive any frame.
    conversio_fault_statics: Vec<String>,
    /// Deduplication index for `conversio_fault_statics`, keyed by
    /// `(enum_def, out_of_range, from_label, to_label)`.
    conversio_fault_static_index: FxHashMap<(DefId, bool, &'static str, &'static str), String>,
    modular_mode: crate::expr::ModularMode,
    /// How many synthesized closure names have been claimed.
    closure_seq: u32,
    /// Error channels active in `do`/`catch` bodies and caught conditional arms.
    channels: Vec<String>,
    /// The resolved payload class for each locally handled channel.
    channel_types: FxHashMap<String, Option<Ty>>,
    /// Handler labels referenced by emitted throw/call propagation paths.
    channel_handlers: FxHashSet<String>,
    /// Namespace function facts for this unit's package imports, keyed by the
    /// importer-local binding and member. Empty on the single-file route.
    imported_functions: FxHashMap<(DefId, radix_lexer::Symbol), crate::CImportedFunction>,
    /// Import bindings whose member reads refuse by name.
    module_bindings: FxHashSet<DefId>,
    /// This unit's exported function spellings (external linkage).
    exported_functions: FxHashSet<String>,
    /// Emit a library unit: no entry, no `main`.
    module_only: bool,
    /// Package emission: relative imports are links, not refusals.
    package_mode: bool,
    /// Imported functions some written call reached, in first-use order: the
    /// `extern` prototypes the importer's unit declares.
    used_imports: Vec<UsedImport>,
    console_bindings: FxHashSet<DefId>,
    /// The import C symbols already recorded in `used_imports`.
    used_import_names: FxHashSet<String>,
    /// The analyzed CLI program's plan, when emission drives a CLI entry.
    cli: Option<crate::cli::CliPlan>,
    /// Authored discard-binding initializer IDs carried by the matching presentation sidecar.
    discard_binding_exprs: FxHashSet<HirId>,
    /// Semantic word-division routes carried by the matching analyzed sidecar.
    word_routes: FxHashMap<HirId, radix_hir::WordRouteFact>,
    /// A binding holding a CLI argument record: its surface index and the
    /// claimed C variable name, by definition id.
    cli_bindings: FxHashMap<DefId, (usize, String)>,
    /// The claimed C variable of the entry's parsed record, set before the
    /// entry block writes so its `args` local binds to it.
    cli_entry_var: Option<String>,
    /// Definition allowed while an await-binding emits its direct local finite-async call.
    awaiting_async_function: Option<DefId>,
    /// Active generator frame while a definition is lowered.
    frame: Option<generator::GeneratorFrame>,
    /// Completed frame typedefs, emitted before callable prototypes in embedding order.
    generator_frames: Vec<generator::FrameTypedef>,
}

/// One concrete generic function instance discovered by a direct call.
struct GenericInstance {
    /// Prototype emitted before all function bodies.
    prototype: String,
    /// Definition emitted after ordinary function bodies.
    definition: String,
}

/// One local, parameter or module constant, by its C identifier.
pub(crate) struct Local {
    /// Claimed C identifier, or `faber_self` for a method receiver.
    pub(crate) name: String,
    /// Storage class used to interpret reads and stores, not an arena `TypeId`.
    pub(crate) ty: Ty,
    /// Folded immutable integer value propagated through reads; `None` means no reusable fold.
    pub(crate) constant: Option<i128>,
}

impl Emitter<'_> {
    /// Whether the body currently being emitted is a settled-static body (function, method,
    /// unmarked static export's internal body, or settled-static closure) that must never
    /// allocate from or dereference `faber_a`.
    pub(crate) fn current_is_static_body(&self) -> bool {
        self.in_static_closure
            || self
                .current
                .and_then(|def_id| self.functions.get(&def_id))
                .is_some_and(|function| function.is_static_body)
    }

    /// Whether `faber_a` is in scope and non-null in the body currently being emitted.
    pub(crate) fn current_takes_arena(&self) -> bool {
        self.arena && !self.current_is_static_body()
    }

    /// Consume pass state and assemble source plus allocation discovery.
    ///
    /// Collect items before entry execution, then flush synthesized functions before selecting
    /// includes and literal statics. The final text puts declarations and prototypes before their
    /// uses even though helper requirements are discovered while writing bodies. Unsupported input
    /// aborts assembly with no source result; module-only output still includes synthesized bodies.
    fn program(mut self, hir: &HirModule) -> Result<(String, bool), CodegenError> {
        // Finite async entries use the ordinary C `main` ABI. Awaited local finite-async calls
        // are emitted synchronously at their binding site, so no entry wrapper or scheduler is needed.
        if !hir.entry_annotations.is_empty() && self.cli.is_none() {
            return Err(not_yet("entry annotation"));
        }
        // Every imported function's C symbol is a file-scope name of this
        // unit: the `extern` prototype declares it. A local private function
        // that sanitizes to the same spelling must take a suffixed C name, or
        // its `static` definition would own the identifier and every call —
        // the import's included — would reach the local body (C11 6.2.2p7:
        // one identifier, two linkages, undefined which wins). An exported
        // function still refuses on the collision (`signature`): its symbol
        // is the spelling both units agreed on and cannot move.
        for import in self.imported_functions.values() {
            self.items_scope.reserve(&import.c_name);
        }
        self.entry_args = hir.entry_args_name;
        // The CLI plan's runtime needs precede emission: the record families
        // the parsers build must be declared.
        let cli_classes: Vec<crate::ty::Ty> = self
            .cli
            .as_ref()
            .map(|plan| {
                std::iter::once(&plan.entry)
                    .chain(plan.commands.iter().filter_map(|c| c.surface.as_ref()))
                    .flat_map(|surface| surface.fields.iter().map(|field| field.class))
                    .collect()
            })
            .unwrap_or_default();
        for class in &cli_classes {
            self.need_class(*class);
            if let Ty::List(elem) = *class {
                self.support.need(crate::helpers::Helper::List(
                    elem,
                    crate::helpers::ListOp::Push,
                ));
            }
        }
        let mut items = self.items(hir)?;
        self.scope = Namer::program_scope();
        self.loops = 0;
        self.returns = Returns::Main;
        self.current = None;
        // Run-time-built constants are set in dependency order before the entry
        // block runs.
        let mut body = items.initializers.clone();
        if self.module_only && !body.is_empty() {
            // The initializer would run in no translation unit's `main`: a
            // module constant this target cannot carry statically refuses.
            return Err(not_yet("run-time constant initializer without an entry"));
        }
        // The CLI support text needs the command definitions' claimed C
        // symbols, so it generates after the items collected their signatures.
        let (cli_structs, cli_prototypes, cli_definitions, cli_prelude) = match &self.cli {
            Some(plan) => {
                if plan.subcommand {
                    // Subcommand dispatch routes every call; the entry body
                    // never runs.
                    (
                        cli::cli_structs(plan),
                        cli::cli_prototypes(plan),
                        cli::generate_cli_support(plan, &|def_id| {
                            self.functions
                                .get(&def_id)
                                .map(|function| (function.name.clone(), function.takes_arena))
                        })?,
                        "    faber_cli_dispatch(faber_a, argc, argv);\n".to_owned(),
                    )
                } else {
                    // Claim the record variable in the entry scope so a later
                    // same-spelling local takes a suffixed name.
                    let claimed = match self.cli_entry_var.clone() {
                        Some(var) => var,
                        None => {
                            let claimed = self.scope.claim("l_args");
                            self.cli_entry_var = Some(claimed.clone());
                            claimed
                        }
                    };
                    let parse = format!(
                        "    faber_cli_args {claimed} = faber_cli_parse_0(faber_a, argc, argv);\n"
                    );
                    (
                        cli::cli_structs(plan),
                        cli::cli_prototypes(plan),
                        cli::generate_cli_support(plan, &|def_id| {
                            self.functions
                                .get(&def_id)
                                .map(|function| (function.name.clone(), function.takes_arena))
                        })?,
                        parse,
                    )
                }
            }
            None => (String::new(), String::new(), String::new(), String::new()),
        };
        if !self.module_only {
            let entry_exit = hir.entry.as_ref().and_then(|entry| {
                radix_codegen_shared::entry_exit::entry_exit_expr(entry, self.types)
            });
            if let Some(entry) = &hir.entry {
                if let Some(exit) = entry_exit {
                    if !cli_prelude.is_empty() {
                        body.push_str(&cli_prelude);
                        // The entry body may never read the record; the
                        // build flags unused variables off, but an explicit
                        // used-mark keeps -Wextra parameter checks quiet.
                        let var = self.cli_entry_var.clone().unwrap_or_default();
                        if !var.is_empty() && !crate::mentions_name(&body, &var) {
                            body.push_str(&format!("    (void){var};\n"));
                        }
                    }
                    // The exit expression is the entry block's result, not a
                    // statement: run the body first, then return its value to
                    // the process as C's `int` status.
                    let mut body_entry = entry.clone();
                    body_entry.expr = None;
                    self.block(&mut body, &body_entry)?;
                    let exit_value = self.expr(exit)?;
                    let exit_value = self.settle(exit_value, Ty::Int)?;
                    if exit_value.value != crate::expr::Value::Int {
                        return Err(unsupported("entry exit value is not an integer"));
                    }
                    self.support.need(crate::helpers::Helper::Trap);
                    let status = format!("faber_t{}", self.temps);
                    self.temps += 1;
                    self.line(
                        &mut body,
                        &format!("int64_t {status} = ({});", exit_value.text),
                    );
                    self.line(
                        &mut body,
                        &format!("if ({status} < 0 || {status} > 255) faber_trap(\"main exit code outside 0..255\");"),
                    );
                    self.depth += 1;
                    self.line(&mut body, &format!("return (int){status};"));
                    self.depth -= 1;
                } else if !cli_prelude.is_empty()
                    && self.cli.as_ref().is_some_and(|plan| plan.subcommand)
                {
                    body.push_str(&cli_prelude);
                } else {
                    if !cli_prelude.is_empty() {
                        body.push_str(&cli_prelude);
                        let var = self.cli_entry_var.clone().unwrap_or_default();
                        if !var.is_empty() && !crate::mentions_name(&body, &var) {
                            body.push_str(&format!("    (void){var};\n"));
                        }
                    }
                    self.block(&mut body, entry)?;
                }
            } else if !cli_prelude.is_empty() {
                body.push_str(&cli_prelude);
            }
        }
        // A closure body is written as its own top-level function, so flush
        // the closures discovered by the function bodies and the entry block
        // before the prototypes and functions are assembled. Generic function
        // instances discovered on the same paths drain here too.
        let (closure_prototypes, closure_definitions) = self.flush_closures()?;
        self.flush_function_instances(&mut items)?;
        // Show functions are asked for while bodies are written, so they are
        // generated last; the support text follows them, since they need
        // helpers too.
        let (show_prototypes, show_definitions) = self.show_functions()?;
        let (fprint_prototypes, fprint_definitions) = self.fprint_functions()?;
        let (equal_prototypes, equal_definitions) = self.equal_functions()?;
        let (copy_prototypes, copy_definitions) = self.copy_functions()?;
        let genus_order = items.genus_order.clone();
        if hir.entry.is_none() && !self.module_only {
            self.support.need(crate::helpers::Helper::Trap);
        }
        // Nested-list families are discovered while bodies were written (the
        // support set holds their Struct rows), so their instantiations are
        // collected after the bodies too.
        let nested_list_families = self.nested_list_family_declarations();
        let vector_declarations = self.vector_declarations();
        let matrix_declarations = self.matrix_declarations();
        let record_declarations = self.record_declarations()?;
        // A structural record's by-value body needs its list field family first.
        // Without structural records, retain the families beside genus declarations.
        items.genera = self.genus_declarations(&genus_order, record_declarations.is_empty())?;
        let sret_declarations = self.sret_declarations()?;
        let mut out = self.support.text(self.arena);
        if !self.grid_reduction_helpers.is_empty() || !self.lane_kernel_helpers.is_empty() {
            out =
                with_host_worker_count(out, radix_codegen_shared::HostWorkerCount::RuntimeDefault);
        }
        out.push_str(&vector_declarations);
        out.push_str(&matrix_declarations);
        out.push_str(&nested_list_families);
        out.push_str(&record_declarations);
        out.push_str(&cli_structs);
        // Text literals are interned while the bodies were written; their
        // statics carry the text header, so a literal's value is the `.s`
        // reference with its counts already in place.
        for (index, (source, bytes, cps)) in self.text_literals.iter().enumerate() {
            writeln!(
                out,
                "FABER_TEXT_LITERAL(faber_L{index}, {source}, {bytes}, {cps});"
            )
            .ok();
        }
        out.push_str(&items.genera);
        for decl in &self.conversio_fault_statics {
            out.push_str(decl);
            out.push('\n');
        }
        out.push_str(&sret_declarations);
        if !items.constants.is_empty() {
            out.push_str(&items.constants);
            out.push('\n');
        }
        out.push_str(&items.frames);
        let generic_prototypes = self
            .generic_instances
            .iter()
            .map(|instance| instance.prototype.as_str())
            .collect::<String>();
        let prototypes = format!(
            "{}{generic_prototypes}{closure_prototypes}{show_prototypes}{fprint_prototypes}{equal_prototypes}{copy_prototypes}{cli_prototypes}",
            items.prototypes(&self.called)
        );
        if !prototypes.is_empty() {
            out.push_str(&prototypes);
            out.push('\n');
        }
        // Every imported function some call reached declares its prototype:
        // the definition lives in the exporting unit's translation unit.
        let import_prototypes = self.import_prototypes()?;
        out.push_str(&import_prototypes);
        for helper in &self.grid_reduction_helpers {
            out.push_str(helper);
            out.push('\n');
        }
        for helper in &self.lane_kernel_helpers {
            out.push_str(helper);
            out.push('\n');
        }
        out.push_str(&items.definitions(&self.called));
        for instance in &self.generic_instances {
            out.push_str(&instance.definition);
        }
        out.push_str(&closure_definitions);
        out.push_str(&show_definitions);
        out.push_str(&fprint_definitions);
        out.push_str(&equal_definitions);
        out.push_str(&copy_definitions);
        out.push_str(&cli_definitions);
        if self.module_only {
            // Package modules have no entry point, but their emitted functions
            // may still propagate a text-payload fault into an unhandled abort.
            append_abort_class_selector(&mut out);
            ensure_size_t_header(&mut out);
            return Ok((out, self.support.uses_arena()));
        }
        if self.uses_args || self.cli.is_some() {
            out.push_str("int main(int argc, char **argv) {\n");
            if !self.uses_args {
                out.push_str("    (void)argc;\n    (void)argv;\n");
            }
        } else {
            out.push_str("int main(void) {\n");
        }
        if self.support.uses_regex() {
            out.push_str("    faber_regex_init_locale();\n");
        }
        if self.arena {
            // The entry translation unit owns the arena passed through program call chains.
            // Its allocations remain live until process exit; no generated teardown runs here.
            out.push_str("    faber_arena faber_root = {0};\n");
            out.push_str("    faber_arena *const faber_a = &faber_root;\n");
            if !mentions_arena(&body) {
                out.push_str("    (void)faber_a;\n");
            }
        }
        out.push_str(&body);
        if hir.entry.is_none() {
            // Match the no-entry refusal at the executable boundary rather than silently
            // producing a successful empty program. The runtime owns the trap's exit behavior.
            out.push_str("    ");
            out.push_str(&crate::trap::c_trap_lit(
                radix_codegen_shared::entry_exit::NO_ENTRY_FUNCTION,
                radix_runtime_contract::trap::TrapKind::ProgramLogic,
            ));
            out.push_str(";\n}\n");
        } else {
            out.push_str("    return 0;\n}\n");
        }
        append_abort_class_selector(&mut out);
        ensure_size_t_header(&mut out);
        Ok((out, self.support.uses_arena()))
    }

    /// Record runtime facilities named by a storage type, without requesting allocation.
    ///
    /// Also records concrete genus list families for later declarations. Function types recurse
    /// through classifiable signature parts; classification failures here are ignored, so this
    /// bookkeeping is not a type-admission check. Text and genus pointers add no requirement.
    pub(crate) fn need_class(&mut self, class: Ty) {
        match class {
            Ty::WideInt
            | Ty::Int
            | Ty::Char
            | Ty::Sized(_)
            | Ty::Modular(_)
            | Ty::Saturating(_)
            | Ty::Bits(_) => {
                self.support.need_ints();
            }
            Ty::Opt(inner) => self.need_class(inner.ty()),
            Ty::Range => self.support.need_ints(),
            Ty::Bool => self.support.need_bool(),
            Ty::Float | Ty::Float32 => self.support.need(crate::helpers::Helper::Float),
            Ty::Decimal => self.support.need(crate::helpers::Helper::Decimal),
            Ty::BigInt => self.support.need(crate::helpers::Helper::BigInt),
            Ty::Text | Ty::Class(_) | Ty::None => {}
            Ty::Record(id) => {
                let fields = match self.types.get(radix_types::TypeId(id)) {
                    radix_types::Type::Record(fields) => {
                        fields.values().copied().collect::<Vec<_>>()
                    }
                    _ => Vec::new(),
                };
                for field in fields {
                    if let Ok(class) = classify(self.type_view(), field) {
                        self.need_class(class);
                    }
                }
            }
            Ty::Value => self.support.need(crate::helpers::Helper::Dynamic),
            Ty::Regex | Ty::Match => self.support.need(crate::helpers::Helper::Regex),
            Ty::List(elem) | Ty::Set(elem) => {
                self.support.need(crate::helpers::Helper::List(
                    elem,
                    crate::helpers::ListOp::Struct,
                ));
                if elem == crate::ty::Elem::Match {
                    self.support.need(crate::helpers::Helper::Regex);
                }
                if let Elem::Class(def_id) = elem {
                    self.genus_list_elements.insert(def_id);
                }
                if elem == crate::ty::Elem::Bool {
                    self.support.need_bool();
                }
                if elem == crate::ty::Elem::BigInt {
                    self.support.need(crate::helpers::Helper::BigInt);
                }
                // A tensor list's cell is that family's handle struct, so the
                // family declaration must precede the list family.
                if let Elem::Tensor(element) = elem {
                    self.support
                        .need(crate::helpers::Helper::Tensor(element.family()));
                }
            }
            Ty::Vector(elem, width) => {
                self.vectors.insert((elem.family(), width));
                match elem {
                    crate::ty::TensorElem::Bool => self.support.need_bool(),
                    crate::ty::TensorElem::Float | crate::ty::TensorElem::Float32 => {
                        self.support.need(crate::helpers::Helper::Float);
                    }
                    _ => self.support.need_ints(),
                }
            }
            Ty::Matrix(elem, rows, columns) => {
                self.matrices.insert((elem, rows, columns));
                self.support.need(crate::helpers::Helper::Float);
                self.support.need_bool();
            }
            Ty::Tensor(elem) => {
                self.support
                    .need(crate::helpers::Helper::Tensor(elem.family()));
            }
            Ty::Map(k, v) => {
                self.need_class(Ty::List(k));
                self.need_class(Ty::List(v));
            }
            Ty::Func(id) => {
                // Every function value uses the shared `faber_fn` carrier, even when its
                // signature has no classifiable parameters or result (for example `() → void`).
                self.support.need(crate::helpers::Helper::Types);
                if let radix_types::Type::Func(sig) = self.types.get(radix_types::TypeId(id)) {
                    for param in &sig.params {
                        if let Ok(class) = crate::ty::classify(self.type_view(), param.ty) {
                            self.need_class(class);
                        }
                    }
                    if let Ok(Some(ret)) = crate::ty::returns(self.type_view(), sig.ret) {
                        self.need_class(ret);
                    }
                }
            }
        }
    }
}

/// A unit that spells `size_t` must see `<stddef.h>` before that use. `faber.h`
/// provides it; a unit that never requested the runtime gets the header directly.
fn ensure_size_t_header(out: &mut String) {
    if !out.contains("size_t") || out.contains("#include \"faber.h\"") || out.contains("<stddef.h>")
    {
        return;
    }
    let directive = "#include <stddef.h>\n";
    if let Some(index) = out.find("#include ") {
        out.insert_str(index, directive);
    } else {
        out.insert_str(0, directive);
    }
}

/// Add the shared fault-code class selector only when a generated dynamic abort needs it.
///
/// Its prototype precedes all emitted call sites; the definition can follow `main` so the
/// stable text snapshots for programs without dynamic aborts stay unchanged.
fn append_abort_class_selector(out: &mut String) {
    let need_abort = out.contains("faber_abort_dynamic(");
    let need_trap = out.contains("faber_trap_dynamic(");
    if !need_abort && !need_trap {
        return;
    }
    let include = "#include \"faber.h\"";
    let Some(include_end) = out.find(include).map(|index| index + include.len()) else {
        return;
    };
    let mut decls =
        String::from("\n\nstatic inline int faber_abort_exit_class(const char *reason);");
    if need_abort {
        decls.push_str("\nstatic inline _Noreturn void faber_abort_dynamic(const char *reason);");
    }
    if need_trap {
        decls.push_str("\nstatic inline _Noreturn void faber_trap_dynamic(const char *reason);");
    }
    out.insert_str(include_end, &decls);
    out.push('\n');
    out.push_str(&crate::trap::dynamic_class_selector(need_abort, need_trap));
}

/// True when emitted C reads the hidden arena `faber_a` as an identifier,
/// rather than mentioning it in a literal or as part of another identifier.
pub(crate) fn mentions_arena(text: &str) -> bool {
    mentions_name(text, "faber_a")
}

/// Test generated C text for an ASCII identifier token exactly equal to `name`.
///
/// Skips escaped string/character literals and both C comment forms so literal payloads cannot
/// suppress required unused-parameter markers. This is a lexical presence check, not C parsing:
/// declarations also count, preprocessing is not interpreted, and unterminated skipped regions
/// simply consume the remaining text. Supply an identifier, not an expression or empty string.
pub(crate) fn mentions_name(text: &str, name: &str) -> bool {
    let bytes = text.as_bytes();
    let mut at = 0;
    while at < bytes.len() {
        match bytes[at] {
            quote @ (b'\'' | b'"') => {
                at += 1;
                while at < bytes.len() {
                    if bytes[at] == b'\\' {
                        at = (at + 2).min(bytes.len());
                    } else {
                        let closes = bytes[at] == quote;
                        at += 1;
                        if closes {
                            break;
                        }
                    }
                }
            }
            b'/' if bytes.get(at + 1) == Some(&b'/') => {
                at += 2;
                while at < bytes.len() && bytes[at] != b'\n' {
                    at += 1;
                }
            }
            b'/' if bytes.get(at + 1) == Some(&b'*') => {
                at += 2;
                while at + 1 < bytes.len() && bytes[at..at + 2] != *b"*/" {
                    at += 1;
                }
                at = (at + 2).min(bytes.len());
            }
            byte if byte == b'_' || byte.is_ascii_alphabetic() => {
                let start = at;
                at += 1;
                while at < bytes.len() && (bytes[at] == b'_' || bytes[at].is_ascii_alphanumeric()) {
                    at += 1;
                }
                if &text[start..at] == name {
                    return true;
                }
            }
            _ => at += 1,
        }
    }
    false
}

#[cfg(all(test, feature = "private-tests"))]
#[path = "wide_intermediate_emit_test.rs"]
mod wide_intermediate_emit_test;

pub mod build;
pub mod document;
pub mod package;
pub mod protocol;

#[cfg(test)]
mod host_worker_count_test;
#[cfg(test)]
mod leaf_routes_test;
#[cfg(test)]
mod names_test;

pub mod in_process;
/// Static in-process emitter plugin handle for registration in Faber binaries.
pub static PLUGIN: in_process::Emitter = in_process::Emitter;

#[cfg(test)]
mod console_alias_test;
#[cfg(test)]
mod conversio_recovery_test;
#[cfg(test)]
mod conversio_test;
#[cfg(test)]
mod display_and_regex_test;
#[cfg(test)]
mod lane_return_test;
#[cfg(test)]
mod tensor_conversion_count_test;
#[cfg(test)]
mod test_emission_test;
