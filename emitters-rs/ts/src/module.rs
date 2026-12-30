//! TypeScript backend orchestration for typed Radix HIR.
//!
//! This module is the target boundary between Radix's checked, compiler-facing
//! HIR and generated TypeScript text. It owns target-wide name resolution,
//! item dispatch, and entry-block wrapping; declaration, statement, expression,
//! and type details stay in sibling modules so target policy remains easy to
//! audit by surface area.
//!
//! CODEGEN CONTRACT
//! ================
//! The TypeScript backend assumes parsing, name resolution, lowering, and
//! semantic typechecking have already accepted the program. It may choose a
//! TypeScript representation that is looser than Faber's source semantics, but
//! it should not rely on TypeScript to catch language rules that Radix has
//! already proven or rejected earlier in the pipeline.
//!
//! TARGET POLICY
//! =============
//! Generated output is intentionally plain TypeScript: stable names, direct
//! declarations, lightweight IIFEs for top-level entry code, and no formatter
//! dependency. This keeps backend behavior deterministic for compiler tests and
//! leaves idiomatic cleanup to downstream tooling when users want it.

use crate::FailableFacts;
use crate::TypeScriptOutput;
use crate::ad_serve::{ServedRoute, collect_served_routes, write_route_registrations};
use crate::decl;
use crate::expr;
use crate::expr::LaneLaunchState;
use crate::failable;
use crate::needs::{TsNeeds, TsNeedsKind, collect_ts_needs};
use crate::stmt;
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::cli_ir;
use radix_codegen_shared::hygiene::TempScope;
use radix_codegen_shared::library_module::is_stdlib_module;
use radix_codegen_shared::names::{
    BindingKind, MissingDefError, NameCatalog, collect_names, prefixed_binding_name,
};
use radix_codegen_shared::runtime_api::{
    self, DISPLAY_VALUE, RuntimeItem, RuntimeRefs, ts_imports,
};
use radix_codegen_shared::{CodeWriter, Codegen, CodegenError, HostEnvironment, HostWorkerCount};
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{
    DefId, HirAnnotationValue, HirBlock, HirEnum, HirExpression, HirExpressionKind, HirField,
    HirFunction, HirId, HirItem, HirItemKind, HirLocal, HirModule, HirParam, HirStatementKind,
    LibraryRegistry,
};
use radix_lexer::{Interner, Symbol};
use radix_types::{Primitive, Type, TypeId, TypeTable};
use std::cell::{Cell, RefCell};

/// Format a Faber-raised trap for stderr and derive its class, shared by the
/// non-CLI and CLI entry catches (`contract::trap`). A `__faberTrap` raise
/// prints its abort or error prefix over the message and takes its carried
/// class; a failable `__faberFail` object prints the trap line over its error
/// text and takes `__faberAbortClass` of that text; anything else is a native
/// JS failure and is rethrown untouched, so Node still reports it as itself.
/// A node host also assigns the contract sysexits status; a browser host
/// cannot, so it only returns the class.
///
/// The failable arm calls `__faberAbortClass`; entry wrappers retain it even
/// when failures can only originate in imported code.
pub(crate) fn entry_fault_report(browser: bool, failable: bool) -> String {
    use crate::trap::{ABORT_PREFIX, TRAP_PREFIX};
    let node_exit = if browser {
        String::new()
    } else {
        " const __faberProcess = (globalThis as any).process; if (__faberProcess) { __faberProcess.exitCode = __c; }".to_owned()
    };
    let fail_arm = if failable {
        format!(
            r#" else if (__e !== null && typeof __e === "object" && (__e as any).__faberFail === true) {{ const __t = globalThis.String((__e as any).error); const __c: number = __faberAbortClass(__t); (globalThis as any).console.error({TRAP_PREFIX:?} + __t);{node_exit} return __c; }}"#
        )
    } else {
        String::new()
    };
    format!(
        r#"if (__e !== null && typeof __e === "object" && (__e as any).__faberTrap === true) {{ const __c: number = (__e as any).__faberClass as number; (globalThis as any).console.error(((__e as any).__faberAbortLine === true ? {ABORT_PREFIX:?} : {TRAP_PREFIX:?}) + __e.message);{node_exit} return __c; }}{fail_arm} else {{ throw __e; }}"#
    )
}

/// The catch that closes a non-CLI entry wrapper. It reports the fault, sets
/// the contract exit status on a node host, and returns the class.
fn entry_fault_catch(browser: bool, failable: bool) -> String {
    format!(
        ")(); }} catch (__e: any) {{ {} }} }})",
        entry_fault_report(browser, failable)
    )
}

/// The catch that closes a CLI entry wrapper. A `FaberCliExit` sentinel is a
/// normal early termination (help, version, parse error, declared exit) that
/// already assigned `process.exitCode`, so the wrapper returns and lets Node
/// drain its streams. Any other fault takes the non-CLI entry's report and
/// status.
fn cli_fault_catch(browser: bool, failable: bool) -> String {
    format!(
        "}} catch (__e: any) {{ if (__e instanceof FaberCliExit) {{ return; }} {} }} }})();",
        entry_fault_report(browser, failable)
    )
}

#[derive(Clone, Copy)]
enum EntryMode {
    Script,
    Module { namespace: Symbol },
}

pub use radix_codegen_shared::IntrinsicSurface;

/// Metadata for an unwitnessed `size` parameter of an imported function that
/// TypeScript codegen carries as a leading run-time argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExternalSizeParam {
    /// Zero-based index among the callee's `size` parameters.
    pub index: usize,
    /// Size parameter name for diagnostics.
    pub name: Symbol,
    /// True when the size parameter names a whole return shape (`tensor<T, S>`).
    pub whole_shape: bool,
}

/// One leading run-time size parameter of a free function, with the parameter
/// positions whose arguments can witness it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RuntimeSizeParam {
    /// Zero-based index among the callee's `size` parameters.
    pub index: usize,
    /// Size parameter name for diagnostics.
    pub name: Symbol,
    /// True when every witness is a nullable scalar axis, so an absent call
    /// may fall back to the explicit size.
    pub fallback: bool,
    /// Zero-based callee parameter positions whose argument witnesses `name`.
    pub witnesses: Vec<usize>,
}

/// Active carried-state reduction frame (`reduce … carry …`).
#[derive(Clone)]
pub(crate) struct CarriedStep {
    pub(crate) carry: DefId,
    pub(crate) state_ty: TypeId,
    pub(crate) bodies: Vec<(HirId, radix_diagnostics::Span)>,
    pub(crate) active_loop: Option<HirId>,
    pub(crate) in_body: bool,
    pub(crate) next_label: Option<String>,
    pub(crate) uses_next: bool,
}

/// Active carried-body entry token returned by [`TsCodegen::enter_carried_body`].
pub(crate) struct CarriedBodyGuard {
    pub(crate) active: bool,
    pub(crate) next_label: Option<String>,
}

pub struct TsCodegen<'a> {
    names: NameCatalog<'a>,
    /// Per-unit semantic fact table (ARCH-U5): installed once at
    /// construction; every emit signature reads it off the receiver instead
    /// of re-threading `&TypeTable` per call.
    pub(super) types: &'a TypeTable,
    /// Per-unit symbol interner (ARCH-U5): same construction contract as
    /// [`Self::types`]; HIR symbol ids resolve through this table.
    pub(super) interner: &'a Interner,
    /// Target spellings for definition identifiers.
    ///
    /// Faber permits names that are ordinary source identifiers but reserved
    /// TypeScript words (for example `void`).  Keep the source spelling in the
    /// shared catalog, while giving every [`DefId`] one stable target-safe spelling
    /// that declarations and references can share.
    target_names: FxHashMap<DefId, String>,
    /// Cross-file exports registered via [`Self::register_external_def`],
    /// keyed to the import binding that namespaces them. References to these
    /// def ids are emitted qualified (`dom.Scope`) so CLI-emitted library
    /// TypeScript resolves cross-module type references under `tsc`
    /// (web-mig U3: tela-browser.ts carried bare `Scope`/`View` refs and
    /// bare `tela:dom`/`tela:tela` imports).
    external_bindings: FxHashMap<DefId, Symbol>,
    /// Selectively imported enum definitions mapped to their local binding name
    /// (`import from "./mod" let { Action }` or `let { Action as A }`), so
    /// variant paths qualify through the imported enum object (`Action.Set`).
    selective_enum_bindings: FxHashMap<DefId, Symbol>,
    /// Selective import-item definitions whose exported symbol is type-only
    /// (`TypeAlias` or `Interface`), so `import { type X }` erases cleanly
    /// under type-stripping runtimes.
    type_only_import_defs: FxHashSet<DefId>,
    /// Resolved path definitions referenced by expressions, used to omit a
    /// dead `norma:text` namespace import from single-file TypeScript output.
    path_uses: FxHashSet<DefId>,
    /// Import path of each namespace binding, keyed by its `DefId`, so a
    /// member call can be lowered by the module it names.
    import_paths: FxHashMap<DefId, Symbol>,
    /// Failable function exports of an imported module, by the import
    /// binding's `DefId`: a `ns.f(..)` call reads its `⇥` channel here because
    /// the importing module's own function facts do not cover the callee.
    external_failable_fns: FxHashMap<DefId, FxHashSet<Symbol>>,
    /// Failable genus methods of an imported struct or interface export, keyed
    /// by the consumer `DefId` of the owner: `obj.m(..)` needs the callee's
    /// `⇥` channel, which this module's own function facts do not cover.
    external_failable_methods: FxHashSet<(DefId, Symbol)>,
    external_size_params: FxHashMap<(DefId, Symbol), Vec<ExternalSizeParam>>,
    /// Forwarded `limes` edge-policy parameters of an imported namespace function, keyed by the
    /// import binding definition and member, with their position among the callee's type params.
    external_policy_params: FxHashMap<(DefId, Symbol), Vec<(usize, Symbol)>>,
    external_word_policy_params:
        FxHashMap<(DefId, Symbol), Vec<(usize, Symbol, radix_hir::WordPolicySlot)>>,
    /// Struct methods whose spelling also names an instance field of the same struct. A class
    /// cannot declare both, so the method is emitted and called as `name$m`.
    colliding_methods: FxHashSet<(DefId, Symbol)>,
    /// Calls whose local path receiver shadows an import binding but whose member is a namespace
    /// export of that imported module, keyed by the shadowing binding definition and member.
    /// The value is the import binding definition the call is emitted through.
    shadowed_namespace_calls: FxHashMap<(DefId, Symbol), DefId>,
    /// Declared types of the module's parameter and local bindings, keyed by
    /// definition. The checker's receiver guard falls back to the binding's
    /// declared type when a receiver expression carries none; emission
    /// resolves the member through the same type.
    binding_declared_types: FxHashMap<DefId, TypeId>,
    /// True when the emission is part of a built Node project, whose provider
    /// files carry the analyzed `norma:time` / `norma:json`
    /// modules the single-file floor elides.
    provider_imports_carried: bool,
    libraries: Option<&'a LibraryRegistry>,
    variant_fields: FxHashMap<DefId, Vec<Symbol>>,
    /// Owning enum `DefId` per variant `DefId` (both local and imported), so
    /// `est` variant type tests distinguish same-named variants of different enums.
    variant_enums: FxHashMap<DefId, DefId>,
    /// Builtin `status` variant definitions, spelled as runtime singletons
    /// (`sermo.Done`) because the frame helper does not declare them locally.
    frame_status_values: FxHashMap<DefId, &'static runtime_api::RuntimeItem>,
    /// Declaring module name per imported enum `DefId`, so cross-module
    /// `est` variant checks match the producer's module-qualified enum marker.
    external_enum_modules: FxHashMap<DefId, String>,
    /// Full declaring-module identity for the module currently being emitted,
    /// supplied by the package driver when available.
    current_module_identity: Option<String>,
    /// The local enum declarations, so an `itera ex` over an ordo can spell its
    /// unit-variant consts in declaration order (need d107efc1); the HIR module
    /// itself is not retained on the receiver.
    enum_items: FxHashMap<DefId, HirEnum>,
    /// Tagged-union discriminant property name per enum (keyed by both the
    /// enum `DefId` and each variant `DefId`), so declaration emission and
    /// pattern reads share one naming decision even when a variant field
    /// collides with `tag` (U-D2 `tela-d2-ts-tag-discriminant`).
    enum_discriminants: FxHashMap<DefId, &'static str>,
    function_param_types: FxHashMap<DefId, Vec<TypeId>>,
    /// Free functions whose body needs a leading run-time size, in declaration
    /// order. A `fallback` entry accepts the explicit size, or `undefined` when
    /// a witness argument is present and the call wrote no explicit size.
    runtime_size_params: FxHashMap<DefId, Vec<RuntimeSizeParam>>,
    /// Free functions forwarding a type parameter as a `limes` edge policy,
    /// mapped to `(type-param index, name)`, so a call site can emit the policy
    /// value the signature now expects.
    runtime_policy_params: FxHashMap<DefId, Vec<(usize, Symbol)>>,
    /// Forwarded tensor word-policy parameters of local free functions.
    runtime_word_policy_params: FxHashMap<DefId, Vec<(usize, Symbol, radix_hir::WordPolicySlot)>>,
    optional_param_types: FxHashMap<DefId, TypeId>,
    /// Parameters and annotated locals typed `list<T>`: a runtime tensor shape
    /// naming one of these is the whole shape list, not a single scalar axis.
    list_bindings: FxHashSet<DefId>,
    pub(super) static_fields: FxHashSet<(DefId, Symbol)>,
    /// Names bound by target-native imports (`import ts "node:fs" fs`): the
    /// module is bound to its target, so its `ignotum` values are the target's
    /// own and their members print verbatim.
    pub(super) target_bound: bool,
    /// Import-item bindings of target-native imports (`import ts "..." let x`),
    /// so a named callee or namespace receiver is recognized as a foreign call
    /// site where Faber absence crosses as JavaScript `undefined`.
    target_import_defs: FxHashSet<DefId>,
    struct_fields: FxHashMap<DefId, Vec<TsStructField>>,
    /// Generic type-alias parameter names, so `type_to_ts` can keep
    /// `X<number>` for generic aliases while peeling non-generic ones.
    alias_type_params: FxHashMap<DefId, Vec<Symbol>>,
    gpu_builtins: FxHashMap<DefId, &'static str>,
    /// `ordo` ordering rows installed by the parent dispatch: the typecheck's
    /// `(variant, declared discriminant)` table, keyed by the comparison's
    /// left-operand HIR id (need 494f0aab, operator ruling 2026-10-15).
    ordo_order: FxHashMap<HirId, Vec<(DefId, i64)>>,
    failable_defs: RefCell<FxHashSet<DefId>>,
    /// (genus or contract, method name) -> method def, so a method call can
    /// be checked against the failable facts.
    method_defs: FxHashMap<(DefId, Symbol), DefId>,
    /// Locally declared functions that are generators (`fiunt`): a call to
    /// one evaluates to the generator object, so its failable result is
    /// consumed by the walk, not by a result unwrap.
    generator_defs: FxHashSet<DefId>,
    /// Genus definitions that declare a no-argument `creo` post-construction
    /// hook; typed construction calls it once the fields are initialized.
    creo_hooks: FxHashSet<DefId>,
    function_err_types: RefCell<FxHashMap<DefId, TypeId>>,
    /// Locally declared `@ conversion` rows available to error boundaries.
    pub(super) conversion_rows: Vec<crate::error_conversion::ConversionRow>,
    deferred_errors: RefCell<Vec<CodegenError>>,
    needs_result_helper: Cell<bool>,
    /// JSON payloads or `inf` cells require the exact integer wire codec.
    big_int_json: Cell<bool>,
    /// True while emitting code directly in the `main` body (not a closure):
    /// an unhandled failable call there throws (D17.8).
    in_main_frame: Cell<bool>,
    /// Whether the value being emitted is a reduction product's widening term,
    /// which rides the exact `bigint` carrier instead of the checked 64-bit one.
    wide_int_value: Cell<bool>,
    /// Whether the value being emitted is a wrapping slot's store source. Such
    /// a store reduces an admitted tree itself; the nodes it reads exactly (a
    /// division, a shift, a call) keep the 64-bit exact cap, so a plain
    /// `wrapping<u64>` sum there is not a plain-result consumer (ruling 17a).
    in_wrapping_store_value: Cell<bool>,
    /// The raw `main args <name>` binding the entry declares. The HIR carries
    /// it as a runtime-provided local with no initializer; the entry reads the
    /// process arguments into it.
    entry_args_name: Option<Symbol>,
    /// Failable calls whose `Result` is consumed raw by statement plumbing (a
    /// local initialiser, a `redde` value, a block tail); every other failable
    /// call inside a protected region unwraps through the nested-failure
    /// sentinel.
    result_calls: RefCell<FxHashSet<HirId>>,
    /// Nesting depth of closures being emitted: the nested-failure sentinel
    /// never crosses a closure frame.
    closure_depth: Cell<u32>,
    /// Nesting depth of protected regions that catch the nested-failure
    /// sentinel (see [`crate::failable::with_unwrap_region`]).
    unwrap_regions: Cell<u32>,
    current_err_ty: Cell<Option<TypeId>>,
    current_generator_yield_ty: Cell<Option<TypeId>>,
    /// Declared return type of the function being emitted (set by
    /// [`TsCodegen::write_item`] around function-body emission). Used to emit
    /// an implicit tail return for statement-only non-void bodies (TS4-3).
    current_ret_ty: Cell<Option<TypeId>>,
    /// Nesting depth of [`crate::stmt::generate_block`] calls, so the implicit
    /// tail return is only appended to the outermost (function body) block.
    block_depth: Cell<u32>,
    /// Ruling R3 routing for `perge` that passes through a `fac` body.
    perge_routes: radix_codegen_shared::breakable::PergeRoutes,
    /// Active carried-state reduction frame (`reduce … carry …`).
    carried_step: RefCell<Option<CarriedStep>>,
    /// Monotonic counter for unique carried-reduction labels.
    carried_counter: Cell<u32>,
    pub(super) transfers: crate::block_transfer::Transfers,
    /// Compiler temporaries (`t0`, `k0`, `z0`, …) of the function being
    /// emitted: numbered per function and clash-free against its user names.
    /// Replaced around each function, method, constant and the entry block.
    temps: RefCell<TempScope>,
    /// Size-name symbol -> the emitted local binding that carries its run-time
    /// value, for the function body being emitted. Replaced around each
    /// function and method, so a shape extent naming a `size` parameter renders
    /// the bound local instead of declining as unrenderable.
    size_bindings: RefCell<FxHashMap<Symbol, String>>,
    /// Scalar `mut` parameter -> the one-element box the caller shares with
    /// the body, for the function being emitted. Replaced around each function
    /// and method so an assignment to such a parameter syncs back into the
    /// box (TypeScript passes a scalar by value).
    mut_boxes: RefCell<FxHashMap<DefId, String>>,
    /// Type-test arm scrutinees that the arm both reads and rebinds. Reads emit
    /// `(binding as Narrowed)` so a write can still target the original binding.
    /// A `const` shadow of the whole arm would freeze the pre-write snapshot and
    /// reject the assignment.
    arm_narrow: RefCell<FxHashMap<DefId, String>>,
    /// Path currently emitted as an assignment or update target. While it matches
    /// a narrowed scrutinee, the path keeps its original spelling.
    narrow_store_target: Cell<Option<DefId>>,
    /// Statement-position `mut` argument expression -> the box the statement
    /// declares around it. Set only while the containing call is emitted, so
    /// the argument writer substitutes the box name for the raw value.
    mut_arg_boxes: RefCell<FxHashMap<HirId, String>>,
    /// Call expressions currently wrapped for `mut` arguments, so the wrapper's
    /// own `generate_expr` recursion emits the call body instead of wrapping it
    /// again.
    mut_arg_calls_in_flight: RefCell<FxHashSet<HirId>>,
    captured_callables: RefCell<FxHashMap<HirId, String>>,
    current_self_def: Cell<Option<DefId>>,
    entry_mode: EntryMode,
    /// The host runtime the emitted program targets. The default process host
    /// keeps Node entry and worker glue; the browser host omits it.
    host_environment: HostEnvironment,
    /// Tier-1 `@ ad` handlers defined in this module (A4/U8).
    served_routes: Vec<ServedRoute>,
    /// The runtime-package namespaces the emitted body spelled. The file
    /// header is written after the body, and its `@faber/runtime` import is
    /// derived from this set, so a file imports a namespace if and only if its
    /// text references it.
    runtime_refs: RuntimeRefs,
    /// The target-neutral worker budget this module was configured with, if
    /// any. [`Self::generate`] prefixes the module with the
    /// `faberGeneratedWorkerCount` declaration it names.
    host_worker_count: Option<HostWorkerCount>,
    /// The kernel whose body is being emitted, so lane loops can tell a kernel
    /// body from an ordinary function. Replaced around each function body.
    current_kernel: Cell<Option<DefId>>,
    /// The active lane launch whose body is being emitted: its tensor roots and
    /// facade binding. Reads and stores of those roots go through the facade so
    /// they observe the launch-start snapshot. Replaced around each lane body.
    lane_launch: RefCell<Option<LaneLaunchState>>,
    /// Top-level `lane_launch.register(...)` definitions emitted for Node
    /// `worker_threads` launches in this module.
    lane_registrations: RefCell<Vec<String>>,
    module_item_defs: FxHashSet<DefId>,
    local_type_defs: FxHashSet<DefId>,
    mutable_loop_binders: FxHashSet<DefId>,
    needs_io_fault_type: Cell<bool>,
}

/// Target-safe identifier for a HIR definition.
///
/// Positional `?` name-holes cannot appear as TypeScript binding names
/// (`const l_? = ...` is a syntax error, and `p_?: T` makes a parameter
/// optional), so they take a unique valid identifier keyed by `DefId`.
fn ts_target_binding_name(kind: Option<BindingKind>, def_id: DefId, name: &str) -> String {
    if name == "?" {
        return format!("_discarded_{}", def_id.0);
    }
    match kind {
        Some(kind) => prefixed_binding_name(kind, name),
        None => sanitize_typescript_identifier(name),
    }
}

/// Build target spellings in declaration order, including import and variant names.
fn collect_target_names<'a>(
    hir: &HirModule,
    interner: &'a Interner,
    reserve_enum_names: bool,
) -> (NameCatalog<'a>, FxHashMap<DefId, String>) {
    let mut names = NameCatalog::new(hir, interner);
    let mut target_names: FxHashMap<DefId, String> = collect_names(hir)
        .into_iter()
        .map(|(def_id, symbol)| {
            let name = interner.resolve(symbol);
            // Lexical bindings carry their kind prefix at every use of the
            // name; the prefix is the escape, so no sanitizing applies.
            let spelling = ts_target_binding_name(names.binding_kind(def_id), def_id, name);
            (def_id, spelling)
        })
        .collect();
    // Import HirItem.def_id is synthetic (1_000_000+) and is not visited
    // by NameCatalog (walk_item only records HirImportItem bindings).
    // Path/type references that use the item DefId must still resolve.
    for item in &hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let Some(import_item) = import.items.first() else {
            continue;
        };
        let name = import_item.alias.unwrap_or(import_item.name);
        names.register_def(item.def_id, name);
        target_names
            .entry(item.def_id)
            .or_insert_with(|| sanitize_typescript_identifier(interner.resolve(name)));
    }
    // Two ordos in one module may share a member name, and every variant
    // is a module-scope declaration named by its bare member spelling, so
    // the second holder of a spelling would redeclare the first (TS2451).
    // Hand spellings out in declaration order and suffix collisions, so
    // declarations and reads keep sharing one def-keyed catalog entry.
    // Reserve top-level value names (and module enum namespace bindings)
    // so a variant binding never collides with `const Enum = { ... }` or
    // another module-scope value declaration.
    let mut variant_spellings: FxHashSet<String> = hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(func) if func.test.is_none() => Some(func.name),
            HirItemKind::Struct(strukt) => Some(strukt.name),
            HirItemKind::Constant(constant) => Some(constant.name),
            HirItemKind::Enum(enum_item) if reserve_enum_names => Some(enum_item.name),
            _ => None,
        })
        .map(|name| sanitize_typescript_identifier(interner.resolve(name)))
        .collect();
    for item in &hir.items {
        let HirItemKind::Enum(enum_item) = &item.kind else {
            continue;
        };
        for variant in &enum_item.variants {
            let Some(current) = target_names.get(&variant.def_id).cloned() else {
                continue;
            };
            let mut chosen = current.clone();
            let mut index = 2_u32;
            while variant_spellings.contains(&chosen) {
                chosen = format!("{current}_{index}");
                index = index.saturating_add(1);
            }
            variant_spellings.insert(chosen.clone());
            target_names.insert(variant.def_id, chosen);
        }
    }
    // An injected builtin carrier (`forma`) is synthesized whenever the usage
    // scan sees its spelling, even when that spelling is a parameter or an
    // import binding rather than the genus. A unit that also imports a module
    // under the same name would then declare a class and an import binding with
    // one identifier (TS2300). Give the synthesized carrier a target-only
    // spelling; `resolve_def` feeds every type reference and construction.
    let import_spellings: FxHashSet<String> = hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Import(import) => Some(import),
            _ => None,
        })
        .flat_map(|import| import.items.iter())
        .map(|import_item| {
            interner
                .resolve(import_item.alias.unwrap_or(import_item.name))
                .to_owned()
        })
        .collect();
    for item in &hir.items {
        let HirItemKind::Struct(strukt) = &item.kind else {
            continue;
        };
        if !item.def_id.is_builtin() {
            continue;
        }
        let source = interner.resolve(strukt.name);
        if import_spellings.contains(source)
            && let Some(spelling) = target_names.get_mut(&item.def_id)
        {
            *spelling = format!("{spelling}$genus");
        }
    }
    (names, target_names)
}

impl<'a> TsCodegen<'a> {
    /// Builds the target name catalog used by every TypeScript emission pass.
    ///
    /// The catalog is constructed from HIR rather than lazily during printing so
    /// declaration, expression, and type emission all share the same spelling
    /// decisions. That keeps cross-file helpers from inventing target names
    /// independently.
    #[must_use]
    pub fn new(hir: &HirModule, types: &'a TypeTable, interner: &'a Interner) -> Self {
        Self::new_with_mode(hir, types, interner, EntryMode::Script)
    }

    fn new_with_mode(
        hir: &HirModule,
        types: &'a TypeTable,
        interner: &'a Interner,
        entry_mode: EntryMode,
    ) -> Self {
        let reserve_enum_names = matches!(entry_mode, EntryMode::Module { .. });
        let (names, target_names) = collect_target_names(hir, interner, reserve_enum_names);
        let path_uses = collect_path_uses(hir);
        Self {
            names,
            types,
            interner,
            target_names,
            external_bindings: FxHashMap::default(),
            selective_enum_bindings: FxHashMap::default(),
            type_only_import_defs: FxHashSet::default(),
            path_uses,
            import_paths: collect_import_paths(hir),
            external_failable_fns: FxHashMap::default(),
            external_failable_methods: FxHashSet::default(),
            external_size_params: FxHashMap::default(),
            external_policy_params: FxHashMap::default(),
            external_word_policy_params: FxHashMap::default(),
            colliding_methods: collect_colliding_methods(hir, interner),
            shadowed_namespace_calls: FxHashMap::default(),
            binding_declared_types: FxHashMap::default(),
            provider_imports_carried: false,
            libraries: None,
            variant_fields: collect_variant_fields(hir),
            variant_enums: collect_variant_enums(hir),
            frame_status_values: collect_frame_status_values(hir, interner),
            external_enum_modules: FxHashMap::default(),
            current_module_identity: None,
            enum_items: hir
                .items
                .iter()
                .filter_map(|item| match &item.kind {
                    HirItemKind::Enum(enum_item) => Some((item.def_id, enum_item.clone())),
                    _ => None,
                })
                .collect(),
            enum_discriminants: collect_enum_discriminants(hir, interner),
            function_param_types: collect_function_param_types(hir),
            runtime_size_params: collect_runtime_size_params(hir, types),
            runtime_policy_params: collect_runtime_policy_params(hir, types, interner),
            runtime_word_policy_params: collect_transitive_word_policy_params(hir, types, interner),
            optional_param_types: collect_optional_param_types(hir),
            list_bindings: collect_list_bindings(hir, types),
            static_fields: hir
                .items
                .iter()
                .filter_map(|item| match &item.kind {
                    HirItemKind::Struct(strukt) => Some((item.def_id, strukt)),
                    _ => None,
                })
                .flat_map(|(def_id, strukt)| {
                    strukt
                        .fields
                        .iter()
                        .filter(|field| field.is_static())
                        .map(move |field| (def_id, field.name))
                })
                .collect(),
            target_bound: hir.items.iter().any(
                |item| matches!(&item.kind, HirItemKind::Import(import) if import.target.is_some()),
            ),
            target_import_defs: hir
                .items
                .iter()
                .flat_map(|item| match &item.kind {
                    HirItemKind::Import(import) if import.target.is_some() => import
                        .items
                        .iter()
                        .map(|import_item| import_item.def_id)
                        .collect(),
                    _ => Vec::new(),
                })
                .collect(),
            struct_fields: collect_struct_fields(hir, interner),
            alias_type_params: collect_alias_type_params(hir),
            gpu_builtins: FxHashMap::default(),
            ordo_order: FxHashMap::default(),
            failable_defs: RefCell::new(FxHashSet::default()),
            method_defs: collect_method_defs(hir),
            generator_defs: collect_generator_defs(hir),
            creo_hooks: collect_creo_hooks(hir, interner),
            mutable_loop_binders: collect_mutable_loop_binders(hir),
            function_err_types: RefCell::new(FxHashMap::default()),
            conversion_rows: crate::error_conversion::collect_rows(hir, interner),
            deferred_errors: RefCell::new(Vec::new()),
            needs_result_helper: Cell::new(false),
            big_int_json: Cell::new(false),
            in_main_frame: Cell::new(false),
            wide_int_value: Cell::new(false),
            in_wrapping_store_value: Cell::new(false),
            entry_args_name: hir.entry_args_name,
            result_calls: RefCell::new(FxHashSet::default()),
            closure_depth: Cell::new(0),
            unwrap_regions: Cell::new(0),
            current_err_ty: Cell::new(None),
            current_generator_yield_ty: Cell::new(None),
            current_ret_ty: Cell::new(None),
            block_depth: Cell::new(0),
            perge_routes: radix_codegen_shared::breakable::PergeRoutes::default(),
            carried_step: RefCell::new(None),
            carried_counter: Cell::new(0),
            transfers: crate::block_transfer::Transfers::default(),
            temps: RefCell::new(TempScope::new(std::iter::empty::<&str>())),
            size_bindings: RefCell::new(FxHashMap::default()),
            mut_boxes: RefCell::new(FxHashMap::default()),
            arm_narrow: RefCell::new(FxHashMap::default()),
            narrow_store_target: Cell::new(None),
            mut_arg_boxes: RefCell::new(FxHashMap::default()),
            mut_arg_calls_in_flight: RefCell::new(FxHashSet::default()),
            captured_callables: RefCell::new(FxHashMap::default()),
            current_self_def: Cell::new(None),
            entry_mode,
            host_environment: HostEnvironment::Process,
            served_routes: collect_served_routes(hir, types, interner),
            runtime_refs: RuntimeRefs::new(),
            host_worker_count: None,
            current_kernel: Cell::new(None),
            lane_launch: RefCell::new(None),
            lane_registrations: RefCell::new(Vec::new()),
            module_item_defs: hir
                .items
                .iter()
                .flat_map(|item| {
                    let mut defs = vec![item.def_id];
                    match &item.kind {
                        HirItemKind::Import(import) => {
                            defs.extend(import.items.iter().map(|it| it.def_id));
                        }
                        HirItemKind::Enum(enum_item) => {
                            defs.extend(enum_item.variants.iter().map(|variant| variant.def_id));
                        }
                        _ => {}
                    }
                    defs
                })
                .collect(),
            local_type_defs: hir
                .items
                .iter()
                .flat_map(|item| match &item.kind {
                    HirItemKind::Struct(_)
                    | HirItemKind::Enum(_)
                    | HirItemKind::Interface(_)
                    | HirItemKind::TypeAlias(_) => vec![item.def_id],
                    HirItemKind::Import(import) if import.selective => {
                        import.items.iter().map(|it| it.def_id).collect()
                    }
                    _ => Vec::new(),
                })
                .collect(),
            needs_io_fault_type: Cell::new(false),
        }
    }

    /// Install the target-neutral worker budget for this emitted module.
    pub fn set_host_worker_count(&mut self, count: HostWorkerCount) {
        self.host_worker_count = Some(count);
    }

    /// Record that the emitted module belongs to a Node project that also emits
    /// the provider modules of its Norma imports, so a `norma:time`
    /// or `norma:json` namespace import must be kept rather than elided.
    pub fn set_provider_imports_carried(&mut self, carried: bool) {
        self.provider_imports_carried = carried;
    }

    /// Whether the emission carries the provider modules of its Norma imports.
    #[must_use]
    pub(super) fn provider_imports_carried(&self) -> bool {
        self.provider_imports_carried
    }

    /// The kernel whose body is being emitted, when the current body belongs
    /// to one.
    #[must_use]
    pub fn current_kernel(&self) -> Option<DefId> {
        self.current_kernel.get()
    }

    /// Replace the current kernel for the body being emitted, returning the
    /// enclosing one for restoration when the body ends.
    pub(crate) fn replace_current_kernel(&self, kernel: Option<DefId>) -> Option<DefId> {
        self.current_kernel.replace(kernel)
    }

    /// Install the active lane launch for a body being emitted, returning the
    /// enclosing one for restoration when the body ends.
    pub(crate) fn replace_lane_launch(
        &self,
        launch: Option<LaneLaunchState>,
    ) -> Option<LaneLaunchState> {
        self.lane_launch.replace(launch)
    }

    /// The active lane launch, when the current body is a lane-launch closure.
    pub(crate) fn lane_launch(&self) -> Option<LaneLaunchState> {
        self.lane_launch.borrow().clone()
    }

    /// Creates a codegen instance for a module with the given namespace.
    #[must_use]
    pub fn new_module(
        hir: &HirModule,
        types: &'a TypeTable,
        interner: &'a Interner,
        namespace: Symbol,
    ) -> Self {
        Self::new_with_mode(hir, types, interner, EntryMode::Module { namespace })
    }

    /// Sets the collision-free declaring-module identity for the current unit.
    pub fn set_module_identity(&mut self, identity: String) {
        self.current_module_identity = Some(identity);
    }

    /// Records that the body spells the `result` namespace (`result.Result`), so
    /// the file imports it even when no failable declaration forced the helper.
    pub(crate) fn note_result_namespace(&self) {
        self.runtime_refs.note(runtime_api::Namespace::Result);
    }

    /// The TypeScript spelling of a runtime helper, recording its namespace so
    /// the file imports it. Every runtime helper call is spelled here, from the
    /// canonical table, never typed into an emitter. A row the TypeScript
    /// runtime does not carry is an internal error, reported at the end of
    /// emission with the spelling left as the row's id.
    pub(crate) fn runtime_helper(&self, item: &RuntimeItem) -> String {
        self.runtime_refs
            .spell(
                radix_codegen_shared::unsupported::Target::HirTypeScript,
                item,
            )
            .unwrap_or_else(|error| {
                self.deferred_errors.borrow_mut().push(CodegenError {
                    message: format!(
                        "TypeScript cannot spell runtime helper `{}.{}`: {error:?}",
                        item.ns.as_str(),
                        item.name
                    ),
                    args: vec![DiagnosticArg::new("issue", "typescript_runtime_helper")],
                });
                format!("{}.{}", item.ns.as_str(), item.name)
            })
    }

    /// The TypeScript spelling of a store-family runtime helper (`exact.store`,
    /// `exact.wrap`, `exact.clamp`) at `site`, recording its namespace like
    /// [`Self::runtime_helper`]. The [`HirStoreSite`] is the witness that the
    /// call sits at a store site: a width limit applies there and nowhere else.
    pub(crate) fn runtime_store_helper(
        &self,
        item: &RuntimeItem,
        site: &radix_hir::HirStoreSite,
    ) -> String {
        match runtime_api::spell_store(
            radix_codegen_shared::unsupported::Target::HirTypeScript,
            item,
            site,
        ) {
            Ok(spelled) => {
                self.runtime_refs.note(item.ns);
                spelled
            }
            Err(error) => {
                self.deferred_errors.borrow_mut().push(CodegenError {
                    message: format!(
                        "TypeScript cannot spell store helper `{}.{}`: {error:?}",
                        item.ns.as_str(),
                        item.name
                    ),
                    args: vec![DiagnosticArg::new("issue", "typescript_runtime_helper")],
                });
                format!("{}.{}", item.ns.as_str(), item.name)
            }
        }
    }

    /// `display.value`: the runtime call that renders a value under a display
    /// hint (`nota`, `scriptum` and composite members).
    pub(crate) fn display_value(&self) -> String {
        self.runtime_helper(&DISPLAY_VALUE)
    }

    /// The handler of this module serving `route`, when tier 1 answers it
    /// locally.
    pub(crate) fn served_route(&self, route: &str) -> Option<&ServedRoute> {
        self.served_routes
            .iter()
            .find(|served| served.route == route)
    }

    /// Resolves a source symbol into the spelling selected for TypeScript text.
    pub(super) fn resolve_symbol(&self, sym: Symbol) -> &str {
        self.names.resolve_symbol(sym)
    }

    pub(super) fn interner(&self) -> &Interner {
        self.names.interner()
    }

    /// Resolve a source symbol in an identifier position.
    ///
    /// String literals and object keys intentionally continue to use
    /// [`Self::resolve_symbol`], because changing their text would change
    /// program data.  Identifier positions use this helper so a legal Faber
    /// name such as `void` cannot produce invalid TypeScript.
    pub(super) fn resolve_ident(&self, sym: Symbol) -> String {
        sanitize_typescript_identifier(self.resolve_symbol(sym))
    }

    /// Target identifier for a declaration site that holds a name symbol plus
    /// its [`DefId`].
    ///
    /// Parameters and locals are prefixed; reading the shared `target_names`
    /// entry keeps the declaration spelling identical to [`Self::resolve_def`]
    /// at every use site. Other definitions fall back to the sanitized source
    /// spelling.
    pub(super) fn binding_ident(&self, def_id: DefId, name: Symbol) -> String {
        self.target_names
            .get(&def_id)
            .cloned()
            .unwrap_or_else(|| ts_target_binding_name(None, def_id, self.resolve_symbol(name)))
    }

    /// Whether `def_id` names a Norma library member. Only a library binding
    /// may take the name-based stdlib lowering: the locale supplies ordinary
    /// verbs (`lege`, `scribe`) as source names too, and a user function
    /// must never inherit runtime behavior by spelling alone.
    pub(super) fn is_library_binding(&self, def_id: DefId) -> bool {
        self.libraries
            .is_some_and(|libraries| libraries.items.contains_key(&def_id))
    }

    /// Whether `def_id` is an import-item binding of a target-native import,
    /// including aliases and a namespace binding.
    pub(super) fn is_target_import_binding(&self, def_id: DefId) -> bool {
        self.target_import_defs.contains(&def_id)
    }

    /// Whether `def_id` binds the `norma:time` namespace.
    pub(super) fn is_norma_time_module_binding(&self, def_id: DefId) -> bool {
        self.import_paths
            .get(&def_id)
            .is_some_and(|path| self.resolve_symbol(*path) == "norma:time")
    }

    /// Whether `receiver` is the `out` or `err` sink constant of a bound
    /// `norma:console` namespace. The sink contract lives in the provider
    /// interface, not in a local `method_defs` row, so the sink lowering names
    /// the member the emitted namespace declares.
    pub(super) fn is_console_sink_constant(&self, receiver: &HirExpression) -> bool {
        let HirExpressionKind::Field(namespace, member) = &receiver.kind else {
            return false;
        };
        let HirExpressionKind::Path(module) = namespace.kind else {
            return false;
        };
        self.import_paths
            .get(&module)
            .is_some_and(|path| is_stdlib_module(self.resolve_symbol(*path), "console"))
            && matches!(self.resolve_symbol(*member), "out" | "err")
    }

    /// Intrinsic routing reads the source binding, never its hygienic target spelling.
    pub(super) fn is_json_module_binding(&self, def_id: DefId) -> bool {
        self.names
            .resolve_def(def_id)
            .is_ok_and(|name| name == "json")
            || self.libraries.is_some_and(|libraries| {
                libraries
                    .items
                    .get(&def_id)
                    .is_some_and(|item| item.exported_name == "json")
            })
    }

    /// Whether `def_id` names a mutable loop binder (`for ... let mut x`).
    pub(super) fn is_mutable_loop_binder(&self, def_id: DefId) -> bool {
        self.mutable_loop_binders.contains(&def_id)
    }

    /// Resolves a semantic definition id into its target declaration name.
    pub(super) fn resolve_def(&self, def_id: DefId) -> &str {
        match self.names.resolve_def(def_id) {
            Ok(name) => self
                .target_names
                .get(&def_id)
                .map_or(name, String::as_str),
            Err(_) if self.gpu_builtins.contains_key(&def_id) => self.gpu_builtins[&def_id],
            Err(err) => self
                .libraries
                .and_then(|libraries| libraries.items.get(&def_id))
                .map_or_else(
                    || {
                        self.deferred_errors.borrow_mut().push(CodegenError {
                            message: format!(
                                "internal: definition id {} could not be resolved during TypeScript code generation",
                                err.def_id.0
                            ),
                            args: vec![
                                DiagnosticArg::new("issue", "typescript_unresolved_defid"),
                                DiagnosticArg::new("def_id", err.def_id.0.to_string()),
                            ],
                        });
                        MissingDefError::MARKER
                    },
                    |item| item.exported_name.as_str(),
                ),
        }
    }

    /// The local enum declaration for a definition, when one exists.
    pub(super) fn enum_item(&self, def_id: DefId) -> Option<&HirEnum> {
        self.enum_items.get(&def_id)
    }

    /// Semantic identity before target identifier hygiene (runtime builtins).
    pub(super) fn source_def_name(&self, def_id: DefId) -> &str {
        self.names
            .resolve_def(def_id)
            .unwrap_or_else(|_| self.resolve_def(def_id))
    }

    pub(super) fn resolve_expr_def(&self, def_id: DefId) -> &str {
        if self.current_self_def.get() == Some(def_id) {
            return "this";
        }
        self.resolve_def(def_id)
    }

    pub(super) fn variant_fields(&self, def_id: DefId) -> Option<&[Symbol]> {
        self.variant_fields.get(&def_id).map(Vec::as_slice)
    }

    pub(super) fn variant_enum_def(&self, def_id: DefId) -> Option<DefId> {
        self.variant_enums.get(&def_id).copied()
    }

    /// Runtime singleton for a builtin `status` variant (`status.done` → `sermo.Done`).
    pub(super) fn frame_status_value(
        &self,
        def_id: DefId,
    ) -> Option<&'static runtime_api::RuntimeItem> {
        self.frame_status_values.get(&def_id).copied()
    }

    /// Stable runtime marker identifying an enum declaration across modules.
    pub(super) fn enum_marker_id(&self, enum_def: DefId) -> String {
        let name = self.source_def_name(enum_def);
        if let Some(full_identity) = self.external_enum_modules.get(&enum_def) {
            return format!("{full_identity}.{name}");
        }
        if let Some(binding) = self.external_bindings.get(&enum_def) {
            return format!("{}.{name}", self.resolve_ident(*binding));
        }
        if let Some(ref id) = self.current_module_identity {
            return format!("{id}.{name}");
        }
        if let EntryMode::Module { namespace } = self.entry_mode {
            return format!("{}.{name}", self.resolve_ident(namespace));
        }
        name.to_owned()
    }

    /// Tagged-union discriminant property name for the enum owning `def_id`
    /// (an enum def or one of its variant defs). Unknown cross-file defs keep
    /// the historical `tag` spelling — matching emission before U-D2.
    pub(super) fn enum_discriminant_name(&self, def_id: DefId) -> &'static str {
        self.enum_discriminants
            .get(&def_id)
            .copied()
            .unwrap_or(decl::DEFAULT_DISCRIMINANT)
    }

    pub(super) fn optional_param_type(&self, def: DefId) -> Option<TypeId> {
        self.optional_param_types.get(&def).copied()
    }

    /// True when `def` is a parameter or annotated local of list type.
    pub(super) fn is_list_binding(&self, def: DefId) -> bool {
        self.list_bindings.contains(&def)
    }

    pub(super) fn function_param_types(&self, def_id: DefId) -> Option<&[TypeId]> {
        self.function_param_types.get(&def_id).map(Vec::as_slice)
    }

    /// The witness-less size parameters of a free function, with their position
    /// in `type_params`; `None` when the function has none.
    pub(super) fn runtime_size_params(&self, def_id: DefId) -> Option<&[RuntimeSizeParam]> {
        self.runtime_size_params.get(&def_id).map(Vec::as_slice)
    }

    /// The `limes` edge-policy type parameters of a free function, with their
    /// position in `type_params`; `None` when the function has none.
    pub(super) fn runtime_policy_params(&self, def_id: DefId) -> Option<&[(usize, Symbol)]> {
        self.runtime_policy_params.get(&def_id).map(Vec::as_slice)
    }

    /// Forwarded tensor word policies of a local free function, in declaration order.
    pub fn runtime_word_policy_params(
        &self,
        def_id: DefId,
    ) -> Option<&[(usize, Symbol, radix_hir::WordPolicySlot)]> {
        self.runtime_word_policy_params
            .get(&def_id)
            .map(Vec::as_slice)
    }

    /// Instance fields of a struct, in declaration order (empty for unknown
    /// cross-file defs whose HIR item is not in this program).
    pub(super) fn struct_fields(&self, def_id: DefId) -> &[TsStructField] {
        self.struct_fields.get(&def_id).map_or(&[], Vec::as_slice)
    }

    /// Whether `def_id` declares a `creo` post-construction hook.
    pub(super) fn struct_has_creo_hook(&self, def_id: DefId) -> bool {
        self.creo_hooks.contains(&def_id)
    }

    pub(super) fn replace_current_self_def(&self, def_id: Option<DefId>) -> Option<DefId> {
        self.current_self_def.replace(def_id)
    }

    pub(super) fn is_failable_def(&self, def_id: DefId) -> bool {
        self.failable_defs.borrow().contains(&def_id)
    }

    pub(super) fn set_failable_defs(&self, defs: FxHashSet<DefId>) {
        self.failable_defs.replace(defs);
    }

    /// Install the module's output tokens (one module is one locale).
    pub fn set_display_tokens(&mut self, tokens: radix_codegen_shared::names::DisplayTokens) {
        self.names.set_display_tokens(tokens);
    }

    /// The `nihil`-token spelled as a TS string literal for this module.
    pub(crate) fn none_literal(&self) -> String {
        ts_string_literal(&self.names.display_tokens().none)
    }

    /// The trailing `, { true_, false_, none }` argument of a runtime display
    /// call, or the empty string for the Latin tokens (the runtime default),
    /// so Latin output stays byte-identical.
    pub(crate) fn display_tokens_arg(&self) -> String {
        let tokens = self.names.display_tokens();
        if *tokens == radix_codegen_shared::names::DisplayTokens::latin() {
            return String::new();
        }
        format!(
            ", {{ true_: {}, false_: {}, none: {} }}",
            ts_string_literal(&tokens.true_),
            ts_string_literal(&tokens.false_),
            ts_string_literal(&tokens.none)
        )
    }

    /// The module's output tokens, read by emitters through the name catalog.
    #[must_use]
    pub fn display_tokens(&self) -> &radix_codegen_shared::names::DisplayTokens {
        self.names.display_tokens()
    }

    /// Install upstream function facts from the analyzed-application contract.
    pub fn set_failable_facts(&mut self, facts: &FailableFacts) {
        self.set_failable_defs(facts.failable.clone());
        for (def_id, err_ty) in &facts.err_tys {
            self.set_function_err_ty(*def_id, *err_ty);
        }
    }

    /// Whether expression code in this unit references an imported binding.
    pub(super) fn import_binding_is_used(&self, def_id: DefId) -> bool {
        self.path_uses.contains(&def_id)
    }

    /// Install imported library item names that are not present in local HIR.
    pub fn set_library_registry(&mut self, libraries: &'a LibraryRegistry) {
        self.libraries = Some(libraries);
    }

    /// Accept the reader-locale intrinsic spelling adapter. TypeScript
    /// intrinsic members keep their canonical registry spellings.
    pub fn set_intrinsic_surface(&mut self, _surface: &'a dyn IntrinsicSurface) {}

    /// Install the host runtime policy used by entry and worker emission.
    pub fn set_host_environment(&mut self, environment: HostEnvironment) {
        self.host_environment = environment;
    }

    pub(crate) fn host_environment(&self) -> HostEnvironment {
        self.host_environment
    }

    pub(crate) fn push_lane_registration(&self, registration: String) {
        self.lane_registrations.borrow_mut().push(registration);
    }

    pub(crate) fn is_module_item_def(&self, def_id: DefId) -> bool {
        self.module_item_defs.contains(&def_id)
    }

    /// Install compiler-owned GPU builtin call names keyed by their `DefId`s.
    ///
    /// GPU builtins (`global_invocation_id`, `workgroup_id`, …) are
    /// resolver-owned symbols with no local HIR declaration, so the name
    /// catalog cannot know them. The parent maps `MirKernelBuiltin` spellings
    /// at the dispatch boundary — the same seam the Rust backend uses for its
    /// `set_gpu_builtins`. Emission translates these calls into a self-contained
    /// host placeholder instead of an unresolved-definition error.
    pub fn set_gpu_builtins(&mut self, gpu_builtins: &[(DefId, &'static str)]) {
        self.gpu_builtins = gpu_builtins.iter().copied().collect();
    }

    /// Install the typecheck's `ordo` order table (need 494f0aab).
    ///
    /// `≺ ≻ ≼ ≽` over two values of one `ordo` orders by declared
    /// discriminant, so the rows resolve each comparison site to its variants'
    /// declared `i64` values instead of declaration position.
    pub fn set_ordo_order_rows(&mut self, comparisons: &FxHashMap<HirId, Vec<(DefId, i64)>>) {
        self.ordo_order.clone_from(comparisons);
    }

    /// The declared `(variant, discriminant)` rows for an ordo comparison
    /// site, when the typecheck recorded one.
    pub(super) fn ordo_order_rows(&self, lhs: HirId) -> Option<&[(DefId, i64)]> {
        self.ordo_order.get(&lhs).map(Vec::as_slice)
    }

    /// The emitted tag string for a variant, when the local HIR declares it.
    ///
    /// This is the spelling the variant constructor already writes into the
    /// tagged object, so the order comparison reads the same key.
    pub(super) fn variant_tag(&self, variant: DefId) -> Option<&str> {
        let name = self.enum_items.values().find_map(|enum_item| {
            enum_item
                .variants
                .iter()
                .find(|declared| declared.def_id == variant)
                .map(|declared| declared.name)
        })?;
        Some(self.resolve_symbol(name))
    }

    /// Whether the def id denotes a compiler-owned GPU builtin call.
    pub(super) fn is_gpu_builtin(&self, def_id: DefId) -> bool {
        self.gpu_builtins.contains_key(&def_id)
    }

    /// Return the target spelling of a compiler-owned GPU builtin.
    ///
    /// Callers must gate on [`Self::is_gpu_builtin`] first; the entry only
    /// exists after [`Self::set_gpu_builtins`] installed the def id.
    pub(super) fn gpu_builtin_spelling(&self, def_id: DefId) -> &'static str {
        self.gpu_builtins[&def_id]
    }

    /// Register a cross-file `DefId` (from a sibling module import) that the
    /// local HIR name catalog does not contain, together with the import
    /// binding that namespaces it. Registered defs are emitted as qualified
    /// references (`dom.Scope`) from [`Self::type_ref`] / [`Self::qualified_ref`].
    pub fn register_external_def(&mut self, def_id: DefId, name: Symbol, binding: Symbol) {
        self.register_named_def(def_id, name);
        self.external_bindings.insert(def_id, binding);
    }

    /// Register a variant of an imported union or `ordo`: its spelling and the
    /// payload fields (shared `commune` fields first) a pattern binds, so a
    /// qualified `module.Variant` pattern resolves like a local variant.
    ///
    /// A variant of an enum reached through an import `binding` is emitted as a
    /// qualified reference (`kit.Idle`); a transitive one keeps its bare name.
    pub fn register_external_variant(
        &mut self,
        enum_def: DefId,
        enum_module: Option<&str>,
        variant: DefId,
        name: Symbol,
        fields: Vec<Symbol>,
        binding: Option<Symbol>,
    ) {
        self.register_named_def(variant, name);
        self.variant_fields.insert(variant, fields);
        self.variant_enums.insert(variant, enum_def);
        if let Some(module_name) = enum_module {
            self.external_enum_modules
                .insert(enum_def, module_name.to_owned());
        }
        if let Some(binding) = binding {
            self.external_bindings.insert(variant, binding);
        }
    }

    /// Record that `member` of the imported module bound by `binding_def` is a
    /// failable function (its call returns a `result.Result`).
    pub fn register_external_failable_fn(&mut self, binding_def: DefId, member: Symbol) {
        self.external_failable_fns
            .entry(binding_def)
            .or_default()
            .insert(member);
    }

    /// Record that `member` of the imported nominal exported as `owner` is a
    /// failable method (its call returns a `result.Result`).
    pub fn register_external_failable_method(&mut self, owner: DefId, member: Symbol) {
        self.external_failable_methods.insert((owner, member));
    }

    /// Record that `member` of the imported module bound by `binding_def` expects
    /// leading run-time size arguments in the listed `Magnitudo` positions.
    pub fn register_external_size_params(
        &mut self,
        binding_def: DefId,
        member: Symbol,
        params: Vec<ExternalSizeParam>,
    ) {
        self.external_size_params
            .insert((binding_def, member), params);
    }

    pub(super) fn external_size_params(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<&[ExternalSizeParam]> {
        let HirExpressionKind::Path(namespace) = &receiver.kind else {
            return None;
        };
        self.external_size_params
            .get(&(*namespace, method))
            .map(Vec::as_slice)
    }

    /// Whether a field forces this method to use its separate target spelling.
    pub(super) fn is_colliding_method(&self, owner: DefId, method: Symbol) -> bool {
        self.colliding_methods.contains(&(owner, method))
    }

    /// A colliding method takes the collision-safe `name$m` declaration spelling.
    pub(super) fn class_method_name(&self, owner: DefId, method: Symbol) -> String {
        if self.is_colliding_method(owner, method) {
            format!("{}$m", self.resolve_symbol(method))
        } else {
            self.resolve_symbol(method).to_owned()
        }
    }

    /// Record that `owner`'s method `method` also names an instance field of the same struct. A
    /// class cannot declare both, so the method is emitted and called as `name$m`.
    pub fn register_colliding_method(&mut self, owner: DefId, method: Symbol) {
        self.colliding_methods.insert((owner, method));
    }

    /// Call-site spelling: interface and bound-parameter dispatch uses the shared
    /// `name$m` slot; nominal calls use the class declaration spelling.
    pub(super) fn receiver_method_name(
        &self,
        receiver_ty: Option<TypeId>,
        method: Symbol,
    ) -> String {
        let Some(ty) = receiver_ty else {
            return self.resolve_symbol(method).to_owned();
        };
        let mut ty = self.types.peel_access_marker(ty).1;
        while let Type::Alias(_, inner) | Type::Ref(_, inner) = self.types.get(ty) {
            ty = *inner;
        }
        if matches!(self.types.get(ty), Type::Interface(_) | Type::Param(_))
            || matches!(self.types.get(ty), Type::Applied(base, _) if matches!(self.types.get(*base), Type::Interface(_)))
        {
            return format!("{}$m", self.resolve_symbol(method));
        }
        let owner = match self.types.get(ty) {
            Type::Struct(def) => Some(*def),
            Type::Applied(base, _) => match self.types.get(*base) {
                Type::Struct(def) => Some(*def),
                _ => None,
            },
            _ => None,
        };
        owner.map_or_else(
            || self.resolve_symbol(method).to_owned(),
            |owner| self.class_method_name(owner, method),
        )
    }

    /// Record forwarded word-policy parameters without changing emitted calls.
    pub fn register_external_word_policy_params(
        &mut self,
        binding_def: DefId,
        member: Symbol,
        params: Vec<(usize, Symbol, radix_hir::WordPolicySlot)>,
    ) {
        self.external_word_policy_params
            .insert((binding_def, member), params);
    }

    /// Include imported call witnesses in local and exported forwarding discovery.
    pub fn prepare_imported_word_policy_params(&mut self, hir: &HirModule) {
        self.runtime_word_policy_params = radix_hir::module_word_policy_params(
            hir,
            self.types,
            self.interner,
            |namespace, member| {
                self.external_word_policy_params
                    .get(&(namespace, member))
                    .map(Vec::as_slice)
            },
        );
    }

    /// Read the recorded word-policy parameters of a namespace function.
    pub fn external_word_policy_params(
        &self,
        binding_def: DefId,
        member: Symbol,
    ) -> Option<&[(usize, Symbol, radix_hir::WordPolicySlot)]> {
        self.external_word_policy_params
            .get(&(binding_def, member))
            .map(Vec::as_slice)
    }

    /// Look up imported word-policy metadata only for a namespace path receiver.
    pub fn external_word_policy_params_for_receiver(
        &self,
        receiver: &HirExpression,
        member: Symbol,
    ) -> Option<&[(usize, Symbol, radix_hir::WordPolicySlot)]> {
        let HirExpressionKind::Path(namespace) = &receiver.kind else {
            return None;
        };
        self.external_word_policy_params(*namespace, member)
    }

    /// Record the forwarded edge-policy parameters an imported namespace function expects as
    /// leading run-time arguments, in declaration order.
    pub fn register_external_policy_params(
        &mut self,
        binding_def: DefId,
        member: Symbol,
        params: Vec<(usize, Symbol)>,
    ) {
        self.external_policy_params
            .insert((binding_def, member), params);
    }

    /// The forwarded edge-policy arguments a namespace call must pass.
    pub(super) fn external_policy_params(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<&[(usize, Symbol)]> {
        let HirExpressionKind::Path(namespace) = &receiver.kind else {
            return None;
        };
        self.external_policy_params
            .get(&(*namespace, method))
            .map(Vec::as_slice)
    }

    /// Record that `binding_def` shadows an import binding and `method` is a function export of
    /// that imported namespace. The call site emits through `import_def`, not the local binding.
    pub fn register_shadowed_namespace_call(
        &mut self,
        binding_def: DefId,
        method: Symbol,
        import_def: DefId,
    ) {
        self.shadowed_namespace_calls
            .insert((binding_def, method), import_def);
    }

    /// The import binding a shadowed path receiver's method call must be emitted through.
    pub(super) fn shadowed_namespace_call(
        &self,
        binding_def: DefId,
        method: Symbol,
    ) -> Option<DefId> {
        self.shadowed_namespace_calls
            .get(&(binding_def, method))
            .copied()
    }

    /// Record declared types for parameter and local bindings. A receiver
    /// expression the checker left untyped resolves its member through them,
    /// mirroring the checker's binding-type fallback.
    pub fn register_binding_declared_types(
        &mut self,
        types: impl IntoIterator<Item = (DefId, TypeId)>,
    ) {
        self.binding_declared_types.extend(types);
    }

    /// The declared type registered for a parameter or local binding, if any.
    pub(super) fn binding_declared_type(&self, binding_def: DefId) -> Option<TypeId> {
        self.binding_declared_types.get(&binding_def).copied()
    }

    /// Record that `enum_def` was imported selectively under `binding`, so its
    /// variants resolve as `<binding>.<Variant>`.
    pub fn register_selective_enum_binding(&mut self, enum_def: DefId, binding: Symbol) {
        self.selective_enum_bindings.insert(enum_def, binding);
    }

    /// Record that a selective import item `def_id` names a type-only export
    /// (`type` alias or `interface`), so import emission marks it `type`.
    pub fn register_type_only_import(&mut self, def_id: DefId) {
        self.type_only_import_defs.insert(def_id);
    }

    /// Whether a selective import item `def_id` names a type-only export.
    pub(super) fn is_type_only_import(&self, def_id: DefId) -> bool {
        self.type_only_import_defs.contains(&def_id)
    }

    /// Register a `DefId` spelling without qualifying it through an import
    /// binding. Used for transitive library leaves that have a file-interface
    /// export but no consumer HIR import (the rust DEFID001 class).
    pub fn register_named_def(&mut self, def_id: DefId, name: Symbol) {
        self.names.register_def(def_id, name);
        self.target_names.entry(def_id).or_insert_with(|| {
            let source = self.names.resolve_symbol(name);
            ts_target_binding_name(self.names.binding_kind(def_id), def_id, source)
        });
    }

    /// Whether `def_id` is a generic type alias (`type X<T> = …`).
    pub(super) fn alias_is_generic(&self, def_id: DefId) -> bool {
        self.alias_type_params
            .get(&def_id)
            .is_some_and(|params| !params.is_empty())
    }

    /// Qualified spelling for a cross-module reference: the import binding
    /// that namespaces the member, followed by the member name (`dom.Scope`),
    /// or `<ns>.<Enum>.<Variant>` / `<Enum>.<Variant>` for an imported enum
    /// variant so colliding variant names across enums stay distinct.
    /// Returns `None` for local definitions and for external defs registered
    /// without a namespace binding.
    pub(super) fn qualified_ref(&self, def_id: DefId) -> Option<String> {
        if let Some(binding) = self.external_bindings.get(&def_id).copied() {
            if let Some(enum_def) = self.variant_enum_def(def_id)
                && self.known_def_name(enum_def).is_some()
            {
                return Some(format!(
                    "{}.{}.{}",
                    self.resolve_ident(binding),
                    self.source_def_name(enum_def),
                    self.source_def_name(def_id)
                ));
            }
            return Some(format!(
                "{}.{}",
                self.resolve_ident(binding),
                self.resolve_def(def_id)
            ));
        }
        if let Some(enum_def) = self.variant_enum_def(def_id)
            && let Some(enum_binding) = self.selective_enum_bindings.get(&enum_def).copied()
        {
            return Some(format!(
                "{}.{}",
                self.resolve_ident(enum_binding),
                self.source_def_name(def_id)
            ));
        }
        None
    }

    /// Whether `def_id` is the compiler-supplied ordering contract (D1.4).
    pub(super) fn is_ordering_contract(&self, def_id: DefId) -> bool {
        self.types.ordering_contract == Some(def_id)
    }

    /// Whether `def_id` is the compiler-supplied sinking contract (0c4d3dc1).
    pub(super) fn is_sinking_contract(&self, def_id: DefId) -> bool {
        self.types.sinking_contract == Some(def_id)
    }

    /// Spelling for a definition in a type-reference position: qualified by
    /// its import binding when the def is a cross-module export (`dom.Scope`),
    /// otherwise the plain target declaration name.
    pub(super) fn type_ref(&self, def_id: DefId) -> std::borrow::Cow<'_, str> {
        // A missing semantic definition is still reported through the deferred
        // codegen diagnostic, but its marker must not leak into generated TS as
        // the identifier `unresolved_def` (TS2304). Type positions have a
        // sound target fallback; value construction handles the same marker at
        // its own seam in `struct_constructor_ts`.
        let resolved = self.resolve_def(def_id);
        if resolved == MissingDefError::MARKER {
            return std::borrow::Cow::Borrowed("any");
        }
        if let Some(carrier) = frame_carrier(self.source_def_name(def_id)) {
            return std::borrow::Cow::Owned(self.runtime_helper(carrier));
        }
        if let Some(binding) = self.external_bindings.get(&def_id) {
            std::borrow::Cow::Owned(format!("{}.{}", self.resolve_ident(*binding), resolved))
        } else {
            if resolved == "IoFault" && !self.local_type_defs.contains(&def_id) {
                self.needs_io_fault_type.set(true);
            }
            std::borrow::Cow::Borrowed(resolved)
        }
    }

    fn take_deferred_errors(&self) -> Vec<CodegenError> {
        self.deferred_errors.borrow_mut().drain(..).collect()
    }

    pub(super) fn has_failable_defs(&self) -> bool {
        !self.failable_defs.borrow().is_empty()
    }

    pub(super) fn big_int_json(&self) -> bool {
        self.big_int_json.get()
    }

    pub(super) fn needs_result_helper(&self) -> bool {
        self.needs_result_helper.get()
    }

    pub(super) fn replace_in_main_frame(&self, in_main: bool) -> bool {
        self.in_main_frame.replace(in_main)
    }

    /// Whether the value being emitted rides the exact `bigint` carrier.
    pub(super) fn wide_int_value(&self) -> bool {
        self.wide_int_value.get()
    }

    /// Install the exact-carrier flag for a reduction product term and return
    /// the previous value so the caller can restore it.
    pub(super) fn replace_wide_int_value(&self, wide: bool) -> bool {
        self.wide_int_value.replace(wide)
    }

    /// Whether the value being emitted is a wrapping slot's store source.
    pub(super) fn in_wrapping_store_value(&self) -> bool {
        self.in_wrapping_store_value.get()
    }

    /// Install the wrapping-store-source flag and return the previous value so
    /// the caller can restore it.
    pub(super) fn replace_in_wrapping_store_value(&self, inside: bool) -> bool {
        self.in_wrapping_store_value.replace(inside)
    }

    /// Whether `local` is the entry's raw `args` binding, which the runtime
    /// supplies: `runtime_provided` with no initializer, named by the entry,
    /// and typed as the list of program arguments.
    pub(super) fn is_entry_args_local(&self, local: &HirLocal) -> bool {
        local.runtime_provided
            && local.init.is_none()
            && self.entry_args_name == Some(local.name)
            && local.ty.is_some_and(|ty| {
                matches!(
                    self.types.get(ty),
                    Type::Array(element)
                        if matches!(
                            self.types.get(*element),
                            Type::Primitive(Primitive::String)
                        )
                )
            })
    }

    /// D17.8: a failable call here has no handler and no `⇥` channel and sits
    /// directly in `main`, so it throws the error.
    pub(super) fn unhandled_call_throws(&self) -> bool {
        self.in_main_frame.get() && self.current_err_ty().is_none()
    }

    /// Record that `expr` is a failable call whose `Result` the surrounding
    /// statement consumes raw.
    pub(super) fn mark_result_call(&self, expr: &HirExpression) {
        self.result_calls.borrow_mut().insert(expr.id);
    }

    pub(super) fn unmark_result_call(&self, expr: &HirExpression) {
        self.result_calls.borrow_mut().remove(&expr.id);
    }

    /// Whether the call `expr` was marked to be consumed as its raw `Result`.
    pub(super) fn is_result_call(&self, expr: &HirExpression) -> bool {
        self.result_calls.borrow().contains(&expr.id)
    }

    /// Enters a closure frame. A closure is its own failure frame: it neither
    /// inherits the enclosing function's `⇥` channel (its `return` is a plain
    /// value of the closure) nor the enclosing protected regions (the
    /// nested-failure sentinel never crosses a closure). A `fac`/`cape` body
    /// inside the closure opens its own channel and region again.
    pub(super) fn enter_closure(&self) -> ClosureFrame {
        self.closure_depth.set(self.closure_depth.get() + 1);
        ClosureFrame {
            err_ty: self.current_err_ty.replace(None),
            unwrap_regions: self.unwrap_regions.replace(0),
        }
    }

    pub(super) fn leave_closure(&self, frame: &ClosureFrame) {
        self.closure_depth
            .set(self.closure_depth.get().saturating_sub(1));
        self.current_err_ty.set(frame.err_ty);
        self.unwrap_regions.set(frame.unwrap_regions);
    }

    pub(super) fn enter_unwrap_region(&self) {
        self.unwrap_regions.set(self.unwrap_regions.get() + 1);
    }

    pub(super) fn leave_unwrap_region(&self) {
        self.unwrap_regions
            .set(self.unwrap_regions.get().saturating_sub(1));
    }

    /// Whether the code being written sits in a `try`/`catch` region whose
    /// catch converts the failure sentinel into the error channel.
    pub(super) fn in_unwrap_region(&self) -> bool {
        self.unwrap_regions.get() > 0
    }

    /// How a failable call `expr` (already known failable) is consumed.
    ///
    /// `Ok(true)`: unwrap through the nested-failure sentinel (inside a
    /// failable function or `fac`/`cape` body, off a result position).
    /// `Ok(false)`: leave the call as is — a raw result position, `main`'s
    /// own frame (which throws instead), or a closure frame.
    ///
    /// # Errors
    ///
    /// A call that needs the sentinel outside any region that catches it
    /// fails closed instead of leaking the sentinel as an exception.
    pub(super) fn nested_failable_unwrap(
        &self,
        expr: &HirExpression,
    ) -> Result<bool, CodegenError> {
        if self.result_calls.borrow().contains(&expr.id) {
            return Ok(false);
        }
        if self.current_err_ty().is_none() {
            // A closure frame has no channel of its own outside a `fac`/`cape`
            // body (unless it declares `⇥`, which gives it one), so a failable
            // call here has no handler to leave through: the analyzer rejects
            // it, and the emitter refuses rather than leak a `Result`.
            if self.closure_depth.get() > 0 {
                return Err(CodegenError {
                    message: "failable call in a TypeScript closure outside a handler".to_owned(),
                    args: vec![DiagnosticArg::new("issue", "ts_failable_call_in_closure")],
                });
            }
            return Ok(false);
        }
        if self.unwrap_regions.get() == 0 {
            return Err(CodegenError {
                message: "failable call in an unprotected TypeScript position".to_owned(),
                args: vec![DiagnosticArg::new(
                    "issue",
                    "ts_failable_nested_call_unprotected",
                )],
            });
        }
        Ok(true)
    }

    pub(super) fn set_needs_result_helper(&self, needed: bool) {
        self.needs_result_helper.set(needed);
    }

    pub(super) fn set_function_err_ty(&self, def_id: DefId, ty: TypeId) {
        self.function_err_types.borrow_mut().insert(def_id, ty);
    }

    pub(super) fn function_err_ty(&self, def_id: DefId) -> Option<TypeId> {
        self.function_err_types.borrow().get(&def_id).copied()
    }

    /// The `⇥` channel a declaration publishes, and therefore the only
    /// reason its emitted signature returns a `result.Result`. A body-level
    /// `ad` marks the row failable but does not add a declared channel: its
    /// failure throws like any other unprotected route failure, and importers
    /// see the non-failable signature their file interface carries.
    pub(super) fn effective_err_ty(&self, def_id: DefId) -> Option<TypeId> {
        if !self.is_failable_def(def_id) {
            return None;
        }
        self.function_err_ty(def_id)
    }

    /// Whether `def_id` names a locally declared generator function.
    pub(super) fn is_generator_def(&self, def_id: DefId) -> bool {
        self.generator_defs.contains(&def_id)
    }

    /// The receiver genus's own `sink` contract member, when the ⇇ operator's
    /// receiver holds one: the operator lowers to this member call, exactly
    /// as its method twin does. The contract fixes the member stem, so the
    /// lookup resolves candidate spellings; collections and views never reach
    /// it (their sink forms lower by carrier type, not by member name).
    pub(super) fn sink_method_symbol(&self, receiver: &HirExpression) -> Option<Symbol> {
        let peeled = self.types.peel_access_marker(receiver.ty?).1;
        let mut receiver = self.types.get(peeled);
        while let Type::Ref(_, inner) | Type::Alias(_, inner) = receiver {
            receiver = self.types.get(*inner);
        }
        let (Type::Struct(owner) | Type::Interface(owner)) = receiver else {
            return None;
        };
        self.method_defs
            .iter()
            .find_map(|((candidate_owner, symbol), _)| {
                (*candidate_owner == *owner && self.interner.resolve(*symbol) == "sink")
                    .then_some(*symbol)
            })
    }

    /// Whether `method` on a receiver of type `receiver_ty` is a failable
    /// genus method (its call returns a `result.Result`).
    pub(super) fn is_failable_method_call(&self, receiver: &HirExpression, method: Symbol) -> bool {
        if let HirExpressionKind::Path(namespace) = &receiver.kind
            && self
                .external_failable_fns
                .get(namespace)
                .is_some_and(|members| members.contains(&method))
        {
            return true;
        }
        let Some(receiver_ty) = receiver.ty else {
            return false;
        };
        if self.is_failable_tensor_method_call(Some(receiver_ty), method)
            || matches!(
                self.at_read_kind(Some(receiver_ty), method),
                Some(
                    crate::expr::AtReadKind::List
                        | crate::expr::AtReadKind::Map
                        | crate::expr::AtReadKind::Text
                )
            )
        {
            return true;
        }
        // need 7797c432 and the 2026-11-25 ruling: a list window (`sectio`)
        // or count (`prima` / `ultima` / `omissa`) reports an out-of-range
        // request on the error channel, so its call is failable.
        if self.trim_kind(Some(receiver_ty), method).is_some()
            || self.is_failable_float_round_call(Some(receiver_ty), method)
            || self.is_failable_scalar_arith_method_call(Some(receiver_ty), method)
        {
            return true;
        }
        // A `mut` parameter or an alias reaches the genus through its wrapper.
        let mut receiver = self.types.get(receiver_ty);
        while let Type::Ref(_, inner) | Type::Alias(_, inner) = receiver {
            receiver = self.types.get(*inner);
        }
        let (Type::Struct(owner) | Type::Interface(owner)) = receiver else {
            return false;
        };
        self.method_defs
            .get(&(*owner, method))
            .is_some_and(|def_id| self.effective_err_ty(*def_id).is_some())
            || self.external_failable_methods.contains(&(*owner, method))
    }

    /// Whether `method` on `receiver_ty` is a failable `Fractus` rounding method
    /// (`pavimentum` / `rotunda` / `tectum` / `trunca`, without the glyph prefix).
    pub(super) fn is_failable_float_round_call(
        &self,
        receiver_ty: Option<TypeId>,
        method: Symbol,
    ) -> bool {
        let Some(ty) = receiver_ty else {
            return false;
        };
        let (_, payload) = self.types.peel_access_marker(ty);
        matches!(
            self.types.get(payload),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
        ) && matches!(
            radix_intrinsics::IntrinsicId::from_canonical_key(self.resolve_symbol(method)),
            Some(
                radix_intrinsics::IntrinsicId::Floor
                    | radix_intrinsics::IntrinsicId::Round
                    | radix_intrinsics::IntrinsicId::Ceiling
                    | radix_intrinsics::IntrinsicId::Truncate
            )
        )
    }

    /// Whether `method` on `receiver_ty` is one of the nine failable scalar
    /// arithmetic methods (`divisa`/`divida`, `modulata`/`modula`, `potentia`,
    /// `sinistrata`/`sinistra`, `dextrata`/`dextra`) over a receiver family the
    /// emitter lowers onto the error channel (issue #2491; the mir-lower twin
    /// is #2614). The bounded integer families fail through the exact runtime
    /// helpers (zero divisor, negative shift or exponent, overflow); the float
    /// families carry the channel the checker types but never report on it
    /// except for a zero divisor or a float remainder. The unbounded (`inf`)
    /// and decimal (`d64`) widths route through their own lowerings and stay
    /// out of this set.
    pub(super) fn is_failable_scalar_arith_method_call(
        &self,
        receiver_ty: Option<TypeId>,
        method: Symbol,
    ) -> bool {
        let Some(ty) = receiver_ty else {
            return false;
        };
        let name = radix_intrinsics::IntrinsicId::from_canonical_key(self.resolve_symbol(method));
        let shift = matches!(
            name,
            Some(radix_intrinsics::IntrinsicId::ShiftedLeft)
                | Some(radix_intrinsics::IntrinsicId::ShiftLeft)
                | Some(radix_intrinsics::IntrinsicId::ShiftedRight)
                | Some(radix_intrinsics::IntrinsicId::ShiftRight)
        );
        if !shift
            && !matches!(
                name,
                Some(radix_intrinsics::IntrinsicId::Divided)
                    | Some(radix_intrinsics::IntrinsicId::Divide)
                    | Some(radix_intrinsics::IntrinsicId::Modulo)
                    | Some(radix_intrinsics::IntrinsicId::ModuloAssign)
                    | Some(radix_intrinsics::IntrinsicId::Power)
            )
        {
            return false;
        }
        let (_, payload) = self.types.peel_access_marker(ty);
        let receiver = crate::expr::normalize_receiver_type(self.types.get(payload), self);
        if let Type::SaturatingWord(width) = receiver {
            return !width.is_unbounded()
                && !width.is_decimal()
                && matches!(
                    name,
                    Some(
                        radix_intrinsics::IntrinsicId::Divide
                            | radix_intrinsics::IntrinsicId::ModuloAssign
                            | radix_intrinsics::IntrinsicId::ShiftLeft
                            | radix_intrinsics::IntrinsicId::ShiftRight
                    )
                );
        }
        match receiver {
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned) => true,
            Type::SizedNumeric(Primitive::Int | Primitive::Signed | Primitive::Unsigned, width) => {
                !width.is_unbounded() && !width.is_decimal()
            }
            // A float receiver carries `potentia`, `divisa` and `modulata`;
            // the bitwise shifts need an integer receiver and cannot type here.
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => !shift,
            _ => false,
        }
    }

    /// Which receiver an `at` read (la `apud`) is over, when `method` on a
    /// receiver of type `receiver_ty` is one (need 65f5bb07).
    pub(super) fn at_read_kind(
        &self,
        receiver_ty: Option<TypeId>,
        method: Symbol,
    ) -> Option<crate::expr::AtReadKind> {
        if radix_intrinsics::IntrinsicId::from_canonical_key(self.resolve_symbol(method))
            != Some(radix_intrinsics::IntrinsicId::At)
        {
            return None;
        }
        crate::expr::at_read_kind_of(self, receiver_ty?)
    }

    /// Which checked list trim, if any, `method` on a receiver of type
    /// `receiver_ty` is (need 7797c432; 2026-11-25 ruling): a `sectio` over a
    /// list reports its bounds and `prima` / `ultima` / `omissa` their count on
    /// the error channel. A text `sectio` reports its code-point bounds the
    /// same way.
    pub(super) fn trim_kind(
        &self,
        receiver_ty: Option<TypeId>,
        method: Symbol,
    ) -> Option<crate::expr::TrimKind> {
        let receiver_ty = receiver_ty?;
        let kind =
            match radix_intrinsics::IntrinsicId::from_canonical_key(self.resolve_symbol(method)) {
                Some(radix_intrinsics::IntrinsicId::Slice) => crate::expr::TrimKind::Slice,
                Some(radix_intrinsics::IntrinsicId::Take) => crate::expr::TrimKind::Take,
                Some(radix_intrinsics::IntrinsicId::TakeLast) => crate::expr::TrimKind::TakeLast,
                Some(radix_intrinsics::IntrinsicId::Drop) => crate::expr::TrimKind::Drop,
                _ => return None,
            };
        match crate::expr::normalize_receiver_type(self.types.get(receiver_ty), self) {
            // A byte list (`list<b8>` / `octeti`) normalizes to `Octeti` and
            // shares the list rows, so it takes the same checked window: its
            // carrier is the same `Array<number>`.
            Type::Array(_) | Type::BoundedArray { .. } | Type::Primitive(Primitive::Bytes) => {
                Some(kind)
            }
            Type::Primitive(Primitive::String | Primitive::Ascii)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
                if kind == crate::expr::TrimKind::Slice =>
            {
                Some(crate::expr::TrimKind::TextSlice)
            }
            _ => None,
        }
    }

    /// Whether `method` on a receiver of type `receiver_ty` is the tensor method
    /// form `accipe` / `ponde`: a failable call over the text error. The carrier's
    /// `accipeChecked` / `pondeChecked` return a `result.Result<_, string>`.
    pub(super) fn is_failable_tensor_method_call(
        &self,
        receiver_ty: Option<TypeId>,
        method: Symbol,
    ) -> bool {
        matches!(
            radix_intrinsics::IntrinsicId::from_canonical_key(self.resolve_symbol(method)),
            Some(radix_intrinsics::IntrinsicId::Get | radix_intrinsics::IntrinsicId::Set)
        ) && receiver_ty.is_some_and(|ty| {
            matches!(
                crate::expr::normalize_receiver_type(self.types.get(ty), self),
                Type::Tensor(_, _)
            )
        })
    }

    pub(super) fn is_direct_failable_call(&self, expr: &HirExpression) -> bool {
        let HirExpressionKind::Call(callee, _, _, _) = &expr.kind else {
            return false;
        };
        let HirExpressionKind::Path(def_id) = &callee.kind else {
            return false;
        };
        // A named function with a declared `⇥` channel, or a value (closure,
        // function-typed parameter) whose function type carries its own `⇥`
        // channel. A body-level `ad` marks the row failable but returns a
        // plain value, so it is not a result at the call site.
        self.effective_err_ty(*def_id).is_some()
            || callee.ty.is_some_and(
                |ty| matches!(self.types.get(ty), Type::Func(sig) if sig.err.is_some()),
            )
    }

    pub(super) fn current_err_ty(&self) -> Option<TypeId> {
        self.current_err_ty.get()
    }

    pub(super) fn replace_current_err_ty(&self, ty: Option<TypeId>) -> Option<TypeId> {
        self.current_err_ty.replace(ty)
    }

    /// Installs the size-name map for the body being emitted and returns the
    /// previous map so the caller can restore it.
    pub(super) fn replace_size_bindings(
        &self,
        bindings: FxHashMap<Symbol, String>,
    ) -> FxHashMap<Symbol, String> {
        self.size_bindings.replace(bindings)
    }

    /// The emitted local that carries `name`'s run-time size, when the current
    /// function bound it.
    pub(super) fn size_binding(&self, name: Symbol) -> Option<String> {
        self.size_bindings.borrow().get(&name).cloned()
    }

    /// The local a marked size argument's operand name (`size n`) reads, when
    /// the enclosing function bound a size of that name.
    pub(super) fn size_binding_named(&self, name: &str) -> Option<String> {
        self.size_bindings
            .borrow()
            .iter()
            .find(|(symbol, _)| self.resolve_symbol(**symbol) == name)
            .map(|(_, local)| local.clone())
    }

    /// Installs the scalar `mut` parameter box map for the body being emitted
    /// and returns the previous map so the caller can restore it.
    pub(super) fn replace_mut_boxes(
        &self,
        boxes: FxHashMap<DefId, String>,
    ) -> FxHashMap<DefId, String> {
        self.mut_boxes.replace(boxes)
    }

    /// The one-element box sharing `def_id`'s `mut` parameter with the caller,
    /// when the current function declared one.
    pub(super) fn mut_box(&self, def_id: DefId) -> Option<String> {
        self.mut_boxes.borrow().get(&def_id).cloned()
    }

    /// Installs per-read casts for scrutinees this arm rebinds, and returns the
    /// map to restore when the arm body finishes. Nested arms merge on top.
    pub(super) fn push_arm_narrows(
        &self,
        extra: FxHashMap<DefId, String>,
    ) -> FxHashMap<DefId, String> {
        let previous = self.arm_narrow.borrow().clone();
        let mut merged = previous.clone();
        merged.extend(extra);
        self.arm_narrow.replace(merged);
        previous
    }

    /// Restores the scrutinee-cast map [`Self::push_arm_narrows`] replaced.
    pub(super) fn restore_arm_narrows(&self, previous: FxHashMap<DefId, String>) {
        self.arm_narrow.replace(previous);
    }

    /// The narrowed TypeScript type of a scrutinee read, when this arm rebinds
    /// that binding. Store targets return `None` so the write keeps the original
    /// name.
    pub(super) fn arm_narrow_cast(&self, def_id: DefId) -> Option<String> {
        if self.narrow_store_target.get() == Some(def_id) {
            return None;
        }
        self.arm_narrow.borrow().get(&def_id).cloned()
    }

    /// Marks `def_id` as the path being emitted as a store target. `None` clears
    /// it. Returns the previous target.
    pub(super) fn set_narrow_store_target(&self, def_id: Option<DefId>) -> Option<DefId> {
        self.narrow_store_target.replace(def_id)
    }

    /// The current `mut` box map, so a nested closure can keep the enclosing
    /// function's boxes active while adding its own.
    pub(super) fn mut_boxes_snapshot(&self) -> FxHashMap<DefId, String> {
        self.mut_boxes.borrow().clone()
    }

    /// Installs the statement-position `mut` argument box map and returns the
    /// previous map so the caller can restore it.
    pub(super) fn replace_mut_arg_boxes(
        &self,
        boxes: FxHashMap<HirId, String>,
    ) -> FxHashMap<HirId, String> {
        self.mut_arg_boxes.replace(boxes)
    }

    /// The box a statement-position `mut` argument passes, keyed by that
    /// argument expression's id.
    pub(super) fn mut_arg_box(&self, id: HirId) -> Option<String> {
        self.mut_arg_boxes.borrow().get(&id).cloned()
    }

    pub(super) fn replace_captured_callables(
        &self,
        values: FxHashMap<HirId, String>,
    ) -> FxHashMap<HirId, String> {
        self.captured_callables.replace(values)
    }

    pub(super) fn captured_callable(&self, id: HirId) -> Option<String> {
        self.captured_callables.borrow().get(&id).cloned()
    }

    /// Mark a call as being wrapped for `mut` arguments. Returns false when the
    /// call is already in flight, so the wrapper's inner emission does not wrap
    /// it a second time.
    pub(super) fn begin_mut_arg_call(&self, id: HirId) -> bool {
        self.mut_arg_calls_in_flight.borrow_mut().insert(id)
    }

    /// Clear the in-flight marker for a wrapped call.
    pub(super) fn end_mut_arg_call(&self, id: HirId) {
        self.mut_arg_calls_in_flight.borrow_mut().remove(&id);
    }

    pub(super) fn replace_current_generator_yield_ty(&self, ty: Option<TypeId>) -> Option<TypeId> {
        self.current_generator_yield_ty.replace(ty)
    }

    pub(super) fn current_generator_yield_ty(&self) -> Option<TypeId> {
        self.current_generator_yield_ty.get()
    }

    pub(super) fn current_ret_ty(&self) -> Option<TypeId> {
        self.current_ret_ty.get()
    }

    pub(super) fn replace_current_ret_ty(&self, ty: Option<TypeId>) -> Option<TypeId> {
        self.current_ret_ty.replace(ty)
    }

    pub(super) fn perge_routes(&self) -> &radix_codegen_shared::breakable::PergeRoutes {
        &self.perge_routes
    }

    pub(crate) fn next_carried_id(&self) -> u32 {
        let next = self.carried_counter.get();
        self.carried_counter.set(next.wrapping_add(1));
        next
    }

    pub(crate) fn replace_carried_step(&self, step: Option<CarriedStep>) -> Option<CarriedStep> {
        self.carried_step.replace(step)
    }

    pub(crate) fn carried_step_snapshot(&self) -> Option<CarriedStep> {
        self.carried_step.borrow().clone()
    }

    pub(crate) fn enter_carried_loop(&self, loop_id: HirId) -> Option<Option<HirId>> {
        let mut guard = self.carried_step.borrow_mut();
        let context = guard.as_mut()?;
        if context.bodies.iter().any(|(id, _)| *id == loop_id) {
            Some(context.active_loop.replace(loop_id))
        } else {
            None
        }
    }

    pub(crate) fn leave_carried_loop(&self, previous: Option<Option<HirId>>) {
        if let Some(previous) = previous
            && let Some(context) = self.carried_step.borrow_mut().as_mut()
        {
            context.active_loop = previous;
        }
    }

    pub(crate) fn enter_carried_body(&self, span: radix_diagnostics::Span) -> CarriedBodyGuard {
        let mut guard = self.carried_step.borrow_mut();
        let Some(context) = guard.as_mut() else {
            return CarriedBodyGuard {
                active: false,
                next_label: None,
            };
        };
        if !context.in_body
            && context
                .active_loop
                .is_some_and(|id| context.bodies.contains(&(id, span)))
        {
            context.in_body = true;
            let next_label = context
                .uses_next
                .then(|| format!("__carry_next_{}", self.next_carried_id()));
            context.next_label = next_label.clone();
            CarriedBodyGuard {
                active: true,
                next_label,
            }
        } else {
            CarriedBodyGuard {
                active: false,
                next_label: None,
            }
        }
    }

    pub(crate) fn leave_carried_body(&self, entered: CarriedBodyGuard) {
        if entered.active
            && let Some(context) = self.carried_step.borrow_mut().as_mut()
        {
            context.in_body = false;
            context.next_label = None;
        }
    }

    /// The compiler temporary `<kind><n>` for `(kind, key)` in the function
    /// being emitted; one key always yields one name.
    pub(super) fn temp_name(&self, kind: char, key: u32) -> String {
        self.temps.borrow_mut().name(kind, key)
    }

    /// Starts a fresh temporary scope and returns the one it replaces; hand the
    /// result to [`Self::end_temp_scope`] when the function is done.
    pub(super) fn begin_temp_scope(&self, scope: TempScope) -> TempScope {
        self.temps.replace(scope)
    }

    /// Restores the scope [`Self::begin_temp_scope`] replaced.
    pub(super) fn end_temp_scope(&self, previous: TempScope) {
        self.temps.replace(previous);
    }

    /// A temporary scope clash-free against every name `function` uses.
    pub(super) fn function_temp_scope(&self, function: &HirFunction) -> TempScope {
        let mut names = UserNames::new(self);
        names.visit_function(function);
        TempScope::new(names.names)
    }

    /// A temporary scope clash-free against every name `block` uses.
    pub(super) fn block_temp_scope(&self, block: &HirBlock) -> TempScope {
        let mut names = UserNames::new(self);
        names.visit_block(block);
        TempScope::new(names.names)
    }

    /// A temporary scope clash-free against every name `item` uses.
    fn item_temp_scope(&self, item: &HirItem) -> TempScope {
        let mut names = UserNames::new(self);
        names.visit_item(item);
        TempScope::new(names.names)
    }

    /// The emitted spelling of a definition id, or `None` when it is unknown;
    /// unlike [`Self::resolve_def`] it never records a deferred error.
    pub(super) fn known_def_name(&self, def_id: DefId) -> Option<String> {
        if let Ok(name) = self.names.resolve_def(def_id) {
            return Some(
                self.target_names
                    .get(&def_id)
                    .map_or(name, String::as_str)
                    .to_owned(),
            );
        }
        self.libraries
            .and_then(|libraries| libraries.items.get(&def_id))
            .map(|item| item.exported_name.clone())
    }

    /// Records entry into a [`crate::stmt::generate_block`] and returns the
    /// block's nesting depth (1 for the outermost function body / entry block).
    pub(super) fn enter_block(&self) -> u32 {
        let next = self.block_depth.get() + 1;
        self.block_depth.set(next);
        next
    }

    /// Leaves the innermost [`crate::stmt::generate_block`] nesting level.
    pub(super) fn leave_block(&self) {
        self.block_depth
            .set(self.block_depth.get().saturating_sub(1));
    }

    /// Dispatches one top-level HIR item to the declaration emitter.
    ///
    /// Item-specific formatting lives in `decl` so this module can remain the
    /// backend's phase coordinator instead of accumulating every TypeScript
    /// surface form in one file.
    fn write_item(
        &self,
        item: &HirItem,
        cli: Option<&cli_ir::CliProgram>,
        writer: &mut CodeWriter,
    ) -> Result<(), CodegenError> {
        // Functions and methods start their own scope in `decl`; every other
        // item (field initialisers, constants) gets one here.
        let previous = self.begin_temp_scope(self.item_temp_scope(item));
        let result = self.write_item_kind(item, cli, writer);
        self.end_temp_scope(previous);
        result
    }

    fn write_item_kind(
        &self,
        item: &HirItem,
        cli: Option<&cli_ir::CliProgram>,
        writer: &mut CodeWriter,
    ) -> Result<(), CodegenError> {
        match &item.kind {
            HirItemKind::Function(func) => {
                if func.field_walk_template {
                    return Ok(());
                }
                // TS4-3: the declared return type is visible to `generate_block`
                // so a statement-only non-void body gets an implicit tail return
                // (otherwise TS2355 fires on every statement-mode discerne).
                let previous_ret_ty = self.replace_current_ret_ty(func.ret_ty);
                let command = cli.and_then(|program| {
                    program.commands.iter().find(|command| {
                        command.module_path.is_none() && command.function_symbol == func.name
                    })
                });
                let result = match command {
                    Some(command) => decl::generate_function_with_cli_args_type(
                        self,
                        item.def_id,
                        func,
                        writer,
                        Some(&crate::cli::command_args_interface_name(command)),
                    ),
                    None => decl::generate_function(self, item.def_id, func, writer),
                };
                self.replace_current_ret_ty(previous_ret_ty);
                result?;
            }
            HirItemKind::Struct(strukt) => {
                decl::generate_class(self, item.def_id, strukt, writer)?;
            }
            HirItemKind::Enum(enum_item) => {
                decl::generate_enum(self, item.def_id, enum_item, writer)?;
            }
            HirItemKind::Interface(interface) => {
                decl::generate_interface(self, interface, writer)?;
            }
            HirItemKind::TypeAlias(alias) => decl::generate_type_alias(self, alias, writer)?,
            HirItemKind::Constant(constant) => decl::generate_const(self, constant, writer)?,
            HirItemKind::Import(import) => decl::generate_import(self, import, writer)?,
            HirItemKind::Space(_) => {} // Reachable space values are rejected by the capability gate.
            HirItemKind::Schema(_) => {
                // Schema decls are type-level relational metadata with no
                // TypeScript runtime representation; never emitted.
            }
        }
        Ok(())
    }
}

/// Whether `name` is a runtime namespace identifier the generated file may
/// import (`display`, `regex`, ...): the names `reserved_names` lists for
/// TypeScript, tested without allocating. A user binding of that name would
/// shadow the import.
fn is_runtime_namespace(name: &str) -> bool {
    // WHY: `result` has no TABLE row; `note_result_namespace` imports it for
    // every failable surface, so the table scan alone would miss it.
    name == runtime_api::Namespace::Result.as_str()
        || runtime_api::TABLE.iter().any(|item| {
            item.targets
                .contains(&radix_codegen_shared::unsupported::Target::HirTypeScript)
                && item.ns.as_str() == name
        })
}

/// Return a TypeScript-safe spelling for a source identifier.
///
/// The Faber lexer accepts these words as ordinary identifiers in source
/// positions.  TypeScript does not permit them as bindings, so append one
/// underscore.  Keeping the transformation deterministic gives declarations
/// and references a stable shared spelling without touching literal text.
///
/// This list now covers function, type, enum, constant, import, and interface
/// names only. Parameters and locals are emitted with their kind prefix
/// (`p_` / `l_`) and never consult it: the prefix is the escape.
fn sanitize_typescript_identifier(name: &str) -> String {
    const RESERVED: &[&str] = &[
        // ECMAScript hard and strict-mode reserved words.
        "break",
        "case",
        "catch",
        "class",
        "const",
        "continue",
        "debugger",
        "default",
        "delete",
        "do",
        "else",
        "enum",
        "export",
        "extends",
        "false",
        "finally",
        "for",
        "function",
        "if",
        "import",
        "in",
        "instanceof",
        "let",
        "new",
        "null",
        "return",
        "super",
        "switch",
        "this",
        "throw",
        "true",
        "try",
        "typeof",
        "var",
        "void",
        "while",
        "with",
        "yield",
        // TypeScript strict-mode words that cannot be binding identifiers.
        "await",
        "implements",
        "interface",
        "package",
        "private",
        "protected",
        "public",
        "static",
        // Strict-mode restricted identifiers: `arguments` and `eval` cannot be
        // binding identifiers in strict-mode code (modules are always strict).
        "arguments",
        "eval",
    ];
    if RESERVED.contains(&name) || is_runtime_namespace(name) {
        format!("{name}_")
    } else {
        name.to_owned()
    }
}

/// The failure state a closure frame replaces and restores
/// (see [`TsCodegen::enter_closure`]).
pub(super) struct ClosureFrame {
    err_ty: Option<TypeId>,
    unwrap_regions: u32,
}

/// Per-enum tagged-union discriminant property names, keyed by both the enum
/// `DefId` and each variant `DefId` so declaration emission and pattern reads
/// make the same naming decision (U-D2 `tela-d2-ts-tag-discriminant`).
fn collect_enum_discriminants(
    hir: &HirModule,
    interner: &Interner,
) -> FxHashMap<DefId, &'static str> {
    let mut discriminants = FxHashMap::default();
    for item in &hir.items {
        if let HirItemKind::Enum(enum_item) = &item.kind {
            let name = decl::enum_discriminant_name(
                &enum_item.commune_fields,
                &enum_item.variants,
                interner,
            );
            discriminants.insert(item.def_id, name);
            for variant in &enum_item.variants {
                discriminants.insert(variant.def_id, name);
            }
        }
    }
    discriminants
}

fn collect_optional_param_types(hir: &HirModule) -> FxHashMap<DefId, TypeId> {
    #[derive(Default)]
    struct OptionalParams(FxHashMap<DefId, TypeId>);
    impl HirVisitor for OptionalParams {
        fn visit_param(&mut self, param: &HirParam) {
            if param.optional && param.default.is_none() {
                self.0.insert(param.def_id, param.ty);
            }
            if let Some(default) = &param.default {
                self.visit_expr(default);
            }
        }
    }
    let mut visitor = OptionalParams::default();
    walk_program(&mut visitor, hir);
    visitor.0
}

fn collect_list_bindings(hir: &HirModule, types: &TypeTable) -> FxHashSet<DefId> {
    struct ListBindings<'a> {
        types: &'a TypeTable,
        found: FxHashSet<DefId>,
    }
    impl HirVisitor for ListBindings<'_> {
        fn visit_param(&mut self, param: &HirParam) {
            if matches!(self.types.get(param.ty), Type::Array(_)) {
                self.found.insert(param.def_id);
            }
            if let Some(default) = &param.default {
                self.visit_expr(default);
            }
        }

        fn visit_local(&mut self, local: &radix_hir::HirLocal) {
            if local
                .ty
                .is_some_and(|ty| matches!(self.types.get(ty), Type::Array(_)))
            {
                self.found.insert(local.def_id);
            }
            radix_hir::visit::walk_local(self, local);
        }
    }
    let mut visitor = ListBindings {
        types,
        found: FxHashSet::default(),
    };
    walk_program(&mut visitor, hir);
    visitor.found
}

fn collect_runtime_size_params(
    hir: &HirModule,
    types: &TypeTable,
) -> FxHashMap<DefId, Vec<RuntimeSizeParam>> {
    let mut functions = FxHashMap::default();
    for item in &hir.items {
        if let HirItemKind::Function(func) = &item.kind {
            let params = crate::size_binding::runtime_size_entries(types, func);
            if !params.is_empty() {
                functions.insert(item.def_id, params);
            }
        }
    }
    functions
}

fn collect_runtime_policy_params(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
) -> FxHashMap<DefId, Vec<(usize, Symbol)>> {
    let mut functions = FxHashMap::default();
    for item in &hir.items {
        if let HirItemKind::Function(func) = &item.kind {
            let params = crate::size_binding::unbound_policy_params(types, func, |method| {
                radix_intrinsics::IntrinsicId::from_canonical_key(interner.resolve(method))
                    == Some(radix_intrinsics::IntrinsicId::Edge)
            });
            if !params.is_empty() {
                functions.insert(item.def_id, params);
            }
        }
    }
    functions
}

pub(crate) fn collect_transitive_word_policy_params(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
) -> FxHashMap<DefId, Vec<(usize, Symbol, radix_hir::WordPolicySlot)>> {
    radix_hir::module_word_policy_params(hir, types, interner, |_, _| None)
}

fn collect_function_param_types(hir: &HirModule) -> FxHashMap<DefId, Vec<TypeId>> {
    let mut functions = FxHashMap::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                functions.insert(
                    item.def_id,
                    func.params.iter().map(|param| param.ty).collect(),
                );
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    functions.insert(
                        method.def_id,
                        method.func.params.iter().map(|param| param.ty).collect(),
                    );
                }
            }
            _ => {}
        }
    }
    functions
}

fn collect_variant_fields(hir: &HirModule) -> FxHashMap<DefId, Vec<Symbol>> {
    let mut fields = FxHashMap::default();
    for item in &hir.items {
        if let HirItemKind::Enum(enum_item) = &item.kind {
            for variant in &enum_item.variants {
                fields.insert(
                    variant.def_id,
                    enum_item
                        .commune_fields
                        .iter()
                        .chain(variant.fields.iter())
                        .map(|field| field.name)
                        .collect(),
                );
            }
        }
    }
    fields
}

fn collect_variant_enums(hir: &HirModule) -> FxHashMap<DefId, DefId> {
    let mut enums = FxHashMap::default();
    for item in &hir.items {
        if let HirItemKind::Enum(enum_item) = &item.kind {
            for variant in &enum_item.variants {
                enums.insert(variant.def_id, item.def_id);
            }
        }
    }
    enums
}

fn collect_alias_type_params(hir: &HirModule) -> FxHashMap<DefId, Vec<Symbol>> {
    let mut type_params = FxHashMap::default();
    for item in &hir.items {
        let HirItemKind::TypeAlias(alias) = &item.kind else {
            continue;
        };
        let names: Vec<Symbol> = alias
            .type_params
            .iter()
            .filter(|param| param.is_typus())
            .map(|param| param.name)
            .collect();
        if !names.is_empty() {
            type_params.insert(item.def_id, names);
        }
    }
    type_params
}

/// One struct instance field, with the metadata `value`/`json` conversion needs:
/// optionality (`sponte`), default expression, and the JSON wire key from the
/// `@ json { nomen = "…" }` annotation (defaults to the source field name).
#[derive(Clone)]
pub(super) struct TsStructField {
    pub name: Symbol,
    pub ty: TypeId,
    pub sponte: bool,
    pub init: Option<HirExpression>,
    pub wire_name: String,
}

/// Collect struct instance fields into a `DefId → fields` map so expression
/// emission can generate `value`/`json` extraction and boxing without re-walking
/// top-level items.
fn collect_struct_fields(
    hir: &HirModule,
    interner: &Interner,
) -> FxHashMap<DefId, Vec<TsStructField>> {
    let mut structs = FxHashMap::default();
    for item in &hir.items {
        let HirItemKind::Struct(strukt) = &item.kind else {
            continue;
        };
        let fields = strukt
            .fields
            .iter()
            .map(|field| TsStructField {
                name: field.name,
                ty: field.ty,
                sponte: field.sponte,
                init: field.init.clone(),
                wire_name: struct_field_wire_name(field, interner)
                    .unwrap_or_else(|| interner.resolve(field.name).to_owned()),
            })
            .collect();
        structs.insert(item.def_id, fields);
    }
    structs
}

/// Read the `@ json { nomen = "…" }` wire key off a field's annotations.
fn struct_field_wire_name(field: &HirField, interner: &Interner) -> Option<String> {
    field.annotations.iter().find_map(|annotation| {
        if interner.resolve(annotation.family) != "json" {
            return None;
        }
        annotation.fields.iter().find_map(|annotation_field| {
            if interner.resolve(annotation_field.name) != "nomen" {
                return None;
            }
            annotation_string_value(&annotation_field.value)
                .map(|sym| interner.resolve(sym).to_owned())
        })
    })
}

/// String payload of an annotation value, accepting both the canonical
/// `HirAnnotationValue::String` and the braced-literal `Expr(String)` form.
fn annotation_string_value(value: &HirAnnotationValue) -> Option<Symbol> {
    match value {
        HirAnnotationValue::String(sym) => Some(*sym),
        HirAnnotationValue::Expr(expr) => match &expr.kind {
            HirExpressionKind::Literal(radix_hir::HirLiteral::String(sym)) => Some(*sym),
            _ => None,
        },
        _ => None,
    }
}

/// Generate a complete TypeScript module from HIR.
///
/// # Errors
///
/// Returns [`CodegenError`] when any declaration, expression, or type cannot be
/// represented in TypeScript.
pub fn generate_module<'a>(
    hir: &HirModule,
    types: &'a TypeTable,
    interner: &'a Interner,
    namespace: Symbol,
) -> Result<TypeScriptOutput, CodegenError> {
    TsCodegen::new_module(hir, types, interner, namespace).emit_module(hir)
}

impl Codegen for TsCodegen<'_> {
    type Output = TypeScriptOutput;

    /// Emits a complete TypeScript compilation unit from checked HIR.
    ///
    /// The fact triple lives on `self` by construction contract (ARCH-U5):
    /// the per-call `types`/`interner` parameters of the shared trait seam
    /// arrive here unused — the tables installed at the construction site
    /// are the ones emission reads.
    fn generate(
        &self,
        hir: &HirModule,
        _: &TypeTable,
        _: &Interner,
    ) -> Result<TypeScriptOutput, CodegenError> {
        self.emit_module(hir)
            .map(|output| self.with_worker_count(output))
    }
}

impl TsCodegen<'_> {
    /// Emits a complete TypeScript compilation unit from checked HIR.
    ///
    /// Top-level declarations are emitted first, followed by the optional entry
    /// block. Entry code is wrapped in an IIFE so Faber's package entry can
    /// contain statements without becoming ambient TypeScript; the wrapper is
    /// marked `async` only when the lowered block actually contains `await`.
    fn emit_module(&self, hir: &HirModule) -> Result<TypeScriptOutput, CodegenError> {
        self.emit_module_with_cli(hir, None)
    }

    /// Emit a CLI entry program: the ordinary module body plus the TypeScript
    /// CLI support (`CliArgs`, help, parser) and a CLI-parsed entry binding.
    ///
    /// # Errors
    ///
    /// Returns [`CodegenError`] when the CLI surface is beyond the narrow
    /// slice ([`crate::cli::generate_cli_support`]) or ordinary module emission
    /// fails.
    pub fn generate_cli(
        &self,
        hir: &HirModule,
        _types: &TypeTable,
        _interner: &Interner,
        cli_program: &cli_ir::CliProgram,
    ) -> Result<TypeScriptOutput, CodegenError> {
        self.emit_module_with_cli(hir, Some(cli_program))
            .map(|output| self.with_worker_count(output))
    }

    /// Prefix the module with its declared worker budget, spelled for the
    /// configured host environment. A lane launch always needs the declaration,
    /// so a module that emits one falls back to the runtime default when no
    /// count was configured. A module without either carries no declaration.
    fn with_worker_count(&self, mut output: TypeScriptOutput) -> TypeScriptOutput {
        let count = match self.host_worker_count {
            Some(count) => Some(count),
            None if self
                .runtime_refs
                .used()
                .contains(&runtime_api::Namespace::LaneLaunch) =>
            {
                Some(HostWorkerCount::RuntimeDefault)
            }
            None => None,
        };
        if let Some(count) = count {
            let script_prefix = "// Generated by radix - do not edit\n\n(() => {\n";
            if self.host_environment == HostEnvironment::Browser
                && let Some(body) = output.code.strip_prefix(script_prefix)
            {
                output.code = format!(
                    "{script_prefix}{}",
                    crate::with_host_worker_count_for(
                        body.to_owned(),
                        count,
                        self.host_environment
                    )
                );
            } else {
                output.code =
                    crate::with_host_worker_count_for(output.code, count, self.host_environment);
            }
        }
        output
    }

    fn emit_module_with_cli(
        &self,
        hir: &HirModule,
        cli: Option<&cli_ir::CliProgram>,
    ) -> Result<TypeScriptOutput, CodegenError> {
        if cli.is_some() && self.host_environment == HostEnvironment::Browser {
            return Err(CodegenError {
                message: "TypeScript CLI emission requires a process host".to_owned(),
                args: vec![DiagnosticArg::new("issue", "ts_cli_requires_process_host")],
            });
        }
        radix_codegen_shared::unsupported::reject_genus_collection_keys(
            self.types,
            radix_codegen_shared::unsupported::Target::HirTypeScript,
        )?;
        radix_codegen_shared::reject_hir_errors(hir)?;
        radix_codegen_shared::reject_space_loop(
            hir,
            self.types,
            radix_target::Target::HirTypeScript,
        )?;
        radix_codegen_shared::reject_complex_type(
            self.types,
            radix_codegen_shared::unsupported::Target::HirTypeScript,
        )?;
        radix_codegen_shared::reject_param_float_type(
            self.types,
            radix_codegen_shared::unsupported::Target::HirTypeScript,
        )?;
        radix_codegen_shared::reject_param_decimal_type(
            self.types,
            radix_codegen_shared::unsupported::Target::HirTypeScript,
        )?;
        crate::types::reject_symbolic_int_type(hir, self.types)?;
        radix_codegen_shared::reject_tensor_lift(
            hir,
            self.types,
            self.interner,
            radix_codegen_shared::unsupported::Target::HirTypeScript,
        )?;
        radix_codegen_shared::reject_unbounded_integer(
            self.types,
            radix_codegen_shared::unsupported::Target::HirTypeScript,
        )?;

        // Parent must pre-install failable facts via set_failable_facts.
        // If not pre-installed, treat as no failable defs.
        self.set_needs_result_helper(
            self.has_failable_defs() || failable::contains_result_surface(hir),
        );
        let frame_helper = uses_frame_helper(hir);
        let mut forced = FxHashSet::default();
        if self.needs_result_helper() {
            forced.insert(TsNeedsKind::ResultHelper);
        }
        // Preserve the historical instans fold: the old caller always passed
        // instans_helper as `false`, so InstansHelper was forced exactly when
        // frame_helper was.
        if frame_helper {
            forced.insert(TsNeedsKind::FrameHelper);
            forced.insert(TsNeedsKind::InstantHelper);
            // Tier 1 (A4/U8): the runtime conversation reads the shared
            // route table before the builtin routes.
            forced.insert(TsNeedsKind::RouteTableHelper);
        }
        if !self.served_routes.is_empty() {
            forced.insert(TsNeedsKind::RouteTableHelper);
        }
        let needs = collect_ts_needs(self, hir, forced);
        self.big_int_json
            .set(needs.contains(TsNeedsKind::BigIntJsonCodec));

        // The body is written first: the header's `@faber/runtime` import is
        // derived from the namespaces the body spelled (`runtime_refs`), so a
        // file imports a namespace if and only if its text references it.
        let mut body = CodeWriter::new();
        for item in &hir.items {
            if !is_emitted_module_item(self, item, frame_helper) {
                continue;
            }
            self.write_item(item, cli, &mut body)?;
            body.newline();
        }

        for registration in self.lane_registrations.borrow().iter() {
            body.writeln(registration);
            body.newline();
        }

        if !self.served_routes.is_empty() {
            write_route_registrations(self, &self.served_routes, &mut body);
            body.newline();
        }

        if let EntryMode::Module { namespace } = self.entry_mode {
            write_module_exports(self, hir, namespace, frame_helper, &mut body);
        }

        if let Some(program) = cli {
            crate::cli::generate_cli_support(program, &mut body)?;
            body.newline();
        }

        let node_lane_worker_guard = self.host_environment == HostEnvironment::Process
            && self
                .runtime_refs
                .used()
                .contains(&runtime_api::Namespace::LaneLaunch);
        if matches!(self.entry_mode, EntryMode::Script)
            && let Some(entry) = &hir.entry
        {
            if node_lane_worker_guard {
                body.writeln("if (faberIsMainThread) {");
            }
            if let Some(program) = cli {
                write_cli_entry(self, entry, program, &mut body)?;
            } else {
                let entry_is_async = expr::block_contains_await(entry, self);
                // `main exit <expr>`: the arrow returns the tail's value,
                // which becomes `process.exitCode`, never a `process.exit`
                // argument: an explicit exit can cut Node's pending pipe
                // writes, losing tail `print` output when stdout is a pipe.
                // `exitCode` ends the process with the same status after the
                // event loop has drained.
                let ends_process =
                    radix_codegen_shared::entry_exit::entry_exit_expr(entry, self.types).is_some();
                let browser = self.host_environment == HostEnvironment::Browser;
                let fault_catch = entry_fault_catch(browser, true);
                // The entry reports an escaping fault and returns the runner's
                // trap status 70; the catch formats the failure for stderr.
                if ends_process && !entry_is_async {
                    if browser {
                        body.write("((code: number | bigint) => { if (code < 0 || code > 255) { (globalThis as any).console.error(\"error: main exit code outside 0..255\"); } return globalThis.Number(code); })(");
                    } else {
                        body.write("((code: number | bigint) => { const __faberProcess = (globalThis as any).process; if (code < 0 || code > 255) { (globalThis as any).console.error(\"error: main exit code outside 0..255\"); if (__faberProcess?.exit) { __faberProcess.exit(70); } } if (__faberProcess) { __faberProcess.exitCode = globalThis.Number(code); } return globalThis.Number(code); })(");
                    }
                }
                // `generate_block` supplies the braces: the arrow body is the
                // entry block itself, closed by its own `}`. A wrapping arrow
                // reports the escaping fault, so a non-async entry returns the
                // inner call's value (the `main exit` value) through the
                // wrapper.
                if entry_is_async {
                    body.write("(async () => { try { return await (async () => ");
                } else {
                    body.write("(() => { try { return (() => ");
                }
                let was_main = self.replace_in_main_frame(true);
                let previous_temps = self.begin_temp_scope(self.block_temp_scope(entry));
                let block_result = stmt::generate_function_block(self, entry, &mut body);
                self.end_temp_scope(previous_temps);
                self.replace_in_main_frame(was_main);
                block_result?;
                if entry_is_async {
                    body.write(&fault_catch);
                    if ends_process {
                        if browser {
                            body.writeln("().then((code: number | bigint) => { if (code < 0 || code > 255) { (globalThis as any).console.error(\"error: main exit code outside 0..255\"); } });");
                        } else {
                            body.writeln("().then((code: number | bigint) => { const __faberProcess = (globalThis as any).process; if (code < 0 || code > 255) { (globalThis as any).console.error(\"error: main exit code outside 0..255\"); if (__faberProcess?.exit) { __faberProcess.exit(70); } } if (__faberProcess) { __faberProcess.exitCode = globalThis.Number(code); } });");
                        }
                    } else {
                        body.writeln("();");
                    }
                } else {
                    body.write(&fault_catch);
                    if ends_process {
                        body.write("()");
                        body.writeln(");");
                    } else {
                        body.writeln("();");
                    }
                }
            }
            if node_lane_worker_guard {
                let run_worker = self.runtime_helper(&runtime_api::LANE_LAUNCH_RUN_WORKER);
                body.writeln("} else {");
                body.writeln(&format!("  {run_worker}(faberWorkerData);"));
                body.writeln("}");
            }
        } else if node_lane_worker_guard {
            let run_worker = self.runtime_helper(&runtime_api::LANE_LAUNCH_RUN_WORKER);
            body.writeln("if (!faberIsMainThread) {");
            body.writeln(&format!("  {run_worker}(faberWorkerData);"));
            body.writeln("}");
        }

        // A script with no entry refuses at startup, like the runner, C, sexp
        // and Swift: print the runner's no-entry text and, on a process host,
        // end with its software status 70. A module entry (library shape)
        // carries no executable entry and stays a no-op.
        if matches!(self.entry_mode, EntryMode::Script) && hir.entry.is_none() {
            let browser = self.host_environment == HostEnvironment::Browser;
            let indent = if node_lane_worker_guard {
                body.writeln("if (faberIsMainThread) {");
                "  "
            } else {
                ""
            };
            body.writeln(&format!(
                "{indent}(globalThis as any).console.error(\"error: {}\");",
                radix_codegen_shared::entry_exit::NO_ENTRY_FUNCTION
            ));
            if !browser {
                body.writeln(&format!(
                    "{indent}if ((globalThis as any).process) {{ (globalThis as any).process.exitCode = 70; }}"
                ));
            }
            if node_lane_worker_guard {
                body.writeln("}");
            }
        }

        // The file is a module (not a script) when it carries any module
        // marker: a recorded runtime namespace import, a needs-driven regex,
        // instant or interval import, an import of another module, or exports
        // (module mode). A script-form
        // file that declares top-level names is also made a module, with an
        // explicit `export {};`: a script's top-level declarations share the
        // global scope with lib.dom, so a user `print` (or `name`, `open`, ...)
        // would collide with it (TS2394/TS2451). A script with no top-level
        // declaration (a bare entry) stays a script. The recorded runtime set
        // is complete here, the body having been written.
        if needs.contains(TsNeedsKind::FrameHelper) {
            self.runtime_refs.note(runtime_api::Namespace::Sermo);
        }
        let has_module_marker = !self.runtime_refs.used().is_empty()
            || needs.contains(TsNeedsKind::RegexHelper)
            || needs.contains(TsNeedsKind::InstantHelper)
            || needs.contains(TsNeedsKind::IntervalHelper)
            || needs.contains(TsNeedsKind::StdinHelper)
            || matches!(self.entry_mode, EntryMode::Module { .. })
            || hir
                .items
                .iter()
                .any(|item| matches!(item.kind, HirItemKind::Import(_)));
        let needs_module_marker =
            !has_module_marker && !module_export_names(self, hir, frame_helper).is_empty();

        if needs.contains(TsNeedsKind::ResultHelper) {
            self.runtime_refs.note(runtime_api::Namespace::Result);
        }

        let deferred = self.take_deferred_errors();
        if let Some(err) = deferred.into_iter().next() {
            return Err(err);
        }

        let body_text = body.finish();
        // Entry catches must handle failures from imported code as well as
        // locally emitted failure objects, so retain their failable arm.
        let pages_helpers_needed = body_text.contains("__faberPages");
        let trap_helpers_needed = pages_helpers_needed
            || body_text.contains("__faberRaise(")
            || body_text.contains("__faberAbortClass(");
        let header = emit_module_header(
            self,
            &needs,
            needs_module_marker,
            trap_helpers_needed,
            pages_helpers_needed,
        );
        let code = if !has_module_marker
            && !needs_module_marker
            && self.runtime_refs.used().is_empty()
            && !self.needs_io_fault_type.get()
        {
            let prefix = "// Generated by radix - do not edit\n\n";
            let rest = header.strip_prefix(prefix).unwrap_or(&header);
            format!("{prefix}(() => {{\n{rest}{body_text}}})();\n")
        } else {
            header + &body_text
        };
        Ok(TypeScriptOutput { code })
    }
}

/// Emit the CLI entry IIFE: bind the parsed record, run the entry body, then
/// apply the declared exit (fixed literal, binding, or args field). The raw
/// runtime args local is replaced by the parser result, so it is skipped in the
/// statement loop.
fn write_cli_entry(
    codegen: &TsCodegen<'_>,
    entry: &HirBlock,
    program: &cli_ir::CliProgram,
    body: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let browser = codegen.host_environment == HostEnvironment::Browser;
    // The subcommand entry only dispatches: `dispatchCliOrExit` parses and
    // routes, and its per-command arms call the generated command function
    // with a typed args record. No single-command parser, no args binding.
    if program.mode == cli_ir::CliMode::Subcommand {
        body.writeln("(() => { try {");
        body.indented(|writer| writer.writeln("dispatchCliOrExit();"));
        body.write(&cli_fault_catch(browser, true));
        return Ok(());
    }
    let args_local = entry.statements.iter().find_map(|stmt| {
        let HirStatementKind::Local(local) = &stmt.kind else {
            return None;
        };
        if local.init.is_some() {
            return None;
        }
        (codegen.resolve_symbol(local.name) == program.entry_args).then_some(local)
    });
    let entry_is_async = expr::block_contains_await(entry, codegen);
    body.writeln(if entry_is_async {
        "(async () => { try {"
    } else {
        "(() => { try {"
    });
    let was_main = codegen.replace_in_main_frame(true);
    let previous_temps = codegen.begin_temp_scope(codegen.block_temp_scope(entry));
    let _depth = codegen.enter_block();
    let mut result = Ok(());
    body.indented(|writer| {
        if entry_is_async {
            writer.writeln("await (async () => {");
        }
        writer.indented(|writer| {
            if let Some(local) = args_local {
                writer.write("const ");
                writer.write(&codegen.binding_ident(local.def_id, local.name));
                writer.writeln(" = parseCliArgsOrExit();");
            }
            for stmt in &entry.statements {
                if result.is_err() {
                    return;
                }
                let HirStatementKind::Local(local) = &stmt.kind else {
                    result = stmt::generate_stmt(codegen, stmt, writer);
                    continue;
                };
                if args_local.is_some_and(|args| args.def_id == local.def_id) {
                    continue;
                }
                result = stmt::generate_stmt(codegen, stmt, writer);
            }
            if result.is_err() {
                return;
            }
            crate::cli::generate_cli_exit(codegen, entry, program.exit.as_ref(), writer);
        });
        if entry_is_async {
            writer.writeln("})();");
        }
    });
    codegen.leave_block();
    codegen.end_temp_scope(previous_temps);
    codegen.replace_in_main_frame(was_main);
    result?;
    body.write(&cli_fault_catch(browser, true));
    Ok(())
}

/// Assemble the generated file's header: the provenance line, the runtime
/// namespace import, the regex package import and the imports each needed
/// helper kind spells, in a fixed order.
fn emit_module_header(
    codegen: &TsCodegen<'_>,
    needs: &TsNeeds,
    needs_module_marker: bool,
    trap_helpers_needed: bool,
    pages_helpers_needed: bool,
) -> String {
    let mut header = CodeWriter::new();
    header.writeln("// Generated by radix - do not edit");
    header.newline();
    if let Some(import) = ts_imports(&codegen.runtime_refs) {
        header.writeln(&import);
        header.newline();
    }

    if codegen.host_environment == HostEnvironment::Process
        && codegen
            .runtime_refs
            .used()
            .contains(&runtime_api::Namespace::LaneLaunch)
    {
        header.writeln(
            "// @ts-ignore TS2307: the corpus build does not install Node's type declarations.",
        );
        header.writeln("import { isMainThread as faberIsMainThread, workerData as faberWorkerData, Worker as FaberWorker, MessageChannel as FaberMessageChannel, receiveMessageOnPort as faberReceiveMessageOnPort } from \"node:worker_threads\";");
        header.newline();
    }

    // RD-13: the regex carrier (`regex.Regex`, `regex.Match`) is the
    // runtime package's `regex` namespace, imported by the table's
    // spelling rule; no inline prelude.
    if needs.contains(TsNeedsKind::RegexHelper) {
        header.writeln("import * as regex from \"@faber/runtime/regex\";");
        header.newline();
    }

    if needs.contains(TsNeedsKind::InstantHelper) {
        header.writeln("import * as instans from \"@faber/runtime/instans\";");
        header.newline();
    }
    if needs.contains(TsNeedsKind::IntervalHelper) {
        header.writeln("import * as intervallum from \"@faber/runtime/intervallum\";");
        header.newline();
    }

    if needs.contains(TsNeedsKind::StdinHelper) {
        header.writeln("import * as stdin from \"@faber/runtime/stdin\";");
        header.newline();
    }

    if codegen.needs_io_fault_type.get() {
        header.writeln("import type { IoFault } from \"@faber/runtime\";");
        header.newline();
    }

    // The trap and abort helpers (`contract::trap` cross-route contract) ship
    // whenever the emitted body spells a raise, asks for an abort class, or
    // can leak a failable failure object to the entry catch (its fail arm
    // derives the class with `__faberAbortClass`). Bare scripts enclose these
    // helpers and the entry body together to avoid cross-file collisions.
    if trap_helpers_needed {
        header.write(&crate::trap::trap_helpers());
        header.newline();
    }
    if pages_helpers_needed {
        header.write(&crate::expr::pages::helpers_text());
        header.newline();
    }

    if needs_module_marker {
        header.writeln("export {};");
        header.newline();
    }

    header.finish()
}

/// Every name a function, block or item uses: declared bindings (locals,
/// parameters, patterns, `cape` bindings) and referenced paths (parameters and
/// module-level names). A [`TempScope`] built from it never hands out one of
/// them as a compiler temporary.
struct UserNames<'c, 'a> {
    codegen: &'c TsCodegen<'a>,
    names: Vec<String>,
}

impl<'c, 'a> UserNames<'c, 'a> {
    fn new(codegen: &'c TsCodegen<'a>) -> Self {
        Self {
            codegen,
            names: Vec::new(),
        }
    }
}

impl HirVisitor for UserNames<'_, '_> {
    fn visit_def(&mut self, def_id: DefId, name: Symbol) {
        let spelling = self
            .codegen
            .target_names
            .get(&def_id)
            .cloned()
            .unwrap_or_else(|| sanitize_typescript_identifier(self.codegen.interner.resolve(name)));
        self.names.push(spelling);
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

/// Whether any expression in the program satisfies `predicate`.
///
/// Shared scan behind the helper-usage checks: each runtime helper is emitted
/// only when the program uses the surface it backs. A matching expression is
/// not descended into — one hit decides the scan.
fn program_uses_expr(hir: &HirModule, mut predicate: impl FnMut(&HirExpression) -> bool) -> bool {
    struct Use<'a> {
        predicate: &'a mut dyn FnMut(&HirExpression) -> bool,
        found: bool,
    }

    impl HirVisitor for Use<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if (self.predicate)(expr) {
                self.found = true;
                return;
            }
            walk_expr(self, expr);
        }
    }

    let mut visitor = Use {
        predicate: &mut predicate,
        found: false,
    };
    walk_program(&mut visitor, hir);
    visitor.found
}

fn uses_frame_helper(hir: &HirModule) -> bool {
    program_uses_expr(hir, |expr| {
        matches!(expr.kind, HirExpressionKind::Route { .. })
    })
}

fn is_frame_builtin_item(codegen: &TsCodegen<'_>, item: &HirItem) -> bool {
    is_frame_builtin_name(codegen.source_def_name(item.def_id))
}

/// Whether a HIR item is emitted as a unit declaration and therefore exported.
fn is_emitted_module_item(codegen: &TsCodegen<'_>, item: &HirItem, frame_helper: bool) -> bool {
    // WHY: Frame helpers supply these runtime carrier bindings; exporting their
    // HIR placeholders would expose names that the unit does not declare.
    !frame_helper || !is_frame_builtin_item(codegen, item)
}

fn collect_import_paths(hir: &HirModule) -> FxHashMap<DefId, Symbol> {
    let mut paths = FxHashMap::default();
    for item in &hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        for binding in &import.items {
            paths.insert(binding.def_id, import.path);
        }
    }
    paths
}

fn collect_path_uses(hir: &HirModule) -> FxHashSet<DefId> {
    #[derive(Default)]
    struct PathUses(FxHashSet<DefId>);

    impl HirVisitor for PathUses {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Path(def_id) = &expr.kind {
                self.0.insert(*def_id);
            }
            walk_expr(self, expr);
        }
    }

    let mut uses = PathUses::default();
    walk_program(&mut uses, hir);
    uses.0
}

fn is_frame_builtin_name(name: &str) -> bool {
    matches!(name, "status" | "scrinium" | "sermo" | "meus" | "tuus")
}

fn write_export_list(keyword: &str, items: &[(String, String)], writer: &mut CodeWriter) {
    writer.write(keyword);
    writer.write(" { ");
    for (idx, (local, exported)) in items.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        if local == exported {
            writer.write(local);
        } else {
            writer.write(&format!("{local} as {exported}"));
        }
    }
    writer.writeln(" };");
}

fn write_enum_namespace_objects(
    codegen: &TsCodegen<'_>,
    hir: &HirModule,
    frame_helper: bool,
    writer: &mut CodeWriter,
) {
    for item in &hir.items {
        if !is_emitted_module_item(codegen, item, frame_helper) {
            continue;
        }
        let HirItemKind::Enum(enum_item) = &item.kind else {
            continue;
        };
        writer.write("const ");
        writer.write(&codegen.resolve_ident(enum_item.name));
        if enum_item.variants.is_empty() {
            writer.writeln(" = {};");
            continue;
        }
        writer.write(" = { ");
        for (idx, variant) in enum_item.variants.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            let local = codegen.binding_ident(variant.def_id, variant.name);
            let exported = codegen.resolve_symbol(variant.name);
            if local == exported {
                writer.write(&local);
            } else {
                writer.write(&format!("{exported}: {local}"));
            }
        }
        writer.writeln(" };");
    }
}

fn write_module_exports(
    codegen: &TsCodegen<'_>,
    hir: &HirModule,
    namespace: Symbol,
    frame_helper: bool,
    writer: &mut CodeWriter,
) {
    // Each pair is the local declaration and the name the module publishes it
    // under: the source spelling, which an importer reads as `module.name`.
    let pair = |name: Symbol| {
        (
            codegen.resolve_ident(name),
            codegen.resolve_symbol(name).to_owned(),
        )
    };
    write_enum_namespace_objects(codegen, hir, frame_helper, writer);

    let top_level_values: Vec<(String, String)> =
        module_value_export_names(codegen, hir, frame_helper)
            .into_iter()
            .map(pair)
            .collect();
    let type_exports: Vec<(String, String)> = module_type_export_names(codegen, hir, frame_helper)
        .into_iter()
        .map(pair)
        .collect();
    let top_level_names: FxHashSet<&str> = top_level_values
        .iter()
        .chain(type_exports.iter())
        .map(|(_, exported)| exported.as_str())
        .collect();
    let variants = module_unambiguous_variant_exports(codegen, hir, frame_helper, &top_level_names);
    let value_exports: Vec<(String, String)> =
        top_level_values.into_iter().chain(variants).collect();

    if value_exports.is_empty() && type_exports.is_empty() {
        // A hollow library module still needs an explicit module marker.
        // Without one, TypeScript treats an otherwise declaration-only file
        // as a script and reports TS2306 when a sibling imports it.
        writer.writeln("export {};");
    } else {
        if !value_exports.is_empty() {
            write_export_list("export", &value_exports, writer);
        }
        if !type_exports.is_empty() {
            write_export_list("export type", &type_exports, writer);
        }
    }

    // Keep the namespace aggregate value-only. Interfaces and aliases are
    // type-only exports and cannot appear as object properties at runtime.
    writer.write("export const ");
    writer.write(&codegen.resolve_ident(namespace));
    if value_exports.is_empty() {
        writer.writeln(" = {};");
    } else {
        writer.write(" = { ");
        for (idx, (local, exported)) in value_exports.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            if local == exported {
                writer.write(local);
            } else {
                writer.write(&format!("{exported}: {local}"));
            }
        }
        writer.writeln(" };");
    }
}

/// Unambiguous bare variant exports (unit constants and payload constructors),
/// omitting any variant name that collides across multiple enums in this module
/// or with a top-level item name. Colliding variants are published strictly
/// through their owning enum namespace object (`Enum.Variant`).
fn module_unambiguous_variant_exports(
    codegen: &TsCodegen<'_>,
    hir: &HirModule,
    frame_helper: bool,
    top_level_names: &FxHashSet<&str>,
) -> Vec<(String, String)> {
    let variants: Vec<(String, String)> = hir
        .items
        .iter()
        .filter(|item| is_emitted_module_item(codegen, item, frame_helper))
        .filter_map(|item| match &item.kind {
            HirItemKind::Enum(enum_item) => Some(enum_item),
            _ => None,
        })
        .flat_map(|enum_item| &enum_item.variants)
        .map(|variant| {
            (
                codegen.binding_ident(variant.def_id, variant.name),
                codegen.resolve_symbol(variant.name).to_owned(),
            )
        })
        .collect();
    let mut counts: FxHashMap<String, usize> = FxHashMap::default();
    for (_, exported) in &variants {
        *counts.entry(exported.clone()).or_insert(0) += 1;
    }
    variants
        .into_iter()
        .filter(|(_, exported)| {
            counts.get(exported.as_str()).copied() == Some(1)
                && !top_level_names.contains(exported.as_str())
        })
        .collect()
}

fn module_export_names(
    codegen: &TsCodegen<'_>,
    hir: &HirModule,
    frame_helper: bool,
) -> Vec<Symbol> {
    let mut names = module_value_export_names(codegen, hir, frame_helper);
    names.extend(module_type_export_names(codegen, hir, frame_helper));
    names
}

fn module_value_export_names(
    codegen: &TsCodegen<'_>,
    hir: &HirModule,
    frame_helper: bool,
) -> Vec<Symbol> {
    hir.items
        .iter()
        .filter(|item| is_emitted_module_item(codegen, item, frame_helper))
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(func) if func.test.is_none() => Some(func.name),
            HirItemKind::Struct(strukt) => Some(strukt.name),
            HirItemKind::Enum(enum_item) => Some(enum_item.name),
            HirItemKind::Constant(constant) => Some(constant.name),
            _ => None,
        })
        .collect()
}

fn module_type_export_names(
    codegen: &TsCodegen<'_>,
    hir: &HirModule,
    frame_helper: bool,
) -> Vec<Symbol> {
    hir.items
        .iter()
        .filter(|item| is_emitted_module_item(codegen, item, frame_helper))
        .filter_map(|item| match &item.kind {
            HirItemKind::Interface(interface) => Some(interface.name),
            HirItemKind::TypeAlias(alias) => Some(alias.name),
            _ => None,
        })
        .collect()
}

fn collect_creo_hooks(hir: &HirModule, interner: &Interner) -> FxHashSet<DefId> {
    hir.items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Struct(strukt) = &item.kind else {
                return None;
            };
            strukt
                .methods
                .iter()
                .any(|method| {
                    interner.resolve(method.func.name) == "creo"
                        && method.func.params.is_empty()
                        && method.func.body.is_some()
                })
                .then_some(item.def_id)
        })
        .collect()
}

/// The locally declared generator functions, free and method alike.
fn collect_generator_defs(hir: &HirModule) -> FxHashSet<DefId> {
    let mut defs = FxHashSet::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) if func.is_generator => {
                defs.insert(item.def_id);
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    if method.func.is_generator {
                        defs.insert(method.def_id);
                    }
                }
            }
            _ => {}
        }
    }
    defs
}

fn collect_mutable_loop_binders(hir: &HirModule) -> FxHashSet<DefId> {
    struct MutableLoopBinders(FxHashSet<DefId>);

    impl HirVisitor for MutableLoopBinders {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::For {
                    binding,
                    mutable: true,
                    ..
                } => {
                    self.0.insert(*binding);
                }
                HirExpressionKind::ForLockstep {
                    bindings,
                    mutable: true,
                    ..
                }
                | HirExpressionKind::ForRange {
                    bindings,
                    mutable: true,
                    ..
                } => {
                    for (binding, _) in bindings {
                        self.0.insert(*binding);
                    }
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }

    let mut visitor = MutableLoopBinders(FxHashSet::default());
    visitor.visit_program(hir);
    visitor.0
}

fn collect_colliding_methods(hir: &HirModule, interner: &Interner) -> FxHashSet<(DefId, Symbol)> {
    let mut collisions = FxHashSet::default();
    for item in &hir.items {
        let HirItemKind::Struct(strukt) = &item.kind else {
            continue;
        };
        let fields: FxHashSet<&str> = strukt
            .fields
            .iter()
            .map(|field| interner.resolve(field.name))
            .collect();
        for method in &strukt.methods {
            if fields.contains(interner.resolve(method.func.name)) {
                collisions.insert((item.def_id, method.func.name));
            }
        }
    }
    collisions
}

fn collect_method_defs(hir: &HirModule) -> FxHashMap<(DefId, Symbol), DefId> {
    let mut defs = FxHashMap::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    defs.insert((item.def_id, method.func.name), method.def_id);
                }
            }
            HirItemKind::Interface(interface) => {
                for method in &interface.methods {
                    defs.insert((item.def_id, method.name), method.def_id);
                }
            }
            _ => {}
        }
    }
    defs
}

/// Built-in conversation identities are runtime types, never local classes.
fn collect_frame_status_values(
    hir: &HirModule,
    interner: &Interner,
) -> FxHashMap<DefId, &'static runtime_api::RuntimeItem> {
    let mut values = FxHashMap::default();
    for item in &hir.items {
        let HirItemKind::Enum(enum_item) = &item.kind else {
            continue;
        };
        if interner.resolve(enum_item.name) != "status" {
            continue;
        }
        for variant in &enum_item.variants {
            let row = match interner.resolve(variant.name) {
                "request" => &runtime_api::SERMO_REQUEST,
                "item" => &runtime_api::SERMO_ITEM,
                "byte" => &runtime_api::SERMO_BYTE,
                "bulk" => &runtime_api::SERMO_BULK,
                "done" => &runtime_api::SERMO_DONE,
                "error" => &runtime_api::SERMO_ERROR,
                "cancel" => &runtime_api::SERMO_CANCEL,
                _ => continue,
            };
            values.insert(variant.def_id, row);
        }
    }
    values
}

fn frame_carrier(name: &str) -> Option<&'static runtime_api::RuntimeItem> {
    match name {
        "status" => Some(&runtime_api::SERMO_STATUS),
        "scrinium" => Some(&runtime_api::SERMO_SCRINIUM),
        "sermo" => Some(&runtime_api::SERMO_SERMO),
        "meus" => Some(&runtime_api::SERMO_MEUS),
        "tuus" => Some(&runtime_api::SERMO_TUUS),
        _ => None,
    }
}

/// A double-quoted TS string literal for a display token.
fn ts_string_literal(text: &str) -> String {
    format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\""))
}
