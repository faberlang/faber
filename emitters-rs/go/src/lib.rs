//! Standalone Go HIR codegen and plugin adapters.

pub mod build;
pub mod cli_contract;
pub mod cli_emission;
pub mod package;
pub mod runtime_files;
pub use decl::capitalize;
pub use radix_codegen_shared::cli_ir as cli;
pub use radix_diagnostics as diagnostics;
pub use radix_hir as hir;
pub mod document;
pub mod loaded_adapter;
pub mod protocol;

mod alias_hazard;
mod copy_value;
pub mod decl;
mod error_conversion;
pub mod expr;
mod failable_hoist;
#[cfg(test)]
#[path = "failable_test.rs"]
mod failable_test;
pub mod frame_shim;
pub mod go_needs;
mod host_worker_count;
pub mod kernel;
pub use kernel::module_has_lane_launch;
pub use size_binding::unbound_size_param_descriptors;
pub mod package_merge;
mod size_binding;
pub mod stmt;
mod trap_form;
pub mod types;

pub use go_needs::{GoNeeds, collect_go_needs};
pub use host_worker_count::with_host_worker_count;
pub use package_merge::{PackageMergeError, merge_package_modules};

use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::hygiene::TempScope;
use radix_codegen_shared::names::{MissingDefError, NameCatalog, prefixed_binding_name};
use radix_codegen_shared::{CodeWriter, Codegen, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirBlock, HirCatch, HirEnum, HirExpression, HirExpressionKind, HirFunction, HirId,
    HirItem, HirItemKind, HirLocal, HirModule, HirTypeParam, LibraryRegistry,
};
use radix_lexer::{Interner, Symbol};
use radix_types::{Primitive, Type, TypeId, TypeTable};
use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;

const SHARED_BUILTIN_DECLARATION: &str = "__go_shared_builtin_declaration";

fn is_builtin_frame_name(name: &str) -> bool {
    matches!(name, "sermo" | "meus" | "tuus" | "scrinium" | "status")
}

/// Mark duplicate compiler-injected types for omission at Go emission.
///
/// All HIR items remain present so every unit retains its own definition and
/// variant catalogs. Only the first declaration of each type is emitted.
pub fn deduplicate_builtin_types(
    hir: &mut HirModule,
    interner: &mut Interner,
    seen: &mut BTreeSet<String>,
) {
    for item in &mut hir.items {
        if item.id != HirId(0)
            || item.span != radix_lexer::Span::default()
            || !item.def_id.is_builtin()
        {
            continue;
        }
        let name = match &item.kind {
            HirItemKind::Enum(enumeration) => interner.resolve(enumeration.name),
            HirItemKind::Struct(structure) => interner.resolve(structure.name),
            _ => continue,
        };
        if is_builtin_frame_name(name) {
            continue;
        }
        if !seen.insert(name.to_owned()) {
            item.annotations.push(radix_hir::HirAnnotation::with_fields(
                interner.intern(SHARED_BUILTIN_DECLARATION),
                Vec::new(),
                radix_lexer::Span::default(),
            ));
        }
    }
}

// ---------------------------------------------------------------------------
// Backend types
// ---------------------------------------------------------------------------

/// Go backend output.
#[derive(Debug, Clone)]
pub struct GoOutput {
    /// Complete generated Go source.
    pub code: String,
}

pub use radix_hir::FailableFacts;

/// Error-return form active in the current emitted Go frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ErrorReturn {
    Function,
    ExactReduction,
    WideReduction,
    LaneFault { lane: &'static str },
}

/// Return type and error propagation form for one emitted Go frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ReturnFrame {
    pub(crate) ty: Option<TypeId>,
    pub(crate) error: ErrorReturn,
}

impl From<Option<TypeId>> for ReturnFrame {
    fn from(ty: Option<TypeId>) -> Self {
        Self {
            ty,
            error: ErrorReturn::Function,
        }
    }
}

/// Folded value of an imported module constant (`module.NAME`), carried so
/// the single-file Go emit can print the literal instead of a package
/// identifier that does not exist in the generated `main` package.
#[derive(Debug, Clone, PartialEq)]
pub enum ImportedConst {
    /// Integer constant.
    Int(i128),
    /// Floating-point constant.
    Float(f64),
    /// Boolean constant.
    Bool(bool),
    /// Text constant.
    Text(String),
}

/// The Go body shape of a selectively imported stdio write member.
///
/// The stdio leaf itself is not wired for the Go target; the console write
/// members are the one surface the backend already owns a stdout/stderr
/// spelling for (the same `fmt` forms the kernel print intrinsics spell), so a
/// selective import binds its caller-owned name to one of these shims.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StdioWriteShim {
    /// One line to stdout with a newline (`print`, `write_line`).
    Line,
    /// Text to stdout without a newline (`write_partial`).
    Partial,
    /// A byte list to stdout (`write_bytes`).
    Bytes,
}

/// A `norma:console` module constant used as a sink (`console.out ⇇ item`).
///
/// The console library's sink instances are the one console surface the Go
/// backend spells directly: the whole-module import carries no namespace
/// variable for its constants, so the write lowers to the raw write the
/// console body would have made (`consolum:dic` on stdout, `consolum:mone` on
/// stderr, neither appending a newline).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsoleSink {
    /// `console.out`: raw text to stdout.
    Out,
    /// `console.err`: raw text to stderr.
    Err,
}

/// The Go identity of one selectively imported member, installed by the
/// module dispatch seam (the leaf cannot see the file interface).
///
/// Go has no per-value import form, so each binding is emitted as a
/// package-level declaration that binds the caller-owned alias to the
/// imported value's single-file identity: a folded const literal, or a stdio
/// write shim. A member with no installed identity is refused by name at
/// emission — a binding is never silently dropped.
#[derive(Debug, Clone, PartialEq)]
pub enum ImportedSelectiveBinding {
    /// A const member: the interface's folded scalar or text value and the
    /// binding's declared type.
    Const { value: ImportedConst, ty: TypeId },
    /// A const member whose provider is a real module: package assembly
    /// flattens the provider's own Go file into the same `package main`, and
    /// that file already declares the member under the binding's spelling.
    /// The binding emits no declaration of its own; every reference resolves
    /// to the provider's declaration.
    ProviderConst,
    /// A console write member: the shim body the backend spells for it.
    StdioWrite(StdioWriteShim),
    /// A type member: every Go reference spells the underlying type through
    /// its `TypeId`, so the binding emits no declaration of its own.
    TypeMember,
    /// A function member whose provider is a real module (local package unit
    /// or carried library module). Package assembly emits the provider's Go
    /// function into the same `package main` under `symbol` (for example
    /// `twice` for a local module or `norma_text__reverse` for a carried
    /// library). Every reference to the caller-owned binding def resolves
    /// directly to `symbol`, so no consumer-side declaration is emitted.
    Function {
        symbol: String,
        sig: Option<radix_types::FuncSig>,
    },
}

/// One instance field of a struct a sibling module declares, as the resolver
/// hands it to the importer: the name, type and default are already in the
/// importing unit's symbol and type space, so they read like local fields.
/// A single field of a struct imported from a sibling module. Its symbols and
/// types are rebuilt in the importing unit's symbol and type space.
#[derive(Debug, Clone)]
pub struct ImportedStructField {
    /// Field name, interned in the importing unit.
    pub name: Symbol,
    /// Declared field type in the importing unit's type table.
    pub ty: TypeId,
    /// Whether the field is a nullable `sponte` slot.
    pub sponte: bool,
    /// Compile-time default rebuilt in the importing unit's space.
    pub init: Option<HirExpression>,
}

type StructFieldTypes = FxHashMap<DefId, FxHashMap<Symbol, TypeId>>;
type StructSponteFields = FxHashMap<DefId, FxHashMap<Symbol, bool>>;
type StructFieldDefaults<'a> = FxHashMap<DefId, FxHashMap<Symbol, &'a HirExpression>>;
type StaticFieldVars = FxHashMap<(DefId, Symbol), String>;
type StructFieldOrder = FxHashMap<DefId, Vec<Symbol>>;
type StructJsonWireKeys = FxHashMap<(DefId, Symbol), String>;

/// One target-native import binding (`import go "math" let m`): the Go
/// import alias and the target's own module specifier, copied verbatim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GoTargetImport {
    /// The Go import alias the binding is referenced by.
    pub(crate) alias: String,
    /// The target's own module specifier, spelled verbatim in the header.
    pub(crate) path: String,
}

/// The target-native import bindings of `hir`, keyed by each binding's def:
/// the map every rooted reference resolves through (ARCH-U5 construction
/// contract, mirroring the ts backend's `target_bound` fact).
fn collect_target_imports(
    hir: &HirModule,
    interner: &Interner,
) -> FxHashMap<DefId, GoTargetImport> {
    hir.items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Import(import) if import.target.is_some() => Some(import),
            _ => None,
        })
        .flat_map(|import| import.items.iter().map(move |item| (item, import)))
        .map(|(item, import)| {
            let alias = interner.resolve(item.alias.unwrap_or(item.name));
            (
                item.def_id,
                GoTargetImport {
                    alias: alias.to_owned(),
                    path: interner.resolve(import.path).to_owned(),
                },
            )
        })
        .collect()
}

#[derive(Clone, Copy)]
pub(crate) struct FunctionParamInfo<'a> {
    def_id: DefId,
    name: Symbol,
    ty: TypeId,
    optional: bool,
    default: Option<&'a HirExpression>,
}

/// Successful `return` from the function that owns a failable-generator
/// consumer callback. The callback is `func(T) bool`, so the return is stored
/// here and the callback stops; the caller replays it after the iterator.
#[derive(Clone)]
pub(crate) struct YieldConsumerExit {
    depth: u32,
    flag: String,
    /// Go name of the stashed result when the owning function returns a value.
    value: Option<String>,
}

/// The failure state a closure frame replaces and restores
/// (see [`GoCodegen::enter_closure_frame`]).
pub(crate) struct ClosureFrame {
    failable: bool,
    err_ty: Option<TypeId>,
    yield_consumer_error: Option<(String, u32)>,
    yield_consumer_exit: Option<YieldConsumerExit>,
}

#[derive(Clone)]
struct CarriedStep {
    carry: DefId,
    ty: TypeId,
    bodies: Vec<(radix_hir::HirId, radix_diagnostics::Span)>,
    active_loop: Option<radix_hir::HirId>,
    next: Option<String>,
    stop: String,
}

/// Shared context for all Go backend emitters.
///
/// The struct deliberately keeps codegen-only metadata beside the canonical
/// name catalog. Expression and statement emission need access to declaration
/// facts that are awkward to recover locally in Go, such as variant field order
/// for type-switch bindings and `sponte` field status for pointer optional
/// initialization. These catalogs are derived from HIR only; they are not a
/// substitute for semantic analysis.
pub struct GoCodegen<'a> {
    /// Canonical spelling for symbols and definitions in generated Go.
    names: NameCatalog<'a>,

    /// Per-unit semantic fact table (ARCH-U5): installed once at
    /// construction; every emit signature reads it off the receiver instead
    /// of re-threading `&TypeTable` per call.
    pub(crate) types: &'a TypeTable,
    /// Per-unit symbol interner (ARCH-U5): same construction contract as
    /// [`Self::types`]; HIR symbol ids resolve through this table.
    pub(crate) interner: &'a Interner,

    /// Target-native import bindings keyed by the binding def a reference
    /// carries (`import go "math" let m` installs `m`). A rooted reference
    /// emits verbatim Go member and method syntax under the import alias.
    target_imports: FxHashMap<DefId, GoTargetImport>,

    /// Imported library item names that are not present in local HIR.
    libraries: Option<&'a LibraryRegistry>,

    /// Lowered HIR this unit emits. Reading it back resolves a namespace
    /// import's provider path, which no per-definition table carries.
    pub(crate) hir: &'a HirModule,

    /// Folded imported module constants keyed by (module path def, member).
    imported_constants: FxHashMap<(DefId, Symbol), ImportedConst>,

    /// `norma:console` sink constants read through a module path, keyed by
    /// (module path def, member).
    console_sinks: FxHashMap<(DefId, Symbol), ConsoleSink>,
    console_writes: FxHashMap<(DefId, Symbol), StdioWriteShim>,
    console_line_read: Option<(DefId, Symbol)>,
    time_sleeps: FxHashSet<(DefId, Symbol)>,

    /// Go identities of selectively imported members, keyed by the
    /// caller-owned binding def the seam installed them for.
    imported_selective_bindings: FxHashMap<DefId, ImportedSelectiveBinding>,

    /// Resolved ordo discriminants keyed by the comparison's left operand.
    ordo_order: FxHashMap<HirId, Vec<(DefId, i64)>>,

    /// Lazy generator functions imported from other modules keyed by (module
    /// path def, member); the value is the yielded element type.
    imported_generators: FxHashMap<(DefId, Symbol), TypeId>,

    /// Imported route spellings and their provider-owned handler names. Only
    /// the entry emits the package router; adapters stay with their providers.
    imported_ad_routes: Vec<(String, String)>,

    /// Functions imported from other modules that declare a `⇥` channel, keyed
    /// by (module path def, member); the value is the declared error type. The
    /// imported unit emits each as a Go `func(..) (T, error)`.
    imported_failable_members: FxHashMap<(DefId, Symbol), TypeId>,

    /// Canonical signatures of the namespace-file functions call sites reach as
    /// `module.member`, keyed by (module path def, member) in the importing
    /// module's own type space. A namespace call is a struct-field call with no
    /// `FunctionParamInfo`, so argument emission reads optionality here.
    imported_function_sigs: FxHashMap<(DefId, Symbol), radix_types::FuncSig>,

    /// Initializers of imported static (`generis`) fields keyed by (imported
    /// genus def, field); a `module.Type.field` read prints the initializer.
    imported_static_fields: FxHashMap<(DefId, Symbol), HirExpression>,

    /// Path-reference counts used to suppress Go's unused-variable errors.
    use_counts: FxHashMap<DefId, usize>,

    /// Active carried-reduction step, scoped while its body is emitted.
    carried_step: RefCell<Option<CarriedStep>>,

    /// Size locals available while emitting the current function body.
    size_bindings: RefCell<FxHashMap<Symbol, (String, bool)>>,

    /// The resolved generic row of the direct call whose witness-ended
    /// parameter store is being emitted, so a callee `size` parameter reads
    /// as the call's size argument rather than a same-named size binding of
    /// the enclosing function (see [`expr::exact_ranged::witness_term`]).
    call_size_row: RefCell<Option<radix_types::ResolvedGenericCall>>,

    /// Inference origins whose declaration uses the promoted unsigned carrier.
    promoted_integer_origins: RefCell<FxHashSet<(u32, u32)>>,
    promoted_integer_bindings: RefCell<FxHashMap<DefId, radix_hir::HirStoreSite>>,
    integer_binding_names: RefCell<FxHashMap<DefId, Symbol>>,
    bounded_acc_updates: RefCell<FxHashMap<HirId, expr::exact_acc::BoundedAccPlan>>,

    /// Caller size witnesses (`let size N ← …`) declared while emitting the
    /// current body, keyed by source name: a call's explicit `size N` operand
    /// reads the witness's Go spelling here.
    size_witness_locals: RefCell<FxHashMap<Symbol, String>>,

    /// Variant definition id to source-order field names for constructors and
    /// `discerne` bindings. Commune fields are prepended so every payload
    /// carries the shared union contract.
    variant_fields: FxHashMap<DefId, Vec<Symbol>>,

    /// Enum definition id to `@ commune` field names.
    commune_fields: FxHashMap<DefId, Vec<Symbol>>,

    /// D2.8: local non-generic `genus`/`discretio` definitions that have a
    /// `faberShow<Name>` print helper, mapped to their Go type name.
    show_defs: FxHashMap<DefId, String>,

    /// Enum definition id to variant defs in source order, for `e.message`
    /// type-switches over every generated struct.
    enum_variants: FxHashMap<DefId, Vec<DefId>>,

    /// Local enum declarations keyed by definition id, so an `itera ex` walk
    /// over an ordo type can enumerate the unit variants in declaration order.
    enum_items: FxHashMap<DefId, HirEnum>,

    /// Struct definition id to declared field types, used by object literals
    /// and optional field access where Go needs concrete pointer shape.
    struct_fields: StructFieldTypes,

    /// Local tensor-only classes whose size parameters are Go phantom types.
    size_phantom_structs: FxHashSet<DefId>,

    /// Struct definition id to source-order field names for dynamic extraction.
    struct_field_order: StructFieldOrder,

    /// `@ json { nomen = "…" }` keys used by dynamic field extraction.
    struct_json_wire_keys: StructJsonWireKeys,

    /// Struct definition id to per-field `sponte` flags so emitters know which
    /// fields are represented as pointers in Go struct values.
    struct_sponte_fields: StructSponteFields,

    /// Struct field default expressions keyed by definition and source field.
    struct_field_defaults: StructFieldDefaults<'a>,

    /// Field defaults of structs imported from sibling modules, owned because
    /// the resolver rebuilds them in this unit's space (see
    /// [`ImportedStructField`]).
    imported_struct_field_defaults: FxHashMap<DefId, FxHashMap<Symbol, HirExpression>>,

    /// Static (`generis`) fields: struct definition and field to the Go
    /// package-level variable that holds the one value declared per type.
    /// Static fields are absent from every per-instance table above.
    static_field_vars: StaticFieldVars,

    /// Generic genus definition to its type-parameter names in declaration
    /// order, so an instantiation can substitute its type arguments into the
    /// field defaults it emits.
    struct_type_params: FxHashMap<DefId, Vec<Symbol>>,

    /// Generic declaration `DefId` to which typus parameter positions require
    /// Go's `comparable` constraint (direct or transitive through applied types).
    comparable_type_params: RefCell<FxHashMap<DefId, Vec<bool>>>,
    comparable_dirty: Cell<bool>,

    /// Precomputed `comparable` flags and parameter names for imported
    /// declarations and functions.
    imported_comparable: radix_hir::comparable_keys::ImportedComparableParams,

    /// Type parameters currently replaced by the type arguments of the generic
    /// genus being constructed (see [`Self::with_applied_subst`]).
    type_subst: RefCell<Vec<(Symbol, TypeId)>>,

    /// Function `DefId` to source parameter metadata for direct-call defaults.
    function_params: FxHashMap<DefId, Vec<FunctionParamInfo<'a>>>,

    /// Witness-less size parameters a free function takes as leading run-time
    /// parameters, with their position among its `size` parameters and whether
    /// each one carries a whole shape.
    runtime_size_params: FxHashMap<DefId, Vec<(usize, Symbol, bool)>>,

    /// Leading run-time size parameters of imported `module.member` callees,
    /// computed from the carried provider's own HIR and keyed in the
    /// importing module's identity space; names stay owned because the two
    /// units intern independently.
    imported_runtime_size_params: FxHashMap<(DefId, Symbol), Vec<(usize, String, bool)>>,

    /// Genus `DefId` and method name to the method's `DefId`, so a method
    /// call resolves its parameter facts from the receiver's type.
    genus_methods: FxHashMap<(DefId, Symbol), DefId>,

    /// Genus definitions that declare a no-argument `creo` post-construction
    /// hook; typed construction calls it once the fields are initialized.
    creo_hooks: FxHashSet<DefId>,

    /// Functions that lower to Go error-return signatures.
    failable_defs: FxHashSet<DefId>,

    /// Declared alternate-exit types for functions and methods.
    function_err_types: FxHashMap<DefId, TypeId>,
    function_ret_types: FxHashMap<DefId, TypeId>,

    /// The `@ conversion` rows this unit declares, in declaration order.
    conversion_rows: Vec<error_conversion::ConversionRow>,

    /// Target-safe spellings for local and parameter bindings.
    binding_names: FxHashMap<DefId, String>,

    /// The compiler-injected frame types (`scrinium`, `status` and its seven
    /// variants) and their runtime spelling (`rt.SermoScrinium`, ...): the
    /// runtime package declares them, so a reference spells the table row.
    frame_defs: FxHashMap<DefId, (radix_codegen_shared::runtime_api::Namespace, String)>,

    /// Generator function definitions to yielded element type.
    generator_yield_types: FxHashMap<DefId, TypeId>,

    /// Generator function and method definitions. Non-failable ones emit
    /// lazily as Go range-over-func iterators; see `is_lazy_generator`.
    generator_defs: FxHashSet<DefId>,

    /// Catch binding definitions introduced by `cape` clauses.
    error_binding_defs: FxHashSet<DefId>,

    /// The catch bindings whose `⇥` channel is text: Go binds the `error`, so a
    /// read of the binding as a `text` is its `.Error()` string.
    error_text_binding_defs: FxHashSet<DefId>,

    /// Catch bindings carrying a nominal value or a wrapped scalar inside a Go `error`.
    error_nominal_binding_defs: FxHashMap<DefId, TypeId>,

    /// `DefId` to storage type for locals, parameters, and list iteration binders.
    binding_types: FxHashMap<DefId, TypeId>,

    /// Bindings declared by a `let mut` loop binder (`for … let mut x`). A
    /// closure that reads one must snapshot it at creation: Go captures the
    /// variable, so a later store to the binder would otherwise be visible.
    mutable_loop_binders: FxHashSet<DefId>,

    /// Per-function overlay for `binding_types` while emitting a function or
    /// method body. Monomorphized specializations of a generic function share
    /// `DefId`s for parameters and locals, so the module-wide map is overwritten
    /// by the last specialization; the scoped overlay keeps each body's own
    /// resolved types.
    local_binding_types: RefCell<FxHashMap<DefId, TypeId>>,

    /// Parameter definitions stored as pointer optionals in generated Go.
    option_param_defs: FxHashSet<DefId>,

    /// Locals whose Go storage is a shared list carrier (`*[]T`): a Faber
    /// alias bind whose length can change through either name (planned by
    /// [`alias_hazard::plan_shared_list_carriers`]). A bind between carriers
    /// copies the pointer, every value read dereferences, and a length change
    /// writes through the shared header, so both names see one list.
    shared_list_defs: RefCell<FxHashSet<DefId>>,

    /// Functions returning `list<T>` whose Go return type is promoted to
    /// `*[]T` so aliasing survives forwarding across calls.
    shared_list_return_fns: RefCell<FxHashSet<DefId>>,

    /// Whether the active function body returns a promoted `*[]T` carrier.
    current_shared_list_return: Cell<bool>,

    /// `mut` genus parameters of free functions, passed by pointer so the
    /// callee's writes land in the caller's value (Go structs copy on pass).
    mut_pointer_param_defs: FxHashSet<DefId>,

    /// Return type and error form while emitting the current Go frame.
    current_return_ty: Cell<ReturnFrame>,

    /// Whether the active function or method uses Go error returns.
    current_failable: Cell<bool>,

    /// Whether the code being emitted is directly in the `main` body (not a
    /// closure or function): an unhandled failable call there panics (D17.8).
    in_main_frame: Cell<bool>,

    /// The raw `main args <name>` binding the entry declares. The HIR carries
    /// it as a runtime-provided local with no initializer; the entry reads the
    /// process arguments into it.
    entry_args_name: Option<Symbol>,

    /// Declared alternate-exit type while emitting a failable body.
    current_err_ty: Cell<Option<TypeId>>,

    /// Yield type while emitting an `@ cursor` generator body.
    current_generator_yield_ty: Cell<Option<TypeId>>,

    /// Set while the exact-carrier expression feeding a `wrapping<W>` store
    /// is being spelled: its `/` and `%` take the word's own zero-divisor
    /// wording (`modular division failed`) through `rt.ExactDivM`/`ModM`,
    /// because the value's HIR type reads as the bare width and cannot carry
    /// the word's policy to the division.
    in_wrapping_word_store: Cell<bool>,

    /// Conversation binding that `cede` pushes item frames onto while
    /// emitting the streaming serving twin of an `@ ad` cursor handler.
    yield_sink: Cell<Option<&'static str>>,

    /// The lane launch active while its goroutine chunk body is emitted:
    /// the `rt.KernelOut` overlay of each written `mut` tensor parameter.
    kernel_launch_frame: RefCell<Option<std::rc::Rc<crate::kernel::KernelLaunchState>>>,

    /// The kernel function or method whose body is being emitted, so a lane
    /// loop that reaches the serial `Itera` emission refuses by name.
    current_kernel_name: RefCell<Option<String>>,

    /// Set while a kernel lane's float arithmetic result is being emitted
    /// inside its explicit conversion, so the barrier is written once.
    kernel_float_guard: Cell<bool>,

    /// Go type name of the argument record that each `@ command` function
    /// receives, keyed by the function name (set by the CLI emitter).
    cli_command_args: RefCell<FxHashMap<Symbol, String>>,

    /// Set while emitting the source expression of an `itera ex` loop over a
    /// lazy generator call: the call stays a raw iterator instead of being
    /// materialized into a slice.
    raw_generator_call: Cell<bool>,

    /// Narrowed optional bindings read through their pointer storage while a
    /// conversion source is emitted: every read in scope spells `(*name)`.
    deref_paths: RefCell<Vec<radix_hir::DefId>>,

    /// Set while emitting a lazy generator body whose `cede` sits under a
    /// closure with no stop channel (`capta`, call defaults): yields buffer
    /// and replay at the end.
    buffered_yield: Cell<bool>,

    /// Stop flag of a lazy generator whose `cede` streams out of a
    /// `fac`/`cape` closure: the closure sets it when the consumer declines a
    /// value, and the handled statement returns before running `cape`.
    lazy_yield_stop: RefCell<Option<String>>,

    /// Error slot of a failable-generator consumer callback (`func(T) bool`),
    /// paired with the handled-closure depth in effect when the consumer
    /// began. The callback cannot return `error`, so a failure inside it is
    /// stored here and the callback returns false; the caller propagates
    /// the slot. A handled closure entered *inside* the consumer (depth
    /// greater than the recorded one) returns its failure to its own
    /// handler instead, while a handled closure that wraps the consumer
    /// (depth equal) does not capture the consumer's own failures.
    yield_consumer_error: RefCell<Option<(String, u32)>>,

    /// Successful return stashed by a failable-generator consumer callback,
    /// paired with the handled-closure depth when the consumer began. A
    /// handled closure or nested function inside the callback returns from
    /// itself; only a return at the recorded depth leaves the owner.
    yield_consumer_exit: RefCell<Option<YieldConsumerExit>>,
    /// Go-loop nesting while a failable-generator consumer callback is open.
    /// `Some(0)` is the callback boundary: `continue` returns true and
    /// `break` returns false, and the failure slot stays clear. Each
    /// ordinary Go loop inside the callback increments the depth so its own
    /// `break` and `continue` stay loop control. `None` is every other frame.
    yield_consumer_loops: Cell<Option<u32>>,

    /// Nesting depth of the `func() error` closures emitted for handled
    /// bodies: a `cede` stop inside one returns the closure's success value,
    /// because a bare `return` cannot satisfy its error return type.
    handled_closure_depth: Cell<u32>,

    /// Set while emitting a lazy generator body (`cede` calls the yield
    /// callback rather than appending).
    lazy_yield: Cell<bool>,

    /// Monotonic counter for site keys: the `TempScope` key of a handled
    /// block, hoisted failable call, discerne switch or list helper, unique
    /// within the emitted file.
    site_key: Cell<u32>,

    /// Failable calls whose `(value, error)` pair the surrounding statement
    /// unpacks itself (a local initialiser, a `redde` value, an expression
    /// statement, or a hoisted temporary). Any other failable call in a
    /// failable body would hand Go a multi-value expression.
    raw_failable_calls: std::cell::RefCell<FxHashSet<HirId>>,

    /// The source of a bare parse conversion armed to emit its failure as a
    /// returned `error` (hoisted position) instead of a trap; consumed by the
    /// parse emitter that owns that source.
    loud_exit_armed: Cell<Option<HirId>>,

    /// Whether an armed loud exit was consumed since it was armed.
    loud_exit_taken: Cell<bool>,

    /// Failable calls already hoisted into a `v0, r0 :=`
    /// statement ahead of their own statement: the expression emits the
    /// temporary's name instead of the call.
    hoisted_failable_calls:
        std::cell::RefCell<FxHashMap<HirId, (String, crate::failable_hoist::SnapshotKind)>>,

    /// Ruling R3 routing for `perge` that passes through a `fac` body.
    perge_routes: radix_codegen_shared::breakable::PergeRoutes,

    /// Compiler temporaries (`t0`, `k0`, `z0`, ...) of the function being
    /// emitted: numbered per function and clash-free against its user names.
    /// Replaced around each function, method and item, and the entry block.
    temps: RefCell<TempScope>,

    /// The runtime namespaces this emission spelled a helper from; the
    /// `faber/rt` import is present exactly when one was recorded.
    runtime_refs: radix_codegen_shared::runtime_api::RuntimeRefs,

    /// Definition ids that reached a type position with no recoverable Go
    /// spelling. Emission drains these before returning output and fails
    /// closed: a placeholder comment must never reach generated source.
    deferred_errors: RefCell<Vec<CodegenError>>,
}

impl<'a> GoCodegen<'a> {
    #[must_use]
    pub fn new(hir: &'a HirModule, types: &'a TypeTable, interner: &'a Interner) -> Self {
        let mut codegen = Self {
            names: NameCatalog::new(hir, interner),
            types,
            interner,
            target_imports: collect_target_imports(hir, interner),
            libraries: None,
            hir,
            imported_constants: FxHashMap::default(),
            console_sinks: FxHashMap::default(),
            console_writes: FxHashMap::default(),
            console_line_read: None,
            time_sleeps: FxHashSet::default(),
            imported_selective_bindings: FxHashMap::default(),
            ordo_order: FxHashMap::default(),
            imported_generators: FxHashMap::default(),
            imported_ad_routes: Vec::new(),
            imported_failable_members: FxHashMap::default(),
            imported_function_sigs: FxHashMap::default(),
            imported_static_fields: FxHashMap::default(),
            use_counts: FxHashMap::default(),
            variant_fields: FxHashMap::default(),
            commune_fields: FxHashMap::default(),
            show_defs: expr::collect_show_defs(hir, interner),
            enum_variants: FxHashMap::default(),
            enum_items: hir
                .items
                .iter()
                .filter_map(|item| match &item.kind {
                    HirItemKind::Enum(enum_item) => Some((item.def_id, enum_item.clone())),
                    _ => None,
                })
                .collect(),
            struct_fields: FxHashMap::default(),
            size_phantom_structs: FxHashSet::default(),
            struct_field_order: FxHashMap::default(),
            struct_json_wire_keys: FxHashMap::default(),
            struct_sponte_fields: FxHashMap::default(),
            struct_field_defaults: FxHashMap::default(),
            imported_struct_field_defaults: FxHashMap::default(),
            static_field_vars: FxHashMap::default(),
            struct_type_params: collect_struct_type_params(hir),
            comparable_type_params: RefCell::new(
                radix_hir::comparable_keys::collect_comparable_type_params(
                    hir,
                    types,
                    &radix_hir::comparable_keys::ImportedComparableParams::default(),
                ),
            ),
            comparable_dirty: Cell::new(false),
            imported_comparable: radix_hir::comparable_keys::ImportedComparableParams::default(),
            size_bindings: RefCell::new(FxHashMap::default()),
            call_size_row: RefCell::new(None),
            promoted_integer_origins: RefCell::new(FxHashSet::default()),
            promoted_integer_bindings: RefCell::new(FxHashMap::default()),
            integer_binding_names: RefCell::new(FxHashMap::default()),
            bounded_acc_updates: RefCell::new(FxHashMap::default()),
            carried_step: RefCell::new(None),
            size_witness_locals: RefCell::new(FxHashMap::default()),
            type_subst: RefCell::new(Vec::new()),
            function_params: FxHashMap::default(),
            runtime_size_params: FxHashMap::default(),
            imported_runtime_size_params: FxHashMap::default(),
            genus_methods: FxHashMap::default(),
            creo_hooks: FxHashSet::default(),
            failable_defs: FxHashSet::default(),
            function_err_types: FxHashMap::default(),
            function_ret_types: FxHashMap::default(),
            binding_names: collect_go_binding_names(hir, interner),
            frame_defs: collect_frame_defs(hir, interner),
            generator_yield_types: FxHashMap::default(),
            generator_defs: FxHashSet::default(),
            error_binding_defs: FxHashSet::default(),
            error_text_binding_defs: FxHashSet::default(),
            error_nominal_binding_defs: FxHashMap::default(),
            conversion_rows: Vec::new(),
            binding_types: FxHashMap::default(),
            mutable_loop_binders: FxHashSet::default(),
            local_binding_types: RefCell::new(FxHashMap::default()),
            option_param_defs: FxHashSet::default(),
            shared_list_defs: RefCell::new(FxHashSet::default()),
            shared_list_return_fns: RefCell::new(FxHashSet::default()),
            current_shared_list_return: Cell::new(false),
            mut_pointer_param_defs: FxHashSet::default(),
            current_return_ty: Cell::new(None.into()),
            current_failable: Cell::new(false),
            in_main_frame: Cell::new(false),
            entry_args_name: hir.entry_args_name,
            current_err_ty: Cell::new(None),
            current_generator_yield_ty: Cell::new(None),
            in_wrapping_word_store: Cell::new(false),
            yield_sink: Cell::new(None),
            kernel_launch_frame: RefCell::new(None),
            current_kernel_name: RefCell::new(None),
            kernel_float_guard: Cell::new(false),
            cli_command_args: RefCell::new(FxHashMap::default()),
            raw_generator_call: Cell::new(false),
            deref_paths: RefCell::new(Vec::new()),
            buffered_yield: Cell::new(false),
            lazy_yield_stop: RefCell::new(None),
            yield_consumer_error: RefCell::new(None),
            yield_consumer_exit: RefCell::new(None),
            yield_consumer_loops: Cell::new(None),
            handled_closure_depth: Cell::new(0),
            lazy_yield: Cell::new(false),
            site_key: Cell::new(0),
            raw_failable_calls: std::cell::RefCell::new(FxHashSet::default()),
            loud_exit_armed: Cell::new(None),
            loud_exit_taken: Cell::new(false),
            hoisted_failable_calls: std::cell::RefCell::new(FxHashMap::default()),
            perge_routes: radix_codegen_shared::breakable::PergeRoutes::default(),
            temps: RefCell::new(TempScope::new(std::iter::empty::<&str>())),
            runtime_refs: radix_codegen_shared::runtime_api::RuntimeRefs::new(),
            deferred_errors: RefCell::new(Vec::new()),
        };
        codegen.collect_module_catalogs(hir);
        codegen
    }

    /// Populate the module's binding, type, and callable catalogs in walk order.
    fn collect_module_catalogs(&mut self, hir: &'a HirModule) {
        // The prefix contract: every parameter and local binding always
        // carries its kind prefix (`p_`/`l_`) before the original name. The
        // HIR walk above seeds item and type-parameter spellings plus the old
        // reserved-suffix escapes; this sweep overrides every catalog-classified
        // binding and also covers pattern, catch and coordinate bindings, which
        // have no `HirParam`/`HirLocal` node, so declaration and use sites agree.
        for (def_id, name) in collect_prefixed_go_binding_names(&self.names) {
            self.binding_names.insert(def_id, name);
        }
        for def_id in reduction_binders_sharing_coordinate_spelling(hir, &self.binding_names) {
            let base = self.binding_names[&def_id].clone();
            let mut suffix = 0_u32;
            let name = loop {
                let candidate = format!("{base}_reduction_{suffix}");
                if !self.binding_names.values().any(|name| name == &candidate) {
                    break candidate;
                }
                suffix += 1;
            };
            self.binding_names.insert(def_id, name);
        }
        self.use_counts = self.collect_use_counts(hir);
        self.collect_variant_catalogs(hir);
        let (
            struct_fields,
            struct_field_order,
            struct_json_wire_keys,
            struct_sponte_fields,
            struct_field_defaults,
        ) = self.collect_struct_fields(hir);
        self.size_phantom_structs = hir
            .items
            .iter()
            .filter_map(|item| {
                let HirItemKind::Struct(strukt) = &item.kind else {
                    return None;
                };
                (!strukt.type_params.is_empty()
                    && strukt
                        .type_params
                        .iter()
                        .all(|p| p.kind == radix_syntax::GenericParamKind::Size)
                    && strukt.methods.is_empty()
                    && strukt.implements.is_empty()
                    && strukt.fields.iter().all(|f| {
                        !f.is_static()
                            && f.init.is_none()
                            && matches!(self.types.get(f.ty), Type::Tensor(_, _))
                    }))
                .then_some(item.def_id)
            })
            .collect();
        self.struct_fields = struct_fields;
        self.struct_field_order = struct_field_order;
        self.struct_json_wire_keys = struct_json_wire_keys;
        self.struct_sponte_fields = struct_sponte_fields;
        self.struct_field_defaults = struct_field_defaults;
        self.static_field_vars = collect_static_field_vars(hir, self.interner);
        self.function_params = self.collect_function_params(hir);
        self.runtime_size_params = self.collect_runtime_size_params(hir);
        self.genus_methods = collect_genus_methods(hir);
        *self.comparable_type_params.borrow_mut() =
            radix_hir::comparable_keys::collect_comparable_type_params(
                hir,
                self.types,
                &self.imported_comparable,
            );
        self.creo_hooks = collect_creo_hooks(hir, self.interner);
        self.failable_defs = radix_hir::failable::derive_failable_defs(hir, Some(self.types));
        self.function_err_types = Self::collect_function_err_types(hir);
        self.function_ret_types = self.collect_function_ret_types(hir);
        self.conversion_rows = collect_conversion_rows(hir, self.interner);
        self.generator_yield_types = self.collect_generator_yield_types(hir);
        for_each_hir_function(hir, |def_id, func| {
            if func.is_generator {
                self.generator_defs.insert(def_id);
            }
        });
        (
            self.error_binding_defs,
            self.error_text_binding_defs,
            self.error_nominal_binding_defs,
        ) = self.collect_error_binding_defs(hir);
        self.binding_types = self.collect_binding_types(hir);
        self.mutable_loop_binders = collect_mutable_loop_binders(hir);
        self.option_param_defs = self.collect_option_param_defs();
        self.mut_pointer_param_defs = self.collect_mut_pointer_param_defs(hir);
    }

    /// Install package-unique Go names for module-private classes.
    ///
    /// Go package assembly places every module in one package. Default/private
    /// classes are confined to their declaring module; public and package-internal
    /// classes keep their shared spelling for cross-module references.
    pub fn set_private_nominal_prefix(&mut self, prefix: &str, hir: &HirModule) {
        for item in &hir.items {
            let HirItemKind::Struct(strukt) = &item.kind else {
                continue;
            };
            if item.annotations.iter().any(|annotation| {
                matches!(
                    self.interner.resolve(annotation.family),
                    "publica" | "interna"
                )
            }) || self.frame_defs.contains_key(&item.def_id)
            {
                continue;
            }
            let name = format!(
                "{prefix}{}",
                decl::go_function_name(self.resolve_symbol(strukt.name))
            );
            self.binding_names.insert(item.def_id, name.clone());
            if self.show_defs.contains_key(&item.def_id) {
                self.show_defs.insert(item.def_id, name.clone());
            }
            for field in strukt.fields.iter().filter(|field| field.is_static()) {
                self.static_field_vars.insert(
                    (item.def_id, field.name),
                    decl::static_field_var_name(&name, self.resolve_symbol(field.name)),
                );
            }
        }
    }

    /// Install the module's output tokens (one module is one locale).
    pub fn set_display_tokens(&mut self, tokens: radix_codegen_shared::names::DisplayTokens) {
        self.names.set_display_tokens(tokens);
    }

    /// The `nihil` token as a Go string literal for this module.
    pub(crate) fn none_literal(&self) -> String {
        go_string_literal(&self.names.display_tokens().none)
    }

    /// The callee and trailing argument of a bivalens/value display call. With
    /// the Latin tokens this is the plain runtime helper and no extra argument,
    /// so Latin output is unchanged; otherwise it is the helper's
    /// `...Tokens` variant and a `rt.DisplayTokens{...}` argument.
    pub(crate) fn display_call(
        &self,
        item: &radix_codegen_shared::runtime_api::RuntimeItem,
    ) -> Result<(String, String), CodegenError> {
        let callee = self.rt_helper(item)?;
        let tokens = self.names.display_tokens();
        if *tokens == radix_codegen_shared::names::DisplayTokens::latin() {
            return Ok((callee, String::new()));
        }
        let package = callee.rsplit_once('.').map_or("", |(package, _)| package);
        let extra = format!(
            ", {package}.DisplayTokens{{True: {}, False: {}, None: {}}}",
            go_string_literal(&tokens.true_),
            go_string_literal(&tokens.false_),
            go_string_literal(&tokens.none)
        );
        Ok((format!("{callee}Tokens"), extra))
    }

    /// The module's output tokens, read by emitters through the name catalog.
    #[must_use]
    pub fn display_tokens(&self) -> &radix_codegen_shared::names::DisplayTokens {
        self.names.display_tokens()
    }

    /// Install upstream failable facts from the analyzed-application contract.
    pub fn set_failable_facts(&mut self, facts: &FailableFacts) {
        self.failable_defs.clone_from(&facts.failable);
        self.function_err_types.clone_from(&facts.err_tys);
    }

    /// Install the semantic ordo discriminant rows for this analyzed unit.
    pub fn set_ordo_order_rows(&mut self, comparisons: &FxHashMap<HirId, Vec<(DefId, i64)>>) {
        self.ordo_order.clone_from(comparisons);
    }

    /// Install folded imported module constants so `module.NAME` reads emit
    /// the literal value (Go output is a single `main` package with no
    /// provider-module namespace).
    pub fn set_imported_constants(&mut self, constants: FxHashMap<(DefId, Symbol), ImportedConst>) {
        self.imported_constants = constants;
    }

    /// Install the `norma:console` sink constants this unit writes through by
    /// module path, so their sink writes spell a raw stdout/stderr write.
    pub fn set_console_sinks(&mut self, sinks: FxHashMap<(DefId, Symbol), ConsoleSink>) {
        self.console_sinks = sinks;
    }

    /// The console sink a `console.out`/`console.err` reference names, when
    /// the module dispatch seam installed one for it.
    pub(crate) fn console_sink(&self, expr: &HirExpression) -> Option<ConsoleSink> {
        let HirExpressionKind::Field(object, member) = &expr.kind else {
            return None;
        };
        let HirExpressionKind::Path(module) = &object.kind else {
            return None;
        };
        self.console_sinks.get(&(*module, *member)).copied()
    }

    /// Install resolved Norma time sleep members, keyed in the caller's arena.
    pub fn set_time_sleeps(&mut self, sleeps: FxHashSet<(DefId, Symbol)>) {
        self.time_sleeps = sleeps;
    }

    pub(crate) fn is_time_sleep(&self, module: DefId, member: Symbol) -> bool {
        self.time_sleeps.contains(&(module, member))
    }

    /// Bind the analyzed compatibility console's line reader to the shared Go runtime reader.
    pub fn set_console_line_read(&mut self, member: Option<(DefId, Symbol)>) {
        self.console_line_read = member;
    }

    pub(crate) fn is_console_line_read(&self, module: DefId, member: Symbol) -> bool {
        self.console_line_read == Some((module, member))
    }

    pub(crate) fn is_compatibility_sink(&self, sink: &HirExpression) -> bool {
        matches!(&sink.kind, HirExpressionKind::Field(object, _)
            if matches!(object.kind, HirExpressionKind::Path(def)
                if self.console_line_read.is_some_and(|(module, _)| module == def)))
    }

    /// Install resolved console namespace write identities in the caller's arena.
    pub fn set_console_writes(&mut self, writes: FxHashMap<(DefId, Symbol), StdioWriteShim>) {
        self.console_writes = writes;
    }

    pub(crate) fn console_write(&self, module: DefId, member: Symbol) -> Option<StdioWriteShim> {
        self.console_writes.get(&(module, member)).copied()
    }

    pub(crate) fn console_writes(&self) -> impl Iterator<Item = &StdioWriteShim> {
        self.console_writes.values()
    }

    /// Install route spellings and canonical handler names from carried providers.
    /// The handlers' adapters must be emitted in sibling files of the same Go package.
    pub fn set_imported_ad_routes(&mut self, routes: Vec<(String, String)>) {
        self.imported_ad_routes = routes;
    }

    /// Install imported lazy generator functions keyed by (module path def,
    /// member); the value is the yielded element type.
    pub fn set_imported_generators(&mut self, generators: FxHashMap<(DefId, Symbol), TypeId>) {
        self.imported_generators = generators;
    }

    /// Install the imported functions that declare a `⇥` channel, keyed by
    /// (module path def, member) with the declared error type, so a call to
    /// one unpacks `(value, error)` like a call to a local failable function.
    pub fn set_imported_failable_members(&mut self, members: FxHashMap<(DefId, Symbol), TypeId>) {
        self.imported_failable_members = members;
    }

    /// Install the canonical signatures of namespace-file functions call sites
    /// reach as `module.member`, keyed in the importing module's own type
    /// space, so a namespace call wraps optional arguments like a direct call.
    pub fn set_imported_function_sigs(
        &mut self,
        sigs: FxHashMap<(DefId, Symbol), radix_types::FuncSig>,
    ) {
        self.imported_function_sigs = sigs;
        self.comparable_dirty.set(true);
    }

    /// Canonical signature of the imported function `module.member`, when one
    /// was installed for a call site this module reaches.
    pub(crate) fn imported_function_sig(
        &self,
        module: DefId,
        member: Symbol,
    ) -> Option<&radix_types::FuncSig> {
        self.imported_function_sigs.get(&(module, member))
    }

    /// Install the leading run-time size parameters of imported `module.member`
    /// callees, computed from each carried provider's own HIR so a namespace
    /// call fills the same leading slots the provider's declaration emits.
    pub fn set_imported_runtime_size_params(
        &mut self,
        params: FxHashMap<(DefId, Symbol), Vec<(usize, String, bool)>>,
    ) {
        self.imported_runtime_size_params = params;
    }

    /// Leading size parameters of the imported function `module.member`, when
    /// facts were carried for a call site this module reaches.
    pub(crate) fn imported_runtime_size_params(
        &self,
        module: DefId,
        member: Symbol,
    ) -> Option<&[(usize, String, bool)]> {
        self.imported_runtime_size_params
            .get(&(module, member))
            .map(Vec::as_slice)
    }

    /// Install the instance fields of structs imported from sibling modules so
    /// a construction literal that omits a defaulted field emits the declared
    /// default, exactly as it does for a struct declared in this unit.
    ///
    /// Local declarations always win: a definition this unit's HIR declares
    /// keeps its own field tables. Static (`const`) members are not instance
    /// fields and must not be passed.
    pub fn set_imported_comparable_params(
        &mut self,
        nominals: FxHashMap<DefId, Vec<bool>>,
        funcs: FxHashMap<(DefId, Symbol), Vec<bool>>,
    ) {
        self.imported_comparable.nominals = nominals;
        self.imported_comparable.funcs = funcs;
        self.comparable_dirty.set(true);
    }

    pub fn set_imported_function_param_names(
        &mut self,
        ns_param_names: FxHashMap<(DefId, Symbol), Vec<Symbol>>,
        def_param_names: FxHashMap<DefId, Vec<Symbol>>,
    ) {
        self.imported_comparable.ns_func_param_names = ns_param_names;
        self.imported_comparable.def_func_param_names = def_param_names;
        self.comparable_dirty.set(true);
    }

    pub fn set_imported_structs(
        &mut self,
        structs: impl IntoIterator<Item = (DefId, Vec<ImportedStructField>)>,
    ) {
        for (def_id, fields) in structs {
            if self.struct_field_order.contains_key(&def_id) {
                continue;
            }
            let mut order = Vec::with_capacity(fields.len());
            let mut types = FxHashMap::default();
            let mut sponte = FxHashMap::default();
            let mut defaults = FxHashMap::default();
            for field in fields {
                order.push(field.name);
                types.insert(field.name, field.ty);
                sponte.insert(field.name, field.sponte);
                if let Some(init) = field.init {
                    defaults.insert(field.name, init);
                }
            }
            self.struct_fields.insert(def_id, types);
            self.struct_field_order.insert(def_id, order);
            self.struct_sponte_fields.insert(def_id, sponte);
            self.imported_struct_field_defaults.insert(def_id, defaults);
        }
    }

    /// Folded imported constant read as `module.NAME`, when one was installed.
    pub(crate) fn imported_constant(
        &self,
        module: DefId,
        member: Symbol,
    ) -> Option<&ImportedConst> {
        self.imported_constants.get(&(module, member))
    }

    /// Install the Go identities of selectively imported members, keyed by the
    /// caller-owned binding def (see [`ImportedSelectiveBinding`]).
    pub fn set_imported_selective_bindings(
        &mut self,
        bindings: FxHashMap<DefId, ImportedSelectiveBinding>,
    ) {
        self.imported_selective_bindings = bindings;
    }

    /// The installed identity of one selectively imported member, when the
    /// seam resolved it to a Go emission shape.
    pub(crate) fn imported_selective_binding(
        &self,
        def_id: DefId,
    ) -> Option<&ImportedSelectiveBinding> {
        self.imported_selective_bindings.get(&def_id)
    }

    /// Every installed selective binding identity, for import-need recording.
    pub(crate) fn imported_selective_bindings(
        &self,
    ) -> impl Iterator<Item = &ImportedSelectiveBinding> {
        self.imported_selective_bindings.values()
    }

    /// Canonical signature of a selectively imported function binding, when installed.
    pub(crate) fn imported_selective_function_sig(
        &self,
        def_id: DefId,
    ) -> Option<&radix_types::FuncSig> {
        match self.imported_selective_bindings.get(&def_id) {
            Some(ImportedSelectiveBinding::Function { sig, .. }) => sig.as_ref(),
            _ => None,
        }
    }

    /// Yield type of an imported lazy generator read as `module.NAME`, when one
    /// was installed.
    pub(crate) fn imported_generator(&self, module: DefId, member: Symbol) -> Option<TypeId> {
        self.imported_generators.get(&(module, member)).copied()
    }

    /// Whether the imported function `module.member` declares a `⇥` channel: a
    /// local file's function the driver installed, or a library module's
    /// function the library registry marks failable.
    pub(crate) fn imported_failable_member(&self, module: DefId, member: Symbol) -> bool {
        if self
            .imported_failable_members
            .contains_key(&(module, member))
        {
            return true;
        }
        let Some(libraries) = self.libraries else {
            return false;
        };
        let Some(binding) = libraries.bindings.get(&module) else {
            return false;
        };
        let name = self.interner.resolve(member);
        libraries.items.values().any(|item| {
            item.is_failable
                && item.kind == radix_hir::LibraryItemKind::Function
                && item.identity == binding.identity
                && item.exported_name == name
        })
    }

    /// Install initializers of imported static fields so `module.Type.field`
    /// reads emit the folded initializer (the provider module's `Type_field`
    /// package variable is not part of a single-file Go emit).
    pub fn set_imported_static_fields(
        &mut self,
        fields: FxHashMap<(DefId, Symbol), HirExpression>,
    ) {
        self.imported_static_fields = fields;
    }

    /// Initializer of an imported static field read through its genus, when installed.
    pub(crate) fn imported_static_field(
        &self,
        genus: DefId,
        field: Symbol,
    ) -> Option<&HirExpression> {
        self.imported_static_fields.get(&(genus, field))
    }

    /// Install imported library item names that are not present in local HIR.
    pub fn set_library_registry(&mut self, libraries: &'a LibraryRegistry) {
        self.libraries = Some(libraries);
    }

    /// Resolve a source symbol to its emitted Go identifier spelling.
    ///
    /// Residual CLI emission in `radix-module` uses this for entry-args
    /// local detection; keep the method public for that cross-crate residual.
    pub fn resolve_symbol(&self, sym: Symbol) -> &str {
        self.names.resolve_symbol(sym)
    }

    pub fn interner(&self) -> &Interner {
        self.names.interner()
    }

    pub(crate) fn resolve_def(&self, def_id: DefId) -> &str {
        self.def_name(def_id).unwrap_or(MissingDefError::MARKER)
    }

    /// The target-native import binding `def_id` names, when it does.
    pub(crate) fn target_import(&self, def_id: DefId) -> Option<&GoTargetImport> {
        self.target_imports.get(&def_id)
    }

    /// Whether this module declares any target-native import.
    pub(crate) fn has_target_imports(&self) -> bool {
        !self.target_imports.is_empty()
    }

    /// Whether `expr` is target-rooted: a target-import binding or a member /
    /// method chain whose object is one. A rooted reference emits verbatim Go
    /// member and method syntax under the import alias.
    pub(crate) fn is_target_rooted(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.target_imports.contains_key(def_id),
            HirExpressionKind::Field(object, _) | HirExpressionKind::MethodCall(object, ..) => {
                self.is_target_rooted(object)
            }
            _ => false,
        }
    }

    /// The aliased header lines (`alias "path"`) of the target-native
    /// imports, sorted. An alias never referenced in the HIR emits as `_`
    /// so Go's unused-import rule cannot reject the file.
    #[must_use]
    pub fn target_import_lines(&self) -> Vec<String> {
        let mut lines = std::collections::BTreeSet::new();
        for (def_id, import) in &self.target_imports {
            let referenced = self.use_counts.get(def_id).copied().unwrap_or(0) > 0;
            let name = if referenced {
                import.alias.as_str()
            } else {
                "_"
            };
            lines.insert(format!("{name} {:?}", import.path));
        }
        lines.into_iter().collect()
    }

    /// Register a cross-file `DefId` (a type imported from a sibling module)
    /// that this unit's HIR does not declare.
    ///
    /// The flattened Go package declares the imported item in a sibling file,
    /// so the reference is the bare exported name. Local HIR declarations
    /// always win; re-registering a def keeps the first spelling.
    pub fn register_external_def(&mut self, def_id: DefId, name: Symbol) {
        self.names.register_def(def_id, name);
    }

    /// Record that `def_id` reached a type position with no recoverable Go
    /// spelling.
    ///
    /// Type printing keeps returning [`MissingDefError::MARKER`] for direct
    /// callers, but successful module emission drains these and fails closed
    /// before any output is returned.
    pub(crate) fn note_unresolved_def(&self, def_id: DefId) {
        self.deferred_errors
            .borrow_mut()
            .push(crate::types::unresolved_defid_error(def_id));
    }

    /// The first unresolved definition recorded during type emission, if any.
    pub fn take_deferred_error(&self) -> Option<CodegenError> {
        self.deferred_errors.borrow_mut().drain(..).next()
    }

    /// Shared lookup order of [`Self::resolve_def`] and
    /// [`Self::known_def_name`]: frame spelling, target-safe binding name,
    /// name catalog, imported library. `None` when no table knows `def_id`.
    fn def_name(&self, def_id: DefId) -> Option<&str> {
        if let Some((ns, spelled)) = self.frame_defs.get(&def_id) {
            self.runtime_refs.note(*ns);
            return Some(spelled);
        }
        if let Some(ImportedSelectiveBinding::Function { symbol, .. }) =
            self.imported_selective_bindings.get(&def_id)
        {
            return Some(symbol.as_str());
        }
        if let Some(name) = self.binding_names.get(&def_id) {
            return Some(name);
        }
        if let Ok(name) = self.names.resolve_def(def_id) {
            return Some(name);
        }
        self.libraries
            .and_then(|libraries| libraries.items.get(&def_id))
            .map(|item| item.exported_name.as_str())
    }

    /// Go spelling of `def_id` as an addressable place: a `mut` pointer
    /// parameter or a shared list carrier is dereferenced, everything else is
    /// its plain name.
    pub(crate) fn place_name(&self, def_id: DefId) -> String {
        let name = self.resolve_def(def_id);
        if self.is_mut_pointer_param(def_id) || self.is_shared_list(def_id) {
            format!("(*{name})")
        } else {
            name.to_owned()
        }
    }

    /// Install the module's shared list carriers and promoted forwarding
    /// return functions (see [`alias_hazard::plan_shared_list_carriers`]).
    /// Called after the plan passes and before any body is emitted.
    pub(crate) fn set_shared_list_plan(&self, plan: alias_hazard::SharedListPlan) {
        *self.shared_list_defs.borrow_mut() = plan.shared_list_defs;
        *self.shared_list_return_fns.borrow_mut() = plan.shared_list_return_fns;
    }

    /// Whether `def_id`'s Go storage is a shared list carrier (`*[]T`).
    pub(crate) fn is_shared_list(&self, def_id: DefId) -> bool {
        self.shared_list_defs.borrow().contains(&def_id)
    }

    /// Whether `def_id`'s Go return type is promoted to `*[]T`.
    pub(crate) fn is_shared_list_return_fn(&self, def_id: DefId) -> bool {
        self.shared_list_return_fns.borrow().contains(&def_id)
    }

    /// Whether the active function body returns a promoted `*[]T` carrier.
    pub(crate) fn current_shared_list_return(&self) -> bool {
        self.current_shared_list_return.get()
    }

    /// Swap the active function's promoted `*[]T` return flag.
    pub(crate) fn replace_current_shared_list_return(&self, value: bool) -> bool {
        self.current_shared_list_return.replace(value)
    }

    /// Whether any binding or promoted forwarding function of the module emits
    /// a shared list carrier: the trigger for the file-local fresh-header
    /// helper.
    pub(crate) fn has_shared_lists(&self) -> bool {
        !self.shared_list_defs.borrow().is_empty()
            || !self.shared_list_return_fns.borrow().is_empty()
    }

    pub(crate) fn is_used(&self, def_id: DefId) -> bool {
        self.use_counts.get(&def_id).copied().unwrap_or(0) > 0
    }

    /// Whether `def_id` names a mutable loop binder (`for … let mut x`).
    pub(crate) fn is_mutable_loop_binder(&self, def_id: DefId) -> bool {
        self.mutable_loop_binders.contains(&def_id)
    }

    /// Return the source-order field catalog for a generated variant struct.
    ///
    /// Constructors and variant `discerne` arms depend on this order to map
    /// positional Faber variant bindings onto exported Go struct fields.
    pub(crate) fn variant_fields(&self, def_id: DefId) -> Option<&[Symbol]> {
        self.variant_fields.get(&def_id).map(Vec::as_slice)
    }

    /// The Go type name of a local genus or discretio that has a print helper.
    pub(crate) fn show_type_name(&self, def_id: DefId) -> Option<&str> {
        self.show_defs.get(&def_id).map(String::as_str)
    }

    pub(crate) fn is_variant_def(&self, def_id: DefId) -> bool {
        self.variant_fields.contains_key(&def_id)
    }

    pub(crate) fn commune_field(&self, enum_def: DefId, field: Symbol) -> bool {
        self.commune_fields
            .get(&enum_def)
            .is_some_and(|fields| fields.contains(&field))
    }

    pub(crate) fn enum_variants(&self, enum_def: DefId) -> &[DefId] {
        self.enum_variants.get(&enum_def).map_or(&[], Vec::as_slice)
    }

    /// The local declaration of an enum, when this unit declares it.
    pub(crate) fn enum_item(&self, def_id: DefId) -> Option<&HirEnum> {
        self.enum_items.get(&def_id)
    }

    pub(crate) fn ordo_order_rows(&self, lhs: HirId) -> Option<&[(DefId, i64)]> {
        self.ordo_order.get(&lhs).map(Vec::as_slice)
    }

    pub(crate) fn is_size_phantom_struct(&self, def_id: DefId) -> bool {
        self.size_phantom_structs.contains(&def_id)
    }

    pub(crate) fn is_struct_def(&self, def_id: DefId) -> bool {
        self.struct_fields.contains_key(&def_id)
    }

    /// Return the declared type for a struct field when the emitter must choose
    /// between a plain value and a pointer optional.
    pub(crate) fn struct_field_type(&self, def_id: DefId, field: Symbol) -> Option<TypeId> {
        self.struct_fields
            .get(&def_id)
            .and_then(|fields| fields.get(&field).copied())
    }

    /// The field's JSON key when its `@ json` annotation names one.
    pub(crate) fn struct_json_wire_key(&self, def_id: DefId, field: Symbol) -> Option<&str> {
        self.struct_json_wire_keys
            .get(&(def_id, field))
            .map(String::as_str)
    }

    /// Run `emit` with the type parameters of the generic genus `def_id`
    /// replaced by the type arguments of `ty` (`Box<int>` makes `T` print as
    /// `int`), so field defaults of an instantiation do not name a `T` that is
    /// not in scope. A type that is not an application of `def_id` with
    /// concrete type arguments leaves the parameters as they are.
    pub(crate) fn with_applied_subst<R>(
        &self,
        def_id: DefId,
        ty: Option<TypeId>,
        emit: impl FnOnce() -> R,
    ) -> R {
        let subst = self.applied_subst(def_id, ty);
        let previous = self.type_subst.replace(subst);
        let result = emit();
        self.type_subst.replace(previous);
        result
    }

    fn applied_subst(&self, def_id: DefId, ty: Option<TypeId>) -> Vec<(Symbol, TypeId)> {
        let Some(params) = self.struct_type_params.get(&def_id) else {
            return Vec::new();
        };
        let Some(ty) = ty else {
            return Vec::new();
        };
        let radix_types::Type::Applied(base, args) =
            expr::normalize_receiver_type(self.types.get(ty), self.types)
        else {
            return Vec::new();
        };
        if !matches!(self.types.get(*base), radix_types::Type::Struct(def) if *def == def_id)
            || args.len() != params.len()
        {
            return Vec::new();
        }
        params
            .iter()
            .zip(args)
            .filter_map(|(name, arg)| match arg {
                radix_types::AppliedArg::Type(id)
                    if !matches!(
                        self.types.get(*id),
                        radix_types::Type::Infer(_) | radix_types::Type::Error
                    ) =>
                {
                    Some((*name, *id))
                }
                _ => None,
            })
            .collect()
    }

    /// Whether `def_id` is a generic genus.
    /// Generic declaration `DefId` to which typus parameter positions require
    /// Go's `comparable` constraint.
    pub(crate) fn comparable_type_param_map(
        &self,
    ) -> std::cell::Ref<'_, FxHashMap<DefId, Vec<bool>>> {
        self.comparable_type_params.borrow()
    }

    pub(crate) fn genus_methods_map(&self) -> &FxHashMap<(DefId, Symbol), DefId> {
        &self.genus_methods
    }

    pub(crate) fn imported_comparable_funcs_map(&self) -> &FxHashMap<(DefId, Symbol), Vec<bool>> {
        &self.imported_comparable.funcs
    }

    pub(crate) fn is_generic_struct(&self, def_id: DefId) -> bool {
        self.struct_type_params.contains_key(&def_id)
    }

    /// The type argument a type parameter is currently replaced by.
    pub(crate) fn subst_type_param(&self, name: Symbol) -> Option<TypeId> {
        self.type_subst
            .borrow()
            .iter()
            .find(|(param, _)| *param == name)
            .map(|(_, ty)| *ty)
    }

    /// Run `emit` with no type-parameter replacement, for rendering a type
    /// argument whose own parameters belong to the enclosing scope.
    pub(crate) fn without_subst<R>(&self, emit: impl FnOnce() -> R) -> R {
        let previous = self.type_subst.take();
        let result = emit();
        self.type_subst.replace(previous);
        result
    }

    pub(crate) fn struct_fields(&self, def_id: DefId) -> Option<&[Symbol]> {
        self.struct_field_order.get(&def_id).map(Vec::as_slice)
    }

    /// Report whether a struct field was declared `sponte`.
    ///
    /// Missing metadata defaults to `false` for compatibility with non-struct
    /// paths. Call sites that require the field's concrete type must query
    /// [`Self::struct_field_type`] separately.
    pub(crate) fn struct_field_is_sponte(&self, def_id: DefId, field: Symbol) -> bool {
        self.struct_sponte_fields
            .get(&def_id)
            .and_then(|fields| fields.get(&field).copied())
            .unwrap_or(false)
    }

    pub(crate) fn struct_field_default(
        &self,
        def_id: DefId,
        field: Symbol,
    ) -> Option<&HirExpression> {
        self.struct_field_defaults
            .get(&def_id)
            .and_then(|fields| fields.get(&field).copied())
            .or_else(|| {
                self.imported_struct_field_defaults
                    .get(&def_id)
                    .and_then(|fields| fields.get(&field))
            })
    }

    /// Go package-level variable holding the static field `field` of the
    /// struct `def_id`, when that field is static.
    pub(crate) fn static_field_var(&self, def_id: DefId, field: Symbol) -> Option<&str> {
        self.static_field_vars
            .get(&(def_id, field))
            .map(String::as_str)
    }

    pub(crate) fn function_params(&self, def_id: DefId) -> Option<&[FunctionParamInfo<'a>]> {
        self.function_params.get(&def_id).map(Vec::as_slice)
    }

    /// The witness-less size parameters of a free function, with their position
    /// among its `size` parameters; `None` when the function has none.
    pub(crate) fn runtime_size_params(&self, def_id: DefId) -> Option<&[(usize, Symbol, bool)]> {
        self.runtime_size_params.get(&def_id).map(Vec::as_slice)
    }

    /// Record one caller size witness (`let size N ← …`) by source name for
    /// the rest of the body's emission.
    pub(crate) fn insert_size_witness_local(&self, name: Symbol, local: &str) {
        self.size_witness_locals
            .borrow_mut()
            .insert(name, local.to_owned());
    }

    /// The Go spelling of the caller size witness whose source name spells
    /// `name`, when one is in scope.
    pub(crate) fn size_witness_local_named(&self, name: &str) -> Option<String> {
        self.size_witness_locals
            .borrow()
            .iter()
            .find(|(symbol, _)| self.resolve_symbol(**symbol) == name)
            .map(|(_, local)| local.clone())
    }

    /// Swap in the resolved generic row of the call whose arguments are
    /// being emitted and return the previous one, so a nested call inside an
    /// argument restores the outer row afterwards.
    pub(crate) fn replace_call_size_row(
        &self,
        row: Option<radix_types::ResolvedGenericCall>,
    ) -> Option<radix_types::ResolvedGenericCall> {
        self.call_size_row.replace(row)
    }

    /// The size argument the active call's row binds `name` to, when the row
    /// is active and binds that callee size parameter.
    pub(crate) fn call_size_binding(&self, name: Symbol) -> Option<radix_types::IndexId> {
        self.call_size_row.borrow().as_ref().and_then(|row| {
            row.bindings
                .iter()
                .find(|binding| binding.name == name)
                .and_then(|binding| match binding.witness {
                    radix_types::GenericWitness::Size(index) => Some(index),
                    _ => None,
                })
        })
    }

    /// Swap in an empty witness map for a fresh body and return the previous
    /// one, so an enclosing body's witnesses never leak into a nested one.
    pub(crate) fn replace_size_witness_locals(
        &self,
        witnesses: FxHashMap<Symbol, String>,
    ) -> FxHashMap<Symbol, String> {
        self.size_witness_locals.replace(witnesses)
    }

    /// Parameter facts of the genus method `method` on `genus`.
    pub(crate) fn genus_method_params(
        &self,
        genus: DefId,
        method: Symbol,
    ) -> Option<&[FunctionParamInfo<'a>]> {
        let def_id = self.genus_methods.get(&(genus, method))?;
        self.function_params(*def_id)
    }

    /// Whether `genus` declares a `creo` post-construction hook.
    pub(crate) fn struct_has_creo_hook(&self, genus: DefId) -> bool {
        self.creo_hooks.contains(&genus)
    }

    /// Whether the genus method `method` on `genus` is failable (returns
    /// `(T, error)`).
    pub(crate) fn is_failable_genus_method(&self, genus: DefId, method: Symbol) -> bool {
        self.genus_methods
            .get(&(genus, method))
            .is_some_and(|def_id| self.failable_defs.contains(def_id))
    }

    /// The definition of the genus method `method` on `genus`, when declared.
    pub(crate) fn genus_method_def_id(&self, genus: DefId, method: Symbol) -> Option<DefId> {
        self.genus_methods.get(&(genus, method)).copied()
    }

    pub(crate) fn is_failable_def(&self, def_id: DefId) -> bool {
        self.failable_defs.contains(&def_id)
            || self
                .imported_selective_function_sig(def_id)
                .is_some_and(|sig| sig.err.is_some())
    }

    /// The declared result type of a function of this unit.
    pub(crate) fn function_ret_ty(&self, def_id: DefId) -> Option<TypeId> {
        self.function_ret_types.get(&def_id).copied()
    }

    pub(crate) fn function_err_ty(&self, def_id: DefId) -> Option<TypeId> {
        self.function_err_types.get(&def_id).copied().or_else(|| {
            self.imported_selective_function_sig(def_id)
                .and_then(|sig| sig.err)
        })
    }

    pub(crate) fn generator_yield_ty(&self, def_id: DefId) -> Option<TypeId> {
        self.generator_yield_types.get(&def_id).copied()
    }

    pub(crate) fn is_error_binding(&self, def_id: DefId) -> bool {
        self.error_binding_defs.contains(&def_id)
    }

    /// The declared payload type to recover from a Go `error` binding.
    pub(crate) fn error_nominal_binding_ty(&self, def_id: DefId) -> Option<TypeId> {
        self.error_nominal_binding_defs.get(&def_id).copied()
    }

    pub(crate) fn is_error_text_binding(&self, def_id: DefId) -> bool {
        self.error_text_binding_defs.contains(&def_id)
    }

    pub(crate) fn binding_stores_option(&self, def_id: DefId) -> bool {
        self.option_param_defs.contains(&def_id)
    }

    pub(crate) fn binding_type(&self, def_id: DefId) -> Option<TypeId> {
        self.local_binding_types
            .borrow()
            .get(&def_id)
            .copied()
            .or_else(|| self.binding_types.get(&def_id).copied())
    }

    pub(crate) fn replace_local_binding_types(
        &self,
        bindings: FxHashMap<DefId, TypeId>,
    ) -> FxHashMap<DefId, TypeId> {
        self.local_binding_types.replace(bindings)
    }

    pub(crate) fn current_return_ty(&self) -> Option<TypeId> {
        self.current_return_ty.get().ty
    }

    pub(crate) fn current_error_return(&self) -> ErrorReturn {
        self.current_return_ty.get().error
    }

    pub(crate) fn replace_current_return_ty(&self, frame: impl Into<ReturnFrame>) -> ReturnFrame {
        self.current_return_ty.replace(frame.into())
    }

    pub(crate) fn install_exact_reduction_return(&self, ty: Option<TypeId>) -> ReturnFrame {
        self.current_return_ty.replace(ReturnFrame {
            ty,
            error: ErrorReturn::ExactReduction,
        })
    }

    pub(crate) fn install_wide_reduction_return(&self, ty: Option<TypeId>) -> ReturnFrame {
        self.current_return_ty.replace(ReturnFrame {
            ty,
            error: ErrorReturn::WideReduction,
        })
    }

    pub(crate) fn install_lane_fault_return(&self, lane: &'static str) -> ReturnFrame {
        let current = self.current_return_ty.get();
        self.current_return_ty.replace(ReturnFrame {
            ty: current.ty,
            error: ErrorReturn::LaneFault { lane },
        })
    }

    pub(crate) fn in_failable_context(&self) -> bool {
        self.current_failable.get()
    }

    pub(crate) fn replace_current_failable(&self, failable: bool) -> bool {
        self.current_failable.replace(failable)
    }

    /// Nesting depth of handled `func() error` closures currently being
    /// emitted; zero in the generator callback itself.
    pub(crate) fn handled_closure_depth(&self) -> u32 {
        self.handled_closure_depth.get()
    }

    pub(crate) fn replace_handled_closure_depth(&self, depth: u32) -> u32 {
        self.handled_closure_depth.replace(depth)
    }

    pub(crate) fn replace_in_main_frame(&self, in_main: bool) -> bool {
        self.in_main_frame.replace(in_main)
    }

    pub(crate) fn replace_bounded_acc_updates(
        &self,
        updates: FxHashMap<HirId, expr::exact_acc::BoundedAccPlan>,
    ) -> FxHashMap<HirId, expr::exact_acc::BoundedAccPlan> {
        self.bounded_acc_updates.replace(updates)
    }

    pub(crate) fn bounded_acc_plan(
        &self,
        rhs: &HirExpression,
        acc_def: DefId,
    ) -> Option<expr::exact_acc::BoundedAccPlan> {
        let mod_id = expr::exact_acc::unwrap_mod_id(self, rhs);
        self.bounded_acc_updates
            .borrow()
            .get(&mod_id)
            .copied()
            .filter(|plan| plan.acc_def == acc_def)
    }

    /// Whether `local` is the entry's raw `args` binding, which the runtime
    /// supplies: `runtime_provided` with no initializer, named by the entry,
    /// and typed as the list of program arguments.
    pub(crate) fn is_entry_args_local(&self, local: &HirLocal) -> bool {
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

    /// Enters a closure frame. A closure is its own failure frame: it
    /// neither inherits the enclosing function's `(T, error)` return shape
    /// (its `return` is a plain value of the closure) nor its `⇥` channel. A
    /// `fac`/`cape` body inside the closure opens its own failable frame again.
    pub(crate) fn enter_closure_frame(&self) -> ClosureFrame {
        // A nested function's `return` belongs to that function. Drop the
        // consumer slots for the body and put them back when it ends.
        ClosureFrame {
            failable: self.current_failable.replace(false),
            err_ty: self.current_err_ty.replace(None),
            yield_consumer_error: self.yield_consumer_error.replace(None),
            yield_consumer_exit: self.yield_consumer_exit.replace(None),
        }
    }

    /// Restores the failure state saved by [`Self::enter_closure_frame`].
    pub(crate) fn leave_closure_frame(&self, frame: &ClosureFrame) {
        self.current_failable.set(frame.failable);
        self.current_err_ty.set(frame.err_ty);
        self.yield_consumer_error
            .replace(frame.yield_consumer_error.clone());
        self.yield_consumer_exit
            .replace(frame.yield_consumer_exit.clone());
    }

    /// An unhandled failable call in a non-failable context panics on
    /// the error, exactly as a failed bare conversion does. Failable functions
    /// and `fac`/`cape` handlers keep their error channel instead.
    pub(crate) fn unhandled_call_panics(&self) -> bool {
        !self.current_failable.get()
    }

    pub(crate) fn current_err_ty(&self) -> Option<TypeId> {
        self.current_err_ty.get()
    }

    pub(crate) fn replace_current_err_ty(&self, ty: Option<TypeId>) -> Option<TypeId> {
        self.current_err_ty.replace(ty)
    }

    /// The Go spelling of a runtime helper, recording its namespace so the
    /// file imports `faber/rt`. Every runtime helper call is spelled here, from
    /// the canonical table, never typed into an emitter.
    pub(crate) fn rt_helper(
        &self,
        item: &radix_codegen_shared::runtime_api::RuntimeItem,
    ) -> Result<String, CodegenError> {
        self.runtime_refs
            .spell(radix_codegen_shared::unsupported::Target::HirGo, item)
            .map_err(|error| CodegenError {
                message: format!(
                    "Go cannot spell runtime helper `{}.{}`: {error:?}",
                    item.ns.as_str(),
                    item.name
                ),
                args: Vec::new(),
            })
    }

    /// The Go spelling of a store-family runtime helper at `site`, recording
    /// its namespace like [`Self::rt_helper`].
    pub(crate) fn rt_store_helper(
        &self,
        item: &radix_codegen_shared::runtime_api::RuntimeItem,
        site: &radix_hir::HirStoreSite,
    ) -> Result<String, CodegenError> {
        let spelled = radix_codegen_shared::runtime_api::spell_store(
            radix_codegen_shared::unsupported::Target::HirGo,
            item,
            site,
        )
        .map_err(|error| CodegenError {
            message: format!(
                "Go cannot spell store helper `{}.{}`: {error:?}",
                item.ns.as_str(),
                item.name
            ),
            args: Vec::new(),
        })?;
        self.runtime_refs.note(item.ns);
        Ok(spelled)
    }

    /// Record that the emitted body spells the `trap` runtime family
    /// (`rt.TrapFail`, ...), so the file imports `faber/rt`. The trap
    /// producers are compiler surface spelled from [`crate::trap_form`], not
    /// runtime-API rows (those rows are Rust-target today).
    pub(crate) fn note_trap_family(&self) {
        self.runtime_refs
            .note(radix_codegen_shared::runtime_api::Namespace::Trap);
    }

    pub(crate) fn perge_routes(&self) -> &radix_codegen_shared::breakable::PergeRoutes {
        &self.perge_routes
    }

    /// Record that `expr` is a failable call whose result pair the surrounding
    /// statement unpacks itself.
    pub(crate) fn mark_raw_failable_call(&self, expr: &HirExpression) {
        self.raw_failable_calls.borrow_mut().insert(expr.id);
    }

    pub(crate) fn is_raw_failable_call(&self, expr: &HirExpression) -> bool {
        self.raw_failable_calls.borrow().contains(&expr.id)
    }

    pub(crate) fn record_hoisted_failable_call(&self, expr: &HirExpression, temp: String) {
        self.record_hoisted_snapshot(expr, temp, crate::failable_hoist::SnapshotKind::Plain);
    }

    pub(crate) fn record_hoisted_snapshot(
        &self,
        expr: &HirExpression,
        temp: String,
        kind: crate::failable_hoist::SnapshotKind,
    ) {
        self.hoisted_failable_calls
            .borrow_mut()
            .insert(expr.id, (temp, kind));
    }

    pub(crate) fn hoisted_failable_call(&self, expr: &HirExpression) -> Option<String> {
        self.hoisted_failable_calls
            .borrow()
            .get(&expr.id)
            .and_then(|(temp, kind)| {
                (*kind == crate::failable_hoist::SnapshotKind::Plain).then(|| temp.clone())
            })
    }

    pub(crate) fn hoisted_snapshot(
        &self,
        expr: &HirExpression,
    ) -> Option<(String, crate::failable_hoist::SnapshotKind)> {
        self.hoisted_failable_calls.borrow().get(&expr.id).cloned()
    }

    /// Arm the bare parse conversion over `source` to emit its failure as a
    /// returned `error`.
    pub(crate) fn arm_loud_exit(&self, source: &HirExpression) {
        self.loud_exit_armed.set(Some(source.id));
        self.loud_exit_taken.set(false);
    }

    /// Disarm and report whether the armed exit was consumed.
    pub(crate) fn disarm_loud_exit(&self) -> bool {
        self.loud_exit_armed.set(None);
        self.loud_exit_taken.replace(false)
    }

    /// Consume the armed exit when it is armed for `source`.
    pub(crate) fn take_loud_exit(&self, source: &HirExpression) -> bool {
        if self.loud_exit_armed.get() == Some(source.id) {
            self.loud_exit_armed.set(None);
            self.loud_exit_taken.set(true);
            return true;
        }
        false
    }

    /// A fresh key for the temporaries of one emission site.
    pub(crate) fn next_site_key(&self) -> u32 {
        let key = self.site_key.get();
        self.site_key.set(key + 1);
        key
    }

    pub(crate) fn current_generator_yield_ty(&self) -> Option<TypeId> {
        self.current_generator_yield_ty.get()
    }

    pub(crate) fn replace_current_generator_yield_ty(&self, ty: Option<TypeId>) -> Option<TypeId> {
        self.current_generator_yield_ty.replace(ty)
    }

    /// Whether calls to `def_id` produce a lazy Go iterator
    /// (`func(func(T) bool)`). Non-failable generators use Go's range-over-func
    /// iterator; failable generators use an error-returning callback stream.
    pub(crate) fn is_lazy_generator(&self, def_id: DefId) -> bool {
        self.generator_defs.contains(&def_id) && !self.is_failable_def(def_id)
    }

    /// Whether `def_id` is a generator with an error channel. Go lowers these
    /// as callback streams whose drain returns that error, rather than as an
    /// eager `([]T, error)` pair.
    pub(crate) fn is_failable_generator(&self, def_id: DefId) -> bool {
        self.generator_defs.contains(&def_id) && self.is_failable_def(def_id)
    }

    /// The Go result carrier (`[]T`) of an eagerly emitted generator whose
    /// yielded element is `yield_ty`.
    ///
    /// A generator's HIR result type is the yielded element, but its Go
    /// signature wraps that element in a slice. Error returns inside the body
    /// need the slice's zero value, not the element's, so the id is looked up
    /// among the types the module already interned: a generator call site
    /// interns `cursor<T>` (A6c), a `list<T>` conversion interns the array.
    pub(crate) fn eager_generator_result_ty(&self, yield_ty: TypeId) -> Option<TypeId> {
        self.types
            .find_array(yield_ty)
            .or_else(|| self.types.find_equal(&Type::Cursor(yield_ty)))
    }

    pub(crate) fn push_deref_path(&self, def_id: radix_hir::DefId) {
        self.deref_paths.borrow_mut().push(def_id);
    }

    pub(crate) fn pop_deref_path(&self) {
        self.deref_paths.borrow_mut().pop();
    }

    pub(crate) fn is_deref_path(&self, def_id: radix_hir::DefId) -> bool {
        self.deref_paths.borrow().contains(&def_id)
    }

    pub(crate) fn take_raw_generator_call(&self) -> bool {
        self.raw_generator_call.replace(false)
    }

    pub(crate) fn set_raw_generator_call(&self) {
        self.raw_generator_call.set(true);
    }

    pub(crate) fn generator_is_lazy(&self) -> bool {
        self.lazy_yield.get()
    }

    pub(crate) fn replace_lazy_yield(&self, lazy: bool) -> bool {
        self.lazy_yield.replace(lazy)
    }

    pub(crate) fn buffered_yield(&self) -> bool {
        self.buffered_yield.get()
    }

    pub(crate) fn replace_buffered_yield(&self, buffered: bool) -> bool {
        self.buffered_yield.replace(buffered)
    }

    /// The stop flag of a lazy generator streaming through a `fac`/`cape`
    /// closure, or `None` when no closure holds a `cede`.
    pub(crate) fn lazy_yield_stop(&self) -> Option<String> {
        self.lazy_yield_stop.borrow().clone()
    }

    pub(crate) fn replace_lazy_yield_stop(&self, stop: Option<String>) -> Option<String> {
        self.lazy_yield_stop.replace(stop)
    }

    /// The error variable a failable-generator consumer callback assigns,
    /// when the body is being emitted inside `func(T) bool`.
    pub(crate) fn yield_consumer_error(&self) -> Option<String> {
        let (slot, depth) = self.yield_consumer_error.borrow().clone()?;
        (depth == self.handled_closure_depth()).then_some(slot)
    }

    pub(crate) fn replace_yield_consumer_error(
        &self,
        slot: Option<(String, u32)>,
    ) -> Option<(String, u32)> {
        self.yield_consumer_error.replace(slot)
    }

    /// The success-exit slot of the failable-generator consumer callback
    /// whose depth matches the closure currently being emitted.
    pub(crate) fn yield_consumer_exit(&self) -> Option<YieldConsumerExit> {
        let exit = self.yield_consumer_exit.borrow().clone()?;
        (exit.depth == self.handled_closure_depth()).then_some(exit)
    }

    pub(crate) fn replace_yield_consumer_exit(
        &self,
        slot: Option<YieldConsumerExit>,
    ) -> Option<YieldConsumerExit> {
        self.yield_consumer_exit.replace(slot)
    }

    /// Open the failable-generator consumer callback. Returns the previous
    /// nesting so a consumer inside a consumer restores it.
    pub(crate) fn begin_yield_consumer(&self) -> Option<u32> {
        self.yield_consumer_loops.replace(Some(0))
    }

    pub(crate) fn end_yield_consumer(&self, previous: Option<u32>) {
        self.yield_consumer_loops.set(previous);
    }

    /// Enter one ordinary Go loop inside a consumer callback. Outside a
    /// consumer this is a no-op and returns `None`.
    pub(crate) fn push_ordinary_loop(&self) -> Option<u32> {
        let previous = self.yield_consumer_loops.get();
        if let Some(depth) = previous {
            self.yield_consumer_loops.set(Some(depth + 1));
        }
        previous
    }

    pub(crate) fn pop_ordinary_loop(&self, previous: Option<u32>) {
        self.yield_consumer_loops.set(previous);
    }

    /// `true` when `break` / `continue` target the consumer callback itself.
    pub(crate) fn at_yield_consumer_boundary(&self) -> bool {
        self.yield_consumer_loops.get() == Some(0)
    }

    /// Name the Go record type that the `@ command` function `function`
    /// receives as its `argumenta` parameter.
    pub fn set_cli_command_args_type(&self, function: Symbol, go_type: String) {
        self.cli_command_args.borrow_mut().insert(function, go_type);
    }

    /// The Go identifier of the top-level function `function`.
    #[must_use]
    pub fn function_go_name(&self, function: Symbol) -> String {
        decl::go_function_name(self.resolve_symbol(function))
    }

    pub(crate) fn cli_command_args_type(&self, function: Symbol) -> Option<String> {
        self.cli_command_args.borrow().get(&function).cloned()
    }

    pub(crate) fn yield_sink(&self) -> Option<&'static str> {
        self.yield_sink.get()
    }

    pub(crate) fn replace_yield_sink(&self, sink: Option<&'static str>) -> Option<&'static str> {
        self.yield_sink.replace(sink)
    }

    #[expect(
        clippy::unused_self,
        reason = "kept as &self for uniform GoCodegen method surface"
    )]
    fn collect_use_counts(&self, hir: &HirModule) -> FxHashMap<DefId, usize> {
        let mut collector = UseCounter {
            counts: FxHashMap::default(),
        };
        collector.visit_program(hir);
        collector.counts
    }

    fn collect_variant_catalogs(&mut self, hir: &HirModule) {
        for item in &hir.items {
            let HirItemKind::Enum(enum_item) = &item.kind else {
                continue;
            };
            let commune: Vec<Symbol> = enum_item
                .commune_fields
                .iter()
                .map(|field| field.name)
                .collect();
            if !commune.is_empty() {
                self.commune_fields.insert(item.def_id, commune.clone());
            }
            let mut variants = Vec::with_capacity(enum_item.variants.len());
            for variant in &enum_item.variants {
                variants.push(variant.def_id);
                self.variant_fields.insert(
                    variant.def_id,
                    commune
                        .iter()
                        .copied()
                        .chain(variant.fields.iter().map(|field| field.name))
                        .collect(),
                );
            }
            self.enum_variants.insert(item.def_id, variants);
        }
        self.qualify_colliding_variant_names(hir);
    }

    /// Go declares every member as a package-level struct, so two enums that
    /// share a member name (`E.a` and `N.a`) would declare `type a` twice.
    /// Each colliding member is spelled `Enum_member`; a member whose name no
    /// other enum uses keeps its bare spelling.
    fn qualify_colliding_variant_names(&mut self, hir: &HirModule) {
        let mut owners: FxHashMap<String, usize> = FxHashMap::default();
        for item in &hir.items {
            if let HirItemKind::Enum(enum_item) = &item.kind {
                for variant in &enum_item.variants {
                    let spelled = decl::go_function_name(self.resolve_symbol(variant.name));
                    *owners.entry(spelled).or_default() += 1;
                }
            }
        }
        for item in &hir.items {
            let HirItemKind::Enum(enum_item) = &item.kind else {
                continue;
            };
            let enum_name = decl::go_function_name(self.resolve_symbol(enum_item.name));
            for variant in &enum_item.variants {
                let spelled = decl::go_function_name(self.resolve_symbol(variant.name));
                if owners.get(&spelled).copied().unwrap_or(0) > 1 {
                    self.binding_names
                        .insert(variant.def_id, format!("{enum_name}_{spelled}"));
                } else if spelled != self.resolve_symbol(variant.name) {
                    // A member named like a Go keyword is declared under its
                    // escaped spelling; every use names the same struct.
                    self.binding_names.insert(variant.def_id, spelled);
                }
            }
        }
    }

    /// The Go struct name of an enum member: its spelling, qualified by the
    /// enum when another enum declares a member of the same name.
    pub(crate) fn variant_type_name(&self, def_id: DefId, name: Symbol) -> String {
        self.binding_names
            .get(&def_id)
            .cloned()
            .unwrap_or_else(|| decl::go_function_name(self.resolve_symbol(name)))
    }

    fn collect_struct_fields(
        &self,
        hir: &'a HirModule,
    ) -> (
        StructFieldTypes,
        StructFieldOrder,
        StructJsonWireKeys,
        StructSponteFields,
        StructFieldDefaults<'a>,
    ) {
        let mut fields = FxHashMap::default();
        let mut field_order = FxHashMap::default();
        let mut json_wire_keys = FxHashMap::default();
        let mut sponte_fields = FxHashMap::default();
        let mut default_fields = FxHashMap::default();
        for item in &hir.items {
            if let HirItemKind::Struct(strukt) = &item.kind {
                let mut field_map = FxHashMap::default();
                let mut order = Vec::with_capacity(strukt.fields.len());
                let mut sponte_map = FxHashMap::default();
                let mut default_map = FxHashMap::default();
                // WHY: a static field belongs to the type, not the instance;
                // it has no struct slot, literal entry, or conversion path.
                for field in strukt.fields.iter().filter(|field| !field.is_static()) {
                    order.push(field.name);
                    field_map.insert(field.name, field.ty);
                    sponte_map.insert(field.name, field.sponte);
                    if let Some(default) = &field.init {
                        default_map.insert(field.name, default);
                    }
                    // Mirror the Python/MIR rule: use only the first field of the first
                    // `@ json` annotation, and only when that field is a string literal.
                    if let Some(annotation) = field
                        .annotations
                        .iter()
                        .find(|annotation| self.interner.resolve(annotation.family) == "json")
                        && let Some(value) = annotation.fields.first().map(|field| &field.value)
                    {
                        let wire_key = match value {
                            radix_hir::HirAnnotationValue::String(symbol) => {
                                Some(self.interner.resolve(*symbol).to_owned())
                            }
                            radix_hir::HirAnnotationValue::Expr(expr) => match &expr.kind {
                                radix_hir::HirExpressionKind::Literal(
                                    radix_hir::HirLiteral::String(symbol),
                                ) => Some(self.interner.resolve(*symbol).to_owned()),
                                _ => None,
                            },
                            _ => None,
                        };
                        if let Some(wire_key) = wire_key {
                            json_wire_keys.insert((item.def_id, field.name), wire_key);
                        }
                    }
                }
                fields.insert(item.def_id, field_map);
                field_order.insert(item.def_id, order);
                sponte_fields.insert(item.def_id, sponte_map);
                default_fields.insert(item.def_id, default_map);
            }
        }
        (
            fields,
            field_order,
            json_wire_keys,
            sponte_fields,
            default_fields,
        )
    }

    #[expect(
        clippy::unused_self,
        reason = "kept as &self for uniform GoCodegen method surface"
    )]
    fn collect_function_params(
        &self,
        hir: &'a HirModule,
    ) -> FxHashMap<DefId, Vec<FunctionParamInfo<'a>>> {
        let mut params = FxHashMap::default();
        for_each_hir_function(hir, |def_id, func| {
            params.insert(def_id, param_info(&func.params));
        });
        for_each_interface_method(hir, |method| {
            params.insert(method.def_id, param_info(&method.params));
        });
        params
    }

    fn collect_runtime_size_params(
        &self,
        hir: &'a HirModule,
    ) -> FxHashMap<DefId, Vec<(usize, Symbol, bool)>> {
        // Local functions only; an imported callee's facts are computed from
        // its carried provider unit and installed with
        // [`Self::set_imported_runtime_size_params`]. A kernel is excluded
        // because its declaration refuses the leading slot.
        let mut params = FxHashMap::default();
        for item in &hir.items {
            let HirItemKind::Function(func) = &item.kind else {
                continue;
            };
            if func.is_kernel {
                continue;
            }
            let sizes = crate::size_binding::unbound_size_params(self, func);
            if !sizes.is_empty() {
                params.insert(item.def_id, sizes);
            }
        }
        params
    }

    #[expect(
        clippy::unused_self,
        reason = "kept as &self for uniform GoCodegen method surface"
    )]
    fn collect_function_ret_types(&self, hir: &'a HirModule) -> FxHashMap<DefId, TypeId> {
        let mut ret_types = FxHashMap::default();
        for_each_hir_function(hir, |def_id, func| {
            if let Some(ret_ty) = func.ret_ty {
                ret_types.insert(def_id, ret_ty);
            }
        });
        ret_types
    }

    fn collect_function_err_types(hir: &'a HirModule) -> FxHashMap<DefId, TypeId> {
        let mut err_types = FxHashMap::default();
        for_each_hir_function(hir, |def_id, func| {
            if let Some(err_ty) = func.err_ty {
                err_types.insert(def_id, err_ty);
            }
        });
        err_types
    }

    #[expect(
        clippy::unused_self,
        reason = "kept as &self for uniform GoCodegen method surface"
    )]
    fn collect_generator_yield_types(&self, hir: &'a HirModule) -> FxHashMap<DefId, TypeId> {
        let mut yield_types = FxHashMap::default();
        for_each_hir_function(hir, |def_id, func| {
            if func.is_generator {
                let Some(yield_ty) = func.ret_ty else {
                    return;
                };
                yield_types.insert(def_id, yield_ty);
            }
        });
        yield_types
    }

    fn collect_error_binding_defs(
        &self,
        hir: &'a HirModule,
    ) -> (FxHashSet<DefId>, FxHashSet<DefId>, FxHashMap<DefId, TypeId>) {
        struct ErrorBindingCollector<'t> {
            types: &'t TypeTable,
            bindings: FxHashSet<DefId>,
            text_bindings: FxHashSet<DefId>,
            nominal_bindings: FxHashMap<DefId, TypeId>,
        }

        impl HirVisitor for ErrorBindingCollector<'_> {
            fn visit_cape(&mut self, cape: &HirCatch) {
                self.bindings.insert(cape.binding_def_id);
                if cape.binding_ty.is_some_and(|ty| {
                    matches!(
                        self.types.get(ty),
                        radix_types::Type::Primitive(
                            radix_types::Primitive::String | radix_types::Primitive::Ascii
                        )
                    )
                }) {
                    self.text_bindings.insert(cape.binding_def_id);
                }
                if let Some(ty) = cape.binding_ty {
                    let mut peeled = ty;
                    while let radix_types::Type::Alias(_, inner) = self.types.get(peeled) {
                        peeled = *inner;
                    }
                    if matches!(
                        self.types.get(peeled),
                        radix_types::Type::Struct(_) | radix_types::Type::Enum(_)
                    ) || crate::types::wraps_error_payload(self.types, ty)
                    {
                        self.nominal_bindings.insert(cape.binding_def_id, ty);
                    }
                }
                radix_hir::visit::walk_cape(self, cape);
            }
        }

        let mut collector = ErrorBindingCollector {
            types: self.types,
            bindings: FxHashSet::default(),
            text_bindings: FxHashSet::default(),
            nominal_bindings: FxHashMap::default(),
        };
        collector.visit_program(hir);
        (
            collector.bindings,
            collector.text_bindings,
            collector.nominal_bindings,
        )
    }

    /// Free-function and genus-method `mut` parameters: every mutable borrow
    /// is emitted as a `*T` so the callee's writes reach the caller's place.
    fn collect_mut_pointer_param_defs(&self, hir: &HirModule) -> FxHashSet<DefId> {
        // Closure literals follow the same rule, so a closure, a named function
        // value and a declared function agree on the pointer carrier.
        struct ClosureParams<'t> {
            codegen: &'t GoCodegen<'t>,
            defs: &'t mut FxHashSet<DefId>,
        }
        impl HirVisitor for ClosureParams<'_> {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if let HirExpressionKind::Closure(params, ..) = &expr.kind {
                    self.defs.extend(
                        params
                            .iter()
                            .filter(|param| {
                                !param.optional && self.codegen.is_mut_borrow_type(param.ty)
                            })
                            .map(|param| param.def_id),
                    );
                }
                radix_hir::visit::walk_expr(self, expr);
            }
        }
        let mut defs = FxHashSet::default();
        for_each_hir_function(hir, |_, func| {
            defs.extend(
                func.params
                    .iter()
                    .filter(|param| !param.optional && self.is_mut_borrow_type(param.ty))
                    .map(|param| param.def_id),
            );
        });
        for_each_interface_method(hir, |method| {
            defs.extend(
                method
                    .params
                    .iter()
                    .filter(|param| !param.optional && self.is_mut_borrow_type(param.ty))
                    .map(|param| param.def_id),
            );
        });
        ClosureParams {
            codegen: self,
            defs: &mut defs,
        }
        .visit_program(hir);
        defs
    }

    /// Whether a function-type parameter slot is a `mut` pointer carrier
    /// (`*T`): the same rule declared and closure parameters use.
    pub(crate) fn is_mut_pointer_sig_param(&self, param: &radix_types::ParamType) -> bool {
        !param.optional && self.is_mut_borrow_type(param.ty)
    }

    fn is_mut_borrow_type(&self, ty: TypeId) -> bool {
        matches!(
            self.types.get(ty),
            radix_types::Type::Ref(radix_types::SemanticMutability::Mutable, _)
        )
    }

    /// Whether `def_id` is a free-function `mut` parameter emitted as `*T`.
    pub(crate) fn is_mut_pointer_param(&self, def_id: DefId) -> bool {
        self.mut_pointer_param_defs.contains(&def_id)
    }

    fn collect_option_param_defs(&self) -> FxHashSet<DefId> {
        self.function_params
            .values()
            .flat_map(|params| params.iter())
            .filter(|param| param.optional && param.default.is_none())
            .map(|param| param.def_id)
            .collect()
    }

    fn collect_binding_types(&self, hir: &'a HirModule) -> FxHashMap<DefId, TypeId> {
        let mut collector = BindingTypeCollector {
            types: self.types,
            bindings: FxHashMap::default(),
        };
        collector.visit_program(hir);
        collector.bindings
    }

    /// The compiler temporary `<kind><n>` for `(kind, key)` in the function
    /// being emitted; one key always yields one name.
    pub(crate) fn temp_name(&self, kind: char, key: u32) -> String {
        self.temps.borrow_mut().name(kind, key)
    }

    /// Starts a fresh temporary scope and returns the one it replaces; hand the
    /// result to [`Self::end_temp_scope`] when the function is done.
    pub(crate) fn begin_temp_scope(&self, scope: TempScope) -> TempScope {
        self.temps.replace(scope)
    }

    /// Restores the scope [`Self::begin_temp_scope`] replaced.
    pub fn end_temp_scope(&self, previous: TempScope) {
        self.temps.replace(previous);
    }

    /// A temporary scope clash-free against every name `function` uses.
    pub(crate) fn function_temp_scope(&self, function: &HirFunction) -> TempScope {
        let mut names = UserNames::new(self);
        names.visit_function(function);
        TempScope::new(names.names)
    }

    /// Starts a temporary scope clash-free against every name `block` uses
    /// (the entry body); hand the result to [`Self::end_temp_scope`].
    ///
    /// The CLI entry emission in `radix-module` calls this around the entry
    /// statements it writes itself.
    pub fn begin_block_temp_scope(&self, block: &HirBlock) -> TempScope {
        let mut names = UserNames::new(self);
        names.visit_block(block);
        self.begin_temp_scope(TempScope::new(names.names))
    }

    /// A temporary scope clash-free against every name `item` uses.
    fn item_temp_scope(&self, item: &HirItem) -> TempScope {
        let mut names = UserNames::new(self);
        names.visit_item(item);
        TempScope::new(names.names)
    }

    /// The emitted spelling of a definition id, or `None` when it is unknown;
    /// unlike [`Self::resolve_def`] it never falls back to the missing marker.
    pub(crate) fn known_def_name(&self, def_id: DefId) -> Option<String> {
        self.def_name(def_id).map(str::to_owned)
    }

    /// Emit one top-level HIR item (function, type, const, import).
    ///
    /// Residual CLI emission in `radix-module` walks items through this
    /// method after writing CLI argv support; keep it public for that path.
    ///
    /// # Errors
    ///
    /// Returns `CodegenError` when the item contains an unsupported form or
    /// type shape that the Go backend cannot emit.
    pub fn generate_item(
        &self,
        item: &HirItem,
        writer: &mut CodeWriter,
    ) -> Result<(), CodegenError> {
        // Functions and methods start their own scope in `decl`; every other
        // item (field initialisers, constants) gets one here.
        let previous = self.begin_temp_scope(self.item_temp_scope(item));
        let result = self.generate_item_kind(item, writer);
        self.end_temp_scope(previous);
        result
    }

    fn generate_item_kind(
        &self,
        item: &HirItem,
        writer: &mut CodeWriter,
    ) -> Result<(), CodegenError> {
        // Compiler-injected frame types are emitted by the frame shim
        // (`frame_shim.rs`), the single source of truth for their Go spelling.
        // The frontend injects `sermo`/`meus`/`tuus` (already skipped inside
        // `generate_struct`) plus the `scrinium` struct and `status` enum;
        // skipping them here keeps the emitted file free of duplicate
        // `scrinium[T]` / `status` definitions that collide with the shim.
        let builtin_frame_name = match &item.kind {
            HirItemKind::Struct(strukt) => Some(strukt.name),
            HirItemKind::Enum(enum_item) => Some(enum_item.name),
            _ => None,
        };
        if builtin_frame_name.is_some_and(|name| is_builtin_frame_name(self.resolve_symbol(name))) {
            return Ok(());
        }
        if item
            .annotations
            .iter()
            .any(|annotation| self.resolve_symbol(annotation.family) == SHARED_BUILTIN_DECLARATION)
        {
            return Ok(());
        }
        match &item.kind {
            HirItemKind::Function(func) => {
                if func.field_walk_template {
                    return Ok(());
                }
                decl::generate_function(self, item.def_id, func, writer)?;
            }
            HirItemKind::Struct(strukt) => {
                decl::generate_struct_for_def(self, item.def_id, strukt, writer)?;
            }
            HirItemKind::Enum(enum_item) => decl::generate_enum(self, enum_item, writer)?,
            HirItemKind::Interface(interface) => {
                decl::generate_interface(self, interface, writer)?;
            }
            HirItemKind::TypeAlias(alias) => decl::generate_type_alias(self, alias, writer)?,
            HirItemKind::Constant(constant) => decl::generate_const(self, constant, writer)?,
            HirItemKind::Import(import) => decl::generate_import(self, import, writer)?,
            HirItemKind::Space(_) => {} // Reachable space values are rejected by the capability gate.
            HirItemKind::Schema(_) => {
                // Schema decls are type-level relational metadata with no Go
                // runtime representation; never emitted.
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Binding names
// ---------------------------------------------------------------------------

/// The compiler-injected frame types of `hir` with their runtime spelling.
///
/// The frontend injects the `scrinium` struct and the `status` enum with its
/// variants when a program uses frame operations (`generate_item_kind` skips
/// them by name for the same reason). The Go runtime declares them
/// (`rt.SermoScrinium`, `rt.SermoStatus`, `rt.SermoDone`, ...), so every
/// reference spells the table row instead of the bare name.
fn collect_frame_defs(
    hir: &HirModule,
    interner: &Interner,
) -> FxHashMap<DefId, (radix_codegen_shared::runtime_api::Namespace, String)> {
    use radix_codegen_shared::runtime_api::{
        RuntimeItem, SERMO_BULK, SERMO_BYTE, SERMO_CANCEL, SERMO_DONE, SERMO_ERROR, SERMO_ITEM,
        SERMO_REQUEST, SERMO_SCRINIUM, SERMO_STATUS, spell,
    };
    let mut defs = FxHashMap::default();
    let mut insert = |def_id: DefId, row: &RuntimeItem| {
        if let Ok(spelled) = spell(radix_codegen_shared::unsupported::Target::HirGo, row) {
            defs.insert(def_id, (row.ns, spelled));
        }
    };
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Struct(strukt) if interner.resolve(strukt.name) == "scrinium" => {
                insert(item.def_id, &SERMO_SCRINIUM);
            }
            HirItemKind::Enum(enum_item) if interner.resolve(enum_item.name) == "status" => {
                insert(item.def_id, &SERMO_STATUS);
                for variant in &enum_item.variants {
                    let row = match interner.resolve(variant.name) {
                        "request" => &SERMO_REQUEST,
                        "item" => &SERMO_ITEM,
                        "byte" => &SERMO_BYTE,
                        "bulk" => &SERMO_BULK,
                        "done" => &SERMO_DONE,
                        "error" => &SERMO_ERROR,
                        "cancel" => &SERMO_CANCEL,
                        _ => continue,
                    };
                    insert(variant.def_id, row);
                }
            }
            _ => {}
        }
    }
    defs
}

fn reduction_binders_sharing_coordinate_spelling(
    hir: &HirModule,
    names: &FxHashMap<DefId, String>,
) -> Vec<DefId> {
    struct CollisionCollector<'a> {
        names: &'a FxHashMap<DefId, String>,
        bindings: Vec<DefId>,
    }

    impl HirVisitor for CollisionCollector<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Reduction {
                coordinates,
                binding: Some((binding, _)),
                ..
            } = &expr.kind
                && let Some(binding_name) = self.names.get(binding)
                && coordinates
                    .iter()
                    .any(|(coordinate, _)| self.names.get(coordinate) == Some(binding_name))
            {
                self.bindings.push(*binding);
            }
            walk_expr(self, expr);
        }
    }

    let mut collector = CollisionCollector {
        names,
        bindings: Vec::new(),
    };
    collector.visit_program(hir);
    let mut seen = FxHashSet::default();
    collector.bindings.retain(|binding| seen.insert(*binding));
    collector.bindings
}

fn collect_go_binding_names(hir: &HirModule, interner: &Interner) -> FxHashMap<DefId, String> {
    struct BindingNameCollector<'a> {
        interner: &'a Interner,
        names: FxHashMap<DefId, String>,
    }

    impl HirVisitor for BindingNameCollector<'_> {
        fn visit_type_param(&mut self, param: &HirTypeParam) {
            let source = self.interner.resolve(param.name);
            self.names
                .insert(param.def_id, go_binding_name(&go_identifier_safe(source)));
        }

        fn visit_item(&mut self, item: &HirItem) {
            // Top-level item names must resolve to the same spelling their
            // declaration emits. Declarations go through `decl::go_function_name`
            // (reserved-word suffixing plus non-identifier normalization), so
            // references must use the same sanitizer or a struct `type` would
            // declare as `type_` but be referenced as raw `type`.
            let name = match &item.kind {
                HirItemKind::Function(func) => Some(func.name),
                HirItemKind::Struct(strukt) => Some(strukt.name),
                HirItemKind::Enum(enum_item) => Some(enum_item.name),
                HirItemKind::Interface(interface) => Some(interface.name),
                HirItemKind::TypeAlias(alias) => Some(alias.name),
                HirItemKind::Schema(schema) => Some(schema.name),
                HirItemKind::Space(_) => None,
                HirItemKind::Constant(constant) => Some(constant.name),
                HirItemKind::Import(import) => {
                    // A namespace binding is a package-level Go variable: a
                    // name equal to a Go package alias or reserved word is
                    // suffixed like any other declaration.
                    if !import.selective {
                        for it in &import.items {
                            let source = self.interner.resolve(it.alias.unwrap_or(it.name));
                            let module = self.interner.resolve(import.path);
                            let binding = if module == "norma:json" {
                                "faberJson".to_owned()
                            } else {
                                go_import_binding_name(source)
                            };
                            self.names.insert(it.def_id, binding);
                        }
                    }
                    None
                }
            };
            if let Some(name) = name {
                self.names.insert(
                    item.def_id,
                    crate::decl::go_function_name(self.interner.resolve(name)),
                );
            }
            radix_hir::visit::walk_item(self, item);
        }
    }

    let mut collector = BindingNameCollector {
        interner,
        names: FxHashMap::default(),
    };
    collector.visit_program(hir);
    collector.names
}

/// Prefixed spellings (`p_`/`l_`) for every parameter and local the shared
/// [`NameCatalog`] classified, including pattern, catch and coordinate
/// bindings that have no `HirParam`/`HirLocal` node of their own.
fn collect_prefixed_go_binding_names(names: &NameCatalog<'_>) -> Vec<(DefId, String)> {
    names
        .registered_defs()
        .filter_map(|def_id| {
            let kind = names.binding_kind(def_id)?;
            let source = names.resolve_def(def_id).ok()?;
            Some((
                def_id,
                prefixed_binding_name(kind, &go_identifier_safe(source)),
            ))
        })
        .collect()
}

/// Spell a source binding name with only characters Go accepts in an
/// identifier.
///
/// WHY: Go identifiers allow Unicode letters (categories L) and digits but not
/// combining marks or ASCII punctuation, so a Devanagari vowel sign or the
/// Faber name-hole sentinel `?` is not a Go identifier character. A letter
/// keeps its spelling (so `l_名前` stays readable); every other character
/// becomes `_uXXXX_`. The `p_`/`l_` prefix that follows means the first
/// character needs no special case.
fn go_identifier_safe(source: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(source.len());
    for ch in source.chars() {
        let go_letter = unicode_ident::is_xid_start(ch) && !ch.is_numeric();
        if ch == '_' || ch.is_ascii_alphanumeric() || go_letter {
            out.push(ch);
        } else {
            write!(out, "_u{:04x}_", u32::from(ch)).ok();
        }
    }
    out
}

/// Every Go import path this backend can emit, with the package name that
/// path binds in the generated file. `go_binding_name` reserves each name and
/// `trim_unused_imports` trims by it, so the two read one table and cannot
/// drift. The faber/rt module binds as package `rt`.
pub(crate) const GO_IMPORT_PACKAGES: &[(&str, &str)] = &[
    ("bufio", "bufio"),
    ("encoding/binary", "binary"),
    ("errors", "errors"),
    ("encoding/json", "json"),
    ("fmt", "fmt"),
    (radix_codegen_shared::runtime_api::GO_RUNTIME_IMPORT, "rt"),
    ("io", "io"),
    ("math", "math"),
    ("math/big", "big"),
    ("math/bits", "bits"),
    ("os", "os"),
    ("reflect", "reflect"),
    ("runtime", "runtime"),
    ("slices", "slices"),
    ("sort", "sort"),
    ("strconv", "strconv"),
    ("strings", "strings"),
    ("sync", "sync"),
    ("sync/atomic", "atomic"),
    ("time", "time"),
    ("unicode/utf16", "utf16"),
    ("unicode/utf8", "utf8"),
];

/// Go spelling of a namespace import binding: the package-level variable the
/// package assembler declares for it and every reference to it agree on this
/// name.
#[must_use]
pub fn go_import_binding_name(source: &str) -> String {
    go_binding_name(source)
}

pub(crate) fn go_binding_name(source: &str) -> String {
    // Covers item, type-parameter and field-adjacent names only: parameters and
    // locals always carry `p_`/`l_` from the binding catalog instead.
    const RESERVED: &[&str] = &[
        // Go keywords.
        "break",
        "case",
        "chan",
        "const",
        "continue",
        "default",
        "defer",
        "else",
        "fallthrough",
        "for",
        "func",
        "go",
        "goto",
        "if",
        "import",
        "interface",
        "map",
        "package",
        "range",
        "return",
        "select",
        "struct",
        "switch",
        "type",
        "var",
        // Predeclared names used by generated Go source and runtime helpers.
        "any",
        "append",
        "bool",
        "byte",
        "cap",
        "clear",
        "close",
        "comparable",
        "complex",
        "complex64",
        "complex128",
        "copy",
        "delete",
        "error",
        "false",
        "float32",
        "float64",
        "imag",
        "int",
        "int8",
        "int16",
        "int32",
        "int64",
        "iota",
        "init",
        "len",
        "main",
        "make",
        "max",
        "min",
        "new",
        "nil",
        "panic",
        "print",
        "println",
        "real",
        "recover",
        "rune",
        "string",
        "true",
        "uint",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "uintptr",
        "faberPayloadError",
        // Package aliases emitted by this backend that are not import paths.
        "regexp",
    ];

    // Every imported package name and the runtime package `rt` come from the
    // one import table that `trim_unused_imports` also reads.
    if RESERVED.contains(&source) || GO_IMPORT_PACKAGES.iter().any(|(_, pkg)| *pkg == source) {
        format!("{source}_")
    } else {
        source.to_owned()
    }
}

/// The `let mut` binders of every loop in `hir`.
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

struct BindingTypeCollector<'a> {
    types: &'a TypeTable,
    bindings: FxHashMap<DefId, TypeId>,
}

impl HirVisitor for BindingTypeCollector<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::For {
            mode: radix_hir::HirForMode::From,
            binding,
            iter,
            ..
        } = &expr.kind
            && let Some(ty) = iter.ty
            && let Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. } =
                crate::expr::normalize_receiver_type(self.types.get(ty), self.types)
        {
            self.bindings.insert(*binding, *element);
        }
        walk_expr(self, expr);
    }

    fn visit_param(&mut self, param: &radix_hir::HirParam) {
        self.bindings.insert(param.def_id, param.ty);
    }

    fn visit_local(&mut self, local: &radix_hir::HirLocal) {
        if let Some(ty) = local
            .ty
            .or_else(|| local.init.as_ref().and_then(|init| init.ty))
        {
            self.bindings.insert(local.def_id, ty);
        }
        radix_hir::visit::walk_local(self, local);
    }
}

pub(crate) fn collect_function_binding_types(
    func: &HirFunction,
    types: &TypeTable,
) -> FxHashMap<DefId, TypeId> {
    let mut collector = BindingTypeCollector {
        types,
        bindings: FxHashMap::default(),
    };
    collector.visit_function(func);
    collector.bindings
}

#[cfg(test)]
mod copy_emit_test;
#[cfg(test)]
mod copy_tensor_test;
#[cfg(test)]
mod decl_emit_test;
#[cfg(test)]
mod entry_args_emit_test;
#[cfg(test)]
mod go_import_trim_test;
#[cfg(test)]
mod imported_def_emit_test;
#[cfg(test)]
mod imported_struct_default_emit_test;
#[cfg(test)]
mod list_width_decode_emit_test;
#[cfg(test)]
mod name_test;
#[cfg(test)]
mod not_yet_issue_test;
#[cfg(test)]
mod optional_await_emit_test;

/// Visit every method declared by an interface, in module declaration order.
fn for_each_interface_method<'a, F>(hir: &'a HirModule, mut visit: F)
where
    F: FnMut(&'a radix_hir::HirInterfaceMethod),
{
    for item in &hir.items {
        if let HirItemKind::Interface(interface) = &item.kind {
            interface.methods.iter().for_each(&mut visit);
        }
    }
}

fn collect_static_field_vars(hir: &HirModule, interner: &Interner) -> StaticFieldVars {
    let mut vars = FxHashMap::default();
    for item in &hir.items {
        if let HirItemKind::Struct(strukt) = &item.kind {
            let struct_name = interner.resolve(strukt.name);
            for field in strukt.fields.iter().filter(|field| field.is_static()) {
                vars.insert(
                    (item.def_id, field.name),
                    decl::static_field_var_name(struct_name, interner.resolve(field.name)),
                );
            }
        }
    }
    vars
}

/// The registered `@ conversion` rows declared by `hir`: one-parameter functions
/// carrying the `conversion` annotation, keyed by their (source, destination) pair.
fn collect_conversion_rows(
    hir: &HirModule,
    interner: &Interner,
) -> Vec<error_conversion::ConversionRow> {
    hir.items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Function(func) = &item.kind else {
                return None;
            };
            if func.params.len() != 1
                || !item
                    .annotations
                    .iter()
                    .any(|annotation| interner.resolve(annotation.family) == "conversio")
            {
                return None;
            }
            Some(error_conversion::ConversionRow {
                def_id: item.def_id,
                source: func.params[0].ty,
                destination: func.ret_ty?,
            })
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

fn collect_genus_methods(hir: &HirModule) -> FxHashMap<(DefId, Symbol), DefId> {
    let mut methods = FxHashMap::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    methods.insert((item.def_id, method.func.name), method.def_id);
                }
            }
            HirItemKind::Interface(interface) => {
                for method in &interface.methods {
                    methods.insert((item.def_id, method.name), method.def_id);
                }
            }
            _ => {}
        }
    }
    methods
}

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

fn param_info(params: &[radix_hir::HirParam]) -> Vec<FunctionParamInfo<'_>> {
    params
        .iter()
        .map(|param| FunctionParamInfo {
            def_id: param.def_id,
            name: param.name,
            ty: param.ty,
            optional: param.optional,
            default: param.default.as_ref(),
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Emission
// ---------------------------------------------------------------------------

impl Codegen for GoCodegen<'_> {
    type Output = GoOutput;

    /// Emits a complete Go compilation unit from checked HIR.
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
    ) -> Result<GoOutput, CodegenError> {
        self.emit_module(hir)
    }
}

impl GoCodegen<'_> {
    /// Emit local `@ ad` adapters and serving twins, plus the entry's package
    /// route table and the `init` that installs it in the runtime.
    ///
    /// # Errors
    ///
    /// Returns `CodegenError` when a route handler cannot be adapted in Go.
    pub fn generate_frame_runtime(
        &self,
        hir: &HirModule,
        writer: &mut CodeWriter,
    ) -> Result<(), CodegenError> {
        if !frame_shim::serves_routes(self, hir) {
            return Ok(());
        }
        frame_shim::generate_go_static_routes(self, hir, writer)?;
        writer.newline();
        Ok(())
    }

    fn emit_module(&self, hir: &HirModule) -> Result<GoOutput, CodegenError> {
        if self.comparable_dirty.replace(false) {
            *self.comparable_type_params.borrow_mut() =
                radix_hir::comparable_keys::collect_comparable_type_params(
                    hir,
                    self.types,
                    &self.imported_comparable,
                );
        }
        radix_codegen_shared::reject_hir_errors(hir)?;
        radix_codegen_shared::reject_space_loop(hir, self.types, radix_target::Target::HirGo)?;
        radix_codegen_shared::reject_complex_type(
            self.types,
            radix_codegen_shared::unsupported::Target::HirGo,
        )?;
        radix_codegen_shared::reject_param_float_type(
            self.types,
            radix_codegen_shared::unsupported::Target::HirGo,
        )?;
        radix_codegen_shared::reject_param_decimal_type(
            self.types,
            radix_codegen_shared::unsupported::Target::HirGo,
        )?;
        radix_codegen_shared::reject_tensor_lift(
            hir,
            self.types,
            self.interner,
            radix_codegen_shared::unsupported::Target::HirGo,
        )?;
        alias_hazard::plan_shared_list_carriers(self, hir)
            .map(|plan| self.set_shared_list_plan(plan))?;

        let mut body = CodeWriter::new();

        for item in &hir.items {
            self.generate_item(item, &mut body)?;
            body.newline();
        }

        self.generate_frame_runtime(hir, &mut body)?;

        if let Some(entry) = &hir.entry {
            // Go has no async/await. Async entry blocks, `fiet`/`fient` calls and await forms
            // (`figendum`, `ReturnAwait`, `Await`) emit synchronously. A `fient` producer uses the
            // same lazy range-over-func iterator as `fiunt`, so its awaits run as the consumer
            // resumes it.
            body.writeln("func main() {");
            let mut block_result = Ok(());
            let was_main = self.replace_in_main_frame(true);
            let previous_bounded_acc =
                self.replace_bounded_acc_updates(expr::exact_acc::analyze_block(self, entry));
            let previous_temps = self.begin_block_temp_scope(entry);
            body.indented(|writer| {
                // The trap-exit boundary, resolved once the whole body is
                // emitted (a program that never reaches `faber/rt` drops
                // the line instead of importing it for the defer alone).
                writer.writeln(crate::trap_form::HANDLE_SLOT);
                block_result = stmt::generate_block_stmts(self, entry, writer);
            });
            self.end_temp_scope(previous_temps);
            self.replace_bounded_acc_updates(previous_bounded_acc);
            self.replace_in_main_frame(was_main);
            block_result?;
            body.writeln("}");
        }
        let body = body.finish();
        // Helpers and package imports both come from structured GoNeeds, and
        // the body is already emitted: the `faber/rt` import is the set of
        // runtime namespaces the body spelled. After emit-time literal folds,
        // a declared std package may have lost every reference (e.g. fmt
        // dropped by panic("lit")); trim std imports whose package is not
        // referenced in the final body so the emitted file stays gofmt/go
        // build clean.
        let needs = collect_go_needs(self, hir);
        let body = prepend_runtime_helpers_from_needs(&body, &needs);
        let body = crate::trap_form::resolve_handle_slot(&body);
        let mut imports = needs.imports().clone();
        trim_unused_imports(&mut imports, &body);
        let mut writer = CodeWriter::new();
        writer.writeln("// Code generated by faber. DO NOT EDIT.");
        writer.newline();
        if self
            .generator_defs
            .iter()
            .any(|def_id| self.is_lazy_generator(*def_id))
            || !self.imported_generators.is_empty()
        {
            // Range-over-func needs language go1.23; the per-file constraint
            // raises the file's language version above the module's `go` line.
            writer.writeln("//go:build go1.23");
            writer.newline();
        }
        writer.writeln("package main");
        emit_go_import_block(&imports, &self.target_import_lines(), &mut writer);
        writer.newline();
        writer.write(&body);

        let code = writer.finish();
        if let Some(err) = self.take_deferred_error() {
            return Err(err);
        }
        Ok(GoOutput { code })
    }
}

/// Drop declared imports whose package is never referenced in the emitted
/// body. This is a hygiene pass over the *final* body (including prepended
/// helpers); it does not decide policy — `GoNeeds` still owns which packages
/// may appear.
fn trim_unused_imports(imports: &mut BTreeSet<&'static str>, body: &str) {
    imports.retain(|path| {
        let Some((_, pkg)) = GO_IMPORT_PACKAGES.iter().find(|(import, _)| import == path) else {
            return true;
        };
        body_references_package(body, pkg)
    });
}

/// Whether the emitted Go `body` contains a real qualified use of `pkg`
/// (`pkg.…`) outside string/rune literals and comments.
///
/// WHY: a plain `contains("pkg.")` matches `pos.x` (an identifier ending in
/// the package name) and `"pkg.x"` (a string literal), so an import whose
/// only real use was removed by an emit-time fold would survive and `go build`
/// would reject the file with "imported and not used". A package selector is
/// the name at an identifier boundary followed by a dot, in code.
pub(crate) fn body_references_package(body: &str, pkg: &str) -> bool {
    let bytes = body.as_bytes();
    let needle = pkg.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'"' | b'\'' => index = skip_go_quoted_literal(body, index, bytes[index]),
            b'`' => index = skip_go_raw_literal(body, index),
            b'/' if bytes.get(index + 1) == Some(&b'/') => {
                index = skip_go_line_comment(body, index);
            }
            b'/' if bytes.get(index + 1) == Some(&b'*') => {
                index = skip_go_block_comment(body, index);
            }
            _ => {
                let at_boundary = index == 0 || !is_go_ident_byte(bytes[index - 1]);
                if at_boundary
                    && bytes[index..].starts_with(needle)
                    && bytes.get(index + needle.len()) == Some(&b'.')
                {
                    return true;
                }
                index += 1;
            }
        }
    }
    false
}

/// Go identifier byte: letters, digits, `_`; a non-ASCII byte is part of a
/// Unicode identifier, so it never starts a package selector either.
fn is_go_ident_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_' || byte >= 0x80
}

/// Skip an interpreted `"…"` or rune `'…'` literal, honoring backslash
/// escapes; returns the index just past the closing quote (or EOF).
fn skip_go_quoted_literal(body: &str, quote_at: usize, quote: u8) -> usize {
    let bytes = body.as_bytes();
    let mut index = quote_at + 1;
    while index < bytes.len() {
        match bytes[index] {
            b'\\' => index += 2,
            byte if byte == quote => return index + 1,
            _ => index += 1,
        }
    }
    bytes.len()
}

/// Skip a raw backtick literal (no escapes); returns the index just past the
/// closing backtick (or EOF).
fn skip_go_raw_literal(body: &str, backtick_at: usize) -> usize {
    body[backtick_at + 1..]
        .find('`')
        .map_or(body.len(), |offset| backtick_at + offset + 2)
}

/// Skip a `// …` comment; returns the index just past the newline (or EOF).
fn skip_go_line_comment(body: &str, slash_at: usize) -> usize {
    body[slash_at..]
        .find('\n')
        .map_or(body.len(), |offset| slash_at + offset + 1)
}

/// Skip a `/* … */` comment; returns the index just past the close (or EOF).
fn skip_go_block_comment(body: &str, slash_at: usize) -> usize {
    body[slash_at + 2..]
        .find("*/")
        .map_or(body.len(), |offset| slash_at + offset + 4)
}

/// Emit a Go `import` block from structured package needs, followed by the
/// aliased target-native lines (`alias "path"`). An aliased line is never a
/// bare package path, so `trim_unused_imports` (which trims by path) cannot
/// drop it; unused aliases are already spelled `_ "path"` at the source.
pub fn emit_go_import_block(
    imports: &BTreeSet<&'static str>,
    aliased: &[String],
    writer: &mut CodeWriter,
) {
    if imports.is_empty() && aliased.is_empty() {
        return;
    }
    writer.newline();
    if imports.len() + aliased.len() == 1 {
        writer.write("import ");
        if let Some(import) = imports.iter().next() {
            writer.writeln(&format!("{import:?}"));
        } else if let Some(line) = aliased.first() {
            writer.writeln(line);
        }
        return;
    }
    writer.writeln("import (");
    writer.indented(|writer| {
        for import in imports {
            writer.writeln(&format!("{import:?}"));
        }
        for line in aliased {
            writer.writeln(line);
        }
    });
    writer.writeln(")");
}

#[must_use]
pub fn prepend_runtime_helpers_from_needs(body: &str, needs: &GoNeeds) -> String {
    if needs.show_helpers.is_empty()
        && !needs.list_ref_helper
        && !needs.door_helpers
        && !needs.payload_error_helper
    {
        return body.to_owned();
    }
    let mut helpers = CodeWriter::new();
    if needs.payload_error_helper {
        helpers.writeln("type faberPayloadError[T any] struct { value T }");
        helpers
            .writeln("func (e faberPayloadError[T]) Error() string { return fmt.Sprint(e.value) }");
        helpers.newline();
    }
    if needs.list_ref_helper {
        // The shared list carrier's fresh-header allocator: a bind whose
        // source is not another carrier's name stores a new header for the
        // value, so names still sharing the old list keep it.
        helpers.writeln("func faberListRef[T any](v []T) *[]T {");
        helpers.indented(|writer| {
            writer.writeln("return &v");
        });
        helpers.writeln("}");
        helpers.newline();
    }
    if needs.door_helpers {
        // The target-native scalar doors: a rooted dynamic value enters a
        // scalar slot through one of these `any` helpers. reflect decides
        // convertibility (a failed door panics: the target's own diagnostic);
        // the integer door truncates, as Go's conversion does.
        helpers.writeln("func faberDoorConvert(value any, target reflect.Type) reflect.Value {");
        helpers.indented(|writer| {
            writer.writeln("rv := reflect.ValueOf(value)");
            writer.writeln("if !rv.IsValid() || !rv.CanConvert(target) {");
            writer.indented(|writer| {
                writer.writeln(
                    "panic(\"target-native import value does not convert to \" + target.String())",
                );
            });
            writer.writeln("}");
            writer.writeln("return rv.Convert(target)");
        });
        helpers.writeln("}");
        helpers.newline();
        helpers.writeln("func faberDoorFloat64(value any) float64 {");
        helpers.indented(|writer| {
            writer.writeln("return faberDoorConvert(value, reflect.TypeOf(float64(0))).Float()");
        });
        helpers.writeln("}");
        helpers.newline();
        helpers.writeln("func faberDoorInt(value any) int64 {");
        helpers.indented(|writer| {
            writer.writeln("return faberDoorConvert(value, reflect.TypeOf(int64(0))).Int()");
        });
        helpers.writeln("}");
        helpers.newline();
        helpers.writeln("func faberDoorBool(value any) bool {");
        helpers.indented(|writer| {
            writer.writeln("return faberDoorConvert(value, reflect.TypeOf(false)).Bool()");
        });
        helpers.writeln("}");
        helpers.newline();
        helpers.writeln("func faberDoorString(value any) string {");
        helpers.indented(|writer| {
            writer.writeln("if s, ok := value.(string); ok { return s }");
            writer.writeln("return fmt.Sprint(value)");
        });
        helpers.writeln("}");
        helpers.newline();
        // The target-native list door: a rooted or `ignotum` value entering
        // `list<T>` is a reflect walk over its elements, each landing through
        // the matching scalar door. A value that is not a list panics: the
        // target's own diagnostic, as the scalar doors do.
        helpers.writeln("func faberDoorList[T any](value any, elem func(any) T) []T {");
        helpers.indented(|writer| {
            writer.writeln("rv := reflect.ValueOf(value)");
            writer.writeln(
                "if !rv.IsValid() || (rv.Kind() != reflect.Slice && rv.Kind() != reflect.Array) {",
            );
            writer.indented(|writer| {
                writer.writeln("panic(\"target-native import value is not a list\")");
            });
            writer.writeln("}");
            writer.writeln("out := make([]T, rv.Len())");
            writer.writeln("for i := 0; i < rv.Len(); i++ {");
            writer.indented(|writer| {
                writer.writeln("out[i] = elem(rv.Index(i).Interface())");
            });
            writer.writeln("}");
            writer.writeln("return out");
        });
        helpers.writeln("}");
        helpers.newline();
    }
    helpers.write(&needs.show_helpers);
    helpers.write(body);
    helpers.finish()
}

// ---------------------------------------------------------------------------
// Temporary clash set
// ---------------------------------------------------------------------------

/// Every name a function, block or item uses: declared bindings (locals,
/// parameters, patterns, `cape` bindings) and referenced paths (parameters and
/// module-level names). A [`TempScope`] built from it never hands out one of
/// them as a compiler temporary.
struct UserNames<'c, 'a> {
    codegen: &'c GoCodegen<'a>,
    names: Vec<String>,
}

impl<'c, 'a> UserNames<'c, 'a> {
    fn new(codegen: &'c GoCodegen<'a>) -> Self {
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
            .known_def_name(def_id)
            .unwrap_or_else(|| self.codegen.names.resolve_symbol(name).to_owned());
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

// ---------------------------------------------------------------------------
// Use counting
// ---------------------------------------------------------------------------

struct UseCounter {
    counts: FxHashMap<DefId, usize>,
}

impl HirVisitor for UseCounter {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                *self.counts.entry(*def_id).or_insert(0) += 1;
            }
            // Go does not count a plain store as a use of the variable
            // (`declared and not used`): only the stored value is read.
            HirExpressionKind::Assign(target, value)
                if matches!(target.kind, HirExpressionKind::Path(_)) =>
            {
                self.visit_expr(value);
                return;
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[path = "lib_test.rs"]
mod tests;

#[cfg(test)]
#[path = "bounded_list_test.rs"]
mod bounded_list_tests;

#[cfg(test)]
#[path = "at_read_emit_test.rs"]
mod at_read_emit_test;

#[cfg(test)]
#[cfg(test)]
#[path = "target_import_test.rs"]
mod target_import_test;

#[cfg(test)]
#[path = "target_import_transfer_test.rs"]
mod target_import_transfer_test;

#[cfg(test)]
#[path = "console_sink_test.rs"]
mod console_sink_test;

/// Generic genus definitions to their type-parameter names.
fn collect_struct_type_params(hir: &HirModule) -> FxHashMap<DefId, Vec<Symbol>> {
    hir.items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Struct(strukt) if !strukt.type_params.is_empty() => Some((
                item.def_id,
                radix_hir::HirTypeParam::typus_params(&strukt.type_params)
                    .map(|param| param.name)
                    .collect(),
            )),
            _ => None,
        })
        .collect()
}

/// Whether `receiver.method(…)` is `compare` through an ordering bound on a
/// type parameter (D1.4).
pub(crate) fn is_ordering_bound_call(
    codegen: &GoCodegen<'_>,
    receiver: &radix_hir::HirExpression,
    method: radix_lexer::Symbol,
) -> bool {
    codegen.types.ordering_contract.is_some()
        && codegen.resolve_symbol(method) == radix_types::ordering::ORDERING_METHOD
        && receiver.ty.is_some_and(|ty| {
            matches!(
                codegen.types.get(codegen.types.peel_access_marker(ty).1),
                radix_types::Type::Param(_)
            )
        })
}

/// Whether `op` orders two tuples (D1.4 lexicographic order).
pub(crate) fn is_tuple_order(
    types: &radix_types::TypeTable,
    op: radix_hir::HirBinOp,
    lhs: &radix_hir::HirExpression,
) -> bool {
    use radix_hir::HirBinOp;
    matches!(
        op,
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
    ) && lhs.ty.is_some_and(|ty| {
        matches!(
            types.get(types.peel_access_marker(ty).1),
            radix_types::Type::Tuple(_)
        )
    })
}

/// A double-quoted Go string literal for a display token.
pub(crate) fn go_string_literal(text: &str) -> String {
    format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\""))
}

#[cfg(test)]
#[path = "console_alias_test.rs"]
mod console_alias_test;

#[cfg(test)]
#[path = "error_conversion_test.rs"]
mod error_conversion_test;

#[cfg(test)]
#[path = "selective_import_test.rs"]
mod selective_import_test;

pub mod in_process;
/// Static in-process emitter plugin handle for registration in Faber binaries.
pub static PLUGIN: in_process::Emitter = in_process::Emitter;

#[cfg(test)]
mod return_thread_test;
