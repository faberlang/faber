//! Rust backend orchestration for `radix` code generation.
//!
//! This module is the target boundary between analyzed Faber HIR and generated
//! Rust source. It owns Rust backend construction, target dispatch entrypoints,
//! generated-file framing, import collection, `incipit` entry emission, CLI
//! attachment, and backend-wide state that declaration/expression/statement
//! emitters need while walking HIR.
//!
//! The backend does not redo semantic checking. It assumes earlier compiler
//! phases have produced HIR, types, resolved definition ids, and diagnostics;
//! this module validates that no recorded HIR errors cross public module
//! generation boundaries and then translates the already-analyzed program into
//! a [`RustOutput`] string.
//!
//! INVARIANTS
//! ===//! - `NameCatalog` and failable-function state are precomputed before emission
//!   so every sub-emitter sees one stable name and error-propagation policy.
//! - Rust fallibility is represented as `Result<T, E_rust>` for generated
//!   functions that can throw, call throwing code, or declare `⇥ E`. Undeclared
//!   throw-only functions still use `String` as the error carrier.
//! - `incipit` emits `fn main()` and is an output boundary: it executes entry
//!   statements but does not itself become a failable function.
//! - Imports are collected after body emission from explicit HIR imports,
//!   typed HIR requirements, and resolved-use facts, then written before the body.
//! - `module_mode` emits embeddable module code; normal mode emits a generated
//!   file prelude with crate-level allowances.
//!
//! TRADE-OFFS
//! ===//! Declared `⇥ E` channels lower to `E_rust`; undeclared throw paths keep
//! `String` so legacy `iace` lowering stays simple. Ownership and reference mapping are
//! also Rust backend policy: Faber reference modes lower to Rust borrow/ownership
//! forms in `types`, `decl`, and `expr` rather than being encoded as a
//! target-neutral runtime abstraction.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Long emitters stay single-scan by design.
// Uniform codegen method surface (state via &self fields).
// Guarded known-range casts.
#![allow(
    clippy::too_many_lines,
    clippy::unused_self,
    clippy::cast_possible_truncation
)]
pub use crate::carried_defaults::{CarriedStructFieldDefault, ImportedFieldDefault};
pub use crate::import_params::{
    ImportedEnumVariantExport, ImportedEnumVariantInfo, ImportedNamespaceFunctionEffects,
    ImportedNamespaceInfo, ImportedNominalDeclaration, ImportedStructFieldInfo, ImportedTypeExport,
    NamespaceImportLookup, SiblingModuleExports, build_file_import_namespaces,
    build_local_import_function_params, build_local_import_namespaces,
    collect_sibling_nominal_def_map, collect_sibling_struct_methods, local_import_module_key,
    register_transitive_sibling_type_paths, remap_function_param_info, remap_type_id,
    remap_type_id_with_nominal_defs,
};
pub use crate::param_borrow::ParamBorrowPlan;
pub use handroll::FxHashMap;
pub type ImportedFunctionParams<'a> = FxHashMap<DefId, Vec<FunctionParamInfo<'a>>>;
pub type ImportedNamespaceModules = FxHashMap<DefId, Vec<String>>;
pub type ImportedNamespaceFunctionParams<'a> =
    FxHashMap<(DefId, String), Vec<FunctionParamInfo<'a>>>;
pub type ImportedNamespaceExports = FxHashMap<DefId, FxHashSet<String>>;
pub type ImportedNamespaceTypePaths = FxHashMap<DefId, String>;
use crate::GpuBuiltin;
use crate::expr::{RowSlices, TensorLoopAccessBindings, TensorLoopAccessRole};
use crate::prelude::{
    block_contains_await, collect_hir_imports, generate_prelude, selective_use_path,
};
use crate::runtime_spelling::runtime_helper;
use crate::{RustFailableFacts, RustOutput};
use handroll::FxHashSet;
use radix_codegen_shared::hygiene::TempScope;
use radix_codegen_shared::names::{NameCatalog, prefixed_binding_name};
use radix_codegen_shared::runtime_api::{GEN_BLOCK_ON, GEN_BLOCK_ON_TOKIO};
use radix_codegen_shared::{CodeWriter, Codegen, CodegenError};
use radix_hir::visit::HirVisitor;
use radix_hir::{
    DefId, HirAnnotation, HirBlock, HirEnum, HirExpression, HirExpressionKind, HirFunction,
    HirItem, HirItemKind, HirModule, HirParam, HirParamMode, HirReceiver, HirTestMetadata,
    HirTestModifier, HirTypeParam, LibraryIdentity, LibraryItemKind, LibraryRegistry,
    TensorEdgePolicyProviderImpl, TensorEdgePolicyRequirement, TensorEdgePolicyTable,
};
use radix_lexer::{Interner, Symbol};
use radix_syntax::GenericParamKind;
use radix_types::{Type, TypeId, TypeTable};
use std::borrow::Cow;
use std::cell::{Cell, OnceCell, Ref, RefCell};
use std::sync::Arc;

#[path = "module/analysis.rs"]
mod analysis;
use analysis::{
    annotations_contain_family, binder_use_type, binding_use_type, collect_cli_record_types,
    function_param_info, has_read_modify_write_map_store, json_annotation_nomen, param_info,
    struct_defs_with_list_windows, type_contains_unresolved_hole,
};
#[path = "module/carried.rs"]
mod carried;
#[path = "module/indexed_list_alias.rs"]
mod indexed_list_alias;
#[path = "module/thread_return.rs"]
mod thread_return;
pub(crate) use carried::CarriedStep;
pub(crate) use thread_return::ThreadReturnFrame;
#[path = "module/mutable_borrowed_locals.rs"]
mod mutable_borrowed_locals;
pub(crate) use mutable_borrowed_locals::root_place_field;
mod policy_specialization;
pub(crate) use mutable_borrowed_locals::ReboundAliasRefusal;
use mutable_borrowed_locals::collect_mutable_borrowed_locals;
pub(crate) use policy_specialization::{
    has_finite_policies, is_policy_specialized, policy_instances,
};
#[path = "module/entry.rs"]
mod entry;
pub(super) use entry::for_each_hir_function;
pub use entry::provider_failable_export_names;
use entry::{
    UserNames, collect_async_defs, collect_async_stream_defs, collect_lazy_const_defs,
    collect_local_function_defs, collect_shadowed_binding_defs, collect_size_param_defs,
    collect_sync_generator_defs, root_place_def_id, rust_snake_case_ident,
    trim_trailing_blank_lines, write_entry_body,
};
#[path = "module/shared_cells.rs"]
mod shared_cells;
pub(super) use shared_cells::SharedCellKind;
use shared_cells::collect_instance_sharing_methods;

/// User-facing test filter requested by the package or CLI layer.
///
/// Selection is captured before Rust emission so ignored tests can be rendered
/// with deterministic Rust `#[ignore = "..."]` reasons instead of leaving test
/// filtering to Cargo runtime behavior.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TestSelection {
    /// Exact test name to keep, if one was requested.
    pub name: Option<String>,

    /// Slash-joined suite path to keep, if one was requested.
    pub suite: Option<String>,

    /// Metadata tag to keep, if one was requested.
    pub tag: Option<String>,
}

/// Target spelling policy for generated Rust field identifiers.
///
/// The default preserves Faber source spelling. Package builds may opt into
/// Rust-style field names without changing source identifiers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RustFieldNamePolicy {
    #[default]
    Preserve,
    SnakeCase,
}

#[derive(Debug, Clone)]
struct TestSelectionState {
    query: TestSelection,
    has_solum_tests: bool,
}

#[derive(Clone)]
pub(super) struct VariantInfo {
    pub(super) enum_def: DefId,
    pub(super) variant_def: DefId,
    pub(super) fields: Vec<Symbol>,
    pub(super) field_types: Vec<TypeId>,
}

#[derive(Clone)]
pub(super) struct StructFieldInfo<'a> {
    pub(super) name: Symbol,
    pub(super) ty: TypeId,
    pub(super) sponte: bool,
    /// Mutable object state retained across shallow carrier clones.
    pub(super) shared: bool,
    pub(super) type_params: Vec<Symbol>,
    pub(super) init: Option<Cow<'a, HirExpression>>,
    annotations: &'a [HirAnnotation],
}

pub(super) enum OmittedStructField<'a> {
    Indexed {
        info: StructFieldInfo<'a>,
        carried_init: Option<ImportedFieldDefault>,
    },
    Extra(CarriedStructFieldDefault),
}

/// A sibling `vel` default reduced to an owned literal.
///
/// WHY: a sibling default expression's `Symbol`s and `TypeId`s belong to the
/// sibling unit. Borrowing it into importer metadata resolves those symbols
/// through the importer's interner and a call site that omits the argument
/// emits an unrelated literal (R01). Decode the literal once, with the
/// sibling interner, and carry the value; [`FunctionParamInfo::default`] stays
/// `None` for imported parameters.
#[derive(Clone, Debug, PartialEq)]
pub enum ImportedDefaultLiteral {
    Int(u64),
    /// A negated integer magnitude: the sibling source wrote `-<value>`.
    NegativeInt(u64),
    Float(f64),
    /// A negated `fractus` magnitude: the sibling source wrote `-<value>`.
    NegativeFloat(f64),
    /// A decimal-text float: the sibling source wrote `<text>` and `value` is
    /// its `f64` reading. Decimal-typed slots need the source text; other
    /// slots use `value`.
    FloatText {
        value: f64,
        text: String,
    },
    /// A negated decimal-text float: `text` is the magnitude text (no sign),
    /// the sibling source wrote `-<text>`.
    NegativeFloatText {
        value: f64,
        text: String,
    },
    Text(String),
    Character(char),
    Boolean(bool),
    None,
}

/// Rust receiver form of the method body being emitted.
///
/// `ego` lowers to the enclosing struct definition path; alias-binding it must
/// borrow the receiver place (`&mut *self` for a borrowed receiver, `&mut self`
/// for an owned one), never emit the struct type name as a value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum SelfReceiverForm {
    /// Not inside a method body, or an instance-sharing carrier receiver.
    #[default]
    None,
    /// `self`
    Owned,
    /// `&self`
    Shared,
    /// `&mut self` (including the lazy generator's named lifetime form)
    Mutable,
}

impl SelfReceiverForm {
    /// Classify the emitted receiver parameter text (`self`, `&self`,
    /// `&mut self`, a lazy generator's named-lifetime form, or the shared
    /// instance carrier).
    pub(super) fn from_receiver_param(receiver: &str) -> Self {
        if receiver == "self" || receiver == "mut self" {
            return Self::Owned;
        }
        if receiver.starts_with("&mut ") || receiver.contains(" mut self") {
            return Self::Mutable;
        }
        if receiver.starts_with('&') {
            return Self::Shared;
        }
        Self::None
    }
}

#[derive(Clone)]
pub struct FunctionParamInfo<'a> {
    pub def_id: DefId,
    pub ty: TypeId,
    pub mode: HirParamMode,
    /// `None` uses this module's local inference. Imported metadata carries
    /// an explicit decision, so producer-local IDs cannot alias local params.
    pub inferred_borrow: Option<bool>,
    pub optional: bool,
    pub default: Option<&'a HirExpression>,
    /// Owned literal decoded from a sibling `vel` default.
    pub default_literal: Option<ImportedDefaultLiteral>,
    /// A sibling `vel` default that is not a carryable literal.
    ///
    /// WHY: the callee slot is a plain `T`, not `T ∪ nihil`, so an omitted
    /// argument cannot be filled with `None` and must fail closed at the call
    /// site. `default_literal` is `None` for non-literal defaults (`[]`,
    /// `2 * 3`, a module constant), which that flag would otherwise read as
    /// a `sponte` optional slot.
    pub default_uncarried: bool,
    /// The generic declaration `ty` was written against.
    pub generics: CallableGenerics,
}

/// Declared generic parameters of one callable, in the symbols of the unit
/// that emits the call.
///
/// A parameter type that mentions `T` means nothing at a call site until `T`
/// is bound: by the receiver's type arguments (`genus`) or by explicit
/// type arguments on the call (`own`). An imported callable carries its
/// declaration here because the importer's HIR has no item to read it from.
#[derive(Clone, Default)]
pub struct CallableGenerics {
    /// Declared parameters of the genus a method belongs to, in declaration
    /// order; bound by the type arguments of the receiver's type.
    pub genus: Arc<[Symbol]>,
    /// Declared parameters of the callable itself, in declaration order;
    /// bound by the call's explicit type arguments.
    pub own: Arc<[Symbol]>,
    /// Declared size (`magnitudo`) parameters of the callable, in
    /// declaration order.
    pub sizes: Arc<[Symbol]>,
    /// Declared result type; with `sizes` it tells a call site whether the
    /// callable takes a trailing result-shape argument (see `return_shape`).
    pub ret: Option<TypeId>,
}

#[derive(Clone)]
struct RuntimeInterfaceInfo {
    rust_type: Option<String>,
}

/// Injected compiler-owned frame carrier `DefId`s recovered from HIR item names.
///
/// WHY: `NameCatalog` is built from the same HIR walk, but builtin directional
/// views must not depend on catalog timing — type rendering and method dispatch
/// compare stable `DefId`s collected once at codegen construction.
#[derive(Clone, Copy, Default)]
struct FrameBuiltinDefIds {
    stream: Option<DefId>,
    scrinium: Option<DefId>,
    status: Option<DefId>,
    meus: Option<DefId>,
    tuus: Option<DefId>,
    shadows_box: bool,
}

fn collect_frame_builtin_def_ids(hir: &HirModule, interner: &Interner) -> FrameBuiltinDefIds {
    let mut ids = FrameBuiltinDefIds::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Struct(strukt) => match interner.resolve(strukt.name) {
                "sermo" => ids.stream = Some(item.def_id),
                "scrinium" => ids.scrinium = Some(item.def_id),
                "meus" => ids.meus = Some(item.def_id),
                "tuus" => ids.tuus = Some(item.def_id),
                "Box" => ids.shadows_box = true,
                _ => {}
            },
            HirItemKind::Enum(enumeration) => match interner.resolve(enumeration.name) {
                "status" => ids.status = Some(item.def_id),
                "Box" => ids.shadows_box = true,
                _ => {}
            },
            HirItemKind::Interface(interface) if interner.resolve(interface.name) == "Box" => {
                ids.shadows_box = true;
            }
            HirItemKind::TypeAlias(alias) if interner.resolve(alias.name) == "Box" => {
                ids.shadows_box = true;
            }
            _ => {}
        }
    }
    ids
}

/// One active null-check rebinding (see [`RustCodegen::narrow_shadows`]).
struct NarrowShadow {
    def_id: DefId,
    /// A use the rebinding cannot express was emitted inside the region.
    violated: bool,
    /// A narrowed read was emitted through the rebinding.
    used: bool,
}

/// Outcome of a closed null-check rebinding region.
#[derive(Clone, Copy)]
pub(super) struct NarrowShadowOutcome {
    /// The region emitted a use that needs the original `Option` binding.
    pub(super) violated: bool,
    /// The region read the rebound value at least once.
    pub(super) used: bool,
}

struct GeneratorMethod {
    owner: DefId,
    name: String,
}

/// Rust backend state shared by all Rust sub-emitters.
///
/// Construction precomputes the name catalog, failable-function closure, test
/// selection state, and struct-field metadata before any Rust text is emitted.
/// That makes emission mostly a deterministic HIR walk instead of a set of
/// local guesses about names, `Result` wrapping, or omitted Faber fields.
type ReadRegionBinding = (
    String,
    Vec<crate::expr::RegionDim>,
    crate::expr::RegionAccess,
);
type ReadBaseScope = FxHashMap<(DefId, Vec<radix_hir::HirId>), String>;

/// A `norma:console` module constant used as a sink (`console.out ⇇ item`).
///
/// The console library's sink instances are the one console surface this
/// backend spells directly: a whole-module import carries no emitted value
/// for its `out`/`err` constants, so the write lowers to the raw write the
/// console body would have made (`consolum:dic` on stdout, `consolum:mone`
/// on stderr, neither appending a newline).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsoleSink {
    /// `console.out`: raw text to stdout.
    Out,
    /// `console.err`: raw text to stderr.
    Err,
}

pub struct RustCodegen<'a> {
    indexed_list_aliases: FxHashMap<DefId, indexed_list_alias::Projection>,
    unsupported_indexed_list_aliases: FxHashSet<DefId>,
    imported_specialized_nominals: FxHashSet<DefId>,
    /// Concrete policy bindings for the function currently being emitted.
    current_policy_bindings: RefCell<Vec<(Symbol, Symbol)>>,
    /// Canonical names for symbols and definitions visible to generated Rust.
    names: NameCatalog<'a>,

    /// Functions that lower to `Result<_, E_rust>`.
    ///
    /// This is a transitive codegen policy computed from HIR calls, throws,
    /// and declared `err_ty`; it is not a second semantic validation pass.
    failable_defs: FxHashSet<DefId>,

    /// Functions whose Rust call result is a future and therefore requires
    /// `.await` before any result handling suffix.
    async_defs: FxHashSet<DefId>,

    /// Functions and methods this module declares. A library item whose def
    /// id equals one of these is a provider-unit id that aliases the local
    /// definition, so the local facts decide it.
    local_function_defs: FxHashSet<DefId>,
    size_param_defs: FxHashSet<DefId>,
    #[cfg(test)]
    pub(crate) linear_size_param_lookup: Cell<bool>,
    #[cfg(test)]
    pub(crate) size_param_item_visits: Cell<usize>,
    /// Top-level function payloads, retaining the first item for each definition.
    hir_functions: FxHashMap<DefId, &'a HirFunction>,
    #[cfg(test)]
    pub(crate) linear_function_lookup: Cell<bool>,
    #[cfg(test)]
    pub(crate) function_item_visits: Cell<usize>,

    /// Async stream functions return an async cursor immediately; calls must not
    /// receive the finite-async `.await` suffix.
    async_stream_defs: FxHashSet<DefId>,

    /// Declared alternate-exit types for functions and methods.
    function_err_types: FxHashMap<DefId, TypeId>,

    /// Declared normal return types before expected-type coercion at call sites.
    function_return_types: FxHashMap<DefId, TypeId>,

    /// Active function `err_ty` while emitting a body.
    current_err_ty: Cell<Option<TypeId>>,

    /// Whether the body being emitted is a `@ kernel` function: the device
    /// numeric model's exact integer carriers and checked element stores
    /// apply inside kernels only (kernel clusters).
    current_kernel: Cell<bool>,

    /// Worker policy used by generated lane launches.
    host_worker_count: radix_codegen_shared::HostWorkerCount,

    /// `implet` bounds of the body being emitted (D1.1), so a call on a
    /// bounded `T` receiver reads the contract method's parameter modes.
    current_generic_bounds: std::cell::RefCell<FxHashMap<Symbol, Vec<radix_types::ContractRef>>>,

    /// Generic-key map hashers currently in scope while rendering a function.
    /// Keys are semantic key-type identities; values are hidden Rust type
    /// parameters that let a generic map accept either supported map carrier.
    current_generic_map_hashers: std::cell::RefCell<FxHashMap<TypeId, String>>,

    /// Faber test selection state used to emit deterministic ignore reasons.
    test_selection: TestSelectionState,

    /// `DefId` -> field metadata for struct construction.
    ///
    /// Enables Rust struct literals to emit complete initializers for omitted `sponte` fields
    /// and fields with genus defaults, while preserving nullable storage as `Option<T>`.
    struct_fields: FxHashMap<DefId, Vec<StructFieldInfo<'a>>>,

    /// Carried producer-side nominal declaration field types remapped into
    /// this module's `TypeTable`, keyed by importer-local nominal `DefId`.
    imported_nominals: FxHashMap<DefId, ImportedNominalDeclaration>,

    /// Carried producer-side struct field defaults and voluntary fields keyed
    /// by importer-local struct `DefId`.
    imported_struct_defaults: FxHashMap<DefId, Vec<CarriedStructFieldDefault>>,

    /// Struct definitions with compiler-owned `@ json` metadata.
    json_structs: FxHashSet<DefId>,

    /// Struct definitions that declare a `creo` post-construction hook.
    struct_creo_hooks: FxHashSet<DefId>,

    /// Current function return type while emitting a body.
    ///
    /// Statement lowering uses this to bridge nullable Faber returns to Rust
    /// `Option<T>` without re-inferring expression types in codegen.
    current_return_ty: Cell<Option<TypeId>>,

    /// Lifetime used when rendering cursor carriers in the current type position.
    cursor_lifetime: Cell<&'static str>,

    /// Current generator yield type while emitting a cursor function body.
    current_generator_yield_ty: Cell<Option<TypeId>>,

    /// Whether the current generator body is an async stream producer.
    current_async_stream_generator: Cell<bool>,

    /// Current named function's formal list for shape-entry and return guards.
    current_shape_function: RefCell<Option<(DefId, Vec<HirParam>)>>,

    /// Word-policy carriers discovered on local named functions.
    word_policy_params: FxHashMap<DefId, Vec<(usize, Symbol, radix_hir::WordPolicySlot)>>,
    /// Imported facts are keyed by namespace binding and member, not foreign DefId.
    imported_word_policy_params:
        FxHashMap<(DefId, String), Vec<(usize, Symbol, radix_hir::WordPolicySlot)>>,

    /// Rust identifier and size-parameter name of the current function's
    /// trailing result-shape argument, when it has one.
    current_return_shape: RefCell<Option<(String, Symbol)>>,

    /// Same-module sync generator functions (`fiunt`). Each free function is
    /// emitted twice: `name__faber_lazy` returning the lazy `faber::Gen`, and
    /// `name` retaining a materializing wrapper for legacy callers.
    sync_generator_defs: FxHashSet<DefId>,

    /// Sync, non-failable-candidate generator methods that may split into a
    /// lazy inherent `name__faber_lazy` item plus an eager wrapper: method
    /// definition → owning genus and Rust method name. Owned-receiver
    /// methods are excluded (no `where Self: 'lt` bound is emitted). The
    /// failable and contract-surface halves of the predicate are checked at
    /// query time, so installed facts always agree with the split.
    generator_methods: FxHashMap<DefId, GeneratorMethod>,

    /// Callee path expression a `for` loop pulls lazily: it names the
    /// `__faber_lazy` variant instead of the materializing wrapper.
    lazy_generator_callee: Cell<Option<radix_hir::HirId>>,

    /// Loop binders currently rendered as borrowed references to iterator items.
    borrowed_loop_binders: RefCell<FxHashSet<DefId>>,

    /// Proven single-use call arguments of owned iteration binders.
    pub(super) movable_loop_args: RefCell<FxHashSet<radix_hir::HirId>>,

    /// Mutable iterator item binders that can be repointed.
    pub(super) mutable_item_binders: RefCell<FxHashSet<DefId>>,
    /// Cloned, non-shared captures of enclosing value closures.
    pub(super) stable_closure_captures: RefCell<Vec<FxHashSet<DefId>>>,

    /// Current struct receiver while emitting an inherent method body.
    ///
    /// HIR lowers `ego` to the enclosing struct definition path. Rust method
    /// emission remaps that path to `self` only while this context is active.
    current_self_def: Cell<Option<DefId>>,

    /// A method whose value closure captures `ego` takes the instance as
    /// `Rc<RefCell<Self>>` instead of `&mut self`. Keyed by method def id to its
    /// owning genus.
    instance_sharing_methods: FxHashMap<DefId, (DefId, Symbol)>,

    /// Whether the receiver currently emits through its shared carrier instead
    /// of Rust `self` (an instance-sharing method body).
    current_self_carrier: Cell<bool>,

    /// Which Rust receiver form the current method body was declared with, so
    /// borrowing `ego` (an alias-bind of the receiver) reborrows the receiver
    /// instead of naming the struct type.
    current_self_receiver: Cell<SelfReceiverForm>,

    /// True when the current method's emitted return signature is the fluent
    /// `&mut Self` override rather than an owned `Self` value.
    current_self_return_borrowed: Cell<bool>,

    /// Ruling R3 routing for `perge` that passes through a `fac` body.
    perge_routes: radix_codegen_shared::breakable::PergeRoutes,

    /// Active carried-state reduction frame (`reduce … carry …`).
    carried_step: RefCell<Option<CarriedStep>>,

    /// Monotonic counter for unique carried-reduction labels.
    carried_counter: Cell<u32>,

    /// Active sequential `thread` lane return target (`redde filum` / `return thread`).
    thread_return: RefCell<Option<ThreadReturnFrame>>,

    /// Monotonic counter for unique thread-lane exit labels.
    thread_return_counter: Cell<u32>,

    /// Compiler temporaries (`t0`, `s0`, `k0`, …) of the function being
    /// emitted: numbered per function and clash-free against its user names.
    /// Replaced around each function, method, item and the entry block.
    temps: RefCell<TempScope>,

    /// `DefId` -> declared or derived binding type.
    ///
    /// Expression annotations can be widened by contextual checks. For path
    /// emission decisions such as `return Some(local)`, the original binding
    /// storage type is the target contract we need.
    binding_types: RefCell<FxHashMap<DefId, TypeId>>,

    /// Generated-name → binding type. Built with `binding_types`.
    binding_types_by_name: RefCell<FxHashMap<String, TypeId>>,

    /// Text iteration binders emit Rust `char`, not bounded-text storage.
    scalar_char_binders: OnceCell<FxHashSet<DefId>>,

    /// Bindings read more than once (or inside any loop) in this module.
    reused_path_defs: OnceCell<FxHashSet<DefId>>,

    /// Active read-region bindings during fast-body/variant emission:
    /// tensor root definition -> (variable, dims, access form).
    read_region_bindings: RefCell<FxHashMap<DefId, ReadRegionBinding>>,
    /// Queued fast variants for admitted region callees, awaiting emission.
    read_region_variants: RefCell<Vec<(DefId, usize, String)>>,
    /// Every variant name ever issued, by `(callee, position)`: a variant is
    /// emitted once however many regions (or nested variants) call it.
    read_region_variant_names: RefCell<FxHashMap<(DefId, usize), String>>,
    /// The active region plan's admitted callees, for the call rewrite.
    read_region_active_callees: RefCell<FxHashMap<DefId, usize>>,

    /// Initializers of every immutable local in the module being emitted
    /// (fusion receipts perf-2026-11-04, increment 1c): `let` is write-once,
    /// so the range prover may read a `Path` of such a local through its
    /// initializer instead of only its slot. Built once here, from the same
    /// HIR this codegen emits.
    local_inits: crate::expr::LocalInits,

    /// Captured locals whose sharing is observable (rebound, or in-place
    /// content mutation of a non-Copy carrier): they live in a shared cell so
    /// every closure and the enclosing scope alias one storage location
    /// (operator ruling 2026-09-24, unmarked closures share the enclosing
    /// scope).
    shared_captures: RefCell<FxHashMap<DefId, SharedCellKind>>,
    /// Closure-private cells for mut loop binders rebound inside a value
    /// closure. Each frame is one `Rc::new(move || …)` being emitted: the
    /// cell is initialized from the binder's value at creation and is never
    /// shared with the enclosing loop local (`CaptureFacts::rebound_in_closure`).
    closure_private_cells: RefCell<Vec<FxHashMap<DefId, SharedCellKind>>>,
    /// Every closure-captured local, including immutable scalar copies.
    pub(super) captured_values: FxHashSet<DefId>,

    /// Null-check rebindings (`if let Some(x) = &x`) whose region is being
    /// emitted. A narrowed read of a listed binding is the rebound reference
    /// (`x.clone()`) instead of `x.clone().unwrap()`.
    narrow_shadows: RefCell<Vec<NarrowShadow>>,

    /// Guard rebindings (`let Some(x) = &x else { … };`) of the function body
    /// being emitted: each narrowed occurrence of the guarded binding after
    /// the guard, mapped to the binding. Their Rust scope is the rest of the
    /// guard's block, so the occurrences (not a region stack) delimit them.
    guard_shadow_uses: RefCell<FxHashMap<radix_hir::HirId, DefId>>,

    /// Bindings whose guard rebinding met a use it cannot express; the
    /// function body is re-emitted without rebinding them.
    guard_shadow_violations: RefCell<FxHashSet<DefId>>,

    /// Bindings excluded from guard rebinding for the function being emitted.
    guard_shadow_banned: RefCell<FxHashSet<DefId>>,

    /// Nesting depth of function bodies being emitted (closure bodies nest).
    body_depth: Cell<u32>,

    /// One-shot marker: the next emitted expression is a call's callee. A
    /// function-value path in callee position is invoked in place, not
    /// cloned as a value.
    callee_position: Cell<bool>,

    /// `DefId` -> HIR parameter mode for function parameters (`de` / `in` / …).
    ///
    /// Used so path emission can auto-deref Rust borrow ABI (`&T` / `&mut T`)
    /// while keeping Faber path syntax unchanged, and field loads can clone
    /// non-Copy payloads from shared borrows.
    binding_param_modes: RefCell<FxHashMap<DefId, HirParamMode>>,

    /// Unmarked parameters proven read-only that render by reference.
    /// Empty for standalone library modules. Sync generators are excluded by
    /// `param_borrow`'s `function_is_plain`, so a generator parameter is never
    /// in this set and its emitted borrow is always a declared access marker.
    inferred_borrowed_params: RefCell<FxHashSet<(DefId, TypeId)>>,

    package_borrow_plan: Option<ParamBorrowPlan>,

    /// List parameters proven to use a borrowed slice ABI.
    inferred_borrowed_slices: RefCell<FxHashSet<(DefId, TypeId)>>,

    /// `DefId` -> tuus payload type for locals initialized from `tuus.cursor()`.
    live_tuus_cursor_locals: RefCell<FxHashMap<DefId, TypeId>>,

    /// Generated-name → live tuus cursor payload. Built with `live_tuus_cursor_locals`.
    live_tuus_cursor_by_name: RefCell<FxHashMap<String, TypeId>>,

    /// `DefId` -> function parameter metadata for direct-call argument recovery.
    function_params: FxHashMap<DefId, Vec<FunctionParamInfo<'a>>>,

    /// Locals that must be mutable in Rust because a direct call borrows them with `in`.
    mutable_borrowed_locals: FxHashSet<DefId>,

    /// Declared generic type-parameter order for generic type aliases
    /// (`type X<T> = …`), keyed by alias `DefId`. Used by the type renderer to
    /// emit generic aliases by name at use sites (`X<i64>`) instead of erasing
    /// to the unbound-parameter body (`T<i64>`).
    alias_type_params: FxHashMap<DefId, Vec<Symbol>>,

    /// Package entry imports of sibling functions keyed by local import `DefId`.
    imported_function_params: FxHashMap<DefId, Vec<FunctionParamInfo<'a>>>,

    /// Package entry namespace bindings mapped to sibling Rust module paths.
    imported_namespace_modules: ImportedNamespaceModules,

    /// The `norma:console` sink constants this unit writes through, keyed by
    /// the import binding def and the member, so their sink writes spell a
    /// raw stdout/stderr write instead of the two-segment module member path.
    console_sinks: FxHashMap<(DefId, Symbol), ConsoleSink>,

    /// Package entry namespace method/function parameters keyed by receiver and member path.
    imported_namespace_function_params: ImportedNamespaceFunctionParams<'a>,

    /// Async and alternate-exit facts for imported namespace functions.
    imported_namespace_function_effects:
        FxHashMap<(DefId, String), ImportedNamespaceFunctionEffects>,

    /// Package entry namespace public members keyed by local import `DefId`.
    imported_namespace_exports: ImportedNamespaceExports,

    /// Consumer-locale surface → canonical export, keyed by import binding.
    imported_member_canonical: FxHashMap<DefId, FxHashMap<String, String>>,

    /// Analysis-only imported type declarations keyed by their synthetic `DefId`.
    imported_namespace_type_paths: ImportedNamespaceTypePaths,

    /// Cross-unit genus methods: (local type `DefId`, method name) → method `DefId`.
    imported_struct_methods: FxHashMap<(DefId, String), DefId>,

    /// Imported contract surfaces keyed by their consumer-local interface `DefId`.
    ///
    /// A contract declared by an imported library module has no local interface
    /// item, so heritage impl synthesis reads its method surface from here.
    imported_interface_methods: FxHashMap<DefId, Vec<Symbol>>,

    /// Receiver-qualified imported methods that declare an alternate-exit channel.
    imported_failable_method_defs: FxHashSet<(DefId, String)>,
    imported_async_method_defs: FxHashSet<(DefId, String)>,
    imported_mut_self_method_defs: FxHashSet<(DefId, String)>,

    /// Return types for imported methods, keyed by importer-local receiver and name.
    imported_method_return_types: FxHashMap<(DefId, String), TypeId>,

    /// Declared `⇥` for imported methods, keyed by importer-local receiver and name.
    imported_method_err_types: FxHashMap<(DefId, String), TypeId>,

    /// Parameter metadata for imported methods, keyed by importer-local receiver and name.
    imported_method_params: FxHashMap<(DefId, String), Vec<FunctionParamInfo<'a>>>,

    /// Compiler-owned GPU builtin calls keyed by semantic builtin `DefId`.
    gpu_builtins: FxHashMap<DefId, GpuBuiltin>,

    /// Parameter definitions whose Rust storage type is `Option<T>`.
    option_param_defs: FxHashSet<DefId>,

    /// Variant `DefId` -> parent enum and payload field names.
    ///
    /// Rust requires enum variants to be qualified at expression and pattern
    /// sites. HIR stores the resolved variant identity, so codegen keeps the
    /// parent relationship here instead of asking expression emitters to infer
    /// it from names.
    variant_info: FxHashMap<DefId, VariantInfo>,

    /// Union `DefId` -> fields declared in its `@ commune` region.
    ///
    /// This is separate from variant payload metadata so member emission can
    /// distinguish an unconditional union field from a variant-only field.
    shared_fields: FxHashMap<DefId, Vec<Symbol>>,
    class_state: RefCell<crate::class_state::ClassState>,

    /// `(storage owner, field)` -> boxed carrier for fields that close a
    /// cycle in the declared type graph (D12.2). The owner is the struct
    /// `DefId` or the variant `DefId`; see [`crate::recursive_fields`].
    boxed_fields: FxHashMap<(DefId, Symbol), crate::recursive_fields::BoxedField>,

    /// Runtime-owned stdlib interfaces keyed by their HIR definition.
    ///
    /// The HTTP source pacta are contracts for the Norma runtime, not local
    /// Rust traits. Codegen records exact-shape matches here so type rendering
    /// can name concrete runtime structs without guessing from unresolved names.
    runtime_interfaces: FxHashMap<DefId, RuntimeInterfaceInfo>,

    /// Target-neutral library provenance supplied by package analysis.
    libraries: LibraryRegistry,

    /// Library item index: identity → (`exported_name` → `DefId`).
    library_item_by_identity_name: FxHashMap<LibraryIdentity, FxHashMap<String, DefId>>,

    /// Module-level consts whose initializer is not const-callable in Rust
    /// (calls a function/method): emitted as `static … LazyLock<T>` and
    /// cloned at use sites (E0015 otherwise).
    lazy_const_defs: FxHashSet<DefId>,

    /// Place-alias binds (local → source) for container aliasing on bind.
    /// Eligible same-payload, unprojected and never-rebound aliases are
    /// represented by their root binding; remaining aliases keep their carrier.
    shared_collection_handles: Cell<Option<bool>>,
    alias_bind_sources: FxHashMap<DefId, DefId>,
    /// Alias bindings whose place carrier is omitted and whose uses emit the root binding.
    root_renamed_aliases: FxHashSet<DefId>,
    /// Alias classes sharing one carrier because a member is rebound. A class
    /// with a parameter member, a member referenced inside a closure, or a
    /// mutably borrowed member accessed alongside another member in one
    /// statement is refused by name instead.
    rebound_alias_cells: FxHashSet<DefId>,
    /// Why an otherwise eligible rebound alias class has no shared carrier.
    unsupported_rebound_aliases: FxHashMap<DefId, mutable_borrowed_locals::ReboundAliasRefusal>,
    /// Alias locals whose source was a field or indexed projection. Their
    /// containing binding is not a unique identity for the projected place.
    projected_alias_binds: FxHashSet<DefId>,

    /// Optional-container binds that alias a non-optional container place
    /// (`lista<T> ∪ nihil a ← xs`, `xs` used again): the Rust carrier has no
    /// representation for an alias lifted through the option (al2, advisor
    /// ruling 2026-09-30 Q2), so the bind fails closed instead of copying.
    unsupported_optional_alias_binds: FxHashSet<DefId>,
    /// Projected and contract aliases whose source root is accessed in a later
    /// statement before the alias's final use; Rust cannot represent that overlap.
    unsupported_alias_conflicts: FxHashSet<DefId>,

    /// Library item index: module path → (`exported_name` → `DefId`). The
    /// identity index keys off import bindings; namespace calls that reach
    /// codegen without a registered binding (single-file corpus emission)
    /// still resolve their in-crate item by emitted module path.
    library_item_by_module_path: FxHashMap<Vec<String>, FxHashMap<String, DefId>>,

    /// Namespace function params by generated namespace name → member.
    ns_fn_params_by_generated_name:
        FxHashMap<String, FxHashMap<String, Vec<FunctionParamInfo<'a>>>>,

    /// Unambiguous imported-namespace function params by member path.
    unique_ns_fn_params_by_name: FxHashMap<String, Vec<FunctionParamInfo<'a>>>,

    /// Unambiguous imported-namespace type path by last-segment name.
    unique_ns_type_path_by_name: FxHashMap<String, String>,

    /// Unambiguous imported-namespace module type path by export name.
    unique_ns_module_type_path_by_name: FxHashMap<String, String>,

    /// Unambiguous imported-namespace binding by generated namespace name.
    ///
    /// Used when a local parameter shadows the import spelling: the HIR Path
    /// `DefId` is the local, but namespace facts stay keyed by the import `DefId`.
    unique_ns_def_by_generated_name: FxHashMap<String, DefId>,

    /// Unambiguous library type path by exported name.
    unique_library_type_path_by_name: FxHashMap<String, String>,

    /// Struct method lookup keyed by `(struct_def_id, method_symbol)`.
    struct_method_defs: crate::method_calls::MethodDefIndex,

    /// Heritage trait-graph facts over this module's genera (U2).
    heritage: crate::heritage::HeritageGraph<'a>,

    /// ∩ composed-trait names claimed during rendering, keyed by the canonical
    /// member set (alias items claim their own name; bare intersections claim
    /// `__I_…`).
    composed_trait_names: RefCell<FxHashMap<Vec<TypeId>, String>>,

    /// Sealed ∪ wrapper names claimed during rendering, keyed by the canonical
    /// member set (`__U_…` — BO-S-4 order is the identity).
    union_wrapper_names: RefCell<FxHashMap<Vec<TypeId>, String>>,

    hir: &'a HirModule,

    /// Optional semantic types for receiver-qualified method resolution.
    types: Option<&'a TypeTable>,

    /// Generated names for non-CLI structural record carriers.
    record_type_names: RefCell<FxHashMap<TypeId, String>>,

    /// Nesting depth inside package `pub mod` emission.
    module_export_depth: Cell<u32>,

    /// Compiler-injected `sermo` / `meus` / `tuus` definition ids for frame lowering.
    frame_builtins: FrameBuiltinDefIds,

    /// Rust target field spelling policy.
    field_name_policy: RustFieldNamePolicy,

    /// Program-wide tier-1 `@ ad` table for the entry (package emission).
    /// `None` makes the entry serve the handlers of its own module.
    static_route_table: Option<Vec<crate::ad_serve::StaticRouteEntry>>,

    /// Runtime shape relations adapted from the coherent semantic analysis.
    shape_obligations: crate::shape_boundary::RustShapeObligations,

    /// Same-analysis semantic edge-policy obligations and validated providers.
    tensor_edge_policy_plan: crate::policy_plan::TensorEdgePolicyPlan,

    /// Imported callback identities mapped to their owning imported nominal,
    /// source route, and canonical method name.
    tensor_edge_policy_callback_identities: FxHashMap<DefId, (DefId, String, String)>,

    /// Optional resolved-use index for structured import needs.
    resolved_uses: Option<&'a FxHashSet<DefId>>,

    /// Optional pre-rendering representation, ownership, derive, bound,
    /// lifetime, visibility, and fidelity decisions supplied by the parent adapter.
    representation_plan: Option<crate::representation_plan::RustRepresentationPlan>,

    /// Returned-borrow facts supplied by the owning analysis. Missing is unknown.
    returned_borrow_origins: FxHashMap<DefId, radix_types::ReturnedBorrowProvenance>,

    /// Deferred codegen errors collected when `resolve_def` falls back to a
    /// placeholder instead of panicking. Drained at generation entrypoints so
    /// badly formed source produces diagnostics, never panics.
    deferred_errors: RefCell<Vec<CodegenError>>,

    /// Scoped access override while emitting one admitted dense tensor loop.
    tensor_loop_access_bindings: RefCell<Option<TensorLoopAccessBindings>>,

    /// Active list/index pairs whose exclusive range loop proves the index is
    /// below the list's unchanged length. Scoped while emitting that loop body.
    range_list_index_bindings: RefCell<Vec<(DefId, DefId)>>,

    /// Binder intervals scoped to the range walk whose body is being emitted.
    range_binder_intervals: RefCell<Vec<(DefId, crate::expr::exact_int_range::Interval)>>,

    /// Range-loop index facts scoped to the walk whose body is being emitted:
    /// each binder with the end term that bounds its axis.
    range_index_facts: RefCell<Vec<crate::expr::RangeIndexFact>>,

    /// Pre-scanned row-major read bases, one map per emitted loop body:
    /// `(root, prefix)` to the base binding in scope.
    read_base_scopes: RefCell<Vec<ReadBaseScope>>,

    /// Definitions whose emitted spelling differs from the source spelling:
    /// lexical bindings carry their kind prefix (`yield` → `p_yield`), Rust
    /// keywords become raw identifiers (`box` → `r#box`); built on first name
    /// resolution.
    escaped_defs: OnceCell<FxHashMap<DefId, String>>,

    /// What this module's generic callables demand of their type parameters,
    /// derived on first use (see [`crate::generic_bounds`]).
    pub(crate) generic_bounds: OnceCell<crate::generic_bounds::GenericBounds>,
}

mod setup;

mod bindings;
mod context;
mod emission;

impl Codegen for RustCodegen<'_> {
    type Output = RustOutput;

    fn generate(
        &self,
        hir: &HirModule,
        types: &TypeTable,
        _interner: &Interner,
    ) -> Result<RustOutput, CodegenError> {
        self.generate_output(hir, types, false, None)
    }
}

impl RustCodegen<'_> {
    /// Generate a complete Rust source file with Rust-owned CLI support.
    ///
    /// CLI lowering is target-owned because the parser, process exits, help
    /// printing, and argument storage types are concrete Rust code rather than
    /// target-neutral HIR constructs.
    ///
    /// # Errors
    ///
    /// Returns [`CodegenError`] when a target gap, unsupported lowering
    /// combination, or internal pipeline violation is discovered during emission.
    pub fn generate_cli(
        &self,
        hir: &HirModule,
        types: &TypeTable,
        cli_program: &radix_codegen_shared::cli_ir::CliProgram,
    ) -> Result<RustOutput, CodegenError> {
        self.generate_output(hir, types, false, Some(cli_program))
    }

    fn generate_output(
        &self,
        hir: &HirModule,
        types: &TypeTable,
        module_mode: bool,
        cli_program: Option<&radix_codegen_shared::cli_ir::CliProgram>,
    ) -> Result<RustOutput, CodegenError> {
        radix_codegen_shared::reject_hir_errors(hir)?;
        radix_codegen_shared::reject_space_loop(hir, types, radix_target::Target::HirRust)?;
        radix_codegen_shared::reject_bits_type(
            types,
            radix_codegen_shared::unsupported::Target::HirRust,
        )?;
        radix_codegen_shared::reject_pages_type(
            types,
            radix_codegen_shared::unsupported::Target::HirRust,
        )?;
        radix_codegen_shared::reject_non_native_int_type(
            types,
            radix_codegen_shared::unsupported::Target::HirRust,
        )?;
        radix_codegen_shared::reject_complex_type(
            types,
            radix_codegen_shared::unsupported::Target::HirRust,
        )?;
        radix_codegen_shared::reject_param_float_type(
            types,
            radix_codegen_shared::unsupported::Target::HirRust,
        )?;
        radix_codegen_shared::reject_param_decimal_type(
            types,
            radix_codegen_shared::unsupported::Target::HirRust,
        )?;
        crate::types::reject_symbolic_int_type(hir, types)?;
        radix_codegen_shared::reject_ledger_type(
            types,
            radix_codegen_shared::unsupported::Target::HirRust,
        )?;
        radix_codegen_shared::reject_tensor_lift(
            hir,
            types,
            self.names.interner(),
            radix_codegen_shared::unsupported::Target::HirRust,
        )?;
        radix_codegen_shared::reject_unbounded_integer(
            types,
            radix_codegen_shared::unsupported::Target::HirRust,
        )?;
        let (binding_types, binding_param_modes) = self.collect_binding_facts(hir, types);
        let shared_captures = self.collect_shared_captures(hir, &binding_types, types);
        self.shared_captures.replace(shared_captures);
        self.install_rebound_alias_cells();
        self.binding_types.replace(binding_types);
        self.binding_param_modes.replace(binding_param_modes);
        // Imported field metadata does not describe this carrier. Keep the
        // existing ABI for embeddable modules and plan standalone classes only.
        // Collection handle selection reads the binding types installed above.
        let class_state = if module_mode {
            crate::class_state::ClassState::default()
        } else {
            crate::class_state::ClassState::plan(self, hir, types)
        };
        self.class_state.replace(class_state);
        let mut inferred =
            (!module_mode).then(|| crate::param_borrow::infer_borrowed_params(self, hir, types));
        if let Some(plan) = &self.package_borrow_plan {
            let mut planned = plan.for_module(hir, self.names.interner());
            // The package plan covers plain functions only. Preserve exactly
            // the pre-existing entry-kernel lending, without enabling inference
            // for kernels in mounted modules or changing their launch ABI.
            if let Some(existing) = inferred {
                for item in &hir.items {
                    if let HirItemKind::Function(func) = &item.kind
                        && func.is_kernel
                    {
                        for param in &func.params {
                            let key = (param.def_id, param.ty);
                            if existing.borrowed.contains(&key) {
                                planned.borrowed.insert(key);
                            }
                        }
                    }
                }
            }
            inferred = Some(planned);
        }
        if let Some(inferred) = inferred {
            let mut modes = self.binding_param_modes.borrow_mut();
            for (def_id, _) in &inferred.borrowed {
                modes.insert(*def_id, HirParamMode::Ref);
            }
            drop(modes);
            self.inferred_borrowed_params.replace(inferred.borrowed);
            self.inferred_borrowed_slices.replace(inferred.slices);
        }
        self.binding_types_by_name.replace(
            self.binding_types
                .borrow()
                .iter()
                .filter(|(def_id, _)| self.can_resolve_def(**def_id))
                .map(|(def_id, ty)| (self.resolve_def(*def_id).to_owned(), *ty))
                .collect(),
        );
        self.live_tuus_cursor_locals.replace(
            crate::live_tuus_cursor::collect_live_tuus_cursor_locals(
                hir,
                self.frame_builtins.tuus,
                &|symbol| self.resolve_symbol(symbol),
                types,
            ),
        );
        self.live_tuus_cursor_by_name.replace(
            self.live_tuus_cursor_locals
                .borrow()
                .iter()
                .filter(|(def_id, _)| self.can_resolve_def(**def_id))
                .map(|(def_id, ty)| (self.resolve_def(*def_id).to_owned(), *ty))
                .collect(),
        );
        self.prepare_record_type_names(hir, types);
        let mut body = CodeWriter::new();
        crate::decl::generate_record_type_declarations(self, types, &mut body);
        if !self.record_type_declarations().is_empty() {
            body.newline();
        }

        // Item emission intentionally precedes the prelude. Imports include
        // source-level HIR imports proven live by resolved-use facts and Rust
        // helper types discovered from the typed HIR.
        for item in &hir.items {
            let cli_args_type_prefix = if module_mode { "crate::" } else { "" };
            self.generate_item(
                item,
                types,
                &mut body,
                cli_program,
                cli_args_type_prefix,
                module_mode,
            )?;
            body.newline();
        }
        // Read-region fast variants queued while emitting function bodies
        // (fusion receipts perf-2026-11-04, increment 2).
        while let Some((def, position, name)) = self.pop_read_region_variant() {
            let Some(func) = self.hir_function(def) else {
                return Err(CodegenError {
                    message: "read-region variant names a non-function".to_owned(),
                    args: Vec::new(),
                });
            };
            let previous = self.begin_temp_scope(TempScope::new(std::iter::empty::<&str>()));
            let result = crate::decl::generate_read_region_variant(
                self, def, position, &name, func, types, &mut body,
            );
            self.end_temp_scope(previous);
            result?;
            body.newline();
        }
        crate::decl::generate_tensor_edge_policy_provider_impls(self, types, &mut body)?;
        crate::ad_serve::generate_route_adapters(self, hir, types, &mut body)?;

        if let Some(cli_program) = cli_program.filter(|_| !module_mode) {
            crate::cli::generate_cli_support(cli_program, &mut body);
            body.newline();
        }

        // `incipit` is emitted as Rust `main`. It is a generated-output
        // boundary, so statements run in entry context instead of inheriting
        // the failable function model used for ordinary Faber functions.
        if let Some(entry) = &hir.entry {
            let entry_needs_block_on = hir.entry_is_async || block_contains_await(entry, types);
            let static_routes = self
                .static_route_table
                .clone()
                .unwrap_or_else(|| crate::ad_serve::local_route_entries(self, hir));
            if !static_routes.is_empty() {
                crate::ad_serve::generate_static_route_table(&static_routes, &mut body);
                body.newline();
            }
            body.writeln("fn main() {");
            let mut entry_result = Ok(());
            let entry_args_name = hir
                .entry_args_name
                .map(|symbol| self.resolve_symbol(symbol).to_owned());
            body.indented(|writer| {
                // The process entry point owns the exit-on-trap contract: the
                // runtime unwinds on a trap until the program asks otherwise.
                // Whether the program depends on the runtime is known only
                // once every item is emitted, so the slot is resolved below.
                writer.writeln(crate::expr::trap_form::EXIT_ON_TRAP_SLOT);
                writer.writeln(crate::expr::trap_form::STDOUT_GUARD_SLOT);
                if !static_routes.is_empty() {
                    crate::ad_serve::write_install_static_routes(writer);
                }
                write_entry_body(
                    self,
                    entry,
                    types,
                    cli_program,
                    entry_args_name.as_deref(),
                    hir.entry_is_async,
                    entry_needs_block_on,
                    writer,
                    &mut entry_result,
                );
            });
            entry_result?;
            body.writeln("}");
        }

        // Heritage trait-graph synthesis (U2): genus traits, `impl Trait for
        // Struct` blocks, ∩ composed traits, and sealed ∪ wrappers. Runs after
        // the item walk and entry emission so lazily claimed names (∩ aliases,
        // anonymous intersections, union wrappers rendered inside bodies) are
        // all known; Rust items are order-independent so placement is free.
        crate::heritage::generate_heritage_items(self, hir, types, &mut body)?;

        crate::class_state::write_copy_support(self, hir, types, &mut body);
        let body_code = trim_trailing_blank_lines(body.finish());
        // Structured needs come from HIR/types — do not scan body_code for imports.
        // Collect target needs first so the resolved local identities it owns
        // can drive source-import selection without filename or text heuristics.
        let mut needs = crate::needs::collect_rust_needs(
            hir,
            types,
            std::collections::BTreeSet::new(),
            self.resolved_uses,
        );
        needs
            .imports
            .extend(collect_hir_imports(self, hir, self.resolved_uses));

        let mut writer = CodeWriter::new();
        if module_mode {
            for import in &needs.imports {
                writer.write("use ");
                writer.write(import);
                writer.writeln(";");
            }
            if !needs.imports.is_empty() {
                writer.newline();
            }
        } else {
            generate_prelude(&mut writer, &needs);
        }
        if needs.needs_frame_shim {
            crate::frame_shim::generate_rust_frame_shim_helpers(&mut writer);
            writer.newline();
        }
        if let Some(types) = self.types
            && crate::ordering::module_needs_faber_ord(self.hir, types)
        {
            crate::ordering::generate_faber_ord(self, needs.needs_faber_runtime, &mut writer);
            writer.newline();
        }
        writer.write(&body_code);

        let deferred = self.take_deferred_errors();
        if let Some(err) = deferred.into_iter().next() {
            return Err(err);
        }

        // The package entry (the unit that owns the program-wide route table)
        // is one part of a crate: whether that crate reaches the runtime is
        // known only once its modules are assembled, so the entry leaves the
        // exit-on-trap slot for `resolve_exit_on_trap_slot` over the whole
        // crate. Any other unit is the whole program and resolves here.
        let code = trim_trailing_blank_lines(writer.finish());
        Ok(RustOutput {
            code: if self.static_route_table.is_some() {
                code
            } else {
                resolve_exit_on_trap_slot(&code)
            },
        })
    }
}

/// Resolve the entry's exit-on-trap slot over the finished program text: the
/// call is kept when the text reaches the `faber` runtime crate and dropped
/// otherwise, because a program that never names the runtime cannot trap
/// through it and a standalone build has no `faber` to call.
#[must_use]
pub fn resolve_exit_on_trap_slot(code: &str) -> String {
    crate::expr::trap_form::resolve_exit_on_trap_slot(code)
}

/// Generate embeddable Rust module source for a checked HIR program.
///
/// Module generation skips the file-level generated prelude. Callers get a
/// [`RustOutput`] whose `code` field is the complete generated module text.
///
/// # Errors
///
/// Returns [`CodegenError`] when a target gap, unsupported lowering
/// combination, or internal pipeline violation is discovered during emission.
pub fn generate_module(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
) -> Result<RustOutput, CodegenError> {
    generate_module_with_test_selection(hir, types, interner, None)
}

/// Generate module source while applying Faber test-selection metadata.
///
/// `reject_hir_errors` guards this public backend boundary from programs that
/// earlier phases already marked erroneous; it does not rerun parsing,
/// resolution, or semantic analysis.
///
/// # Errors
///
/// Returns [`CodegenError`] when a target gap, unsupported lowering
/// combination, or internal pipeline violation is discovered during emission.
pub fn generate_module_with_test_selection(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    test_selection: Option<TestSelection>,
) -> Result<RustOutput, CodegenError> {
    generate_module_with_library_registry_and_test_selection(
        hir,
        types,
        interner,
        &LibraryRegistry::default(),
        test_selection,
    )
}

/// # Errors
///
/// Returns [`CodegenError`] when a target gap, unsupported lowering
/// combination, or internal pipeline violation is discovered during emission.
pub fn generate_module_with_library_registry_and_test_selection(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    libraries: &LibraryRegistry,
    test_selection: Option<TestSelection>,
) -> Result<RustOutput, CodegenError> {
    RustCodegen::new_with_library_registry_test_selection_and_types(
        hir,
        interner,
        libraries,
        test_selection,
        Some(types),
    )
    .generate_output(hir, types, true, None)
}

fn tensor_edge_policy_nominal_def(type_id: TypeId, types: &TypeTable) -> Option<DefId> {
    match types.get(type_id) {
        Type::Struct(def_id) => Some(*def_id),
        Type::Applied(base, _) => tensor_edge_policy_nominal_def(*base, types),
        Type::Alias(_, inner) => tensor_edge_policy_nominal_def(*inner, types),
        _ => None,
    }
}

fn tensor_edge_policy_index_dimension(
    index: radix_types::IndexId,
    types: &TypeTable,
    interner: &Interner,
) -> Option<String> {
    match types.get_index(index) {
        radix_types::IndexExpr::Literal(value) => Some(value.to_string()),
        radix_types::IndexExpr::Param(symbol) => Some(interner.resolve(*symbol).to_owned()),
        radix_types::IndexExpr::Affine { .. }
        | radix_types::IndexExpr::Scale { .. }
        | radix_types::IndexExpr::Add { .. }
        | radix_types::IndexExpr::Subtract { .. }
        | radix_types::IndexExpr::Divide { .. } => {
            Some(crate::figura::format_figura(index, types, interner))
        }
        radix_types::IndexExpr::Runtime(_)
        | radix_types::IndexExpr::LengthRange { .. }
        | radix_types::IndexExpr::Tuple(_)
        | radix_types::IndexExpr::Infer(_)
        | radix_types::IndexExpr::Unspecified => None,
    }
}

fn strip_rust_type_comments(rendered: &str) -> String {
    let mut output = String::with_capacity(rendered.len());
    let mut remaining = rendered;
    while let Some(start) = remaining.find("/*") {
        output.push_str(&remaining[..start]);
        let comment = &remaining[start + 2..];
        let Some(end) = comment.find("*/") else {
            return output;
        };
        remaining = &comment[end + 2..];
    }
    output.push_str(remaining);
    output.trim().to_owned()
}

pub struct ModuleGenerationRequest<'a> {
    pub hir: &'a HirModule,
    pub types: &'a TypeTable,
    pub interner: &'a Interner,
    pub libraries: &'a LibraryRegistry,
    pub test_selection: Option<TestSelection>,
    /// Worker policy for emitted lane launches; None retains the runtime default.
    pub host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
    /// Optional semantic failable/async facts from the coherent package analysis.
    /// When absent, standalone callers retain the leaf-local fallback analysis.
    pub function_facts: Option<&'a RustFailableFacts>,
    /// Returned-borrow provenance from the same analysis; absent rows are unknown.
    pub returned_borrow_origins:
        Option<&'a FxHashMap<DefId, radix_types::ReturnedBorrowProvenance>>,
    /// Runtime tensor shape relations and witnesses from the same analysis.
    pub shape_obligations: Option<&'a crate::shape_boundary::RustShapeObligations>,
    /// Same-analysis tensor edge-policy obligations and validated providers.
    pub tensor_edge_policies: Option<&'a TensorEdgePolicyTable>,
    /// Validated provider rows selected for emission by the package adapter.
    /// The complete sidecar remains available for intrinsic call validation.
    pub tensor_edge_policy_provider_impls_to_emit: Option<&'a [TensorEdgePolicyProviderImpl]>,
    /// Imported callback identities: callback `DefId`, owning policy `DefId`,
    /// import route, and exact exported method name.
    pub tensor_edge_policy_callback_identities: &'a [(DefId, DefId, String, String)],
    pub module_mode: bool,
    /// Shared private-function ABI for an executable package, never a library.
    pub package_borrow_plan: Option<&'a ParamBorrowPlan>,
    /// Optional CLI program for package CLI commands. Subcommand support can
    /// reference functions from mounted modules, so CLI argument types stay
    /// addressable as `crate::...` in module mode.
    pub cli_program: Option<&'a radix_codegen_shared::cli_ir::CliProgram>,
    pub imported_function_params: Option<ImportedFunctionParams<'a>>,
    pub imported_namespace_info: Option<ImportedNamespaceInfo<'a>>,
    pub gpu_builtins: &'a [(DefId, GpuBuiltin)],
    pub field_name_policy: RustFieldNamePolicy,
    /// Program-wide tier-1 `@ ad` table for the entry; `None` serves the
    /// entry module's own handlers.
    pub static_route_table: Option<Vec<crate::ad_serve::StaticRouteEntry>>,
    /// Display tokens of the emitted file's own locale; `None` keeps the
    /// Latin default.
    pub display_tokens: Option<radix_codegen_shared::names::DisplayTokens>,
    /// The `norma:console` sink constants this file writes through, keyed by
    /// the import binding def and the member; their sink writes spell a raw
    /// stdout/stderr write instead of the two-segment module member path.
    pub console_sinks: FxHashMap<(DefId, Symbol), ConsoleSink>,
}

/// # Errors
///
/// Returns [`CodegenError`] when a target gap, unsupported lowering
/// combination, or internal pipeline violation is discovered during emission.
pub fn generate_with_library_registry_test_selection_and_imports(
    request: ModuleGenerationRequest<'_>,
) -> Result<RustOutput, CodegenError> {
    generate_with_package_shared_collections(request, false)
}

pub(crate) fn generate_with_package_shared_collections(
    request: ModuleGenerationRequest<'_>,
    force_shared_collections: bool,
) -> Result<RustOutput, CodegenError> {
    let ModuleGenerationRequest {
        hir,
        types,
        interner,
        libraries,
        test_selection,
        host_worker_count,
        function_facts,
        returned_borrow_origins,
        shape_obligations,
        tensor_edge_policies,
        tensor_edge_policy_provider_impls_to_emit,
        tensor_edge_policy_callback_identities,
        module_mode,
        package_borrow_plan,
        cli_program,
        imported_function_params,
        imported_namespace_info,
        gpu_builtins,
        field_name_policy,
        static_route_table,
        display_tokens,
        console_sinks,
    } = request;
    let mut codegen = RustCodegen::new_with_library_registry_test_selection_and_types(
        hir,
        interner,
        libraries,
        test_selection,
        Some(types),
    );
    if force_shared_collections {
        codegen.shared_collection_handles.set(Some(true));
    }
    if let Some(count) = host_worker_count {
        codegen.set_host_worker_count(count);
    }
    if let Some(plan) = package_borrow_plan {
        codegen.set_package_borrow_plan(plan.clone());
    }
    if let Some(facts) = function_facts {
        codegen.set_function_facts(facts);
    }
    if let Some(origins) = returned_borrow_origins {
        codegen.set_returned_borrow_origins(origins);
    }
    if let Some(obligations) = shape_obligations {
        codegen.set_shape_obligations(obligations.clone());
    }
    codegen.set_tensor_edge_policy_table(tensor_edge_policies);
    codegen
        .set_tensor_edge_policy_provider_impls_to_emit(tensor_edge_policy_provider_impls_to_emit);
    codegen.set_tensor_edge_policy_callback_identities(
        tensor_edge_policy_callback_identities.iter().cloned(),
    );
    if let Some(params) = imported_function_params {
        codegen.set_imported_function_params(params);
    }
    if let Some(info) = imported_namespace_info {
        codegen.set_imported_namespace_info(info);
    }
    codegen.set_console_sinks(console_sinks);
    // Imported call parameter rows arrive after the constructor's local-only
    // mutability prepass. Re-run that prepass now so namespace calls such as
    // `bits.bits_put_bits(mut out, …)` can mark `out` as a Rust `mut` binding.
    // The argument emitter already consults these rows; the binding analysis
    // must consume the same facts or it can emit `&mut out` for an immutable
    // local (E0596).
    let (
        mutable_borrowed_locals,
        alias_bind_sources,
        root_renamed_aliases,
        rebound_alias_cells,
        projected_alias_binds,
        unsupported_optional_alias_binds,
        unsupported_alias_conflicts,
        unsupported_rebound_aliases,
    ) = collect_mutable_borrowed_locals(&codegen, hir, interner);
    codegen.mutable_borrowed_locals = mutable_borrowed_locals;
    codegen.alias_bind_sources = alias_bind_sources;
    codegen.root_renamed_aliases = root_renamed_aliases;
    codegen.rebound_alias_cells = rebound_alias_cells;
    codegen.projected_alias_binds = projected_alias_binds;
    codegen.unsupported_optional_alias_binds = unsupported_optional_alias_binds;
    codegen.unsupported_alias_conflicts = unsupported_alias_conflicts;
    codegen.unsupported_rebound_aliases = unsupported_rebound_aliases;
    codegen.install_rebound_alias_cells();
    codegen.set_gpu_builtins(gpu_builtins);
    codegen.set_field_name_policy(field_name_policy);
    if let Some(entries) = static_route_table {
        codegen.set_static_route_table(entries);
    }
    if let Some(tokens) = display_tokens {
        codegen.set_display_tokens(tokens);
    }
    codegen.generate_output(hir, types, module_mode, cli_program)
}

#[cfg(test)]
#[path = "shared_field_emit_test.rs"]
mod shared_field_emit_tests;

#[cfg(test)]
#[path = "failable_test.rs"]
mod failable_tests;

#[cfg(test)]
#[path = "func_type_failable_test.rs"]
mod func_type_failable_tests;
