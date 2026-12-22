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
pub use crate::import_params::{
    ImportedEnumVariantExport, ImportedEnumVariantInfo, ImportedNamespaceFunctionEffects,
    ImportedNamespaceInfo, ImportedStructFieldInfo, ImportedTypeExport, NamespaceImportLookup,
    SiblingModuleExports, build_file_import_namespaces, build_local_import_function_params,
    build_local_import_namespaces, collect_sibling_nominal_def_map, collect_sibling_struct_methods,
    local_import_module_key, register_transitive_sibling_type_paths, remap_function_param_info,
    remap_type_id, remap_type_id_with_nominal_defs,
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
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirAnnotation, HirAnnotationValue, HirBlock, HirEnum, HirExpression, HirExpressionKind,
    HirFunction, HirItem, HirItemKind, HirLiteral, HirModule, HirParam, HirParamMode, HirReceiver,
    HirTestMetadata, HirTestModifier, HirTypeParam, LibraryIdentity, LibraryItemKind,
    LibraryRegistry, TensorEdgePolicyProviderImpl, TensorEdgePolicyRequirement,
    TensorEdgePolicyTable,
};
use radix_lexer::{Interner, Symbol};
use radix_syntax::GenericParamKind;
use radix_types::{Type, TypeId, TypeTable};
use std::borrow::Cow;
use std::cell::{Cell, OnceCell, Ref, RefCell};
use std::sync::Arc;

#[path = "module/carried.rs"]
mod carried;
pub(crate) use carried::CarriedStep;
#[path = "module/mutable_borrowed_locals.rs"]
mod mutable_borrowed_locals;
pub(crate) use mutable_borrowed_locals::ReboundAliasRefusal;
use mutable_borrowed_locals::collect_mutable_borrowed_locals;

fn struct_defs_with_list_windows(hir: &HirModule, types: &TypeTable) -> FxHashSet<DefId> {
    // Rust's generic window helper clones its slots. For nominal class values,
    // mutable fields need shared cells so that this shallow slot clone keeps
    // object state aliased while whole-slot replacement remains local.
    struct WindowElements<'a> {
        types: &'a TypeTable,
        structs: FxHashSet<DefId>,
    }

    impl HirVisitor for WindowElements<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Index(object, index) = &expr.kind
                && index.ty.is_some_and(|ty| {
                    matches!(
                        self.types.get(self.types.peel_access_marker(ty).1),
                        Type::Range(..)
                    )
                })
                && let Some(object_ty) = object.ty
                && let Some(element) = list_element_for_type(self.types, object_ty)
                && let Some(def_id) = struct_type_def(self.types, element)
            {
                self.structs.insert(def_id);
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }

    fn list_element_for_type(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
        match types.get(types.peel_access_marker(ty).1) {
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. } => Some(*element),
            Type::Alias(_, inner) | Type::Ref(_, inner) => list_element_for_type(types, *inner),
            Type::Applied(base, _) => list_element_for_type(types, *base),
            _ => None,
        }
    }

    fn struct_type_def(types: &TypeTable, ty: TypeId) -> Option<DefId> {
        match types.get(types.peel_access_marker(ty).1) {
            Type::Struct(def_id) => Some(*def_id),
            Type::Alias(_, inner) | Type::Ref(_, inner) => struct_type_def(types, *inner),
            Type::Applied(base, _) => struct_type_def(types, *base),
            _ => None,
        }
    }

    let mut visitor = WindowElements {
        types,
        structs: FxHashSet::default(),
    };
    visitor.visit_program(hir);
    visitor.structs
}

fn has_read_modify_write_map_store(hir: &HirModule, types: &TypeTable) -> bool {
    struct ReadsMap<'a> {
        types: &'a TypeTable,
        binding: DefId,
        found: bool,
    }
    impl radix_hir::visit::HirVisitor for ReadsMap<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Index(object, _) = &expr.kind
                && matches!(object.kind, HirExpressionKind::Path(def_id) if def_id == self.binding)
                && object.ty.is_some_and(|ty| {
                    crate::type_shape::type_id_is_map(
                        self.types.peel_access_marker(ty).1,
                        self.types,
                    )
                })
            {
                self.found = true;
            }
            if !self.found {
                radix_hir::visit::walk_expr(self, expr);
            }
        }
    }

    struct StoresMapReadModifyWrite<'a> {
        types: &'a TypeTable,
        found: bool,
    }
    impl radix_hir::visit::HirVisitor for StoresMapReadModifyWrite<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Assign(target, value) = &expr.kind
                && let HirExpressionKind::Index(object, _) = &target.kind
                && let HirExpressionKind::Path(binding) = object.kind
                && object.ty.is_some_and(|ty| {
                    crate::type_shape::type_id_is_map(
                        self.types.peel_access_marker(ty).1,
                        self.types,
                    )
                })
            {
                let mut reads = ReadsMap {
                    types: self.types,
                    binding,
                    found: false,
                };
                radix_hir::visit::walk_expr(&mut reads, value);
                self.found |= reads.found;
            }
            if !self.found {
                radix_hir::visit::walk_expr(self, expr);
            }
        }
    }

    let mut visitor = StoresMapReadModifyWrite {
        types,
        found: false,
    };
    radix_hir::visit::walk_program(&mut visitor, hir);
    visitor.found
}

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

    /// Ruling R3 routing for `perge` that passes through a `fac` body.
    perge_routes: radix_codegen_shared::breakable::PergeRoutes,

    /// Active carried-state reduction frame (`reduce … carry …`).
    carried_step: RefCell<Option<CarriedStep>>,

    /// Monotonic counter for unique carried-reduction labels.
    carried_counter: Cell<u32>,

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

impl<'a> RustCodegen<'a> {
    #[must_use]
    pub fn new(hir: &'a HirModule, interner: &'a Interner) -> Self {
        Self::new_with_test_selection(hir, interner, None)
    }

    #[must_use]
    pub fn new_with_types(
        hir: &'a HirModule,
        interner: &'a Interner,
        types: &'a TypeTable,
    ) -> Self {
        Self::new_with_library_registry_test_selection_and_types(
            hir,
            interner,
            &LibraryRegistry::default(),
            None,
            Some(types),
        )
    }

    #[must_use]
    pub fn new_with_test_selection(
        hir: &'a HirModule,
        interner: &'a Interner,
        test_selection: Option<TestSelection>,
    ) -> Self {
        Self::new_with_library_registry_test_selection_and_types(
            hir,
            interner,
            &LibraryRegistry::default(),
            test_selection,
            None,
        )
    }

    #[must_use]
    pub fn new_with_library_registry_and_test_selection(
        hir: &'a HirModule,
        interner: &'a Interner,
        libraries: &LibraryRegistry,
        test_selection: Option<TestSelection>,
    ) -> Self {
        Self::new_with_library_registry_test_selection_and_types(
            hir,
            interner,
            libraries,
            test_selection,
            None,
        )
    }

    #[must_use]
    pub fn new_with_library_registry_test_selection_and_types(
        hir: &'a HirModule,
        interner: &'a Interner,
        libraries: &LibraryRegistry,
        test_selection: Option<TestSelection>,
        types: Option<&'a TypeTable>,
    ) -> Self {
        let names = NameCatalog::new(hir, interner);
        let frame_builtins = collect_frame_builtin_def_ids(hir, interner);
        let mut codegen = Self {
            names,
            representation_plan: None,
            returned_borrow_origins: FxHashMap::default(),
            failable_defs: FxHashSet::default(),
            async_defs: collect_async_defs(hir),
            local_function_defs: collect_local_function_defs(hir),
            async_stream_defs: collect_async_stream_defs(hir),
            function_err_types: FxHashMap::default(),
            function_return_types: FxHashMap::default(),
            current_err_ty: Cell::new(None),
            current_kernel: Cell::new(false),
            host_worker_count: radix_codegen_shared::HostWorkerCount::RuntimeDefault,
            temps: RefCell::new(TempScope::new(std::iter::empty::<&str>())),
            current_generic_bounds: std::cell::RefCell::new(FxHashMap::default()),
            current_generic_map_hashers: std::cell::RefCell::new(FxHashMap::default()),
            test_selection: TestSelectionState {
                query: test_selection.unwrap_or_default(),
                has_solum_tests: hir
                    .items
                    .iter()
                    .any(|item| matches!(&item.kind, HirItemKind::Function(func) if func.test.as_ref().is_some_and(|test| test.modifiers.iter().any(|modifier| matches!(modifier, HirTestModifier::Only))))),
            },
            struct_fields: FxHashMap::default(),
            json_structs: FxHashSet::default(),
            struct_creo_hooks: FxHashSet::default(),
            current_return_ty: Cell::new(None),
            cursor_lifetime: Cell::new("'static"),
            current_generator_yield_ty: Cell::new(None),
            current_async_stream_generator: Cell::new(false),
            current_shape_function: RefCell::new(None),
            word_policy_params: FxHashMap::default(),
            imported_word_policy_params: FxHashMap::default(),
            current_return_shape: RefCell::new(None),
            sync_generator_defs: FxHashSet::default(),
            generator_methods: FxHashMap::default(),
            lazy_generator_callee: Cell::new(None),
            borrowed_loop_binders: RefCell::new(FxHashSet::default()),
            mutable_item_binders: RefCell::new(FxHashSet::default()),
            stable_closure_captures: RefCell::new(Vec::new()),
            current_self_def: Cell::new(None),
            current_self_receiver: Cell::new(SelfReceiverForm::None),
            instance_sharing_methods: collect_instance_sharing_methods(hir, interner, types),
            current_self_carrier: Cell::new(false),
            perge_routes: radix_codegen_shared::breakable::PergeRoutes::default(),
            carried_step: RefCell::new(None),
            carried_counter: Cell::new(0),
            binding_types: RefCell::new(FxHashMap::default()),
            binding_types_by_name: RefCell::new(FxHashMap::default()),
            local_inits: crate::expr::LocalInits::collect(hir, types),
            read_region_bindings: RefCell::new(FxHashMap::default()),
            read_region_variants: RefCell::new(Vec::new()),
            read_region_variant_names: RefCell::new(FxHashMap::default()),
            read_region_active_callees: RefCell::new(FxHashMap::default()),
            shared_captures: RefCell::new(FxHashMap::default()),
            closure_private_cells: RefCell::new(Vec::new()),
            captured_values: radix_hir::capture::CaptureFacts::for_module(hir).captured,
            narrow_shadows: RefCell::new(Vec::new()),
            guard_shadow_uses: RefCell::new(FxHashMap::default()),
            guard_shadow_violations: RefCell::new(FxHashSet::default()),
            guard_shadow_banned: RefCell::new(FxHashSet::default()),
            body_depth: Cell::new(0),
            callee_position: Cell::new(false),
            binding_param_modes: RefCell::new(FxHashMap::default()),
            inferred_borrowed_params: RefCell::new(FxHashSet::default()),
            package_borrow_plan: None,
            inferred_borrowed_slices: RefCell::new(FxHashSet::default()),
            live_tuus_cursor_locals: RefCell::new(FxHashMap::default()),
            live_tuus_cursor_by_name: RefCell::new(FxHashMap::default()),
            function_params: FxHashMap::default(),
            mutable_borrowed_locals: FxHashSet::default(),
            alias_type_params: FxHashMap::default(),
            imported_function_params: FxHashMap::default(),
            imported_namespace_modules: FxHashMap::default(),
            console_sinks: FxHashMap::default(),
            imported_namespace_function_params: FxHashMap::default(),
            imported_namespace_function_effects: FxHashMap::default(),
            imported_namespace_exports: FxHashMap::default(),
            imported_member_canonical: FxHashMap::default(),
            imported_namespace_type_paths: FxHashMap::default(),
            imported_struct_methods: FxHashMap::default(),
            imported_interface_methods: FxHashMap::default(),
            imported_failable_method_defs: FxHashSet::default(),
            imported_async_method_defs: FxHashSet::default(),
            imported_method_return_types: FxHashMap::default(),
            imported_method_err_types: FxHashMap::default(),
            imported_method_params: FxHashMap::default(),
            gpu_builtins: FxHashMap::default(),
            option_param_defs: FxHashSet::default(),
            variant_info: FxHashMap::default(),
            shared_fields: FxHashMap::default(),
            class_state: RefCell::default(),
            boxed_fields: FxHashMap::default(),
            runtime_interfaces: FxHashMap::default(),
            libraries: libraries.clone(),
            library_item_by_identity_name: FxHashMap::default(),
            library_item_by_module_path: FxHashMap::default(),
            shared_collection_handles: Cell::new(None),
            alias_bind_sources: FxHashMap::default(),
            root_renamed_aliases: FxHashSet::default(),
            rebound_alias_cells: FxHashSet::default(),
            unsupported_rebound_aliases: FxHashMap::default(),
            projected_alias_binds: FxHashSet::default(),
            unsupported_optional_alias_binds: FxHashSet::default(),
            unsupported_alias_conflicts: FxHashSet::default(),
            lazy_const_defs: FxHashSet::default(),
            ns_fn_params_by_generated_name: FxHashMap::default(),
            unique_ns_fn_params_by_name: FxHashMap::default(),
            unique_ns_type_path_by_name: FxHashMap::default(),
            unique_ns_module_type_path_by_name: FxHashMap::default(),
            unique_ns_def_by_generated_name: FxHashMap::default(),
            unique_library_type_path_by_name: FxHashMap::default(),
            struct_method_defs: crate::method_calls::collect_struct_method_defs(hir),
            heritage: crate::heritage::HeritageGraph::new(hir, types.and_then(|types| types.ordering_contract)),
            composed_trait_names: RefCell::new(FxHashMap::default()),
            union_wrapper_names: RefCell::new(FxHashMap::default()),
            hir,
            types,
            record_type_names: RefCell::new(FxHashMap::default()),
            module_export_depth: Cell::new(0),
            frame_builtins,
            field_name_policy: RustFieldNamePolicy::Preserve,
            static_route_table: None,
            shape_obligations: crate::shape_boundary::RustShapeObligations::default(),
            tensor_edge_policy_plan: crate::policy_plan::TensorEdgePolicyPlan::default(),
            tensor_edge_policy_callback_identities: FxHashMap::default(),
            resolved_uses: None,
            deferred_errors: RefCell::new(Vec::new()),
            tensor_loop_access_bindings: RefCell::new(None),
            range_list_index_bindings: RefCell::new(Vec::new()),
            range_binder_intervals: RefCell::new(Vec::new()),
            range_index_facts: RefCell::new(Vec::new()),
            read_base_scopes: RefCell::new(Vec::new()),
            escaped_defs: OnceCell::new(),
            generic_bounds: OnceCell::new(),
        };
        codegen.failable_defs = radix_hir::failable::derive_failable_defs(hir, codegen.types);
        if codegen.types.is_some() {
            codegen.sync_generator_defs = collect_sync_generator_defs(hir);
            codegen.generator_methods = codegen.collect_generator_methods(hir);
        }
        if let Some(types) = codegen.types {
            codegen.word_policy_params =
                radix_hir::module_word_policy_params(hir, types, interner, |_, _| None);
        }
        codegen.extend_library_failable();
        codegen.function_err_types = codegen.collect_function_err_types(hir);
        codegen.function_return_types = codegen.collect_function_return_types(hir);
        codegen.struct_fields = codegen.collect_struct_fields(hir);
        codegen.json_structs = codegen.collect_json_structs(hir);
        codegen.struct_creo_hooks = codegen.collect_struct_creo_hooks(hir);
        codegen.function_params = codegen.collect_function_params(hir);
        codegen.lazy_const_defs = collect_lazy_const_defs(hir);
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
        codegen.alias_type_params = codegen.collect_type_alias_params(hir);
        codegen.option_param_defs = codegen.collect_option_param_defs();
        codegen.variant_info = codegen.collect_variant_info(hir);
        codegen.shared_fields = codegen.collect_shared_fields(hir);
        codegen.recompute_boxed_fields();
        codegen.runtime_interfaces = codegen.collect_runtime_interfaces(hir);
        codegen.rebuild_library_indexes();
        codegen
    }

    pub fn set_field_name_policy(&mut self, policy: RustFieldNamePolicy) {
        self.field_name_policy = policy;
    }

    /// Install the module's output tokens (one module is one locale).
    pub fn set_display_tokens(&mut self, tokens: radix_codegen_shared::names::DisplayTokens) {
        self.names.set_display_tokens(tokens);
    }

    /// The module's output tokens, read by emitters through the name catalog.
    #[must_use]
    pub fn display_tokens(&self) -> &radix_codegen_shared::names::DisplayTokens {
        self.names.display_tokens()
    }

    /// Supply typed runtime shape obligations from the parent semantic adapter.
    pub fn set_shape_obligations(
        &mut self,
        obligations: crate::shape_boundary::RustShapeObligations,
    ) {
        self.shape_obligations = obligations;
    }

    /// Supply same-stamp policy obligations and checked custom callback facts.
    pub fn set_tensor_edge_policy_table(&mut self, table: Option<&TensorEdgePolicyTable>) {
        self.tensor_edge_policy_plan = crate::policy_plan::TensorEdgePolicyPlan::from_table(table);
    }

    /// Supply imported callback identities resolved from the same file
    /// interfaces that supplied their checked signatures.
    pub fn set_tensor_edge_policy_callback_identities(
        &mut self,
        rows: impl IntoIterator<Item = (DefId, DefId, String, String)>,
    ) {
        self.tensor_edge_policy_callback_identities = rows
            .into_iter()
            .map(|(callback, owner, route, name)| (callback, (owner, route, name)))
            .collect();
    }

    pub(super) fn tensor_edge_policy_callback_identity(
        &self,
        callback: DefId,
    ) -> Option<(DefId, &str, &str)> {
        self.tensor_edge_policy_callback_identities
            .get(&callback)
            .map(|(owner, route, name)| (*owner, route.as_str(), name.as_str()))
    }

    /// Restrict which validated policy impl rows this unit emits while
    /// retaining the complete table for call-site validation.
    pub fn set_tensor_edge_policy_provider_impls_to_emit(
        &mut self,
        rows: Option<&[TensorEdgePolicyProviderImpl]>,
    ) {
        self.tensor_edge_policy_plan
            .set_provider_impls_to_emit(rows);
    }

    /// Stable key for one custom provider row across analyzed module arenas.
    ///
    /// Local nominal paths include the generated provider module path. Imported
    /// paths come from this unit's own namespace map, so callers never move
    /// semantic arena IDs between units.
    ///
    /// # Errors
    ///
    /// Returns [`CodegenError`] when the resolved policy is not owned by the
    /// generated Rust crate, when the provider's identity does not match its
    /// policy type, or when nominal-path rendering for either key fails.
    pub fn tensor_edge_policy_provider_key(
        &self,
        provider: &TensorEdgePolicyProviderImpl,
        types: &TypeTable,
        generated_module: Option<&str>,
    ) -> Result<Option<String>, CodegenError> {
        let TensorEdgePolicyProviderImpl {
            policy_type,
            element_type,
            rank,
            policy,
        } = provider;
        let radix_hir::ResolvedTensorEdgePolicy::Custom { policy_def, .. } = policy else {
            return Ok(None);
        };
        if tensor_edge_policy_nominal_def(*policy_type, types) != Some(*policy_def) {
            return Err(CodegenError {
                message: "checked tensor edge policy provider identity does not match its type"
                    .into(),
                args: Vec::new(),
            });
        }
        let policy_key =
            self.tensor_edge_policy_type_identity(*policy_type, types, generated_module, true)?;
        if !policy_key.starts_with("crate::") {
            return Err(CodegenError {
                message: "custom tensor edge policy is not owned by the generated Rust crate"
                    .into(),
                args: Vec::new(),
            });
        }
        let element_key =
            self.tensor_edge_policy_type_identity(*element_type, types, generated_module, false)?;
        Ok(Some(format!("{policy_key}|{element_key}|{rank}")))
    }

    fn tensor_edge_policy_type_identity(
        &self,
        type_id: TypeId,
        types: &TypeTable,
        generated_module: Option<&str>,
        policy_position: bool,
    ) -> Result<String, CodegenError> {
        let ty = types.get(type_id);
        let rust_type = |type_id| crate::types::type_to_rust(self, type_id, types);
        let nested = |type_id| {
            self.tensor_edge_policy_type_identity(type_id, types, generated_module, false)
        };
        Ok(match ty {
            Type::Struct(def_id) | Type::Enum(def_id) => {
                self.tensor_edge_policy_nominal_path(*def_id, generated_module)?
            }
            Type::Interface(def_id) => format!(
                "dyn {}",
                self.tensor_edge_policy_nominal_path(*def_id, generated_module)?
            ),
            Type::Alias(_, inner) => self.tensor_edge_policy_type_identity(
                *inner,
                types,
                generated_module,
                policy_position,
            )?,
            Type::Applied(base, args) => {
                let base = self.tensor_edge_policy_type_identity(
                    *base,
                    types,
                    generated_module,
                    policy_position,
                )?;
                let mut rendered = Vec::with_capacity(args.len());
                for arg in args {
                    rendered.push(match arg {
                        radix_types::AppliedArg::Type(type_id) => self
                            .tensor_edge_policy_type_identity(
                                *type_id,
                                types,
                                generated_module,
                                policy_position,
                            )?,
                        radix_types::AppliedArg::Size(index) => {
                            crate::figura::format_figura(*index, types, self.interner())
                        }
                        radix_types::AppliedArg::Policy(
                            radix_types::GenericPolicyArg::Policy(sym)
                            | radix_types::GenericPolicyArg::Param(sym),
                        ) => format!("via {}", self.resolve_symbol(*sym)),
                        radix_types::AppliedArg::Policy(radix_types::GenericPolicyArg::Infer(
                            _,
                        )) => "via _".to_owned(),
                    });
                }
                if rendered.is_empty() {
                    base
                } else {
                    format!("{base}<{}>", rendered.join(", "))
                }
            }
            Type::Param(_) if !policy_position => {
                radix_codegen_shared::hygiene::RUST_TENSOR_ELEMENT_PARAM.to_owned()
            }
            Type::Param(symbol) => format!("type-parameter:{}", self.resolve_symbol(*symbol)),
            Type::Array(element) | Type::Cursor(element) => {
                format!("Vec<{}>", nested(*element)?)
            }
            Type::Queue(element) => format!("faber::Queue<{}>", nested(*element)?),
            Type::Stack(element) => format!("faber::Stack<{}>", nested(*element)?),
            Type::Map(key, value) => format!(
                "std::collections::HashMap<{}, {}>",
                nested(*key)?,
                nested(*value)?
            ),
            Type::Set(element) => {
                format!("std::collections::HashSet<{}>", nested(*element)?)
            }
            Type::Option(inner) => format!("Option<{}>", nested(*inner)?),
            Type::Ref(mutability, inner) => match mutability {
                radix_types::SemanticMutability::Immutable => format!("&{}", nested(*inner)?),
                radix_types::SemanticMutability::Mutable => {
                    format!("&mut {}", nested(*inner)?)
                }
                radix_types::SemanticMutability::Own | radix_types::SemanticMutability::Copy => {
                    nested(*inner)?
                }
            },
            Type::Tensor(element, _) => format!("faber::Tensor<{}>", nested(*element)?),
            Type::Sparse(element, _) => format!("faber::Sparsa<{}>", nested(*element)?),
            Type::Vector(element, width) => {
                let element = nested(*element)?;
                if let Some(width) = crate::vector_width::literal_vector_width(*width, types) {
                    format!("[{element}; {width}]")
                } else if let radix_types::IndexExpr::Param(symbol) = types.get_index(*width) {
                    format!("[{element}; {}]", self.resolve_symbol(*symbol))
                } else {
                    format!("Vec<{element}>")
                }
            }
            Type::Matrix(element, shape) => {
                let element = nested(*element)?;
                if let Some((rows, columns)) =
                    crate::matrix_shape::literal_matrix_shape(*shape, types)
                {
                    format!("[[{element}; {columns}]; {rows}]")
                } else if let radix_types::IndexExpr::Tuple(dims) = types.get_index(*shape)
                    && let [rows, columns] = dims.as_slice()
                    && let (Some(rows), Some(columns)) = (
                        tensor_edge_policy_index_dimension(*rows, types, self.interner()),
                        tensor_edge_policy_index_dimension(*columns, types, self.interner()),
                    )
                {
                    format!("[[{element}; {columns}]; {rows}]")
                } else {
                    format!("Vec<Vec<{element}>>")
                }
            }
            Type::Tuple(elements) => {
                let mut rendered = elements
                    .iter()
                    .map(|element| nested(*element))
                    .collect::<Result<Vec<_>, _>>()?;
                if rendered.len() == 1 {
                    rendered[0].push(',');
                }
                format!("({})", rendered.join(", "))
            }
            Type::Record(fields) => {
                let mut fields = fields
                    .iter()
                    .map(|(name, ty)| Ok((self.resolve_symbol(*name).to_owned(), nested(*ty)?)))
                    .collect::<Result<Vec<_>, CodegenError>>()?;
                fields.sort_by(|left, right| left.0.cmp(&right.0));
                let module = generated_module.unwrap_or("root");
                format!(
                    "record@crate::{module}{{{}}}",
                    fields
                        .into_iter()
                        .map(|(name, ty)| format!("{name}:{ty}"))
                        .collect::<Vec<_>>()
                        .join(",")
                )
            }
            Type::Union(members) | Type::Intersection(members) => {
                let mut members = members
                    .iter()
                    .map(|member| nested(*member))
                    .collect::<Result<Vec<_>, _>>()?;
                members.sort();
                let kind = if matches!(ty, Type::Union(_)) {
                    "union"
                } else {
                    "intersection"
                };
                let module = generated_module.unwrap_or("root");
                format!("{kind}@crate::{module}{{{}}}", members.join(","))
            }
            _ => strip_rust_type_comments(&rust_type(type_id)),
        })
    }

    fn tensor_edge_policy_nominal_path(
        &self,
        def_id: DefId,
        generated_module: Option<&str>,
    ) -> Result<String, CodegenError> {
        if let Some(path) = self.imported_namespace_type_paths.get(&def_id) {
            return Ok(path.clone());
        }
        if let Some(local_name) = self.local_nominal_rust_name(def_id) {
            return Ok(match generated_module {
                Some(module_path) => format!("crate::{module_path}::{local_name}"),
                None => format!("crate::{local_name}"),
            });
        }
        let path = self.rust_type_path_for_def(def_id);
        if path.starts_with("crate::") || path.contains("::") {
            return Ok(path);
        }
        Err(CodegenError {
            message: "tensor edge provider type has no stable generated Rust path".into(),
            args: Vec::new(),
        })
    }

    fn local_nominal_rust_name(&self, def_id: DefId) -> Option<String> {
        for item in &self.hir.items {
            let name = match &item.kind {
                HirItemKind::Struct(strukt) if item.def_id == def_id => Some(strukt.name),
                HirItemKind::Enum(enumeration) if item.def_id == def_id => Some(enumeration.name),
                HirItemKind::Interface(interface) if item.def_id == def_id => Some(interface.name),
                HirItemKind::TypeAlias(alias) if item.def_id == def_id => Some(alias.name),
                _ => None,
            };
            if let Some(name) = name {
                return Some(self.rust_ident(name).into_owned());
            }
        }
        None
    }

    /// The module's HIR.
    pub(crate) fn hir(&self) -> &'a HirModule {
        self.hir
    }

    /// Whether the top-level item owning `def_id` carries an explicit
    /// `@ public` / `@ publica` annotation.
    pub(crate) fn is_public_item(&self, def_id: DefId) -> bool {
        self.hir.items.iter().any(|item| {
            item.def_id == def_id
                && item.annotations.iter().any(|ann| {
                    radix_syntax::AnnotationFamily::from_symbol(ann.family, self.interner())
                        == Some(radix_syntax::AnnotationFamily::Public)
                })
        })
    }

    pub(super) fn tensor_edge_policy_requirements(
        &self,
        function: DefId,
    ) -> &[TensorEdgePolicyRequirement] {
        self.tensor_edge_policy_plan.requirements_for(function)
    }

    pub(super) fn word_route(&self, site: radix_hir::HirId) -> Option<radix_hir::WordRouteFact> {
        self.tensor_edge_policy_plan.word_route(site)
    }

    pub(super) fn order_comparison_rows(&self, lhs: radix_hir::HirId) -> Option<&[(DefId, i64)]> {
        self.tensor_edge_policy_plan.order_comparison_rows(lhs)
    }

    pub(super) fn tensor_edge_policy_provider_rows(&self) -> &[TensorEdgePolicyProviderImpl] {
        self.tensor_edge_policy_plan.provider_rows()
    }

    pub(super) fn tensor_edge_policy_provider_impls_to_emit(
        &self,
    ) -> &[TensorEdgePolicyProviderImpl] {
        self.tensor_edge_policy_plan.provider_impls_to_emit()
    }

    pub(super) fn has_tensor_edge_policy_provider(
        &self,
        policy_type: TypeId,
        element_type: TypeId,
        rank: usize,
        types: &TypeTable,
    ) -> bool {
        self.tensor_edge_policy_plan
            .has_provider(policy_type, element_type, rank, types)
    }

    /// Forwarded word-policy parameters on a local named function.
    pub fn word_policy_params(
        &self,
        function: DefId,
    ) -> &[(usize, Symbol, radix_hir::WordPolicySlot)] {
        self.word_policy_params
            .get(&function)
            .map_or(&[], Vec::as_slice)
    }

    /// Forwarded word-policy parameters on an imported namespace member.
    pub fn imported_word_policy_params(
        &self,
        namespace: DefId,
        member: &str,
    ) -> &[(usize, Symbol, radix_hir::WordPolicySlot)] {
        self.imported_word_policy_params
            .get(&(namespace, member.to_owned()))
            .map_or(&[], Vec::as_slice)
    }

    pub(super) fn shape_call_relations(
        &self,
        call: radix_hir::HirId,
    ) -> &[crate::shape_boundary::ShapeRelation] {
        self.shape_obligations.call_relations(call)
    }

    pub(super) fn shape_function_relations(
        &self,
        function: DefId,
    ) -> &[crate::shape_boundary::ShapeRelation] {
        self.shape_obligations.function_relations(function)
    }

    pub(super) fn shape_call_size_binding(
        &self,
        call: radix_hir::HirId,
        parameter: u32,
    ) -> Option<radix_types::IndexId> {
        self.shape_obligations.call_size_binding(call, parameter)
    }

    pub(super) fn shape_call_size_bindings(
        &self,
        call: radix_hir::HirId,
    ) -> &[crate::shape_boundary::RuntimeSizeBinding] {
        self.shape_obligations.call_size_bindings(call)
    }

    pub(super) fn shape_function_size_binding(
        &self,
        function: DefId,
        parameter: u32,
    ) -> Option<radix_types::IndexId> {
        self.shape_obligations
            .function_size_binding(function, parameter)
    }

    pub(super) fn replace_current_shape_function(
        &self,
        function: Option<(DefId, Vec<HirParam>)>,
    ) -> Option<(DefId, Vec<HirParam>)> {
        std::mem::replace(&mut *self.current_shape_function.borrow_mut(), function)
    }

    pub(super) fn current_shape_function(&self) -> Option<(DefId, Vec<HirParam>)> {
        self.current_shape_function.borrow().clone()
    }

    pub(super) fn replace_current_return_shape(
        &self,
        shape: Option<(String, Symbol)>,
    ) -> Option<(String, Symbol)> {
        std::mem::replace(&mut *self.current_return_shape.borrow_mut(), shape)
    }

    /// The current function's result-shape argument: its Rust identifier and
    /// the size parameter it stands for.
    pub(super) fn current_return_shape(&self) -> Option<(String, Symbol)> {
        self.current_return_shape.borrow().clone()
    }

    pub(super) fn function_size_parameter_ordinal(
        &self,
        function_id: DefId,
        name: Symbol,
    ) -> Option<u32> {
        let function = self.hir.items.iter().find_map(|item| match &item.kind {
            HirItemKind::Function(function) if item.def_id == function_id => {
                Some(function.as_ref())
            }
            HirItemKind::Struct(strukt) => strukt
                .methods
                .iter()
                .find(|method| method.def_id == function_id)
                .map(|method| &method.func),
            _ => None,
        })?;
        function
            .type_params
            .iter()
            .position(|parameter| parameter.name == name)
            .and_then(|ordinal| u32::try_from(ordinal).ok())
    }

    pub(super) fn function_has_size_parameter(
        &self,
        function_id: DefId,
        name: Symbol,
    ) -> Option<bool> {
        self.hir.items.iter().find_map(|item| {
            let function = match &item.kind {
                HirItemKind::Function(function) if item.def_id == function_id => {
                    Some(function.as_ref())
                }
                HirItemKind::Struct(strukt) => strukt
                    .methods
                    .iter()
                    .find(|method| method.def_id == function_id)
                    .map(|method| &method.func),
                _ => None,
            }?;
            Some(function.type_params.iter().any(|parameter| {
                parameter.name == name && parameter.kind == GenericParamKind::Size
            }))
        })
    }

    /// Whether `def_id` is a `size` generic parameter of any function or
    /// method: its value use emits through the i64 runtime witness binding
    /// (or a const generic), never the use-site's painted integer width.
    pub(super) fn def_is_size_param(&self, def_id: DefId) -> bool {
        self.hir.items.iter().any(|item| {
            let functions: Vec<&HirFunction> = match &item.kind {
                HirItemKind::Function(function) => vec![function.as_ref()],
                HirItemKind::Struct(strukt) => {
                    strukt.methods.iter().map(|method| &method.func).collect()
                }
                _ => Vec::new(),
            };
            functions.iter().any(|function| {
                function
                    .type_params
                    .iter()
                    .any(|param| param.def_id == def_id && param.kind == GenericParamKind::Size)
            })
        })
    }

    pub(super) fn method_receiver_mode(&self, function_id: DefId) -> Option<HirReceiver> {
        self.hir.items.iter().find_map(|item| match &item.kind {
            HirItemKind::Struct(strukt) => strukt
                .methods
                .iter()
                .find(|method| method.def_id == function_id)
                .map(|method| {
                    let siblings: Vec<_> = strukt.methods.iter().collect();
                    // Call captures must use the same inferred receiver ABI as
                    // the emitted method, not the source marker alone.
                    match crate::decl::trait_method_receiver(self, item.def_id, method, &siblings) {
                        "&mut self" => HirReceiver::MutRef,
                        "self" | "mut self" => HirReceiver::Owned,
                        _ => HirReceiver::Ref,
                    }
                }),
            _ => None,
        })
    }

    /// Program-wide tier-1 table the entry installs (package emission).
    pub fn set_static_route_table(&mut self, entries: Vec<crate::ad_serve::StaticRouteEntry>) {
        self.static_route_table = Some(entries);
    }

    /// Rust spelling for the dynamic `valor` carrier in type position (not variant constructors).
    ///
    /// Always qualified `faber::Valor` — no import alias rewrite (`valor_emit` policy).
    pub(super) fn value_rust_ident(&self) -> &'static str {
        "faber::Valor"
    }

    pub(super) fn interner(&self) -> &Interner {
        self.names.interner()
    }

    /// Prepare stable named carriers for user record types.
    ///
    /// CLI records keep their dedicated parser-owned declarations, while ratio
    /// records receive declarations emitted ahead of the HIR items that use them.
    pub(super) fn prepare_record_type_names(&self, hir: &HirModule, types: &TypeTable) {
        let cli_records = collect_cli_record_types(hir);
        let mut names = self.record_type_names.borrow_mut();
        names.clear();
        let mut next = 0u32;
        for index in 0..types.type_count() {
            let type_id = TypeId(index as u32);
            if !matches!(types.get(type_id), Type::Record(_))
                || cli_records.contains(&type_id)
                || type_contains_unresolved_hole(type_id, types)
            {
                continue;
            }
            names.insert(type_id, format!("__FaberRecord{next}"));
            next += 1;
        }
    }

    pub(super) fn record_type_name(&self, type_id: TypeId) -> Option<String> {
        self.record_type_names.borrow().get(&type_id).cloned()
    }

    pub(super) fn record_type_declarations(&self) -> Vec<(TypeId, String)> {
        let mut declarations = self
            .record_type_names
            .borrow()
            .iter()
            .map(|(type_id, name)| (*type_id, name.clone()))
            .collect::<Vec<_>>();
        declarations.sort_by_key(|(type_id, _)| type_id.0);
        declarations
    }

    pub(super) fn resolve_symbol(&self, sym: Symbol) -> &str {
        self.names.resolve_symbol(sym)
    }

    /// The spelling of a declared name in an identifier position: a Rust
    /// keyword becomes a raw identifier (see [`crate::ident`]).
    pub(super) fn rust_ident(&self, sym: Symbol) -> Cow<'_, str> {
        crate::ident::rust_ident(self.resolve_symbol(sym))
    }

    /// Qualified `std::boxed::Box` when a top-level item in the module shadows
    /// Rust's prelude `Box` type.
    pub(crate) fn rust_box_path(&self) -> &'static str {
        if self.frame_builtins.shadows_box {
            "std::boxed::Box"
        } else {
            "Box"
        }
    }

    /// The spelling of a lexical binding (parameter or local) in an identifier
    /// position: the kind prefix followed by the original name (see
    /// [`radix_codegen_shared::names::prefixed_binding_name`]).
    pub(super) fn rust_binding_ident(&self, def_id: DefId, sym: Symbol) -> Cow<'_, str> {
        let emitted_def = self.emitted_binding_def(def_id);
        if emitted_def != def_id
            && let Some(escaped) = self.escaped_def_name(emitted_def)
        {
            return Cow::Borrowed(escaped);
        }
        if let Some(escaped) = self.escaped_def_name(def_id)
            && self.names.binding_kind(def_id).is_some()
        {
            return Cow::Borrowed(escaped);
        }
        self.rust_ident(sym)
    }

    pub(super) fn rust_field_ident(&self, sym: Symbol) -> String {
        match self.field_name_policy {
            RustFieldNamePolicy::Preserve => self.rust_ident(sym).into_owned(),
            RustFieldNamePolicy::SnakeCase => {
                crate::ident::rust_ident(&rust_snake_case_ident(self.resolve_symbol(sym)))
                    .into_owned()
            }
        }
    }

    fn escaped_def_name(&self, def_id: DefId) -> Option<&str> {
        let escaped = self.escaped_defs.get_or_init(|| {
            self.names
                .registered_defs()
                .filter_map(|def| {
                    let name = self.names.resolve_def(def).ok()?;
                    if let Some(kind) = self.names.binding_kind(def) {
                        // Keep an internal name for a positional discard so generated
                        // adapters can forward its value. Unlike `p_?` or `_`, this is a valid
                        // Rust binding that preserves the discarded slot's value. Other names
                        // pass through `rust_ident`, so a Faber name that is a Rust keyword
                        // still emits a valid binding.
                        if name == "?" {
                            return Some((def, format!("_discarded_arg_{}", def.0)));
                        }
                        let prefixed = prefixed_binding_name(kind, name);
                        return Some((def, crate::ident::rust_ident(&prefixed).into_owned()));
                    }
                    match crate::ident::rust_ident(name) {
                        Cow::Owned(escaped) => Some((def, escaped)),
                        Cow::Borrowed(_) => None,
                    }
                })
                .collect()
        });
        escaped.get(&def_id).map(String::as_str)
    }

    pub(super) fn resolve_def(&self, def_id: DefId) -> &str {
        if self.current_self_carrier.get() && self.self_alias_matches(def_id) {
            return "__faber_self";
        }
        let def_id = self.emitted_binding_def(def_id);
        if let Some(escaped) = self.escaped_def_name(def_id) {
            return escaped;
        }
        match self.names.resolve_def(def_id) {
            Ok(name) => name,
            Err(err) => self
                .libraries
                .items
                .get(&def_id)
                .map_or_else(
                    || {
                        // A compiler-owned namespace can have an emitted module
                        // path without a source item in the name catalog.
                        if let Some(name) = self.imported_namespace_modules.get(&def_id).and_then(|path| path.last()) {
                            return name.as_str();
                        }
                        // Third fallback: cross-file nominal types and their
                        // imported enum/union variants. The importer-local
                        // DefId was registered in type_paths during
                        // build_local_import_namespaces / library-namespace
                        // extension. Extract the last path segment as the
                        // source name.
                        if let Some(path) = self.imported_namespace_type_paths.get(&def_id) {
                            return path.rsplit("::").next().unwrap_or(path);
                        }
                        // Badly formed source must never panic codegen. Record
                        // the unresolved DefId as a deferred error and return a
                        // deterministic placeholder so emission can continue and
                        // collect further diagnostics in the same pass.
                        self.deferred_errors.borrow_mut().push(CodegenError {
                            message: format!(
                                "internal: definition id {} could not be resolved during code generation",
                                err.def_id.0
                            ),
                            args: vec![],
                        });
                        "__faber_unresolved_def"
                    },
                    |item| item.exported_name.as_str(),
                ),
        }
    }

    /// Record a deferred codegen error for collection at the generation boundary.
    pub(super) fn record_deferred_error(&self, error: CodegenError) {
        self.deferred_errors.borrow_mut().push(error);
    }

    /// Drain deferred codegen errors collected during emission.
    /// Called by generation entrypoints after the main walk completes.
    pub(super) fn take_deferred_errors(&self) -> Vec<CodegenError> {
        self.deferred_errors.borrow_mut().drain(..).collect()
    }

    pub(super) fn can_resolve_def(&self, def_id: DefId) -> bool {
        self.names.catalog_contains_def(def_id)
            || self.libraries.items.contains_key(&def_id)
            || self.imported_namespace_type_paths.contains_key(&def_id)
            || self
                .imported_namespace_modules
                .get(&def_id)
                .is_some_and(|path| !path.is_empty())
    }

    /// Declared generic type-parameter names for a type alias, when generic.
    pub(super) fn alias_type_params(&self, def_id: DefId) -> Option<&[Symbol]> {
        self.alias_type_params.get(&def_id).map(Vec::as_slice)
    }

    pub(super) fn gpu_builtin(&self, def_id: DefId) -> Option<GpuBuiltin> {
        self.gpu_builtins.get(&def_id).copied()
    }

    pub(super) fn is_frame_stream_def(&self, def_id: DefId) -> bool {
        self.frame_builtins.stream == Some(def_id)
    }

    /// The registered `@ conversio` row for the ordered pair
    /// `(source, destination)`, when this module declares one. The row may be
    /// infallible or failable (`⇥ E`); [`Self::conversion_row_is_failable`]
    /// tells the two apart.
    ///
    /// A bare failable `sermo ↦ T` that propagates into a non-text `⇥ E`
    /// channel maps its `FrameError` through this row, so the declared fault
    /// is built from the `{kind, path}` record instead of platform text. The
    /// row is an ordinary declaration; this lookup recovers the function the
    /// semantic registry selected without a second resolution pass.
    #[must_use]
    pub(super) fn conversion_row_for(
        &self,
        types: &TypeTable,
        source: TypeId,
        destination: TypeId,
    ) -> Option<DefId> {
        self.hir.items.iter().find_map(|item| {
            let HirItemKind::Function(func) = &item.kind else {
                return None;
            };
            if func.params.len() != 1
                || !item
                    .annotations
                    .iter()
                    .any(|annotation| self.names.resolve_symbol(annotation.family) == "conversio")
            {
                return None;
            }
            let row_source = func.params[0].ty;
            let row_destination = func.ret_ty?;
            (types.equals(row_source, source) && types.equals(row_destination, destination))
                .then_some(item.def_id)
        })
    }

    /// Whether the registered conversion row `def_id` declares its own `⇥`
    /// error channel, so its call yields a `Result` rather than the fault.
    #[must_use]
    pub(super) fn conversion_row_is_failable(&self, def_id: DefId) -> bool {
        self.hir.items.iter().any(|item| {
            item.def_id == def_id
                && matches!(&item.kind, HirItemKind::Function(func) if func.err_ty.is_some())
        })
    }

    pub(super) fn frame_directional_view_kind(&self, struct_def_id: DefId) -> Option<&'static str> {
        if self.frame_builtins.meus == Some(struct_def_id) {
            Some("meus")
        } else if self.frame_builtins.tuus == Some(struct_def_id) {
            Some("tuus")
        } else {
            None
        }
    }

    pub(super) fn is_runtime_frame_carrier_def(&self, def_id: DefId) -> bool {
        self.frame_builtins.meus == Some(def_id) || self.frame_builtins.tuus == Some(def_id)
    }

    pub(super) fn variant_info(&self, def_id: DefId) -> Option<&VariantInfo> {
        self.variant_info.get(&def_id)
    }

    pub(super) fn shared_field_field(&self, enum_def: DefId, field: Symbol) -> bool {
        self.shared_fields
            .get(&enum_def)
            .is_some_and(|fields| fields.contains(&field))
    }

    pub(super) fn enum_variant_infos(&self, enum_def: DefId) -> Vec<&VariantInfo> {
        let mut variants = self
            .variant_info
            .values()
            .filter(|variant| variant.enum_def == enum_def)
            .collect::<Vec<_>>();
        variants.sort_by_key(|variant| self.resolve_def(variant.variant_def).to_owned());
        variants
    }

    pub(super) fn runtime_interface_type(&self, def_id: DefId) -> Option<&str> {
        self.runtime_interfaces
            .get(&def_id)
            .and_then(|info| info.rust_type.as_deref())
    }

    pub(super) fn library_runtime_type(&self, def_id: DefId) -> Option<&str> {
        self.libraries
            .items
            .get(&def_id)?
            .rust_runtime_type
            .as_deref()
    }

    pub(super) fn should_elide_runtime_interface_decl(&self, def_id: DefId) -> bool {
        self.runtime_interfaces.contains_key(&def_id)
    }

    pub(super) fn should_elide_library_decl(&self, def_id: DefId) -> bool {
        self.libraries
            .items
            .get(&def_id)
            .is_some_and(|item| item.elide_rust_decl)
    }

    /// Live directional views are runtime carriers in `faber::frame`, not generated structs.
    pub(super) fn should_elide_runtime_frame_carrier(&self, def_id: DefId) -> bool {
        self.is_runtime_frame_carrier_def(def_id)
    }

    /// Omit compiler-owned frame type shells only when their Rust representation
    /// is supplied by the runtime. `status` and `scrinium` remain local types
    /// even when no `ad` shim is needed: finish/get lowering refers to them.
    pub(super) fn should_elide_frame_builtin(&self, def_id: DefId) -> bool {
        self.is_frame_stream_def(def_id) || self.is_runtime_frame_carrier_def(def_id)
    }

    /// Whether a call of this definition returns a `Result` to unwrap. An async
    /// generator's `⇥` is its cursor's error channel: the call returns the
    /// cursor itself.
    pub(super) fn is_failable_def(&self, def_id: DefId) -> bool {
        self.failable_defs.contains(&def_id) && !self.async_stream_defs.contains(&def_id)
    }

    pub(super) fn is_async_def(&self, def_id: DefId) -> bool {
        (self.async_defs.contains(&def_id) && !self.async_stream_defs.contains(&def_id))
            || (!self.local_function_defs.contains(&def_id)
                && self
                    .libraries
                    .items
                    .get(&def_id)
                    .is_some_and(|item| item.is_async))
    }

    /// Install upstream function facts from the analyzed-application contract.
    pub fn set_function_facts(&mut self, facts: &crate::RustFailableFacts) {
        self.failable_defs.clone_from(&facts.failable);
        self.async_defs.extend(facts.async_defs.iter().copied());
        self.extend_library_failable();
    }

    /// Install returned-borrow provenance from the same analyzed HIR snapshot.
    pub fn set_returned_borrow_origins(
        &mut self,
        origins: &FxHashMap<DefId, radix_types::ReturnedBorrowProvenance>,
    ) {
        self.returned_borrow_origins.clone_from(origins);
    }

    pub(crate) fn returned_borrow_origin(
        &self,
        def_id: DefId,
    ) -> Option<&radix_types::ReturnedBorrowProvenance> {
        self.returned_borrow_origins.get(&def_id)
    }

    /// Install resolved-use facts for structured emission needs.
    pub fn set_used_import_defs(&mut self, defs: &'a FxHashSet<DefId>) {
        self.resolved_uses = Some(defs);
    }

    /// Install the SCR-05 representation plan (parent adapter builds it from
    /// the coherent analyzed snapshot; this leaf never derives it).
    pub fn set_representation_plan(
        &mut self,
        plan: crate::representation_plan::RustRepresentationPlan,
    ) {
        self.representation_plan = Some(plan);
    }

    /// The installed representation plan, when the parent adapter supplied one.
    #[must_use]
    pub fn representation_plan(
        &self,
    ) -> Option<&crate::representation_plan::RustRepresentationPlan> {
        self.representation_plan.as_ref()
    }

    fn extend_library_failable(&mut self) {
        // A library item sharing a def id with a function this module declares
        // is a provider-unit id aliasing the local definition (the facade
        // `session` over the client's failable `session`): the local
        // derivation decides, not the provider's interface row.
        self.failable_defs.extend(
            self.libraries
                .items
                .values()
                .filter(|item| item.is_failable && !self.local_function_defs.contains(&item.def_id))
                .map(|item| item.def_id),
        );
    }

    /// Method a genus union member declares under `method` (D9.2).
    pub(super) fn member_method_def(&self, member_ty: TypeId, method: Symbol) -> Option<DefId> {
        crate::method_calls::resolve_member_method_def(
            &self.struct_method_defs,
            member_ty,
            method,
            self.types?,
        )
    }

    /// The method of a genus this module declares that `receiver.method(..)`
    /// calls. An imported genus's method ids belong to the sibling unit and
    /// are not answered here.
    pub(crate) fn local_method_call_def(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<DefId> {
        crate::method_calls::resolve_method_call_def(
            &self.struct_method_defs,
            receiver,
            method,
            self.types,
        )
    }

    /// Whether a method call names a local lazy generator item. Imported
    /// method `DefId`s belong to sibling units, so they must not be tested in
    /// this module's lazy-method index even if their numeric ids collide.
    pub(crate) fn is_lazy_method_call(&self, receiver: &HirExpression, method: Symbol) -> bool {
        self.local_method_call_def(receiver, method)
            .is_some_and(|def_id| self.is_lazy_generator_method(def_id))
    }

    /// The method of a genus this module declares that an optional-chain call
    /// (`object?.method(..)`) invokes, keyed by the option's payload type: the
    /// object expression carries `Option<T>`, so the receiver-expression
    /// lookups above cannot answer it. Imported genus methods are not
    /// resolved here either.
    pub(super) fn payload_method_call_def(
        &self,
        payload_ty: TypeId,
        method: Symbol,
    ) -> Option<DefId> {
        crate::method_calls::resolve_method_def_on_type(
            &self.struct_method_defs,
            payload_ty,
            method,
            self.types?,
        )
    }

    pub(super) fn resolve_method_call_def(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<DefId> {
        if let Some(def_id) = self.local_method_call_def(receiver, method) {
            return Some(def_id);
        }
        let key = self.imported_method_key(receiver, method)?;
        self.imported_struct_methods.get(&key).copied()
    }

    fn imported_method_key(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<(DefId, String)> {
        // Cross-unit package imports: the receiver type DefId belongs to this
        // unit, while sibling method DefIds are only unique inside their own
        // unit. Keep imported facts qualified by receiver plus method name.
        let types = self.types?;
        let receiver_ty = receiver.ty?;
        let struct_def = match crate::type_shape::type_from_id(receiver_ty, types) {
            radix_types::Type::Struct(def) => def,
            radix_types::Type::Ref(_, inner) | radix_types::Type::Applied(inner, _) => {
                match crate::type_shape::type_from_id(inner, types) {
                    radix_types::Type::Struct(def) => def,
                    _ => return None,
                }
            }
            _ => return None,
        };
        Some((struct_def, self.resolve_symbol(method).to_owned()))
    }

    pub(super) fn method_call_params(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<(DefId, &[FunctionParamInfo<'a>])> {
        if let Some(def_id) = self.local_method_call_def(receiver, method) {
            return self.function_params(def_id).map(|params| (def_id, params));
        }
        if let Some(def_id) = self.bound_method_def(receiver, method) {
            return self.function_params(def_id).map(|params| (def_id, params));
        }
        let key = self.imported_method_key(receiver, method)?;
        let def_id = *self.imported_struct_methods.get(&key)?;
        self.imported_method_params
            .get(&key)
            .map(Vec::as_slice)
            .map(|params| (def_id, params))
    }

    /// Signature-only local interface methods carry their own error channel.
    fn local_interface_method(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<&radix_hir::HirInterfaceMethod> {
        let types = self.types?;
        let mut ty = receiver.ty?;
        loop {
            match types.get(ty) {
                Type::Ref(_, inner) | Type::Alias(_, inner) | Type::Applied(inner, _) => {
                    ty = *inner
                }
                Type::Interface(def) => {
                    return self
                        .hir_interface(*def)?
                        .methods
                        .iter()
                        .find(|m| m.name == method);
                }
                _ => return None,
            }
        }
    }

    pub(super) fn method_call_err_ty(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<TypeId> {
        if let Some(def_id) = self.local_method_call_def(receiver, method) {
            return self.function_err_ty(def_id);
        }
        if let Some(signature) = self.local_interface_method(receiver, method) {
            return signature.err_ty;
        }
        let key = self.imported_method_key(receiver, method)?;
        self.imported_method_err_types.get(&key).copied()
    }

    pub(super) fn method_call_return_ty(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<TypeId> {
        if let Some(def_id) = self.local_method_call_def(receiver, method) {
            return self.function_return_ty(def_id);
        }
        let key = self.imported_method_key(receiver, method)?;
        self.imported_method_return_types.get(&key).copied()
    }

    pub(super) fn is_failable_method_call(&self, receiver: &HirExpression, method: Symbol) -> bool {
        if let Some(def_id) = self.local_method_call_def(receiver, method) {
            return self.is_failable_def(def_id);
        }
        if let Some(signature) = self.local_interface_method(receiver, method) {
            return signature.err_ty.is_some();
        }
        self.imported_method_key(receiver, method)
            .is_some_and(|key| self.imported_failable_method_defs.contains(&key))
    }

    /// Whether a method call awaits: a local method by its def, an imported
    /// genus method by its receiver-qualified key (sibling `DefId`s are only
    /// unique inside their own unit, so the raw def never names an async set).
    pub(super) fn is_awaited_method_call(&self, receiver: &HirExpression, method: Symbol) -> bool {
        if let Some(def_id) = self.local_method_call_def(receiver, method) {
            return self.is_async_def(def_id);
        }
        self.imported_method_key(receiver, method)
            .is_some_and(|key| self.imported_async_method_defs.contains(&key))
    }

    pub(super) fn is_async_method_call(&self, receiver: &HirExpression, method: Symbol) -> bool {
        let HirExpressionKind::Path(receiver_def) = receiver.kind else {
            return self
                .resolve_method_call_def(receiver, method)
                .is_some_and(|def_id| self.is_async_def(def_id));
        };
        let method_name = self.resolve_symbol(method);
        if let Some(effects) = self.imported_namespace_function_effects(receiver_def, method_name) {
            return effects.is_async;
        }
        self.library_item_def_id(receiver_def, method_name)
            .or_else(|| self.resolve_method_call_def(receiver, method))
            .is_some_and(|def_id| self.is_async_def(def_id))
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
    fn known_def_name(&self, def_id: DefId) -> Option<String> {
        self.can_resolve_def(def_id)
            .then(|| self.resolve_def(def_id).to_owned())
    }

    pub(super) fn current_return_ty(&self) -> Option<TypeId> {
        self.current_return_ty.get()
    }

    pub(super) fn emitting_nested_module(&self) -> bool {
        self.module_export_depth.get() > 0
    }

    pub(super) fn replace_current_return_ty(&self, ty: Option<TypeId>) -> Option<TypeId> {
        self.current_return_ty.replace(ty)
    }

    pub(super) fn current_err_ty(&self) -> Option<TypeId> {
        self.current_err_ty.get()
    }

    pub(super) fn replace_current_err_ty(&self, ty: Option<TypeId>) -> Option<TypeId> {
        self.current_err_ty.replace(ty)
    }

    /// Select the worker count baked into generated lane launches.
    pub fn set_host_worker_count(&mut self, count: radix_codegen_shared::HostWorkerCount) {
        self.host_worker_count = count;
    }

    pub(super) fn host_worker_count_expr(&self) -> String {
        match self.host_worker_count {
            radix_codegen_shared::HostWorkerCount::RuntimeDefault => {
                "std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1))"
                    .to_owned()
            }
            radix_codegen_shared::HostWorkerCount::Fixed(count) => format!("{}usize", count.get()),
        }
    }

    /// Whether the body being emitted is a `@ kernel` function.
    pub(super) fn current_kernel(&self) -> bool {
        self.current_kernel.get()
    }

    pub(super) fn replace_current_kernel(&self, is_kernel: bool) -> bool {
        self.current_kernel.replace(is_kernel)
    }

    /// Install the bounds of the callable whose body is emitted next.
    pub(super) fn replace_current_generic_bounds(
        &self,
        type_params: &[HirTypeParam],
    ) -> FxHashMap<Symbol, Vec<radix_types::ContractRef>> {
        let bounds = type_params
            .iter()
            .filter_map(|param| match &param.constraint {
                radix_hir::HirTypeParamConstraint::Implements(bounds) => {
                    Some((param.name, bounds.clone()))
                }
                _ => None,
            })
            .collect();
        self.current_generic_bounds.replace(bounds)
    }

    pub(super) fn restore_current_generic_bounds(
        &self,
        bounds: FxHashMap<Symbol, Vec<radix_types::ContractRef>>,
    ) {
        self.current_generic_bounds.replace(bounds);
    }

    pub(crate) fn replace_current_generic_map_hashers(
        &self,
        hashers: FxHashMap<TypeId, String>,
    ) -> FxHashMap<TypeId, String> {
        self.current_generic_map_hashers.replace(hashers)
    }

    pub(crate) fn restore_current_generic_map_hashers(&self, hashers: FxHashMap<TypeId, String>) {
        self.current_generic_map_hashers.replace(hashers);
    }

    pub(crate) fn generic_map_hasher(&self, key: TypeId) -> Option<String> {
        self.current_generic_map_hashers.borrow().get(&key).cloned()
    }

    /// Contract method a call on a bounded type-parameter receiver reaches.
    fn bound_method_def(&self, receiver: &HirExpression, method: Symbol) -> Option<DefId> {
        let types = self.types?;
        let receiver_ty = receiver.ty?;
        let (_, payload) = types.peel_access_marker(receiver_ty);
        // A contract-typed value dispatches dynamically to the contract's own
        // declared signature.
        if let radix_types::Type::Interface(contract) = types.get(payload) {
            return self
                .hir_interface(*contract)?
                .methods
                .iter()
                .find(|candidate| candidate.name == method)
                .map(|candidate| candidate.def_id);
        }
        let radix_types::Type::Param(param) = types.get(payload) else {
            return None;
        };
        let bounds = self.current_generic_bounds.borrow();
        bounds.get(param)?.iter().find_map(|bound| {
            self.hir_interface(bound.contract)?
                .methods
                .iter()
                .find(|candidate| candidate.name == method)
                .map(|candidate| candidate.def_id)
        })
    }

    pub(super) fn function_err_ty(&self, def_id: DefId) -> Option<TypeId> {
        self.function_err_types.get(&def_id).copied()
    }

    pub(super) fn function_return_ty(&self, def_id: DefId) -> Option<TypeId> {
        self.function_return_types.get(&def_id).copied()
    }

    pub(super) fn cursor_lifetime(&self) -> &'static str {
        self.cursor_lifetime.get()
    }

    pub(super) fn replace_cursor_lifetime(&self, lifetime: &'static str) -> &'static str {
        self.cursor_lifetime.replace(lifetime)
    }

    pub(super) fn current_generator_yield_ty(&self) -> Option<TypeId> {
        self.current_generator_yield_ty.get()
    }

    pub(super) fn replace_current_generator_yield_ty(&self, ty: Option<TypeId>) -> Option<TypeId> {
        self.current_generator_yield_ty.replace(ty)
    }

    pub(super) fn is_sync_generator_def(&self, def_id: DefId) -> bool {
        self.sync_generator_defs.contains(&def_id)
    }

    pub(super) fn lazy_generator_callee(&self) -> Option<radix_hir::HirId> {
        self.lazy_generator_callee.get()
    }

    pub(super) fn replace_lazy_generator_callee(
        &self,
        id: Option<radix_hir::HirId>,
    ) -> Option<radix_hir::HirId> {
        self.lazy_generator_callee.replace(id)
    }

    pub(super) fn loop_binder_is_borrowed(&self, binding: DefId) -> bool {
        self.borrowed_loop_binders.borrow().contains(&binding)
    }

    /// Set or clear a loop's borrowed-binder marker, returning its previous
    /// state so nested emission can restore the surrounding scope.
    pub(super) fn replace_loop_binder_borrowed(&self, binding: DefId, borrowed: bool) -> bool {
        let mut binders = self.borrowed_loop_binders.borrow_mut();
        let previous = binders.contains(&binding);
        if borrowed {
            binders.insert(binding);
        } else {
            binders.remove(&binding);
        }
        previous
    }

    pub(super) fn current_async_stream_generator(&self) -> bool {
        self.current_async_stream_generator.get()
    }

    pub(super) fn replace_current_async_stream_generator(&self, value: bool) -> bool {
        self.current_async_stream_generator.replace(value)
    }

    pub(crate) fn perge_routes(&self) -> &radix_codegen_shared::breakable::PergeRoutes {
        &self.perge_routes
    }

    pub(super) fn current_self_def(&self) -> Option<DefId> {
        self.current_self_def.get()
    }

    pub(super) fn replace_current_self_def(&self, def_id: Option<DefId>) -> Option<DefId> {
        self.current_self_def.replace(def_id)
    }

    pub(super) fn current_self_receiver(&self) -> SelfReceiverForm {
        self.current_self_receiver.get()
    }

    pub(super) fn replace_current_self_receiver(&self, form: SelfReceiverForm) -> SelfReceiverForm {
        self.current_self_receiver.replace(form)
    }

    /// Open a null-check rebinding region for `def_id`.
    pub(super) fn begin_narrow_shadow(&self, def_id: DefId) {
        self.narrow_shadows.borrow_mut().push(NarrowShadow {
            def_id,
            violated: false,
            used: false,
        });
    }

    /// Close the innermost null-check rebinding region.
    pub(super) fn end_narrow_shadow(&self) -> NarrowShadowOutcome {
        let closed = self.narrow_shadows.borrow_mut().pop();
        closed.map_or(
            NarrowShadowOutcome {
                violated: true,
                used: false,
            },
            |shadow| NarrowShadowOutcome {
                violated: shadow.violated,
                used: shadow.used,
            },
        )
    }

    pub(super) fn narrow_shadow_active(&self, def_id: DefId) -> bool {
        self.narrow_shadows
            .borrow()
            .iter()
            .any(|shadow| shadow.def_id == def_id)
    }

    /// Rebind `def_id` for the narrowed occurrences `uses` (a guard whose
    /// block continues past the rebinding).
    pub(super) fn begin_guard_shadow(&self, def_id: DefId, uses: &[radix_hir::HirId]) {
        let mut map = self.guard_shadow_uses.borrow_mut();
        for id in uses {
            map.insert(*id, def_id);
        }
    }

    /// The binding a guard rebinding serves at occurrence `id`.
    pub(super) fn guard_shadow_def(&self, id: radix_hir::HirId) -> Option<DefId> {
        self.guard_shadow_uses.borrow().get(&id).copied()
    }

    pub(super) fn guard_shadow_banned(&self, def_id: DefId) -> bool {
        self.guard_shadow_banned.borrow().contains(&def_id)
    }

    /// Record a use at occurrence `id` that needs the original `Option`.
    pub(super) fn note_guard_shadow_violation(&self, id: radix_hir::HirId) {
        if let Some(def_id) = self.guard_shadow_def(id) {
            self.guard_shadow_violations.borrow_mut().insert(def_id);
        }
    }

    /// Enter a function body. `true` when it is the outermost one (the body
    /// that owns guard rebindings and may re-emit itself).
    pub(super) fn enter_body(&self) -> bool {
        let depth = self.body_depth.get();
        self.body_depth.set(depth + 1);
        depth == 0
    }

    /// Whether a function body is being emitted (guard rebindings need one to
    /// re-emit on a violation).
    pub(super) fn in_body(&self) -> bool {
        self.body_depth.get() > 0
    }

    pub(super) fn leave_body(&self) {
        self.body_depth.set(self.body_depth.get().saturating_sub(1));
    }

    /// Close an outermost body pass. Returns `true` when a guard rebinding
    /// was violated: those bindings are banned and the body must be emitted
    /// again. Otherwise the per-body state is cleared.
    pub(super) fn finish_body_pass(&self) -> bool {
        let violated: Vec<DefId> = self.guard_shadow_violations.borrow_mut().drain().collect();
        self.guard_shadow_uses.borrow_mut().clear();
        if violated.is_empty() {
            self.guard_shadow_banned.borrow_mut().clear();
            return false;
        }
        self.guard_shadow_banned.borrow_mut().extend(violated);
        true
    }

    /// Record a narrowed read served by the rebinding of `def_id`.
    pub(super) fn note_narrow_shadow_read(&self, def_id: DefId) {
        for shadow in self.narrow_shadows.borrow_mut().iter_mut() {
            if shadow.def_id == def_id {
                shadow.used = true;
            }
        }
    }

    /// Record a use of `def_id` that needs the original `Option` binding:
    /// every active region for it must fall back to the unwrap form.
    pub(super) fn note_narrow_shadow_violation(&self, def_id: DefId) {
        if self.narrow_shadows.borrow().is_empty() {
            return;
        }
        for shadow in self.narrow_shadows.borrow_mut().iter_mut() {
            if shadow.def_id == def_id {
                shadow.violated = true;
            }
        }
    }

    /// A closure may outlive the rebinding it would capture: every active
    /// region falls back to the unwrap form.
    pub(super) fn note_all_narrow_shadows_violated(&self) {
        for shadow in self.narrow_shadows.borrow_mut().iter_mut() {
            shadow.violated = true;
        }
        let guarded: Vec<DefId> = self.guard_shadow_uses.borrow().values().copied().collect();
        self.guard_shadow_violations.borrow_mut().extend(guarded);
    }

    /// Shared-cell storage of a captured binding, when sharing is observable.
    pub(super) fn shared_capture(&self, def_id: DefId) -> Option<SharedCellKind> {
        if self.current_self_carrier.get() && self.self_alias_matches(def_id) {
            return Some(SharedCellKind::RefCell);
        }
        self.shared_captures.borrow().get(&def_id).copied()
    }

    /// Closure-private cell for a mut loop binder rebound inside the current
    /// value-closure nest, when the store must not touch the enclosing binder.
    pub(super) fn closure_private_cell(&self, def_id: DefId) -> Option<SharedCellKind> {
        self.closure_private_cells
            .borrow()
            .iter()
            .rev()
            .find_map(|frame| frame.get(&def_id).copied())
    }

    /// Push a value-closure's private-cell frame for the duration of its body.
    pub(super) fn push_closure_private_cells(&self, cells: FxHashMap<DefId, SharedCellKind>) {
        self.closure_private_cells.borrow_mut().push(cells);
    }

    /// Pop the innermost value-closure private-cell frame.
    pub(super) fn pop_closure_private_cells(&self) {
        self.closure_private_cells.borrow_mut().pop();
    }

    /// Whether a binding is a member of a rebound alias class.
    pub(super) fn is_rebound_alias_cell(&self, def_id: DefId) -> bool {
        self.rebound_alias_cells.contains(&def_id)
    }

    /// Give every rebound alias class member a shared `RefCell` carrier.
    pub(super) fn install_rebound_alias_cells(&self) {
        let mut captures = self.shared_captures.borrow_mut();
        for member in &self.rebound_alias_cells {
            captures.entry(*member).or_insert(SharedCellKind::RefCell);
        }
    }

    /// The immutable-local initializers the range prover reads through
    /// (fusion receipts perf-2026-11-04, increment 1c).
    pub(super) fn local_inits(&self) -> &crate::expr::LocalInits {
        &self.local_inits
    }

    /// A function item's payload by definition, for local callees.
    pub(super) fn hir_function(&self, def: DefId) -> Option<&'a HirFunction> {
        self.hir.items.iter().find_map(|item| {
            if item.def_id == def {
                match &item.kind {
                    HirItemKind::Function(function) => Some(&**function),
                    _ => None,
                }
            } else {
                None
            }
        })
    }

    /// A function payload containing the declared generic parameter identity.
    pub(super) fn function_for_type_param(&self, parameter: DefId) -> Option<&'a HirFunction> {
        self.hir.items.iter().find_map(|item| match &item.kind {
            HirItemKind::Function(function)
                if function
                    .type_params
                    .iter()
                    .any(|param| param.def_id == parameter) =>
            {
                Some(&**function)
            }
            HirItemKind::Struct(strukt) => strukt.methods.iter().find_map(|method| {
                method
                    .func
                    .type_params
                    .iter()
                    .any(|param| param.def_id == parameter)
                    .then_some(&method.func)
            }),
            _ => None,
        })
    }

    /// The Rust identifier for an in-scope size const generic used as a value.
    /// Generic size names have Faber's read-only `int` type, so expression
    /// emission widens the target `usize` carrier before use.
    pub(super) fn const_generic_size_value_name(
        &self,
        parameter: DefId,
        types: &TypeTable,
    ) -> Option<String> {
        let function = self.function_for_type_param(parameter)?;
        let generic = function.type_params.iter().find(|generic| {
            generic.def_id == parameter && generic.kind == GenericParamKind::Size
        })?;
        let mut signature_tys: Vec<_> = function.params.iter().map(|param| param.ty).collect();
        signature_tys.extend(function.ret_ty);
        crate::decl::emitted_size_params(self, &function.type_params, &signature_tys, types)
            .iter()
            .any(|emitted| emitted.def_id == generic.def_id)
            .then(|| self.resolve_def(parameter).to_owned())
    }

    /// Whether `def` names a function this module declares.
    pub(super) fn is_local_function_def(&self, def: DefId) -> bool {
        self.local_function_defs.contains(&def)
    }

    /// Install or clear a read-region binding for `root`.
    pub(super) fn set_read_region_binding(
        &self,
        root: DefId,
        flat: &str,
        dims: &[crate::expr::RegionDim],
        access: crate::expr::RegionAccess,
    ) {
        self.read_region_bindings
            .borrow_mut()
            .insert(root, (flat.to_owned(), dims.to_vec(), access));
    }

    pub(super) fn clear_read_region_binding(&self, root: DefId) {
        self.read_region_bindings.borrow_mut().remove(&root);
    }

    /// The active binding for `root`, if any.
    pub(super) fn read_region_binding(
        &self,
        root: DefId,
    ) -> Option<(
        String,
        Vec<crate::expr::RegionDim>,
        crate::expr::RegionAccess,
    )> {
        self.read_region_bindings.borrow().get(&root).cloned()
    }

    /// Point the call rewrite at the active plan's admitted callees.
    pub(super) fn set_read_region_callees(&self, callees: &FxHashMap<DefId, usize>) {
        self.read_region_active_callees
            .borrow_mut()
            .extend(callees.iter().map(|(k, v)| (*k, *v)));
    }

    pub(super) fn clear_read_region_callees(&self) {
        self.read_region_active_callees.borrow_mut().clear();
    }

    /// The admitted parameter position for a call to `def` in the active
    /// region, when any.
    pub(super) fn read_region_callee_position(&self, def: DefId) -> Option<usize> {
        self.read_region_active_callees.borrow().get(&def).copied()
    }

    /// Queue (or return the existing name of) the fast variant of `def`.
    pub(super) fn queue_read_region_variant(&self, def: DefId, position: usize) -> String {
        if let Some(name) = self
            .read_region_variant_names
            .borrow()
            .get(&(def, position))
        {
            return name.clone();
        }
        let base = self.hir_function(def).map_or_else(
            || format!("fn{def:?}"),
            |f| self.rust_ident(f.name).into_owned(),
        );
        let mut names = self.read_region_variant_names.borrow_mut();
        let mut index = 0usize;
        let name = loop {
            index += 1;
            let candidate = format!("{base}__faber_region{index}");
            if !names.values().any(|issued| *issued == candidate) {
                break candidate;
            }
        };
        names.insert((def, position), name.clone());
        self.read_region_variants
            .borrow_mut()
            .push((def, position, name.clone()));
        name
    }

    /// Take one queued fast variant, if any remain.
    pub(super) fn pop_read_region_variant(&self) -> Option<(DefId, usize, String)> {
        self.read_region_variants.borrow_mut().pop()
    }

    /// Mark the next expression as a call's callee (see `callee_position`).
    pub(super) fn set_callee_position(&self, value: bool) -> bool {
        self.callee_position.replace(value)
    }

    /// Consume the one-shot callee marker.
    pub(super) fn take_callee_position(&self) -> bool {
        self.callee_position.replace(false)
    }

    pub(super) fn binding_type(&self, def_id: DefId) -> Option<TypeId> {
        self.binding_types
            .borrow()
            .get(&self.emitted_binding_def(def_id))
            .copied()
    }

    pub(super) fn binding_type_by_generated_name(&self, def_id: DefId) -> Option<TypeId> {
        let name = self.resolve_def(def_id);
        self.binding_types_by_name.borrow().get(name).copied()
    }

    /// Temporarily replace a binding's emitted type; returns the previous entry.
    ///
    /// A handled body that cannot fail leaves its catch binding typed `ignotum`,
    /// while Rust's `Err` slot still carries the enclosing error type. Emission
    /// installs that concrete type for the catch body and restores it afterwards.
    pub(super) fn replace_binding_type(&self, def_id: DefId, ty: TypeId) -> Option<TypeId> {
        self.binding_types
            .borrow_mut()
            .insert(self.emitted_binding_def(def_id), ty)
    }

    /// Restore an entry replaced by [`Self::replace_binding_type`].
    pub(super) fn restore_binding_type(&self, def_id: DefId, ty: Option<TypeId>) {
        let key = self.emitted_binding_def(def_id);
        let mut bindings = self.binding_types.borrow_mut();
        match ty {
            Some(ty) => {
                bindings.insert(key, ty);
            }
            None => {
                bindings.remove(&key);
            }
        }
    }

    /// True when the binding is a `de`/`in` parameter emitted as Rust `&T`/`&mut T`.
    pub(super) fn binding_is_borrowed_param(&self, def_id: DefId) -> bool {
        matches!(
            self.binding_param_mode(def_id),
            Some(HirParamMode::Ref | HirParamMode::Mut)
        )
    }

    /// The Faber parameter mode of a binding, when it is a function/method parameter.
    pub(super) fn binding_param_mode(&self, def_id: DefId) -> Option<HirParamMode> {
        self.binding_param_modes
            .borrow()
            .get(&self.emitted_binding_def(def_id))
            .copied()
    }

    /// Compute this producer module's private-function ABI for package assembly.
    /// Importers must receive the same plan; standalone libraries must not use it.
    pub fn infer_package_borrow_plan(&self, types: &TypeTable) -> ParamBorrowPlan {
        let (binding_types, modes) = self.collect_binding_facts(self.hir, types);
        self.binding_types.replace(binding_types);
        self.binding_param_modes.replace(modes);
        let inferred = crate::param_borrow::infer_package_borrowed_params(self, self.hir, types);
        ParamBorrowPlan::from_inferred(self.hir, self.names.interner(), &inferred)
    }

    /// Infer only unannotated local functions for an inlined library module.
    /// Exported and internal annotated functions retain their declared ABI.
    pub fn infer_inlined_library_borrow_plan(&self, types: &TypeTable) -> ParamBorrowPlan {
        let (binding_types, modes) = self.collect_binding_facts(self.hir, types);
        self.binding_types.replace(binding_types);
        self.binding_param_modes.replace(modes);
        let inferred = crate::param_borrow::infer_borrowed_params(self, self.hir, types);
        ParamBorrowPlan::from_inferred(self.hir, self.names.interner(), &inferred)
    }

    /// Install a package-coordinated ABI rather than inferring per emitted unit.
    pub fn set_package_borrow_plan(&mut self, plan: ParamBorrowPlan) {
        self.package_borrow_plan = Some(plan);
    }

    /// Whether an unmarked parameter was proven read-only and renders as `&T`.
    pub(super) fn param_is_inferred_borrow(&self, def_id: DefId, ty: TypeId) -> bool {
        self.inferred_borrowed_params
            .borrow()
            .contains(&(def_id, ty))
    }

    /// Whether a list parameter was proven to use a borrowed slice carrier.
    pub(super) fn param_is_inferred_slice_borrow(&self, def_id: DefId, ty: TypeId) -> bool {
        self.inferred_borrowed_slices
            .borrow()
            .contains(&(def_id, ty))
    }

    pub(super) fn binding_is_parameter(&self, def_id: DefId) -> bool {
        self.binding_param_modes
            .borrow()
            .contains_key(&self.emitted_binding_def(def_id))
    }

    /// Whether a module-level const emits as a `LazyLock` static.
    pub(super) fn const_item_is_lazy(&self, def_id: DefId) -> bool {
        self.lazy_const_defs.contains(&def_id)
    }

    pub(super) fn uses_shared_collection_handles(&self) -> bool {
        if let Some(enabled) = self.shared_collection_handles.get() {
            return enabled;
        }
        let Some(types) = self.types else {
            return false;
        };
        let alias_needs_shared_storage = self.alias_bind_sources.keys().any(|def_id| {
            self.binding_type(*def_id).is_some_and(|ty| {
                let (_, payload) = types.peel_access_marker(ty);
                crate::type_shape::type_id_is_shared_collection(payload, types)
            })
        });
        let enabled =
            alias_needs_shared_storage || has_read_modify_write_map_store(self.hir, types);
        self.shared_collection_handles.set(Some(enabled));
        enabled
    }

    /// True when this binding is an explicit `mut` place alias. Its bind
    /// borrows the source mutably even when no later statement writes through
    /// it, so an owned receiver source must be bound with `mut self`.
    pub(super) fn local_is_explicit_mut_alias(&self, def_id: DefId) -> bool {
        let Some(types) = self.types else {
            return false;
        };
        let Some(ty) = self.binding_type(def_id) else {
            return false;
        };
        self.alias_bind_sources.contains_key(&def_id)
            && types.peel_access_marker(ty).0 == Some(radix_types::AccessMarker::Mut)
    }

    /// The borrowed source for a place-alias bind (MU-1 aliasing on bind).
    pub(super) fn local_alias_bind_source(&self, def_id: DefId) -> Option<DefId> {
        if self.alias_emits_as_root(def_id).is_some() {
            return None;
        }
        self.alias_bind_sources.get(&def_id).copied()
    }

    /// A same-payload, unprojected alias with no rebind emits no carrier: all
    /// of its uses name the root binding. Shared captures retain their cell
    /// representation and therefore do not use this redirect.
    pub(super) fn alias_emits_as_root(&self, def_id: DefId) -> Option<DefId> {
        if !self.root_renamed_aliases.contains(&def_id) {
            return None;
        }
        let root = self.alias_bind_root(def_id);
        let captures = self.shared_captures.borrow();
        (!captures.contains_key(&def_id) && !captures.contains_key(&root)).then_some(root)
    }

    /// The binding identity used by Rust emission for an eligible alias.
    pub(super) fn emitted_binding_def(&self, def_id: DefId) -> DefId {
        self.alias_emits_as_root(def_id).unwrap_or(def_id)
    }

    /// Replace the tensor-loop access binding in the current expression-emission scope.
    pub(super) fn replace_tensor_loop_access_bindings(
        &self,
        bindings: Option<TensorLoopAccessBindings>,
    ) -> Option<TensorLoopAccessBindings> {
        std::mem::replace(
            &mut *self.tensor_loop_access_bindings.borrow_mut(),
            bindings,
        )
    }

    /// Record a list/index proof for the duration of a range loop body.
    pub(super) fn push_range_list_index_binding(&self, list: DefId, index: DefId) {
        self.range_list_index_bindings
            .borrow_mut()
            .push((list, index));
    }

    /// Remove the most recently installed range/list proof.
    pub(super) fn pop_range_list_index_binding(&self) {
        self.range_list_index_bindings.borrow_mut().pop();
    }

    /// Record the interval a range walk may bind for the duration of its body.
    pub(super) fn push_range_binder_interval(
        &self,
        binder: DefId,
        interval: crate::expr::exact_int_range::Interval,
    ) {
        self.range_binder_intervals
            .borrow_mut()
            .push((binder, interval));
    }

    /// Remove the most recently installed range-binder interval.
    pub(super) fn pop_range_binder_interval(&self) {
        self.range_binder_intervals.borrow_mut().pop();
    }

    /// The active range-binder intervals, borrowed for one proof.
    pub(super) fn loop_binder_intervals(
        &self,
    ) -> std::cell::Ref<'_, Vec<(DefId, crate::expr::exact_int_range::Interval)>> {
        self.range_binder_intervals.borrow()
    }

    /// Record the index fact a range walk proves for its body.
    pub(super) fn push_range_index_fact(&self, fact: crate::expr::RangeIndexFact) {
        self.range_index_facts.borrow_mut().push(fact);
    }

    /// Remove the most recently installed range index fact.
    pub(super) fn pop_range_index_fact(&self) {
        self.range_index_facts.borrow_mut().pop();
    }

    /// The nearest active range index fact for `binder`.
    pub(super) fn range_index_fact(&self, binder: DefId) -> Option<crate::expr::RangeIndexFact> {
        self.range_index_facts
            .borrow()
            .iter()
            .rev()
            .find(|fact| fact.binder == binder)
            .copied()
    }

    /// Install the pre-scanned read bases of one loop body.
    pub(super) fn push_read_base_scope(
        &self,
        bases: FxHashMap<(DefId, Vec<radix_hir::HirId>), String>,
    ) {
        self.read_base_scopes.borrow_mut().push(bases);
    }

    /// Remove the most recently installed read-base scope.
    pub(super) fn pop_read_base_scope(&self) {
        self.read_base_scopes.borrow_mut().pop();
    }

    /// The base binding for `root` and a read's invariant prefix.
    pub(super) fn read_base_name(
        &self,
        root: DefId,
        prefix: &[radix_hir::HirId],
    ) -> Option<String> {
        self.read_base_scopes
            .borrow()
            .iter()
            .rev()
            .find_map(|scope| scope.get(&(root, prefix.to_vec())).cloned())
    }

    /// Whether this exact list path and loop-index path are covered by an
    /// active, conservatively admitted list-length range proof.
    pub(super) fn range_list_index_is_proven(
        &self,
        object: &HirExpression,
        index: &HirExpression,
    ) -> bool {
        let (HirExpressionKind::Path(list), HirExpressionKind::Path(index)) =
            (&object.kind, &index.kind)
        else {
            return false;
        };
        self.range_list_index_bindings
            .borrow()
            .iter()
            .rev()
            .any(|proof| proof == &(*list, *index))
    }

    /// Resolve a direct tensor place through the active loop access binding.
    pub(super) fn tensor_loop_access_binding(
        &self,
        object: &HirExpression,
    ) -> Option<(TensorLoopAccessRole, String)> {
        let active = self.tensor_loop_access_bindings.borrow();
        let bindings = active.as_ref()?;
        let role = bindings.role_for(self, object)?;
        Some((role, bindings.access_for(self, object)))
    }

    /// The active range body's certificate for this particular index node.
    pub(super) fn tensor_loop_index_proof(
        &self,
        index: &HirExpression,
    ) -> Option<crate::expr::TensorLoopIndexProof> {
        self.tensor_loop_access_bindings
            .borrow()
            .as_ref()?
            .index_proof(index)
    }

    /// The plain-slice body's per-iteration row-major linear binding, when a
    /// kernel lane-set body installed one (§5.1: proven own-coordinate
    /// accesses address their slot slices through it).
    pub(super) fn tensor_loop_plain_linear(&self) -> Option<String> {
        self.tensor_loop_access_bindings
            .borrow()
            .as_ref()?
            .plain_linear()
            .map(str::to_owned)
    }

    /// The active range body's per-row plain slices, when an admitted
    /// rank-two range body installed the rows addressing.
    pub(super) fn tensor_loop_rows(&self) -> Option<RowSlices> {
        self.tensor_loop_access_bindings
            .borrow()
            .as_ref()?
            .rows()
            .cloned()
    }

    /// Whether a bind is an optional-container alias the Rust carrier cannot
    /// represent (see `unsupported_optional_alias_binds`).
    pub(super) fn unsupported_optional_alias_bind(&self, def_id: DefId) -> bool {
        self.unsupported_optional_alias_binds.contains(&def_id)
    }

    /// Whether a projected or contract alias overlaps a later access to its root.
    pub(super) fn unsupported_alias_conflict(&self, def_id: DefId) -> bool {
        self.unsupported_alias_conflicts.contains(&def_id)
    }

    /// Why a rebound alias class member has no shared `Rc<RefCell<…>>` carrier.
    pub(super) fn unsupported_rebound_alias(
        &self,
        def_id: DefId,
    ) -> Option<&mutable_borrowed_locals::ReboundAliasRefusal> {
        self.unsupported_rebound_aliases.get(&def_id)
    }

    /// Whether an alias chain includes a field/index projection, whose
    /// containing root is insufficient to identify the projected place.
    pub(super) fn alias_bind_has_projected_source(&self, def_id: DefId) -> bool {
        let mut current = def_id;
        for _ in 0..=self.alias_bind_sources.len() {
            if self.projected_alias_binds.contains(&current) {
                return true;
            }
            match self.alias_bind_sources.get(&current) {
                Some(source) if *source != current => current = *source,
                _ => return false,
            }
        }
        false
    }

    /// The binding a place ultimately writes through: an alias-bind local
    /// resolves (transitively) to the root of its source place.
    pub(super) fn alias_bind_root(&self, def_id: DefId) -> DefId {
        let mut current = def_id;
        for _ in 0..=self.alias_bind_sources.len() {
            match self.alias_bind_sources.get(&current) {
                Some(source) if *source != current => current = *source,
                _ => break,
            }
        }
        current
    }

    /// An unmarked alias path may read through its canonical owner instead of
    /// keeping a Rust alias carrier live. Eligible aliases are handled by the
    /// root-binding representation; other aliases retain this legacy fallback.
    pub(super) fn local_alias_read_root(&self, def_id: DefId) -> Option<DefId> {
        if self.alias_emits_as_root(def_id).is_some()
            || !self.alias_bind_sources.contains_key(&def_id)
            || self.alias_bind_has_projected_source(def_id)
            || !self.local_requires_mutable_binding(def_id)
        {
            return None;
        }
        let types = self.types?;
        let ty = self.binding_type(def_id)?;
        let (marker, payload) = types.peel_access_marker(ty);
        if marker == Some(radix_types::AccessMarker::Mut)
            || matches!(
                types.get(payload),
                radix_types::Type::Array(_)
                    | radix_types::Type::BoundedArray { .. }
                    | radix_types::Type::RangedArray { .. }
                    | radix_types::Type::Option(_)
                    | radix_types::Type::Map(_, _)
                    | radix_types::Type::Set(_)
                    | radix_types::Type::Tensor(..)
                    | radix_types::Type::Sparse(..)
            )
        {
            return None;
        }
        Some(self.alias_bind_root(def_id))
    }

    pub(super) fn local_requires_mutable_binding(&self, def_id: DefId) -> bool {
        self.mutable_borrowed_locals
            .contains(&self.emitted_binding_def(def_id))
    }

    pub(super) fn live_tuus_cursor_payload(&self, def_id: DefId) -> Option<TypeId> {
        self.live_tuus_cursor_locals.borrow().get(&def_id).copied()
    }

    pub(super) fn live_tuus_cursor_payload_by_generated_name(
        &self,
        def_id: DefId,
    ) -> Option<TypeId> {
        let name = self.resolve_def(def_id);
        self.live_tuus_cursor_by_name.borrow().get(name).copied()
    }

    pub(super) fn function_param_count(&self, def_id: DefId) -> Option<usize> {
        self.function_params(def_id).map(<[_]>::len)
    }

    pub(super) fn function_params(&self, def_id: DefId) -> Option<&[FunctionParamInfo<'a>]> {
        self.function_params
            .get(&def_id)
            .or_else(|| self.imported_function_params.get(&def_id))
            .map(Vec::as_slice)
    }

    pub(super) fn rust_call_generic_map_layout(
        &self,
        callee: Option<DefId>,
        types: &TypeTable,
    ) -> (usize, usize) {
        if let Some(function) = callee.and_then(|def_id| self.hir_function(def_id)) {
            let mut signature_tys: Vec<_> = function.params.iter().map(|param| param.ty).collect();
            signature_tys.extend(function.ret_ty);
            return (
                function
                    .type_params
                    .iter()
                    .filter(|param| param.kind == GenericParamKind::Type)
                    .count(),
                crate::types::generic_map_hasher_keys(&signature_tys, types).len(),
            );
        }

        let Some(params) = callee.and_then(|def_id| self.function_params(def_id)) else {
            return (0, 0);
        };
        let Some(generics) = params.first().map(|param| &param.generics) else {
            return (0, 0);
        };
        let mut signature_tys = params.iter().map(|param| param.ty).collect::<Vec<_>>();
        signature_tys.extend(generics.ret);
        (
            generics.own.len(),
            crate::types::generic_map_hasher_keys(&signature_tys, types).len(),
        )
    }

    /// Type arguments that belong on generated Rust turbofish.
    ///
    /// Size arguments are retained only when their declarations emit Rust
    /// const-generic slots. Tensor-only shape parameters are erased by the
    /// dynamic tensor carrier and must stay absent from the call-site turbofish.
    pub(super) fn rust_call_type_args(
        &self,
        callee: Option<DefId>,
        type_args: &[TypeId],
        types: &TypeTable,
    ) -> Vec<TypeId> {
        let is_explicit_size = |ty| match types.get(ty) {
            Type::Param(name) => {
                radix_types::parse_explicit_size(self.resolve_symbol(*name)).is_some()
            }
            _ => false,
        };
        let is_explicit_policy = |ty| match types.get(ty) {
            Type::Param(name) => {
                radix_types::parse_explicit_policy(self.resolve_symbol(*name)).is_some()
            }
            _ => false,
        };

        if let Some(function) = callee
            .and_then(|def_id| self.hir_function(def_id))
            .filter(|function| function.type_params.len() == type_args.len())
        {
            let mut signature_tys: Vec<_> = function.params.iter().map(|param| param.ty).collect();
            signature_tys.extend(function.ret_ty);
            let emitted_sizes = crate::decl::emitted_size_params(
                self,
                &function.type_params,
                &signature_tys,
                types,
            )
            .iter()
            .map(|param| param.def_id)
            .collect::<FxHashSet<_>>();
            let mut rust_args = Vec::new();
            for kind in [GenericParamKind::Type, GenericParamKind::Size] {
                for (param, argument) in function.type_params.iter().zip(type_args.iter().copied())
                {
                    if param.kind == kind
                        && (kind == GenericParamKind::Type || emitted_sizes.contains(&param.def_id))
                    {
                        rust_args.push(argument);
                    }
                }
            }
            return rust_args;
        }

        // Imported functions do not have a local HIR item, but their generic
        // declarations and signature types are carried by FunctionParamInfo.
        let Some(params) = callee.and_then(|def_id| self.function_params(def_id)) else {
            return type_args
                .iter()
                .copied()
                .filter(|ty| !is_explicit_size(*ty) && !is_explicit_policy(*ty))
                .collect();
        };
        let Some(generics) = params.first().map(|param| &param.generics) else {
            return type_args
                .iter()
                .copied()
                .filter(|ty| !is_explicit_size(*ty) && !is_explicit_policy(*ty))
                .collect();
        };
        let emitted_sizes = self.imported_emitted_size_names(params, generics, types);
        let mut explicit_size_index = 0;
        type_args
            .iter()
            .copied()
            .filter_map(|ty| {
                if !is_explicit_size(ty) {
                    return Some(ty);
                }
                let index = explicit_size_index;
                explicit_size_index += 1;
                let declared = generics.sizes.get(index)?;
                emitted_sizes.contains(declared).then_some(ty)
            })
            .collect()
    }

    fn imported_emitted_size_names(
        &self,
        params: &[FunctionParamInfo<'_>],
        generics: &CallableGenerics,
        types: &TypeTable,
    ) -> FxHashSet<Symbol> {
        let mut signature_tys = params.iter().map(|param| param.ty).collect::<Vec<_>>();
        if let Some(ret) = generics.ret {
            signature_tys.push(ret);
        }
        generics
            .sizes
            .iter()
            .copied()
            .filter(|size| {
                signature_tys.iter().all(|ty| {
                    !crate::vector_width::size_params_in_type_in_module(
                        self,
                        *ty,
                        types,
                        &mut FxHashSet::default(),
                    )
                    .contains(size)
                        || crate::types::plan_preserves_const_generics(self, *ty).unwrap_or(true)
                }) && signature_tys.iter().any(|ty| {
                    crate::vector_width::size_params_in_type_in_module(
                        self,
                        *ty,
                        types,
                        &mut FxHashSet::default(),
                    )
                    .contains(size)
                })
            })
            .collect()
    }

    /// A fixed-capacity list `ref` erases capacity from its Rust slice carrier.
    /// Spell the const arguments from the checked call row instead of counting
    /// on rustc to infer them from the argument type.
    pub(super) fn rust_fixed_list_view_call_type_args(
        &self,
        callee: DefId,
        call: radix_hir::HirId,
        types: &TypeTable,
    ) -> Option<(Vec<String>, usize)> {
        let params = self.function_params(callee)?;
        let generics = &params.first()?.generics;
        let symbolic_list_view = params.iter().any(|param| {
            let (marker, payload) = types.peel_access_marker(param.ty);
            let borrowed = marker == Some(radix_types::AccessMarker::Ref)
                || marker.is_none() && param.inferred_borrow.unwrap_or_else(|| self.param_is_inferred_borrow(param.def_id, param.ty));
            borrowed && matches!(types.get(payload), Type::BoundedBytes { capacity } | Type::BoundedArray { capacity, .. }
                    if !matches!(types.get_index(*capacity), radix_types::IndexExpr::Literal(_)))
        });
        if !symbolic_list_view || generics.sizes.is_empty() {
            return None;
        }
        let size_names = if let Some(function) = self.hir_function(callee) {
            let mut signature_tys: Vec<_> = params.iter().map(|param| param.ty).collect();
            signature_tys.extend(function.ret_ty);
            crate::decl::emitted_size_params(self, &function.type_params, &signature_tys, types)
                .into_iter()
                .map(|param| param.name)
                .collect()
        } else {
            self.imported_emitted_size_names(params, generics, types)
        };
        if size_names.is_empty() {
            return None;
        }
        let row = radix_types::find_resolved_generic_call(
            &types.resolved_generic_calls,
            Some(callee),
            call,
        )?;
        let witness = |name| {
            row.bindings
                .iter()
                .find(|binding| binding.name == name)
                .map(|binding| binding.witness)
        };
        let mut result = Vec::new();
        for &name in &*generics.own {
            if let radix_types::GenericWitness::Type(ty) = witness(name)? {
                result.push(crate::types::type_arg_to_rust(self, ty, types));
            }
        }
        let type_count = result.len();
        for &name in generics
            .sizes
            .iter()
            .filter(|name| size_names.contains(name))
        {
            let radix_types::GenericWitness::Size(index) = witness(name)? else {
                return None;
            };
            let arg = match types.get_index(index) {
                radix_types::IndexExpr::Param(name) => self.resolve_symbol(*name).to_owned(),
                _ => radix_types::evaluate_index_dimension(index, types)
                    .ok()??
                    .to_string(),
            };
            result.push(arg);
        }
        Some((result, type_count))
    }

    pub fn set_imported_function_params(&mut self, params: ImportedFunctionParams<'a>) {
        self.imported_function_params = params;
        for param in self
            .imported_function_params
            .values()
            .flat_map(|params| params.iter())
        {
            if param.optional && param.default.is_none() && param.default_literal.is_none() {
                self.option_param_defs.insert(param.def_id);
            }
        }
    }

    pub fn set_gpu_builtins(&mut self, gpu_builtins: &[(DefId, GpuBuiltin)]) {
        self.gpu_builtins = gpu_builtins.iter().copied().collect();
    }

    pub fn set_imported_namespace_info(&mut self, info: ImportedNamespaceInfo<'a>) {
        self.imported_word_policy_params = info.word_policy_params;
        self.imported_namespace_modules = info.modules;
        self.imported_namespace_function_params = info.function_params;
        self.imported_namespace_function_effects = info.function_effects;
        self.imported_namespace_exports = info.exports;
        self.imported_member_canonical = info.canonical_members;
        if let Some(types) = self.types {
            let interner = self.interner();
            self.word_policy_params = radix_hir::module_word_policy_params(
                self.hir,
                types,
                interner,
                |namespace_def, member| {
                    let surface = interner.resolve(member);
                    let canonical = self.imported_member_canonical(namespace_def, surface);
                    self.imported_word_policy_params
                        .get(&(namespace_def, canonical.to_owned()))
                        .or_else(|| {
                            self.imported_word_policy_params
                                .get(&(namespace_def, surface.to_owned()))
                        })
                        .map(Vec::as_slice)
                },
            );
        }
        self.imported_namespace_type_paths = info.type_paths;
        self.imported_struct_methods = info.struct_methods;
        self.imported_interface_methods = info.interface_methods;
        self.imported_failable_method_defs = info.failable_method_defs;
        self.imported_async_method_defs = info.async_method_defs;
        self.imported_method_return_types = info.method_return_types;
        self.imported_method_err_types = info.method_err_types;
        self.imported_method_params = info.method_params;
        for (def_id, variant) in info.enum_variants {
            self.shared_fields
                .entry(variant.enum_def)
                .or_insert_with(|| variant.commune_fields.clone());
            self.variant_info.entry(def_id).or_insert(VariantInfo {
                enum_def: variant.enum_def,
                variant_def: def_id,
                fields: variant.fields,
                field_types: variant.field_types,
            });
        }
        self.struct_fields
            .extend(info.struct_fields.into_iter().map(|(def_id, fields)| {
                (
                    def_id,
                    fields
                        .into_iter()
                        .map(|field| StructFieldInfo {
                            name: field.name,
                            ty: field.ty,
                            sponte: field.optional,
                            shared: false,
                            type_params: field.type_params,
                            init: field.init.map(Cow::Owned),
                            annotations: &[],
                        })
                        .collect(),
                )
            }));
        for param in self
            .imported_namespace_function_params
            .values()
            .flat_map(|params| params.iter())
        {
            if param.optional && param.default.is_none() && param.default_literal.is_none() {
                self.option_param_defs.insert(param.def_id);
            }
        }
        self.recompute_boxed_fields();
        self.rebuild_namespace_indexes();
    }

    /// Supply imported nominal paths to the package adapter's temporary
    /// tensor-policy identity renderer.
    pub fn set_imported_namespace_type_paths(&mut self, paths: ImportedNamespaceTypePaths) {
        self.imported_namespace_type_paths = paths;
    }

    /// Recompute the recursive-field boxing set over every known struct and
    /// variant (local and imported), so consumers agree with the declaring
    /// module's carrier.
    fn recompute_boxed_fields(&mut self) {
        use crate::recursive_fields::FieldEdge;
        let Some(types) = self.types else {
            return;
        };
        let node_of = |owner: DefId| {
            self.variant_info
                .get(&owner)
                .map_or(owner, |variant| variant.enum_def)
        };
        let mut edges = Vec::new();
        for (owner, fields) in &self.struct_fields {
            for field in fields {
                edges.push(FieldEdge {
                    owner: *owner,
                    node: node_of(*owner),
                    name: field.name,
                    ty: field.ty,
                    sponte: field.sponte,
                });
            }
        }
        for (owner, variant) in &self.variant_info {
            if self.struct_fields.contains_key(owner) {
                continue;
            }
            for (name, ty) in variant.fields.iter().zip(&variant.field_types) {
                edges.push(FieldEdge {
                    owner: *owner,
                    node: variant.enum_def,
                    name: *name,
                    ty: *ty,
                    sponte: false,
                });
            }
        }
        self.boxed_fields = crate::recursive_fields::boxed_fields(&edges, types);
    }

    /// Boxed carrier of a field that closes a type cycle (D12.2), keyed by
    /// its storage owner (struct or variant `DefId`).
    pub(super) fn boxed_field(
        &self,
        owner: DefId,
        field: Symbol,
    ) -> Option<crate::recursive_fields::BoxedField> {
        self.boxed_fields.get(&(owner, field)).copied()
    }

    /// Precompute the library-item reverse index and unique library type paths.
    fn rebuild_library_indexes(&mut self) {
        let mut by_identity: FxHashMap<LibraryIdentity, FxHashMap<String, DefId>> =
            FxHashMap::default();
        for (&def_id, item) in &self.libraries.items {
            by_identity
                .entry(item.identity.clone())
                .or_default()
                .insert(item.exported_name.clone(), def_id);
        }
        self.library_item_by_identity_name = by_identity;

        let mut by_module_path: FxHashMap<Vec<String>, FxHashMap<String, DefId>> =
            FxHashMap::default();
        for (&def_id, item) in &self.libraries.items {
            by_module_path
                .entry(item.identity.module_path.clone())
                .or_default()
                .insert(item.exported_name.clone(), def_id);
        }
        self.library_item_by_module_path = by_module_path;

        let mut path_candidates: FxHashMap<String, Option<String>> = FxHashMap::default();
        for item in self.libraries.items.values() {
            if !matches!(
                item.kind,
                LibraryItemKind::Struct | LibraryItemKind::Enum | LibraryItemKind::TypeAlias
            ) {
                continue;
            }
            let path = item.rust_runtime_type.clone().unwrap_or_else(|| {
                let mut path = String::from("crate");
                for segment in &item.identity.module_path {
                    path.push_str("::");
                    path.push_str(segment);
                }
                path.push_str("::");
                path.push_str(&item.exported_name);
                path
            });
            match path_candidates.entry(item.exported_name.clone()) {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(Some(path));
                }
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    *entry.get_mut() = None;
                }
            }
        }
        self.unique_library_type_path_by_name = path_candidates
            .into_iter()
            .filter_map(|(name, path)| path.map(|path| (name, path)))
            .collect();
    }

    /// Precompute namespace unique/name indexes after import info lands.
    fn rebuild_namespace_indexes(&mut self) {
        let mut by_generated: FxHashMap<String, FxHashMap<String, Vec<FunctionParamInfo<'a>>>> =
            FxHashMap::default();
        for ((binding_def, member), params) in &self.imported_namespace_function_params {
            if !self.can_resolve_def(*binding_def) {
                continue;
            }
            let ns_name = self.resolve_def(*binding_def).to_owned();
            by_generated
                .entry(ns_name)
                .or_default()
                .entry(member.clone())
                .or_insert_with(|| params.clone());
        }
        self.ns_fn_params_by_generated_name = by_generated;

        let mut member_counts: FxHashMap<&str, usize> = FxHashMap::default();
        for (_, member) in self.imported_namespace_function_params.keys() {
            *member_counts.entry(member.as_str()).or_insert(0) += 1;
        }
        let mut unique_params: FxHashMap<String, Vec<FunctionParamInfo<'a>>> = FxHashMap::default();
        for ((_, member), params) in &self.imported_namespace_function_params {
            if member_counts.get(member.as_str()).copied() == Some(1) {
                unique_params.insert(member.clone(), params.clone());
            }
        }
        self.unique_ns_fn_params_by_name = unique_params;

        let mut type_path_candidates: FxHashMap<String, Option<String>> = FxHashMap::default();
        for path in self.imported_namespace_type_paths.values() {
            let Some(last) = path.rsplit("::").next() else {
                continue;
            };
            match type_path_candidates.entry(last.to_owned()) {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(Some(path.clone()));
                }
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    *entry.get_mut() = None;
                }
            }
        }
        self.unique_ns_type_path_by_name = type_path_candidates
            .into_iter()
            .filter_map(|(name, path)| path.map(|path| (name, path)))
            .collect();

        let mut module_path_candidates: FxHashMap<String, Option<String>> = FxHashMap::default();
        for (namespace_def_id, module) in &self.imported_namespace_modules {
            let Some(members) = self.imported_namespace_exports.get(namespace_def_id) else {
                continue;
            };
            for name in members {
                let mut path = String::from("crate");
                for segment in module {
                    path.push_str("::");
                    path.push_str(segment);
                }
                path.push_str("::");
                path.push_str(name);
                match module_path_candidates.entry(name.clone()) {
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(Some(path));
                    }
                    std::collections::hash_map::Entry::Occupied(mut entry) => {
                        *entry.get_mut() = None;
                    }
                }
            }
        }
        self.unique_ns_module_type_path_by_name = module_path_candidates
            .into_iter()
            .filter_map(|(name, path)| path.map(|path| (name, path)))
            .collect();

        let mut ns_def_candidates: FxHashMap<String, Option<DefId>> = FxHashMap::default();
        for &namespace_def_id in self.imported_namespace_modules.keys() {
            if !self.can_resolve_def(namespace_def_id) {
                continue;
            }
            let ns_name = self.resolve_def(namespace_def_id).to_owned();
            match ns_def_candidates.entry(ns_name) {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(Some(namespace_def_id));
                }
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    *entry.get_mut() = None;
                }
            }
        }
        self.unique_ns_def_by_generated_name = ns_def_candidates
            .into_iter()
            .filter_map(|(name, def_id)| def_id.map(|def_id| (name, def_id)))
            .collect();
    }

    pub(super) fn imported_namespace_module(&self, def_id: DefId) -> Option<&[String]> {
        self.imported_namespace_modules
            .get(&def_id)
            .map(Vec::as_slice)
    }

    /// Install the `norma:console` sink constants this unit writes through by
    /// module path, so their sink writes spell a raw stdout/stderr write.
    pub fn set_console_sinks(&mut self, sinks: FxHashMap<(DefId, Symbol), ConsoleSink>) {
        self.console_sinks = sinks;
    }

    /// The console sink a `console.out`/`console.err` reference names, when
    /// the module dispatch seam installed one for it.
    pub(crate) fn console_sink(&self, expr: &radix_hir::HirExpression) -> Option<ConsoleSink> {
        let radix_hir::HirExpressionKind::Field(object, member) = &expr.kind else {
            return None;
        };
        let radix_hir::HirExpressionKind::Path(module) = &object.kind else {
            return None;
        };
        self.console_sinks.get(&(*module, *member)).copied()
    }

    /// Resolve the imported namespace binding for a method-call receiver.
    ///
    /// The HIR Path `DefId` is the nearest value binding. A local parameter can
    /// therefore shadow the import while typecheck still treats `name.member`
    /// as a namespace call (it looks up the namespace by source spelling).
    /// Namespace facts stay keyed by the import `DefId`; recover that identity
    /// when the member is an export of the uniquely named imported namespace.
    pub(super) fn imported_namespace_identity(
        &self,
        receiver_def: DefId,
        member: &str,
    ) -> Option<DefId> {
        if self.imported_namespace_modules.contains_key(&receiver_def) {
            return Some(receiver_def);
        }
        let ns_def = self.imported_namespace_def_by_generated_name(receiver_def)?;
        self.namespace_exports_function(ns_def, member)
            .then_some(ns_def)
    }

    fn imported_namespace_def_by_generated_name(&self, receiver_def: DefId) -> Option<DefId> {
        if !self.can_resolve_def(receiver_def) {
            return None;
        }
        // A binding receiver emits under its prefixed name (`p_shape`), while
        // the namespace table is keyed by the source spelling of the import.
        // Look the receiver up by its source name so a shadowing parameter or
        // local does not hide the imported namespace identity.
        if let Ok(name) = self.names.resolve_def(receiver_def) {
            let key = crate::ident::rust_ident(name);
            return self
                .unique_ns_def_by_generated_name
                .get(key.as_ref())
                .copied();
        }
        // Library and imported-type defs are not catalog bindings; the
        // generated-name path is their only spelling.
        let name = self.resolve_def(receiver_def);
        self.unique_ns_def_by_generated_name.get(name).copied()
    }

    fn namespace_exports_function(&self, ns_def: DefId, member: &str) -> bool {
        self.namespace_member_has_function_facts(ns_def, member)
            || self
                .imported_namespace_exports
                .get(&ns_def)
                .is_some_and(|members| {
                    let canonical = self.imported_member_canonical(ns_def, member);
                    members.contains(member) || members.contains(canonical)
                })
    }

    /// Whether an imported namespace member is a function (not a const or type).
    pub(super) fn imported_namespace_member_is_function(
        &self,
        ns_def: DefId,
        member: &str,
    ) -> bool {
        self.namespace_member_has_function_facts(ns_def, member)
    }

    fn namespace_member_has_function_facts(&self, ns_def: DefId, member: &str) -> bool {
        let canonical = self.imported_member_canonical(ns_def, member);
        self.imported_namespace_function_params
            .contains_key(&(ns_def, member.to_owned()))
            || (canonical != member
                && self
                    .imported_namespace_function_params
                    .contains_key(&(ns_def, canonical.to_owned())))
            || self
                .imported_namespace_function_effects
                .contains_key(&(ns_def, member.to_owned()))
            || (canonical != member
                && self
                    .imported_namespace_function_effects
                    .contains_key(&(ns_def, canonical.to_owned())))
    }

    pub(super) fn imported_namespace_function_params(
        &self,
        namespace_def_id: DefId,
        member_path: &str,
    ) -> Option<&[FunctionParamInfo<'a>]> {
        self.imported_namespace_function_params
            .get(&(namespace_def_id, member_path.to_owned()))
            .map(Vec::as_slice)
    }

    pub(super) fn imported_namespace_function_effects(
        &self,
        namespace_def_id: DefId,
        member_path: &str,
    ) -> Option<ImportedNamespaceFunctionEffects> {
        self.imported_namespace_function_effects
            .get(&(namespace_def_id, member_path.to_owned()))
            .copied()
    }

    pub(super) fn imported_namespace_function_params_by_generated_name(
        &self,
        namespace_def_id: DefId,
        member_path: &str,
    ) -> Option<&[FunctionParamInfo<'a>]> {
        let namespace_name = self.resolve_def(namespace_def_id);
        self.ns_fn_params_by_generated_name
            .get(namespace_name)?
            .get(member_path)
            .map(Vec::as_slice)
    }

    pub(super) fn unique_imported_namespace_function_params(
        &self,
        member_path: &str,
    ) -> Option<&[FunctionParamInfo<'a>]> {
        self.unique_ns_fn_params_by_name
            .get(member_path)
            .map(Vec::as_slice)
    }

    pub(super) fn imported_member_canonical<'s>(
        &'s self,
        namespace_def_id: DefId,
        surface: &'s str,
    ) -> &'s str {
        self.imported_member_canonical
            .get(&namespace_def_id)
            .and_then(|map| map.get(surface))
            .map_or(surface, String::as_str)
    }

    pub(super) fn imported_namespace_exports_member(
        &self,
        namespace_def_id: DefId,
        member_path: &str,
    ) -> bool {
        let member = member_path.split('.').next().unwrap_or(member_path);
        let canonical = self.imported_member_canonical(namespace_def_id, member);
        self.imported_namespace_exports
            .get(&namespace_def_id)
            .is_none_or(|members| {
                members.contains(member)
                    || members.contains(canonical)
                    || self.canonical_member_installed(namespace_def_id, member)
            })
    }

    pub(super) fn imported_namespace_type_path(&self, def_id: DefId) -> Option<&str> {
        self.imported_namespace_type_paths
            .get(&def_id)
            .map(String::as_str)
    }

    pub(super) fn rust_type_path_for_def(&self, def_id: DefId) -> String {
        // Check the cross-file side-channel before resolve_def. For imported
        // nominal types (structs/enums/interfaces from sibling files), the
        // DefId is importer-local and was registered in type_paths during
        // build_local_import_namespaces. resolve_def would fail on these
        // because the NameCatalog only walks the current file's HIR.
        if let Some(path) = self.imported_namespace_type_path(def_id) {
            return path.to_owned();
        }
        let name = self.resolve_def(def_id);
        self.unique_imported_namespace_type_path_by_name(name)
            .or_else(|| self.unique_imported_namespace_module_type_path_by_name(name))
            .or_else(|| self.unique_library_type_path_by_name(name))
            .map_or_else(|| name.to_owned(), str::to_owned)
    }

    fn unique_imported_namespace_type_path_by_name(&self, name: &str) -> Option<&str> {
        self.unique_ns_type_path_by_name
            .get(name)
            .map(String::as_str)
    }

    fn unique_imported_namespace_module_type_path_by_name(&self, name: &str) -> Option<&str> {
        self.unique_ns_module_type_path_by_name
            .get(name)
            .map(String::as_str)
    }

    fn unique_library_type_path_by_name(&self, name: &str) -> Option<&str> {
        self.unique_library_type_path_by_name
            .get(name)
            .map(String::as_str)
    }

    pub(super) fn library_reexport_namespace(
        &self,
        parent_def_id: DefId,
        child_name: &str,
    ) -> Option<&str> {
        self.libraries
            .reexports
            .get(&(parent_def_id, child_name.to_owned()))
            .map(String::as_str)
    }

    pub(super) fn is_library_binding(&self, def_id: DefId) -> bool {
        self.libraries.bindings.contains_key(&def_id)
    }

    pub(super) fn library_exports_member(&self, def_id: DefId, member_path: &str) -> bool {
        let member = member_path.split('.').next().unwrap_or(member_path);
        let canonical = self.imported_member_canonical(def_id, member);
        self.libraries.exports.get(&def_id).is_none_or(|members| {
            members.contains(member)
                || members.contains(canonical)
                || self.canonical_member_installed(def_id, member)
        })
    }

    fn canonical_member_installed(&self, def_id: DefId, member: &str) -> bool {
        self.imported_member_canonical
            .get(&def_id)
            .is_some_and(|map| map.values().any(|canonical| canonical == member))
    }

    pub(super) fn library_item_def_id(
        &self,
        binding_def_id: DefId,
        member_path: &str,
    ) -> Option<DefId> {
        let binding = self.libraries.bindings.get(&binding_def_id)?;
        let by_name = self.library_item_by_identity_name.get(&binding.identity)?;
        by_name.get(member_path).copied().or_else(|| {
            let canonical = self.imported_member_canonical(binding_def_id, member_path);
            (canonical != member_path)
                .then(|| by_name.get(canonical).copied())
                .flatten()
        })
    }

    /// Resolve an in-crate library item by its emitted module path and member
    /// name; `None` when no item matches. The corpus single-file emission
    /// registers items without a binding `DefId`, so namespace call sites fall
    /// back to this index to learn the callee's codegen facts.
    pub(super) fn library_item_def_by_module_path(
        &self,
        module_path: &[String],
        member_path: &str,
    ) -> Option<DefId> {
        let by_name = self.library_item_by_module_path.get(module_path)?;
        by_name.get(member_path).copied()
    }

    pub(super) fn library_runtime_call_path(
        &self,
        binding_def_id: DefId,
        member_path: &str,
    ) -> Option<&str> {
        let def_id = self.library_item_def_id(binding_def_id, member_path)?;
        self.libraries
            .items
            .get(&def_id)?
            .rust_runtime_type
            .as_deref()
    }

    pub(super) fn binding_stores_option(&self, def_id: DefId) -> bool {
        let def_id = self.emitted_binding_def(def_id);
        self.option_param_defs.contains(&def_id)
            || self.types.is_some_and(|types| {
                self.binding_type(def_id).is_some_and(|ty| {
                    let (_, payload) = types.peel_access_marker(ty);
                    matches!(types.get(payload), Type::Option(_))
                })
            })
    }

    pub(super) fn test_ignore_reason(&self, func: &HirFunction) -> Option<String> {
        let test = func.test.as_ref()?;
        if let Some(reason) = self.selection_ignore_reason(
            test,
            &self.test_selection.query,
            self.test_selection.has_solum_tests,
        ) {
            return Some(reason);
        }
        self.source_ignore_reason(test)
    }

    fn selection_ignore_reason(
        &self,
        test: &HirTestMetadata,
        query: &TestSelection,
        has_solum_tests: bool,
    ) -> Option<String> {
        if has_solum_tests
            && !test
                .modifiers
                .iter()
                .any(|modifier| matches!(modifier, HirTestModifier::Only))
        {
            return Some("faber: not selected by solum".to_owned());
        }

        if let Some(name) = query.name.as_deref()
            && self.resolve_symbol(test.name) != name
        {
            return Some(format!("faber: not selected by name {name}"));
        }

        if let Some(suite) = query.suite.as_deref()
            && self.test_suite_path(test) != suite
        {
            return Some(format!("faber: not selected by suite {suite}"));
        }

        if let Some(tag) = query.tag.as_deref()
            && !self.test_has_tag(test, tag)
        {
            return Some(format!("faber: not selected by tag {tag}"));
        }

        None
    }

    fn source_ignore_reason(&self, test: &HirTestMetadata) -> Option<String> {
        for modifier in &test.modifiers {
            match modifier {
                HirTestModifier::Skip(reason) => {
                    return Some(format!("faber: omitte - {}", self.resolve_symbol(*reason)));
                }
                HirTestModifier::Future(reason) => {
                    return Some(format!("faber: futurum - {}", self.resolve_symbol(*reason)));
                }
                _ => {}
            }
        }
        None
    }

    fn test_suite_path(&self, test: &HirTestMetadata) -> String {
        test.suite_path
            .iter()
            .map(|sym| self.resolve_symbol(*sym))
            .collect::<Vec<_>>()
            .join("/")
    }

    fn test_has_tag(&self, test: &HirTestMetadata, tag: &str) -> bool {
        test.modifiers
            .iter()
            .any(|modifier| matches!(modifier, HirTestModifier::Tag(value) if self.resolve_symbol(*value) == tag))
    }

    fn generate_item(
        &self,
        item: &HirItem,
        types: &TypeTable,
        writer: &mut CodeWriter,
        cli_program: Option<&radix_codegen_shared::cli_ir::CliProgram>,
        cli_args_type_prefix: &str,
        module_mode: bool,
    ) -> Result<(), CodegenError> {
        // Functions and methods start their own scope in `decl`; every other
        // item (field initialisers, constants) gets one here.
        let previous = self.begin_temp_scope(self.item_temp_scope(item));
        let result = self.generate_item_kind(
            item,
            types,
            writer,
            cli_program,
            cli_args_type_prefix,
            module_mode,
        );
        self.end_temp_scope(previous);
        result
    }

    fn generate_item_kind(
        &self,
        item: &HirItem,
        types: &TypeTable,
        writer: &mut CodeWriter,
        cli_program: Option<&radix_codegen_shared::cli_ir::CliProgram>,
        cli_args_type_prefix: &str,
        module_mode: bool,
    ) -> Result<(), CodegenError> {
        match &item.kind {
            HirItemKind::Function(func) => {
                if func.field_walk_template || self.should_elide_library_decl(item.def_id) {
                    return Ok(());
                }
                if let Some(command) = cli_program.and_then(|program| {
                    program.commands.iter().find(|command| {
                        command.module_path.is_none() && command.function_symbol == func.name
                    })
                }) {
                    let args_type = format!(
                        "{cli_args_type_prefix}{}",
                        crate::cli::command_args_struct_name(command)
                    );
                    crate::decl::generate_function_with_cli_args_type(
                        self,
                        item.def_id,
                        func,
                        types,
                        writer,
                        Some(&args_type),
                    )?;
                } else if module_mode {
                    crate::decl::generate_module_function(self, item.def_id, func, types, writer)?;
                } else {
                    crate::decl::generate_function(self, item.def_id, func, types, writer)?;
                }
            }
            HirItemKind::Struct(s) => {
                if self.imported_namespace_type_path(item.def_id).is_some() {
                    return Ok(());
                }
                if !self.should_elide_frame_builtin(item.def_id) {
                    crate::decl::generate_struct(self, item.def_id, s, types, writer)?;
                }
            }
            HirItemKind::Enum(e) => {
                if self.imported_namespace_type_path(item.def_id).is_some() {
                    return Ok(());
                }
                if !self.should_elide_frame_builtin(item.def_id) {
                    crate::decl::generate_enum(self, e, types, writer)?;
                }
            }
            HirItemKind::Interface(i) => {
                if self.imported_namespace_type_path(item.def_id).is_some() {
                    return Ok(());
                }
                if !self.should_elide_runtime_interface_decl(item.def_id) {
                    crate::decl::generate_trait(self, item.def_id, i, types, writer)?;
                }
            }
            HirItemKind::TypeAlias(a) => {
                if self.imported_namespace_type_path(item.def_id).is_some() {
                    return Ok(());
                }
                crate::decl::generate_type_alias(self, a, types, writer)?;
            }
            HirItemKind::Constant(c) => {
                crate::decl::generate_const(self, item.def_id, c, types, writer)?;
            }
            HirItemKind::Import(import) => {
                if let Some(target) = import.target {
                    return Err(CodegenError {
                        message: format!(
                            "Rust target-native import `{}` from `{}` is deferred",
                            self.resolve_symbol(target),
                            self.resolve_symbol(import.path)
                        ),
                        args: vec![
                            radix_diagnostics::DiagnosticArg::new(
                                "issue",
                                "rust_target_import_deferred",
                            ),
                            radix_diagnostics::DiagnosticArg::new(
                                "specifier",
                                self.resolve_symbol(import.path),
                            ),
                        ],
                    });
                }
                // EOT-2W: selective bindings lower to ordinary imported-value
                // `use` lines in the prelude. Fail closed when no Rust module
                // path can represent the import — a binding must never be
                // silently dropped from the output.
                if import.selective
                    && selective_use_path(self.resolve_symbol(import.path)).is_none()
                {
                    return Err(CodegenError {
                        message: format!(
                            "selective import `{}` has no Rust module path",
                            self.resolve_symbol(import.path)
                        ),
                        args: vec![radix_diagnostics::DiagnosticArg::new(
                            "issue",
                            "rust_selective_import_unresolved",
                        )],
                    });
                }
                // Handled in prelude or use statements
            }
            HirItemKind::Schema(_) => {
                // Schema decls are type-level relational metadata with no
                // runtime representation; they never emit a Rust type.
            }
        }
        Ok(())
    }

    /// Library-backed interfaces whose Rust declarations are elided in favor of
    /// a concrete runtime type.
    fn collect_runtime_interfaces(
        &self,
        hir: &HirModule,
    ) -> FxHashMap<DefId, RuntimeInterfaceInfo> {
        let mut interfaces = FxHashMap::default();

        for item in &hir.items {
            let HirItemKind::Interface(_) = &item.kind else {
                continue;
            };

            let Some(info) = self.library_runtime_interface_info(item.def_id) else {
                continue;
            };

            interfaces.insert(item.def_id, info);
        }

        interfaces
    }

    fn library_runtime_interface_info(&self, def_id: DefId) -> Option<RuntimeInterfaceInfo> {
        let item = self.libraries.items.get(&def_id)?;
        if item.kind != LibraryItemKind::Interface || !item.elide_rust_decl {
            return None;
        }

        Some(RuntimeInterfaceInfo {
            rust_type: item.rust_runtime_type.clone(),
        })
    }

    /// The Rust spelling of the `block_on` the entry and route adapters call: the
    /// Tokio form when a library binding brings a Tokio runtime type, else the
    /// std form. Both live in the `faber` crate (`block_on_tokio` behind its
    /// `tokio` feature).
    pub(super) fn block_on_spelling(&self) -> String {
        runtime_helper(if self.needs_tokio_block_on() {
            &GEN_BLOCK_ON_TOKIO
        } else {
            &GEN_BLOCK_ON
        })
    }

    pub(super) fn needs_tokio_block_on(&self) -> bool {
        self.libraries
            .bindings
            .values()
            .any(|binding| binding.rust_runtime_module.is_some())
            || self
                .libraries
                .items
                .values()
                .any(|item| item.rust_runtime_type.is_some())
    }

    /// Precompute struct field metadata needed by Rust declaration and literal emission.
    ///
    /// WHY: Rust struct literals require all fields. Faber fields with `sponte` or genus
    /// defaults may be omitted at construction, so codegen must fill them explicitly.
    ///
    /// Union variant fields are registered under their variant `DefId` too:
    /// variant construction lowers to a constructor call whose field values are
    /// wrapped against this registry (`struct_field_stores_option`), so a
    /// `T ∪ nihil` variant field must emit `Some(…)`. Struct-literal
    /// emission (`HirExpressionKind::Struct`) and omitted-field filling read
    /// the same registry, keeping one storage-type policy across both shapes.
    /// Variant fields carry no `sponte`/default metadata.
    fn collect_struct_fields(
        &self,
        hir: &'a HirModule,
    ) -> FxHashMap<DefId, Vec<StructFieldInfo<'a>>> {
        let windowed_structs = self
            .types
            .map(|types| struct_defs_with_list_windows(hir, types))
            .unwrap_or_default();
        let mut fields = FxHashMap::default();
        for item in &hir.items {
            if let HirItemKind::Struct(strukt) = &item.kind {
                fields.insert(
                    item.def_id,
                    strukt
                        .fields
                        .iter()
                        .filter(|field| !field.is_static())
                        .map(|field| StructFieldInfo {
                            name: field.name,
                            ty: field.ty,
                            sponte: field.sponte,
                            shared: windowed_structs.contains(&item.def_id)
                                && field.modifier == Some(radix_syntax::FieldModifier::Mut),
                            type_params: strukt
                                .type_params
                                .iter()
                                .map(|param| param.name)
                                .collect(),
                            init: field.init.as_ref().map(Cow::Borrowed),
                            annotations: &field.annotations,
                        })
                        .collect(),
                );
            }
            if let HirItemKind::Enum(enum_item) = &item.kind {
                for variant in &enum_item.variants {
                    let variant_fields = enum_item
                        .commune_fields
                        .iter()
                        .chain(variant.fields.iter())
                        .map(|field| StructFieldInfo {
                            name: field.name,
                            ty: field.ty,
                            sponte: false,
                            shared: false,
                            type_params: enum_item
                                .type_params
                                .iter()
                                .map(|param| param.name)
                                .collect(),
                            init: None,
                            annotations: &[],
                        })
                        .collect::<Vec<_>>();
                    if variant_fields.is_empty() {
                        continue;
                    }
                    fields.insert(variant.def_id, variant_fields);
                }
            }
        }
        fields
    }

    fn collect_json_structs(&self, hir: &'a HirModule) -> FxHashSet<DefId> {
        hir.items
            .iter()
            .filter_map(|item| match &item.kind {
                HirItemKind::Struct(_)
                    if annotations_contain_family(&item.annotations, self, "json") =>
                {
                    Some(item.def_id)
                }
                _ => None,
            })
            .collect()
    }

    pub(super) fn struct_field_value_key(
        &self,
        def_id: DefId,
        field: &StructFieldInfo<'a>,
    ) -> &str {
        if !self.json_structs.contains(&def_id) {
            return self.resolve_symbol(field.name);
        }
        field
            .annotations
            .iter()
            .find(|annotation| {
                annotations_contain_family(std::slice::from_ref(annotation), self, "json")
            })
            .and_then(json_annotation_nomen)
            .map_or_else(
                || self.resolve_symbol(field.name),
                |symbol| self.resolve_symbol(symbol),
            )
    }

    fn collect_struct_creo_hooks(&self, hir: &'a HirModule) -> FxHashSet<DefId> {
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
                        self.resolve_symbol(method.func.name) == "creo"
                            && method.func.params.is_empty()
                            && method.func.body.is_some()
                    })
                    .then_some(item.def_id)
            })
            .collect()
    }

    fn collect_function_params(
        &self,
        hir: &'a HirModule,
    ) -> FxHashMap<DefId, Vec<FunctionParamInfo<'a>>> {
        let mut params = FxHashMap::default();
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Function(func) => {
                    params.insert(item.def_id, function_param_info(func, Arc::from([])));
                }
                HirItemKind::Struct(strukt) => {
                    // A method's signature may name the genus's parameters;
                    // the receiver's type arguments bind them at a call.
                    let genus: Arc<[Symbol]> =
                        strukt.type_params.iter().map(|param| param.name).collect();
                    for method in &strukt.methods {
                        params.insert(
                            method.def_id,
                            function_param_info(&method.func, genus.clone()),
                        );
                    }
                }
                // Contract methods carry parameter modes for bound calls (D1.1).
                HirItemKind::Interface(interface) => {
                    for method in &interface.methods {
                        params.insert(
                            method.def_id,
                            method
                                .params
                                .iter()
                                .map(|param| param_info(param, &CallableGenerics::default()))
                                .collect(),
                        );
                    }
                }
                _ => {}
            }
        }
        params
    }

    fn collect_type_alias_params(&self, hir: &'a HirModule) -> FxHashMap<DefId, Vec<Symbol>> {
        let mut type_params = FxHashMap::default();
        for item in &hir.items {
            let HirItemKind::TypeAlias(alias) = &item.kind else {
                continue;
            };
            let names: Vec<Symbol> = HirTypeParam::typus_params(&alias.type_params)
                .map(|param| param.name)
                .collect();
            if !names.is_empty() {
                type_params.insert(item.def_id, names);
            }
        }
        type_params
    }

    fn collect_function_err_types(&self, hir: &'a HirModule) -> FxHashMap<DefId, TypeId> {
        let mut err_types = FxHashMap::default();
        for_each_hir_function(hir, |def_id, func| {
            if let Some(err_ty) = func.err_ty {
                err_types.insert(def_id, err_ty);
            }
        });
        err_types
    }

    fn collect_function_return_types(&self, hir: &'a HirModule) -> FxHashMap<DefId, TypeId> {
        let mut return_types = FxHashMap::default();
        for_each_hir_function(hir, |def_id, func| {
            if let Some(ret_ty) = func.ret_ty {
                return_types.insert(def_id, ret_ty);
            }
        });
        return_types
    }

    fn collect_option_param_defs(&self) -> FxHashSet<DefId> {
        self.function_params
            .values()
            .flat_map(|params| params.iter())
            .filter(|param| {
                param.optional && param.default.is_none() && param.default_literal.is_none()
            })
            .map(|param| param.def_id)
            .collect()
    }

    fn collect_shared_fields(&self, hir: &HirModule) -> FxHashMap<DefId, Vec<Symbol>> {
        hir.items
            .iter()
            .filter_map(|item| {
                let HirItemKind::Enum(enum_item) = &item.kind else {
                    return None;
                };
                if enum_item.commune_fields.is_empty() {
                    return None;
                }
                Some((
                    item.def_id,
                    enum_item
                        .commune_fields
                        .iter()
                        .map(|field| field.name)
                        .collect(),
                ))
            })
            .collect()
    }

    fn collect_variant_info(&self, hir: &HirModule) -> FxHashMap<DefId, VariantInfo> {
        let mut info = FxHashMap::default();
        for item in &hir.items {
            let HirItemKind::Enum(enum_item) = &item.kind else {
                continue;
            };
            for variant in &enum_item.variants {
                let fields = enum_item
                    .commune_fields
                    .iter()
                    .chain(variant.fields.iter())
                    .collect::<Vec<_>>();
                info.insert(
                    variant.def_id,
                    VariantInfo {
                        enum_def: item.def_id,
                        variant_def: variant.def_id,
                        fields: fields.iter().map(|field| field.name).collect(),
                        field_types: fields.iter().map(|field| field.ty).collect(),
                    },
                );
            }
        }
        info
    }

    fn collect_binding_facts(
        &self,
        hir: &HirModule,
        types: &TypeTable,
    ) -> (FxHashMap<DefId, TypeId>, FxHashMap<DefId, HirParamMode>) {
        struct BindingFactCollector<'a> {
            types: &'a TypeTable,
            bindings: FxHashMap<DefId, TypeId>,
            param_modes: FxHashMap<DefId, HirParamMode>,
        }

        impl radix_hir::visit::HirVisitor for BindingFactCollector<'_> {
            fn visit_param(&mut self, param: &radix_hir::HirParam) {
                self.bindings.insert(param.def_id, param.ty);
                self.param_modes.insert(param.def_id, param.mode);
                // A closure written as a default carries its own params.
                if let Some(default) = &param.default {
                    self.visit_expr(default);
                }
            }

            fn visit_local(&mut self, local: &radix_hir::HirLocal) {
                if let Some(ty) = local.ty {
                    self.bindings.insert(local.def_id, ty);
                }
                radix_hir::visit::walk_local(self, local);
            }

            fn visit_cape(&mut self, cape: &radix_hir::HirCatch) {
                if let Some(ty) = cape.binding_ty {
                    self.bindings.insert(cape.binding_def_id, ty);
                }
                radix_hir::visit::walk_cape(self, cape);
            }

            fn visit_expr(&mut self, expr: &HirExpression) {
                if let radix_hir::HirExpressionKind::CarriedReduce {
                    carry: (def_id, _),
                    state_ty: Some(state_ty),
                    ..
                } = &expr.kind
                {
                    self.bindings.insert(*def_id, *state_ty);
                }
                if let radix_hir::HirExpressionKind::For {
                    coordinates,
                    body,
                    binding: def_id,
                    binding_ty,
                    ..
                } = &expr.kind
                {
                    if let Some(binding_ty) = binding_ty {
                        self.bindings.insert(*def_id, *binding_ty);
                    }
                    for (coordinate, _) in coordinates {
                        if let Some(ty) = binding_use_type(*coordinate, body) {
                            self.bindings.insert(*coordinate, ty);
                        }
                    }
                }
                // NR-4 range products still need body-use refinement: unlike
                // the N=1 `Itera` node, `IteraRange` carries no checked binder
                // type field. Their default storage cursor is `numerus`.
                if let radix_hir::HirExpressionKind::ForRange { bindings, body, .. } = &expr.kind {
                    let number = self.types.primitive(radix_types::Primitive::Int);
                    for (def_id, _) in bindings {
                        let binder = binder_use_type(self.types, *def_id, body).unwrap_or(number);
                        self.bindings.insert(*def_id, binder);
                    }
                }
                radix_hir::visit::walk_expr(self, expr);
            }
        }

        let mut collector = BindingFactCollector {
            types,
            bindings: FxHashMap::default(),
            param_modes: FxHashMap::default(),
        };
        radix_hir::visit::HirVisitor::visit_program(&mut collector, hir);
        (collector.bindings, collector.param_modes)
    }

    pub(super) fn struct_field_info(
        &self,
        def_id: DefId,
        field: Symbol,
    ) -> Option<StructFieldInfo<'a>> {
        let mut info = self
            .struct_fields
            .get(&def_id)?
            .iter()
            .find(|info| info.name == field)
            .cloned()?;
        info.shared |= self.class_state.borrow().field_is_cell(def_id, field);
        Some(info)
    }

    /// Returns true when the Rust storage type for this field is `Option<_>`.
    ///
    /// Must stay aligned with `generate_struct` and `type_to_rust`: spontaneous
    /// non-nullable fields lower to `Option<T>`, and semantic `T ∪ nihil` fields
    /// lower to `Option<T>` when analysis represents them as `Option<T>`.
    pub(super) fn struct_field_stores_option(
        &self,
        def_id: DefId,
        field: Symbol,
        types: &TypeTable,
    ) -> bool {
        self.struct_field_info(def_id, field).is_some_and(|info| {
            if info.sponte && !crate::type_shape::type_id_is_option(info.ty, types) {
                return true;
            }
            matches!(
                crate::type_shape::type_from_id(info.ty, types),
                Type::Option(_)
            )
        })
    }

    pub(super) fn struct_instance_fields(&self, def_id: DefId) -> Vec<StructFieldInfo<'a>> {
        let mut fields = self.struct_fields.get(&def_id).cloned().unwrap_or_default();
        let class_state = self.class_state.borrow();
        for field in &mut fields {
            field.shared |= class_state.field_is_cell(def_id, field.name);
        }
        fields
    }

    pub(crate) fn class_state(&self) -> Ref<'_, crate::class_state::ClassState> {
        self.class_state.borrow()
    }

    pub(super) fn sorted_struct_omittable_fields(&self, def_id: DefId) -> Vec<StructFieldInfo<'a>> {
        let mut fields = self.struct_instance_fields(def_id);
        fields.retain(|field| field.sponte || field.init.is_some());
        fields.sort_by(|a, b| self.resolve_symbol(a.name).cmp(self.resolve_symbol(b.name)));
        fields
    }

    pub(super) fn struct_has_creo_hook(&self, def_id: DefId) -> bool {
        self.struct_creo_hooks.contains(&def_id)
    }

    /// Whether `def_id` is the compiler-recognized sinking contract.
    pub(crate) fn is_sinking_contract(&self, def_id: DefId) -> bool {
        self.types
            .is_some_and(|types| types.sinking_contract == Some(def_id))
    }

    /// Whether a selective import binding names a compiler-supplied contract
    /// (ordering D1.4, sinking 0c4d3dc1).
    pub(crate) fn is_compiler_contract_binding(&self, def_id: DefId) -> bool {
        self.types.is_some_and(|types| {
            types.ordering_contract_bindings.contains(&def_id)
                || types.sinking_contract_bindings.contains(&def_id)
        })
    }

    /// Heritage trait-graph facts for this module.
    pub(super) fn heritage(&self) -> &crate::heritage::HeritageGraph<'a> {
        &self.heritage
    }

    /// The local enum declaration for a definition, when one exists.
    pub(super) fn enum_item(&self, def_id: DefId) -> Option<&'a HirEnum> {
        self.hir.items.iter().find_map(|item| match &item.kind {
            HirItemKind::Enum(enum_item) if item.def_id == def_id => Some(enum_item),
            _ => None,
        })
    }

    /// The claimed ∩ composed-trait names (canonical member set → name).
    pub(super) fn composed_trait_registry(&self) -> &RefCell<FxHashMap<Vec<TypeId>, String>> {
        &self.composed_trait_names
    }

    /// The claimed sealed ∪ wrapper names (canonical member set → name).
    pub(super) fn union_wrapper_registry(&self) -> &RefCell<FxHashMap<Vec<TypeId>, String>> {
        &self.union_wrapper_names
    }

    /// Claim a composed-trait name for an ∩ member set. The first claim wins
    /// (alias items claim before anonymous `__I_` synthesis), keeping one
    /// name per canonical shape.
    pub(super) fn claim_composed_trait(&self, members: &[TypeId], name: &str) {
        let mut registry = self.composed_trait_names.borrow_mut();
        registry
            .entry(members.to_vec())
            .or_insert_with(|| name.to_owned());
    }

    /// The composed-trait name for an ∩ member set, claiming an anonymous
    /// `__I_…` name on first use.
    pub(super) fn composed_trait_name_for(&self, members: &[TypeId], types: &TypeTable) -> String {
        if let Some(name) = self.composed_trait_names.borrow().get(members) {
            return name.clone();
        }
        let name = crate::heritage::anonymous_composed_trait_name(self, members, types);
        self.composed_trait_names
            .borrow_mut()
            .insert(members.to_vec(), name.clone());
        name
    }

    /// The sealed wrapper name for a nominal union, claiming `__U_…` on first
    /// use. All-primitive unions never claim (they stay on dynamic value).
    pub(super) fn union_wrapper_name_for(&self, members: &[TypeId], types: &TypeTable) -> String {
        if let Some(name) = self.union_wrapper_names.borrow().get(members) {
            return name.clone();
        }
        let name = crate::heritage::union_wrapper_name(self, members, types);
        self.union_wrapper_names
            .borrow_mut()
            .insert(members.to_vec(), name.clone());
        name
    }

    /// Whether this `DefId` spells `self` right now (the active receiver).
    pub(super) fn self_alias_matches(&self, def_id: DefId) -> bool {
        self.current_self_def.get() == Some(def_id)
    }

    /// Whether the active receiver is emitted through its shared carrier.
    pub(super) fn current_self_carrier(&self) -> bool {
        self.current_self_carrier.get()
    }

    /// Open or close the receiver-carrier context; returns the previous value.
    pub(super) fn replace_current_self_carrier(&self, value: bool) -> bool {
        self.current_self_carrier.replace(value)
    }

    /// The genus owning an instance-sharing method, unless the method is part
    /// of a contract surface (those stay fail-closed on the trait impl copy).
    pub(super) fn instance_sharing_method_owner(&self, def_id: DefId) -> Option<DefId> {
        let (owner, name) = *self.instance_sharing_methods.get(&def_id)?;
        let contract_method = crate::heritage::contract_surface_names(self, owner)
            .is_some_and(|names| names.contains(self.resolve_symbol(name)));
        (!contract_method).then_some(owner)
    }

    /// The local interface item for a `DefId`, if this module declares it.
    pub(super) fn hir_interface(&self, def_id: DefId) -> Option<&radix_hir::HirInterface> {
        self.hir.items.iter().find_map(|item| match &item.kind {
            HirItemKind::Interface(interface) if item.def_id == def_id => Some(interface),
            _ => None,
        })
    }

    /// The installed surface of an imported contract `DefId`, if a library
    /// import supplied it. `None` means this module knows no such surface.
    pub(super) fn imported_interface_methods(&self, def_id: DefId) -> Option<&[Symbol]> {
        self.imported_interface_methods
            .get(&def_id)
            .map(Vec::as_slice)
    }
}

fn param_info<'a>(param: &'a HirParam, generics: &CallableGenerics) -> FunctionParamInfo<'a> {
    FunctionParamInfo {
        def_id: param.def_id,
        ty: param.ty,
        mode: param.mode,
        inferred_borrow: None,
        optional: param.optional,
        default: param.default.as_ref(),
        default_literal: None,
        default_uncarried: false,
        generics: generics.clone(),
    }
}

fn function_param_info(func: &HirFunction, genus: Arc<[Symbol]>) -> Vec<FunctionParamInfo<'_>> {
    let generics = CallableGenerics {
        genus,
        own: func.type_params.iter().map(|param| param.name).collect(),
        sizes: func
            .type_params
            .iter()
            .filter(|param| param.kind == GenericParamKind::Size)
            .map(|param| param.name)
            .collect(),
        ret: func.ret_ty,
    };
    func.params
        .iter()
        .map(|param| param_info(param, &generics))
        .collect()
}

fn annotations_contain_family(
    annotations: &[HirAnnotation],
    codegen: &RustCodegen<'_>,
    family: &str,
) -> bool {
    annotations
        .iter()
        .any(|annotation| codegen.resolve_symbol(annotation.family) == family)
}

fn json_annotation_nomen(annotation: &HirAnnotation) -> Option<Symbol> {
    let field = annotation.fields.iter().find(|field| {
        matches!(
            &field.value,
            HirAnnotationValue::String(_) | HirAnnotationValue::Expr(_)
        )
    })?;
    match &field.value {
        HirAnnotationValue::String(symbol) => Some(*symbol),
        HirAnnotationValue::Expr(expr) => match &expr.kind {
            HirExpressionKind::Literal(HirLiteral::String(symbol)) => Some(*symbol),
            _ => None,
        },
        _ => None,
    }
}

/// Coordinate binders do not have an explicit type field in HIR. Their
/// checked path uses carry the narrowed type, so retain that fact for Rust
/// loop-carrier emission just as the element binder's declared type is kept.
fn binding_use_type(def_id: DefId, block: &HirBlock) -> Option<TypeId> {
    struct BindingUseScan {
        def_id: DefId,
        found: Option<TypeId>,
    }

    impl radix_hir::visit::HirVisitor for BindingUseScan {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found.is_none()
                && let HirExpressionKind::Path(def) = &expr.kind
                && *def == self.def_id
            {
                self.found = expr.ty;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }

    let mut scan = BindingUseScan {
        def_id,
        found: None,
    };
    scan.visit_block(block);
    scan.found
}

/// the default `numerus` walk cursor. `IteraRange` does not carry the checked
/// binder type that the N=1 `Itera` node carries; `None` means no body use
/// supplies `inf`.
fn binder_use_type(types: &TypeTable, def_id: DefId, block: &HirBlock) -> Option<TypeId> {
    struct BinderUseScan<'a> {
        def_id: DefId,
        types: &'a TypeTable,
        found: Option<TypeId>,
    }

    impl radix_hir::visit::HirVisitor for BinderUseScan<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found.is_none()
                && let HirExpressionKind::Path(def) = &expr.kind
                && *def == self.def_id
                && let Some(ty) = expr.ty
                && radix_types::numeric_width::numerus_integer_width(
                    self.types,
                    self.types.peel_access_marker(ty).1,
                ) == Some(radix_types::numeric_width::NumericWidth::Inf)
            {
                self.found = Some(ty);
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }

    let mut scan = BinderUseScan {
        def_id,
        types,
        found: None,
    };
    scan.visit_block(block);
    scan.found
}

/// Return whether a type contains an unresolved inference hole.
///
/// The semantic pass canonicalizes the HIR types that survive into codegen,
/// but the append-only type arena also retains intermediate record shapes from
/// before that canonicalization. Those stale shapes must not become Rust
/// carrier declarations: `Type::Infer` would render as `_`, which is invalid
/// in a struct field signature. Keep this guard at the declaration boundary so
/// only complete carriers receive generated names.
fn type_contains_unresolved_hole(type_id: TypeId, types: &TypeTable) -> bool {
    fn visit(type_id: TypeId, types: &TypeTable, seen: &mut FxHashSet<TypeId>) -> bool {
        if !seen.insert(type_id) {
            return false;
        }
        match types.get(type_id) {
            Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::TensorEdgePolicy(_)
            | Type::SymbolicFloat { .. }
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. } => true,
            Type::Array(inner)
            | Type::Option(inner)
            | Type::Ref(_, inner)
            | Type::Set(inner)
            | Type::Promise(inner)
            | Type::Cursor(inner)
            | Type::Queue(inner)
            | Type::Stack(inner)
            | Type::Heap { element: inner, .. }
            | Type::Atomic(inner)
            | Type::Range(inner, _)
            | Type::Alias(_, inner)
            | Type::Tensor(inner, _)
            | Type::Vector(inner, _)
            | Type::Matrix(inner, _)
            | Type::Sparse(inner, _) => visit(*inner, types, seen),
            Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::BoundedQueue { element, .. }
            | Type::BoundedStack { element, .. } => visit(*element, types, seen),
            Type::Map(key, value)
            | Type::Ledger(key, value)
            | Type::PromiseFailable(key, value)
            | Type::AsyncCursor(key, value) => {
                visit(*key, types, seen) || visit(*value, types, seen)
            }
            Type::Record(fields) => fields.values().any(|field| visit(*field, types, seen)),
            Type::Func(signature) => {
                signature
                    .params
                    .iter()
                    .any(|param| visit(param.ty, types, seen))
                    || visit(signature.ret, types, seen)
                    || signature.err.is_some_and(|err| visit(err, types, seen))
                    || signature.type_params.iter().any(|param| {
                        matches!(
                            &param.constraint,
                            radix_types::TypeParamConstraint::OneOf(members)
                                if members.iter().any(|ty| visit(*ty, types, seen))
                        )
                    })
            }
            Type::Applied(base, args) => {
                visit(*base, types, seen)
                    || args.iter().any(|arg| match arg {
                        radix_types::AppliedArg::Type(id) => visit(*id, types, seen),
                        radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => {
                            false
                        }
                    })
            }
            Type::Union(members) | Type::Tuple(members) | Type::Intersection(members) => {
                members.iter().any(|member| visit(*member, types, seen))
            }
            Type::Primitive(_)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::SizedNumeric(_, _)
            | Type::ModularWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::Bits(_)
            | Type::Pages { .. }
            | Type::SaturatingWord(_)
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::Complex(_)
            | Type::Rational
            | Type::SizedInstant(_)
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Param(_)
            | Type::Error => false,
        }
    }

    visit(type_id, types, &mut FxHashSet::default())
}

fn collect_cli_record_types(hir: &HirModule) -> FxHashSet<TypeId> {
    let mut records = FxHashSet::default();
    for item in &hir.items {
        if let HirItemKind::Function(function) = &item.kind
            && let Some(cli_args) = &function.cli_args
        {
            records.insert(cli_args.ty);
        }
    }

    if let Some(entry_name) = hir.entry_args_name {
        struct EntryCliRecordCollector {
            name: Symbol,
            records: FxHashSet<TypeId>,
        }

        impl radix_hir::visit::HirVisitor for EntryCliRecordCollector {
            fn visit_local(&mut self, local: &radix_hir::HirLocal) {
                if local.runtime_provided
                    && local.name == self.name
                    && let Some(ty) = local.ty
                {
                    self.records.insert(ty);
                }
                radix_hir::visit::walk_local(self, local);
            }
        }

        let mut collector = EntryCliRecordCollector {
            name: entry_name,
            records: FxHashSet::default(),
        };
        if let Some(entry) = &hir.entry {
            radix_hir::visit::HirVisitor::visit_block(&mut collector, entry);
        }
        records.extend(collector.records);
    }
    records
}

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

/// Module-level consts whose initializer is not const-callable in Rust
/// (calls, method calls, or conversions that lower to runtime helpers —
/// E0015); they emit as `LazyLock` statics. Literal-only initializers
/// (scalars and literal lists) stay `const`.
fn collect_lazy_const_defs(hir: &HirModule) -> FxHashSet<DefId> {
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
pub(super) fn for_each_hir_function<'a, F>(hir: &'a HirModule, mut visit: F)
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
fn collect_shadowed_binding_defs(codegen: &RustCodegen<'_>, hir: &HirModule) -> FxHashSet<DefId> {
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

fn root_place_def_id(expr: &HirExpression) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        HirExpressionKind::Field(base, _)
        | HirExpressionKind::Index(base, _)
        | HirExpressionKind::Deref(base) => root_place_def_id(base),
        _ => None,
    }
}

fn collect_local_function_defs(hir: &HirModule) -> FxHashSet<DefId> {
    let mut defs = FxHashSet::default();
    for_each_hir_function(hir, |def_id, _| {
        defs.insert(def_id);
    });
    defs
}

fn collect_async_defs(hir: &HirModule) -> FxHashSet<DefId> {
    let mut async_defs = FxHashSet::default();
    for_each_hir_function(hir, |def_id, function| {
        if function.is_async {
            async_defs.insert(def_id);
        }
    });
    async_defs
}

fn collect_sync_generator_defs(hir: &HirModule) -> FxHashSet<DefId> {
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
    fn collect_generator_methods(&self, hir: &HirModule) -> FxHashMap<DefId, GeneratorMethod> {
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
    pub(super) fn is_lazy_generator_method(&self, def_id: DefId) -> bool {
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

fn collect_async_stream_defs(hir: &HirModule) -> FxHashSet<DefId> {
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

fn write_entry_body(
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
struct UserNames<'c, 'a> {
    codegen: &'c RustCodegen<'a>,
    names: Vec<String>,
}

impl<'c, 'a> UserNames<'c, 'a> {
    fn new(codegen: &'c RustCodegen<'a>) -> Self {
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

fn trim_trailing_blank_lines(mut code: String) -> String {
    while code.ends_with("\n\n") {
        code.pop();
    }
    if !code.is_empty() && !code.ends_with('\n') {
        code.push('\n');
    }
    code
}

fn rust_snake_case_ident(source: &str) -> String {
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

#[cfg(test)]
#[path = "shared_field_emit_test.rs"]
mod shared_field_emit_tests;

#[cfg(test)]
#[path = "failable_test.rs"]
mod failable_tests;

#[cfg(test)]
#[path = "func_type_failable_test.rs"]
mod func_type_failable_tests;

/// Storage carrier of a shared captured binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SharedCellKind {
    /// `Rc<Cell<T>>` for trivially-Copy payloads: `get`/`set`, never a
    /// dynamic borrow.
    Cell,
    /// `Rc<RefCell<T>>` for non-Copy payloads. Rebound alias cells use
    /// `borrow()` for value reads and `borrow_mut()` for places; other shared
    /// captures retain `borrow_mut()` access.
    RefCell,
}

/// Methods whose escaping value closure refers to `ego`, keyed to the genus
/// and method name. Raw IIFE and intrinsic callbacks do not escape.
fn collect_instance_sharing_methods(
    hir: &HirModule,
    interner: &Interner,
    types: Option<&TypeTable>,
) -> FxHashMap<DefId, (DefId, Symbol)> {
    struct Detector<'a> {
        interner: &'a Interner,
        types: Option<&'a TypeTable>,
        self_def: DefId,
        in_closure: bool,
        found: bool,
    }
    impl Detector<'_> {
        fn visit_raw(&mut self, expr: &radix_hir::HirExpression) {
            if let radix_hir::HirExpressionKind::Closure(_, _, _, body) = &expr.kind {
                radix_hir::visit::HirVisitor::visit_expr(self, body);
            } else {
                radix_hir::visit::HirVisitor::visit_expr(self, expr);
            }
        }
    }
    impl radix_hir::visit::HirVisitor for Detector<'_> {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if self.found {
                return;
            }
            if let radix_hir::HirExpressionKind::Path(def_id) = &expr.kind
                && self.in_closure
                && *def_id == self.self_def
            {
                self.found = true;
                return;
            }
            if let radix_hir::HirExpressionKind::Call(callee, _, args, _) = &expr.kind {
                self.visit_raw(callee);
                for arg in args {
                    self.visit_expr(&arg.expr);
                }
                return;
            }
            if let radix_hir::HirExpressionKind::MethodCall(receiver, method, _, args, _) =
                &expr.kind
            {
                use radix_intrinsics::IntrinsicMirKind;
                use radix_types::MirCollectionOp;
                let callback = receiver
                    .ty
                    .zip(self.types)
                    .and_then(|(ty, types)| {
                        radix_intrinsics::lookup_method_for_type_id(
                            ty,
                            types,
                            self.interner.resolve(*method),
                            args.len(),
                        )
                    })
                    .and_then(|entry| match entry.mir_kind {
                        IntrinsicMirKind::HigherOrderFilter
                        | IntrinsicMirKind::HigherOrderFind
                        | IntrinsicMirKind::HigherOrderAll
                        | IntrinsicMirKind::HigherOrderAny
                        | IntrinsicMirKind::HigherOrderMap
                        | IntrinsicMirKind::HigherOrderReduce
                        | IntrinsicMirKind::HigherOrderScan
                        | IntrinsicMirKind::HigherOrderSortBy => Some(0),
                        IntrinsicMirKind::Collection(MirCollectionOp::RegexReplace) => Some(1),
                        _ => None,
                    });
                self.visit_expr(receiver);
                for (i, arg) in args.iter().enumerate() {
                    if callback == Some(i) {
                        self.visit_raw(&arg.expr);
                    } else {
                        self.visit_expr(&arg.expr);
                    }
                }
                return;
            }
            if matches!(expr.kind, radix_hir::HirExpressionKind::Closure(..)) {
                let previous = self.in_closure;
                self.in_closure = true;
                radix_hir::visit::walk_expr(self, expr);
                self.in_closure = previous;
                return;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }

    let mut methods = FxHashMap::default();
    for item in &hir.items {
        let HirItemKind::Struct(strukt) = &item.kind else {
            continue;
        };
        for method in &strukt.methods {
            if matches!(method.receiver, radix_hir::HirReceiver::Owned) {
                continue;
            }
            let Some(body) = method.func.body.as_ref() else {
                continue;
            };
            let mut detector = Detector {
                interner,
                types,
                self_def: item.def_id,
                in_closure: false,
                found: false,
            };
            radix_hir::visit::HirVisitor::visit_block(&mut detector, body);
            if detector.found {
                methods.insert(method.def_id, (item.def_id, method.func.name));
            }
        }
    }
    methods
}

impl<'a> RustCodegen<'a> {
    /// Captured locals that need shared-cell storage in Rust.
    ///
    /// A rebound captured `var` always shares. Rust carriers for lists, maps,
    /// text, and records are values (a closure clone would be a copy), so a
    /// captured non-Copy binding whose content is mutated in place shares too.
    /// Members of a rebound alias class join this map afterwards (see
    /// `install_rebound_alias_cells`): they share one `Rc<RefCell<…>>` carrier
    /// because the runner re-points a rebound name instead of writing through.
    /// A local that receives an instance-sharing method shares the same way:
    /// the method takes its instance by `Rc<RefCell<…>>`, so the caller's
    /// binding must hold that carrier.
    fn collect_shared_captures(
        &self,
        hir: &HirModule,
        binding_types: &FxHashMap<DefId, TypeId>,
        types: &TypeTable,
    ) -> FxHashMap<DefId, SharedCellKind> {
        let facts = radix_hir::capture::CaptureFacts::for_module(hir);
        let mut shared: FxHashMap<DefId, SharedCellKind> = facts
            .captured
            .iter()
            .filter_map(|def_id| {
                let ty = *binding_types.get(def_id)?;
                let copy = crate::stmt::type_is_trivially_copy(ty, types);
                let shares = facts.shared.contains(def_id)
                    || (!copy && facts.content_mutated.contains(def_id));
                shares.then_some((
                    *def_id,
                    if copy {
                        SharedCellKind::Cell
                    } else {
                        SharedCellKind::RefCell
                    },
                ))
            })
            .collect();

        struct LocalDefs {
            locals: FxHashSet<DefId>,
        }
        impl radix_hir::visit::HirVisitor for LocalDefs {
            fn visit_local(&mut self, local: &radix_hir::HirLocal) {
                self.locals.insert(local.def_id);
                radix_hir::visit::walk_local(self, local);
            }
        }
        let mut local_defs = LocalDefs {
            locals: FxHashSet::default(),
        };
        radix_hir::visit::HirVisitor::visit_program(&mut local_defs, hir);
        let local_defs = local_defs.locals;

        struct SharingReceivers<'a> {
            codegen: &'a RustCodegen<'a>,
            locals: &'a FxHashSet<DefId>,
            receivers: Vec<DefId>,
        }
        impl radix_hir::visit::HirVisitor for SharingReceivers<'_> {
            fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
                if let radix_hir::HirExpressionKind::MethodCall(receiver, method, ..) = &expr.kind
                    && let radix_hir::HirExpressionKind::Path(def_id) = &receiver.kind
                    && self.locals.contains(def_id)
                    && self
                        .codegen
                        .resolve_method_call_def(receiver, *method)
                        .and_then(|def_id| self.codegen.instance_sharing_method_owner(def_id))
                        .is_some()
                    && !self.receivers.contains(def_id)
                {
                    self.receivers.push(*def_id);
                }
                radix_hir::visit::walk_expr(self, expr);
            }
        }
        let mut receivers = SharingReceivers {
            codegen: self,
            locals: &local_defs,
            receivers: Vec::new(),
        };
        radix_hir::visit::HirVisitor::visit_program(&mut receivers, hir);
        for def_id in receivers.receivers {
            shared.insert(def_id, SharedCellKind::RefCell);
        }
        shared
    }
}
