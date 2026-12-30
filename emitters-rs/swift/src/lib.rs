//! Swift HIR codegen backend (leaf crate).
//!
//! Owns HIR-to-Swift emission, name resolution, type translation, and runtime
//! helper generation. Emitted Swift needs macOS 15: ordinary `int` arithmetic
//! lowers to `Int128`. `radix-module` re-exports this leaf through its codegen
//! surface and owns module-level target dispatch; the `radix` façade re-exports
//! that module API. Parent analysis installs [`SwiftFailableFacts`] through
//! [`SwiftCodegen::set_failable_facts`] so this crate does not depend on
//! `radix-semantic`.

mod bits;
mod cli;
mod clock;
pub use clock::ClockSleep;
mod console;
pub use console::ConsoleOperation;

/// Target identity of one selectively imported member, keyed by its
/// caller-owned binding `DefId`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectiveBinding {
    /// A value or function member exported by a sibling package module or
    /// carried library namespace: references spell `<namespace>.<member>`.
    NamespaceMember { namespace: String, member: String },
    /// A type member exported by a sibling package module or carried library:
    /// references spell the underlying type through its `TypeId`.
    TypeMember,
    /// A selectively imported `norma:console` operation.
    Console(ConsoleOperation),
    /// A selectively imported `norma:time` sleep operation.
    Clock(ClockSleep),
}
pub mod decimal_helper;
mod decl;
mod equality;
mod exact_int;
pub mod expr;
pub mod failable;
mod float_display;
mod format_value;
mod host_worker_count;
pub mod ident;
mod json_genus;
mod magnus;
pub mod needs;
mod nominal_size;
mod sendable;
pub mod sermo;
pub mod shape_boundary;
mod show;
mod text_helpers;

pub use host_worker_count::with_host_worker_count;
pub use text_helpers::RuntimeTextHelpers;

pub mod stmt;
pub mod types;

pub use failable::FailableFacts;
pub use needs::{SwiftHelperNeeds, SwiftImportNeeds, SwiftNeeds};

use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::cli_ir;
use radix_codegen_shared::names::{NameCatalog, prefixed_binding_name};
use radix_codegen_shared::{CodeWriter, Codegen, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirCatch, HirEnum, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem,
    HirItemKind, HirLocal, HirModule, HirStatementKind,
};
use radix_lexer::{Interner, Symbol};
use radix_runtime_contract::fault_codes::FAULT_CODES;
use radix_runtime_contract::trap::{self, TrapKind};
use radix_types::{AppliedArg, Primitive, Type, TypeId, TypeTable};
use std::borrow::Cow;
use std::cell::{Cell, RefCell};

/// Output mode controlling access modifiers and entry-point emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    /// Emit a runnable application with `@main` entry point (default).
    Application,
    /// Emit a library module with `public` declarations and no `@main`.
    Library,
    /// Emit one member of a package namespace, without imports or runtime prelude.
    PackageMember,
}

/// Swift backend output.
#[derive(Debug, Clone)]
pub struct SwiftOutput {
    /// Complete generated Swift source.
    pub code: String,
    /// Swift imports and ordinary runtime helper requirements discovered for this unit.
    pub needs: SwiftNeeds,
    /// Additional runtime helper switches discovered during emission.
    pub runtime_helpers: RuntimeHelpers,
    /// Faber-served `answer` routes discovered in this unit (for package assembly).
    pub served_routes: Vec<sermo::ServedRouteInfo>,
    /// Host-answered `answer ... external` contracts discovered in this unit.
    pub external_routes: Vec<sermo::ExternalRouteInfo>,
    /// Exported failable `(namespace, function_name)` pairs for cross-module `try` emission.
    pub failable_exports: Vec<(String, String)>,
}

/// The throwing `at` read helpers (need 65f5bb07): an out-of-range index or a
/// missing key throws the runner's report text, so a handler or a `⇥` channel
/// sees the same failure on Swift. A text indexes by Unicode scalar.
const AT_READ_HELPER: &str = r#"func faberAtList<T>(_ src: [T], _ i: Int) throws -> T {
    guard i >= 0 && i < src.count else {
        throw FaberRuntimeError.error("at: index out of range or key missing")
    }
    return src[i]
}
func faberAtMap<K: Hashable, V>(_ src: [K: V], _ k: K) throws -> V {
    guard let v = src[k] else {
        throw FaberRuntimeError.error("at: index out of range or key missing")
    }
    return v
}
func faberAtText(_ src: String, _ i: Int) throws -> Unicode.Scalar {
    let scalars = src.unicodeScalars
    guard i >= 0,
          let idx = scalars.index(scalars.startIndex, offsetBy: i, limitedBy: scalars.endIndex),
          idx < scalars.endIndex
    else {
        throw FaberRuntimeError.error("at: index out of range or key missing")
    }
    return scalars[idx]
}"#;

const SYNC_GENERATOR_HELPER: &str = r"private final class FaberSyncGeneratorState<Element> {
    let ready = DispatchSemaphore(value: 0)
    let demand = DispatchSemaphore(value: 0)
    let lock = NSLock()
    var value: Element?
    var finished = false
    var cancelled = false

    func send(_ value: Element) -> Bool {
        lock.lock()
        if cancelled {
            lock.unlock()
            return false
        }
        self.value = value
        lock.unlock()
        ready.signal()
        demand.wait()
        lock.lock()
        let active = !cancelled
        lock.unlock()
        return active
    }

    func finish() {
        lock.lock()
        finished = true
        lock.unlock()
        ready.signal()
    }
}

public final class FaberSyncGenerator<Element>: IteratorProtocol, Sequence {
    public typealias Iterator = FaberSyncGenerator<Element>
    private let state: FaberSyncGeneratorState<Element>

    public init(_ produce: @escaping (@escaping (Element) -> Bool) -> Void) {
        let state = FaberSyncGeneratorState<Element>()
        self.state = state
        Thread {
            state.demand.wait()
            state.lock.lock()
            let cancelled = state.cancelled
            state.lock.unlock()
            guard !cancelled else { return }
            produce { state.send($0) }
            state.finish()
        }.start()
    }

    public func next() -> Element? {
        state.lock.lock()
        if state.finished || state.cancelled {
            state.lock.unlock()
            return nil
        }
        state.lock.unlock()
        state.demand.signal()
        state.ready.wait()
        state.lock.lock()
        defer { state.lock.unlock() }
        return state.finished ? nil : state.value
    }

    public func makeIterator() -> Self { self }

    deinit {
        state.lock.lock()
        state.cancelled = true
        state.lock.unlock()
        state.demand.signal()
    }
}";

const SYNC_THROWING_GENERATOR_HELPER: &str = r"private final class FaberSyncThrowingGeneratorState<Element> {
    let ready = DispatchSemaphore(value: 0)
    let demand = DispatchSemaphore(value: 0)
    let lock = NSLock()
    var value: Element?
    var failure: Error?
    var finished = false
    var cancelled = false

    func send(_ value: Element) -> Bool {
        lock.lock()
        if cancelled {
            lock.unlock()
            return false
        }
        self.value = value
        lock.unlock()
        ready.signal()
        demand.wait()
        lock.lock()
        let active = !cancelled
        lock.unlock()
        return active
    }

    func fail(_ error: Error) {
        lock.lock()
        failure = error
        finished = true
        lock.unlock()
        ready.signal()
    }

    func finish() {
        lock.lock()
        finished = true
        lock.unlock()
        ready.signal()
    }
}

public final class FaberSyncThrowingGenerator<Element> {
    private let state: FaberSyncThrowingGeneratorState<Element>

    public init(_ produce: @escaping (@escaping (Element) -> Bool) throws -> Void) {
        let state = FaberSyncThrowingGeneratorState<Element>()
        self.state = state
        Thread {
            state.demand.wait()
            state.lock.lock()
            let cancelled = state.cancelled
            state.lock.unlock()
            guard !cancelled else { return }
            do {
                try produce { state.send($0) }
                state.finish()
            } catch {
                state.fail(error)
            }
        }.start()
    }

    public func next() throws -> Element? {
        state.lock.lock()
        if let failure = state.failure {
            state.failure = nil
            state.lock.unlock()
            throw failure
        }
        if state.finished || state.cancelled {
            state.lock.unlock()
            return nil
        }
        state.lock.unlock()
        state.demand.signal()
        state.ready.wait()
        state.lock.lock()
        defer { state.lock.unlock() }
        if let failure = state.failure {
            state.failure = nil
            throw failure
        }
        return state.finished ? nil : state.value
    }

    deinit {
        state.lock.lock()
        state.cancelled = true
        state.lock.unlock()
        state.demand.signal()
    }
}";

/// Shared context for all Swift backend emitters.
///
/// The struct keeps codegen-only metadata beside the canonical name catalog.
/// Active carried-state reduction frame (`reduce … carry …`).
#[derive(Clone)]
pub(crate) struct CarriedStep {
    pub(crate) carry: DefId,
    pub(crate) ty: TypeId,
    pub(crate) bodies: Vec<(radix_hir::HirId, radix_diagnostics::Span)>,
    pub(crate) active_loop: Option<radix_hir::HirId>,
    pub(crate) in_body: bool,
    pub(crate) next_label: Option<String>,
    pub(crate) uses_next: bool,
}

/// Active carried-body entry token returned by [`SwiftCodegen::enter_carried_body`].
pub(crate) struct CarriedBodyGuard {
    pub(crate) active: bool,
    pub(crate) next_label: Option<String>,
}

pub struct SwiftCodegen<'a> {
    /// Canonical spelling for symbols and definitions in generated Swift.
    names: NameCatalog<'a>,
    /// The synthetic raw member name while emitting its converted-binder prelude.
    reduction_raw_binding: RefCell<Option<(DefId, String)>>,

    /// Per-unit semantic fact table (ARCH-U5): installed once at
    /// construction; every emit signature reads it off the receiver instead
    /// of re-threading `&TypeTable` per call.
    pub(crate) types: &'a TypeTable,

    /// Mutable loop binders are captured by value by closures.
    mutable_loop_binders: FxHashSet<DefId>,

    /// Definitions that lower to Swift `throws` signatures.
    failable_defs: FxHashSet<DefId>,

    /// Generic type aliases: applied at use sites, never declared in Swift.
    generic_alias_defs: FxHashSet<DefId>,

    /// Declared alternate-exit types for functions and methods.
    function_err_types: FxHashMap<DefId, TypeId>,

    /// Registered one-argument `@ conversion` rows declared in this unit.
    conversion_rows: Vec<sermo::ConversionRow>,

    /// Declared error type of the active callable or handler body, when known.
    current_err_ty: Cell<Option<TypeId>>,

    /// Whether body emission has shape obligations for this callable.
    shape_obligations: shape_boundary::SwiftShapeObligations,
    enclosing_shape_calls: RefCell<Vec<shape_boundary::EnclosingCall>>,

    /// Generic descriptors for callable definitions, in source order.
    function_type_params: FxHashMap<DefId, Vec<radix_hir::HirTypeParam>>,
    /// Unshadowed owner descriptors appended to method-local ordinals.
    function_owner_type_params: FxHashMap<DefId, Vec<radix_hir::HirTypeParam>>,

    /// Current callable's formal bindings, used by runtime parameter-axis terms.
    current_function_params: RefCell<Vec<(DefId, TypeId)>>,
    current_size_witness_names: RefCell<Vec<String>>,
    size_parameter_names: FxHashMap<DefId, Symbol>,

    /// Generated names for structural record carriers in this output unit.
    record_type_names: RefCell<FxHashMap<TypeId, String>>,

    /// Canonical member set → synthesized value-union carrier name.
    union_carrier_names: RefCell<FxHashMap<Vec<TypeId>, String>>,

    /// The result type of the callable whose body is being emitted.
    current_return_type: Cell<Option<TypeId>>,

    /// The entry record's semantic type when a CLI program drives emission:
    /// the entry's raw `args` binding is the parsed record, not an argv list.
    cli_entry_record: RefCell<Option<TypeId>>,

    /// A command function's `argumenta` parameter type, by function symbol:
    /// the registered record carrier the signature and dispatcher agree on.
    cli_command_args: RefCell<FxHashMap<Symbol, TypeId>>,

    /// Set of `DefId`s whose Swift declarations should conform to `Error`.
    /// Populated from error types referenced in failable function signatures.
    error_type_defs: RefCell<FxHashSet<DefId>>,

    /// Ruling R3 routing for `perge` that passes through a `fac` body.
    perge_routes: radix_codegen_shared::breakable::PergeRoutes,
    /// Active carried-state reduction frame (`reduce … carry …`).
    carried_step: RefCell<Option<CarriedStep>>,
    /// Monotonic counter for unique carried-reduction labels.
    carried_counter: Cell<u32>,
    /// Scoped stack of hoisted product-entry capture frames keyed by source `HirId`.
    product_frames: RefCell<Vec<crate::expr::product::ProductFrame>>,
    async_functions: FxHashSet<DefId>,
    async_value_params: FxHashMap<DefId, Vec<bool>>,
    async_arg_overrides: RefCell<FxHashMap<HirId, String>>,
    console_modules: FxHashSet<DefId>,
    console_operations: FxHashMap<(DefId, Symbol), ConsoleOperation>,
    /// Norma time namespaces whose every use is an installed timer wrapper.
    clock_modules: FxHashSet<DefId>,
    /// Resolved timer wrappers by namespace and member.
    clock_sleeps: FxHashMap<(DefId, Symbol), ClockSleep>,

    /// `ordo` comparison facts keyed by the left operand's HIR identity.
    ordo_order: FxHashMap<radix_hir::HirId, Vec<(DefId, i64)>>,

    /// Word-operand division and remainder route facts keyed by the binary expression identity.
    word_routes: FxHashMap<radix_hir::HirId, radix_hir::WordRouteFact>,

    /// Set of `DefId`s that are product type (genus) declarations.
    /// Used to detect `self` references inside method bodies.
    struct_defs: FxHashSet<DefId>,

    /// Genus `DefId` → instance fields in declaration order (name, type,
    /// `sponte`), for copy-with-changes construction (D15.1).
    struct_instance_fields: FxHashMap<DefId, Vec<(Symbol, TypeId, bool)>>,

    /// Reassignable instance fields, used to detect potentially cyclic copy paths.
    copy_mutable_fields: FxHashSet<(DefId, Symbol)>,

    /// Genus `DefId` → declared type parameters in order, so an applied
    /// genus's field types instantiate at copy time.
    struct_type_params: FxHashMap<DefId, Vec<Symbol>>,

    /// Class definition → full generic ordinals and the hidden Swift fields
    /// carrying their runtime sizes.
    struct_size_fields: FxHashMap<DefId, Vec<(usize, String)>>,

    /// Genus `DefId`s declared with type parameters.
    generic_structs: FxHashSet<DefId>,

    /// Genus `DefId` → json wire shape, for `genus ↦ json` and `json ↦ genus`.
    json_genus_shapes: FxHashMap<DefId, json_genus::JsonGenusShape>,

    /// Genus `DefId`s a json conversion named, in first-use order; their
    /// helper functions follow the body.
    json_genus_requested: RefCell<Vec<DefId>>,

    /// Static (`generis`) fields as genus `DefId` and field name. A static is
    /// declared once per class as `static let` and read type-qualified; it is
    /// absent from [`Self::struct_instance_fields`].
    static_fields: FxHashSet<(DefId, Symbol)>,

    /// Enum `DefId` → local declaration, retaining declaration-order variants
    /// for `itera ex` over an enum type.
    enum_items: FxHashMap<DefId, HirEnum>,

    /// Variant `DefId` → source-order field names (unit-variant granularity).
    /// Commune fields are prepended so every associated-value list carries
    /// the shared union contract.
    variant_fields: FxHashMap<DefId, Vec<Symbol>>,

    /// Enum `DefId` → `@ commune` field names and types.
    commune_fields: FxHashMap<DefId, Vec<(Symbol, TypeId)>>,

    /// Enum `DefId` → variant defs in source order, for `e.message` switches.
    enum_variants: FxHashMap<DefId, Vec<DefId>>,

    /// Variant `DefId` → parent enum `DefId`.
    variant_parent: FxHashMap<DefId, DefId>,

    /// Callable `DefId` → source-order external labels (free functions and
    /// struct methods). `None` at a position marks a genuinely unnamed
    /// parameter: the declaration emits `_`, call sites emit no label.
    callable_labels: FxHashMap<DefId, Vec<Option<Symbol>>>,

    /// Callable `DefId` (free function, struct method, interface requirement)
    /// → declared parameter types, so a call site can widen an `ascii`
    /// argument bound to a `string` parameter.
    callable_param_tys: FxHashMap<DefId, Vec<TypeId>>,

    /// Callable return types, retained for matching instantiated call results.
    callable_ret_tys: FxHashMap<DefId, TypeId>,

    /// Callable `DefId` → source-order positions whose parameter is a
    /// defaultless `sponte` optional, so an argument forwarding another such
    /// binding passes the optional storage instead of a narrowed unwrap.
    callable_optional_params: FxHashMap<DefId, Vec<bool>>,

    /// Struct `DefId` + method symbol → method `DefId`.
    struct_method_defs: FxHashMap<(DefId, Symbol), DefId>,

    /// Interfaces declared in this module; each emits a Swift protocol.
    interface_defs: FxHashSet<DefId>,

    /// Struct `DefId` → protocol conformances with no generic arguments. This
    /// supports a Faber union alias when every alternative can share a Swift
    /// protocol existential carrier.
    struct_interfaces: FxHashMap<DefId, Vec<DefId>>,

    /// Type-parameter name → contracts that bound it in some function
    /// (`T implements C<T>`); resolves method labels on a `T` receiver.
    param_bounds: FxHashMap<Symbol, Vec<DefId>>,

    /// Initializer-expression ids of positional `?` name-hole bindings.
    ///
    /// Lowering keeps no local for a name-hole binding, so the dropped
    /// initializer is an ordinary expression statement. These ids let emission
    /// spell the discard (`_ = …`) rather than leave a bare value.
    discard_exprs: FxHashSet<HirId>,

    /// Binding `DefId` → declared HIR type (parameters and locals).
    ///
    /// Populated by [`SwiftCodegen::collect_binding_types`]. The declared type
    /// is the *storage* shape (`Option<T>` for nullable bindings) even when a
    /// use-site expression carries the narrowed non-null type — the signal
    /// used to force-unwrap narrowed receiver/field/index uses.
    binding_types: FxHashMap<DefId, TypeId>,

    /// Parameters emitted as Swift optional (`T? = nil`) because they are
    /// `sponte` without a default value, even though their HIR `param.ty`
    /// is the unwrapped `T`.
    optional_bindings: FxHashSet<DefId>,

    /// Collection locals and parameters backed by a `FaberRef<T>` box
    /// (`_fabbox_<name>`) because they participate in collection sharing.
    boxed_collection_locals: FxHashSet<DefId>,
    /// Collection locals whose binding itself is reassigned (`x ← ...`), so
    /// their `_fabbox_<name>` wrapper needs `var` instead of `let`.
    reassigned_boxed_locals: FxHashSet<DefId>,

    /// Non-static value-collection struct fields `(struct_def, field_name)`
    /// backed by a `FaberRef<T>` box (`_fabbox_<field>`) so class fields
    /// share storage with aliases, arguments, and return values.
    boxed_collection_fields: FxHashSet<(DefId, Symbol)>,

    /// Function/method parameters whose Swift ABI carrier is `FaberRef<T>`
    /// directly (`_fabbox_<name>: FaberRef<T>`) so cross-call sharing works.
    boxed_value_params: FxHashSet<DefId>,

    /// For each module-defined function or method, parameter indices whose
    /// Swift parameter carries `FaberRef<T>` (`boxed_value_params`).
    boxed_param_positions: FxHashMap<DefId, FxHashSet<usize>>,

    /// Module-defined functions and methods whose Swift return type is
    /// `FaberRef<T>` so returned collections preserve shared storage.
    boxed_return_fns: FxHashSet<DefId>,

    /// The `DefId` of the function or method body currently being emitted.
    current_callable_def: Cell<Option<DefId>>,

    /// When set to a call expression's `HirId`, suppresses appending `.value`
    /// to a `boxed_return_fns` call so a box-expecting site receives the
    /// `FaberRef<T>` directly.
    suppress_boxed_call_id: Cell<Option<HirId>>,

    /// Mutable collection locals initialized from or assigned a forwarding
    /// field/index/non-null place and also rebound; refused by name until
    /// Swift lowers place-alias rebinding without value-type drift.
    refused_place_rebind_locals: FxHashSet<DefId>,

    /// Locals declared `UInt64` because their inferred `int` initializer has
    /// a wrapping-`u64` origin fitting `u64` but not `i64` (`stmt.rs`).
    /// Later assignments to these defs must land through the same `UInt64`
    /// store shape, not the bare-`Int` assignment shape.
    promoted_wrapping_u64_locals: RefCell<FxHashSet<DefId>>,

    /// The local def currently being assigned to (set by the `Assign`
    /// handler around RHS emission, restored on exit), so the implicit
    /// store can apply the promoted shape above.
    promoted_assignment_target: Cell<Option<DefId>>,

    /// Non-escaped `mut` collection parameters that are rebound (or forwarded
    /// `mut` to a callee that may rebind) and either participate in boxing or
    /// receive a boxed argument at some call site. Emitted directly as
    /// `inout FaberRef<T>` (`_fabbox_<name>: inout FaberRef<T>`) so pre-rebind
    /// mutations stay on the old box while rebinding re-points the caller's box.
    boxed_inout_rebind_params: FxHashSet<DefId>,

    /// For each module-defined function or method, parameter indices whose
    /// Swift parameter carries `inout FaberRef<T>` (`boxed_inout_rebind_params`).
    boxed_inout_rebind_positions: FxHashMap<DefId, FxHashSet<usize>>,

    /// Public free functions that keep an `inout T` public ABI wrapper and
    /// forward to an internal `_fabboxfn_` twin carrying `inout FaberRef<T>`
    /// for callers that pass boxed collections.
    public_boxed_rebind_shims: FxHashSet<DefId>,

    /// Active temporary `FaberRef<T>` variable names keyed by the argument
    /// expression's `HirId` while emitting a call wrapped in an IIFE for
    /// unboxed non-local places. Taken immediately by the callee's argument
    /// loop so nested calls never inherit outer temps.
    active_boxed_inout_temp_args: RefCell<FxHashMap<HirId, String>>,

    /// Whether the call currently being emitted targets the internal
    /// `_fabboxfn_` twin of a `public_boxed_rebind_shims` function.
    in_boxed_rebind_shim_call: Cell<bool>,

    /// For each module-defined function or method, parameter indices whose
    /// `mut` collection parameter is reassigned inside the body.
    reassigned_in_param_positions: FxHashMap<DefId, FxHashSet<usize>>,

    /// Functions and methods whose bodies are defined in the current module.
    known_local_callees: FxHashSet<DefId>,

    /// Whether any `throw` expression carries a primitive value that needs
    /// the `FaberRuntimeError` wrapper from the `FaberRuntime` package.
    has_primitive_throws: Cell<bool>,

    /// Whether generated Swift code names the `FaberRuntime.Magnus` carrier.
    uses_magnus: Cell<bool>,

    /// Whether the program names the `regex` runtime namespace (a regex or
    /// match type, or `text.escape`), which lives in the `FaberRuntime`
    /// package and whose failed conversion throws a `FaberRuntimeError`.
    uses_regex_runtime: Cell<bool>,

    /// Whether generated Swift calls the `FaberClock` runtime shim.
    uses_clock_runtime: Cell<bool>,

    /// Whether the generated program uses the `FaberRef` carrier from the
    /// `FaberRuntime` package.
    uses_ref_box: Cell<bool>,

    /// Whether emission showed a float through the `faberFractus*` display
    /// helper, which the prologue then declares.
    uses_float_display: Cell<bool>,

    /// Whether emission used the `¶` helper renderers, which require Foundation.
    uses_format_helper: Cell<bool>,

    /// Whether emission shifted or showed a raw-bits value through the
    /// `faberBits*` helpers, which the prologue then declares.
    uses_bits_helper: Cell<bool>,

    /// True while emitting code directly in the `main` body.
    in_main_frame: Cell<bool>,

    /// The raw `main args <name>` binding the entry declares. The HIR carries
    /// it as a runtime-provided local with no initializer; the entry reads the
    /// process arguments into it.
    entry_args_name: Option<Symbol>,

    /// Whether emission is inside a synchronous generator's producer closure.
    in_sync_generator: Cell<bool>,

    /// Whether emission is writing the source of a failable generator's
    /// throwing pull loop, the one position where its carrier may be named.
    in_throwing_generator_walk: Cell<bool>,

    /// Whether the function body being emitted is a failable (`throws`)
    /// function, where a throwing call needs `try`, not `try!`.
    in_failable_fn: Cell<bool>,

    /// The kernel-role function whose body is being emitted, when it is a
    /// plain kernel. Lane-loop admission reads it; shader roles never reach
    /// emission (kernel admission refuses them first).
    current_kernel: Cell<Option<Symbol>>,

    /// The lane launch whose closure body is being emitted. Tensor reads and
    /// stores of the launch roots route to the snapshots and the per-chunk
    /// write log while it is set.
    active_lane_launch: RefCell<Option<crate::expr::lane_launch::LaneLaunchState>>,
    lane_body: RefCell<Option<(*const radix_hir::HirBlock, String)>>,

    /// Whether emission spelled an `at` read, whose throwing `faberAt*`
    /// helpers the prologue then declares (need 65f5bb07).
    pub(crate) uses_at_helper: Cell<bool>,

    /// Whether emission spelled a checked list `slice`/`take` closure, whose
    /// fault payload travels in the `FaberRuntimeError` wrapper.
    pub(crate) uses_runtime_error: Cell<bool>,

    /// Whether emission spelled a trap or abort (`faberFail`/`faberAbort`),
    /// whose helpers the prologue then declares.
    pub(crate) uses_trap_helpers: Cell<bool>,

    /// Whether emission wrapped an unhandled failable call in
    /// `faberTryBang`, whose helper reads the runtime's error wrapper.
    pub(crate) uses_try_bang: Cell<bool>,

    /// Whether emission named `FaberSermo` / conversation runtime helpers.
    pub(crate) uses_sermo_runtime: Cell<bool>,

    /// Whether `faberInstallRoutes()` was emitted for this unit (so `Main.main()` calls it).
    pub(crate) has_installed_routes: Cell<bool>,

    /// Additional served `answer` routes collected from sibling package modules.
    imported_served_routes: Vec<sermo::ServedRouteInfo>,

    /// Additional `answer ... external` routes collected from sibling package modules.
    imported_external_routes: Vec<sermo::ExternalRouteInfo>,

    /// Whether the `call ⊥ default` body is being emitted: a failable call
    /// inside it spells `try?`, because its failure channel supplies the
    /// default instead of propagating (D17.8 does not apply).
    pub(crate) in_call_default: Cell<bool>,

    /// Genus `DefId` → the sink-method symbol of its `Sink` implementation
    /// (`sink`/`immerge` source spellings), for the `⇇` contract send.
    struct_sink_methods: FxHashMap<DefId, Symbol>,

    /// Open `do { } catch { }` handler bodies around the code being emitted.
    handler_depth: Cell<u32>,

    /// Whether to emit library-mode output (public API, no @main).
    output_mode: OutputMode,
    /// When true, even `PackageMember` modules emit `public` namespaces and
    /// members so `--library` packages expose cross-module types referenced by
    /// `public protocol FaberHost` and public entry classes.
    library_exports: bool,

    /// Explicit Swift module name for library-mode output.
    module_name: Option<String>,

    /// Import binding identities routed to package namespaces.
    alias_namespaces: std::collections::HashMap<DefId, String>,
    /// Resolved target identities for selectively imported members.
    selective_bindings: FxHashMap<DefId, SelectiveBinding>,
    /// Cross-file nominal and variant `DefId`s routed to the provider's
    /// package namespace.
    external_namespaces: FxHashMap<DefId, String>,
    /// Exported failable `(namespace, method_name)` pairs from sibling package modules.
    failable_namespace_methods: FxHashSet<(String, String)>,
    /// Conformance extensions deferred to file scope for a package member:
    /// Swift accepts an extension only at file scope, and a member's types are
    /// nested in its namespace enum.
    pending_extensions: std::cell::RefCell<Vec<String>>,

    /// Whether imports are links to sibling Swift files rather than unsupported single-file imports.
    package_imports_elided: bool,

    /// Runtime requirements accumulated from other package members.
    needs_seed: SwiftNeeds,
    runtime_helper_seed: RuntimeHelpers,
}

impl<'a> SwiftCodegen<'a> {
    /// The type a lookup reads for `id`: a `saturating<W>` or `trapping<W>`
    /// float cell reads as the bare float of width `W` (N7e D1). Only store
    /// and conversion boundaries tell a policy cell apart.
    pub(crate) fn ty(&self, id: TypeId) -> &'a Type {
        types::bare_float(self.types.get(id))
    }

    #[must_use]
    pub fn new(hir: &'a HirModule, types: &'a TypeTable, interner: &'a Interner) -> Self {
        let mut codegen = Self {
            names: NameCatalog::new(hir, interner),
            reduction_raw_binding: RefCell::new(None),
            types,
            mutable_loop_binders: collect_mutable_loop_binders(hir),
            failable_defs: FxHashSet::default(),
            generic_alias_defs: FxHashSet::default(),
            function_err_types: FxHashMap::default(),
            conversion_rows: Vec::new(),
            current_err_ty: Cell::new(None),
            shape_obligations: shape_boundary::SwiftShapeObligations::default(),
            enclosing_shape_calls: RefCell::new(Vec::new()),
            function_type_params: hir
                .items
                .iter()
                .flat_map(|item| match &item.kind {
                    HirItemKind::Function(func) => vec![(item.def_id, func.type_params.clone())],
                    HirItemKind::Struct(strukt) => strukt
                        .methods
                        .iter()
                        .map(|method| (method.def_id, method.func.type_params.clone()))
                        .collect(),
                    _ => Vec::new(),
                })
                .collect(),
            function_owner_type_params: hir
                .items
                .iter()
                .flat_map(|item| match &item.kind {
                    HirItemKind::Struct(strukt) => strukt
                        .methods
                        .iter()
                        .map(|method| {
                            let params = strukt
                                .type_params
                                .iter()
                                .filter(|owner| {
                                    !method
                                        .func
                                        .type_params
                                        .iter()
                                        .any(|param| param.name == owner.name)
                                })
                                .cloned()
                                .collect();
                            (method.def_id, params)
                        })
                        .collect::<Vec<_>>(),
                    _ => Vec::new(),
                })
                .collect(),
            current_function_params: RefCell::new(Vec::new()),
            current_size_witness_names: RefCell::new(Vec::new()),
            size_parameter_names: FxHashMap::default(),
            record_type_names: RefCell::new(FxHashMap::default()),
            union_carrier_names: RefCell::new(FxHashMap::default()),
            current_return_type: Cell::new(None),
            cli_entry_record: RefCell::new(None),
            cli_command_args: RefCell::new(FxHashMap::default()),
            error_type_defs: RefCell::new(FxHashSet::default()),
            perge_routes: radix_codegen_shared::breakable::PergeRoutes::default(),
            carried_step: RefCell::new(None),
            carried_counter: Cell::new(0),
            product_frames: RefCell::new(Vec::new()),
            async_functions: hir.items.iter().flat_map(|item| match &item.kind {
                HirItemKind::Function(func) if func.is_async && !func.is_generator => {
                    vec![item.def_id]
                }
                HirItemKind::Struct(strukt) => strukt
                    .methods
                    .iter()
                    .filter(|method| method.func.is_async && !method.func.is_generator)
                    .map(|method| method.def_id)
                    .collect(),
                _ => Vec::new(),
            }).collect(),
            async_value_params: hir.items.iter().filter_map(|item| match &item.kind {
                HirItemKind::Function(func) if func.params.iter().all(|param| matches!(param.mode, radix_hir::HirParamMode::Owned) && (matches!(types.get(param.ty), Type::Primitive(radix_types::Primitive::Bool | radix_types::Primitive::Int | radix_types::Primitive::Float | radix_types::Primitive::String | radix_types::Primitive::Ascii)) || matches!(types.get(param.ty), Type::Array(element) if matches!(types.get(*element), Type::Primitive(radix_types::Primitive::Int))))) => Some((item.def_id, func.params.iter().map(|param| param.default.as_ref().is_some_and(|expr| matches!(expr.kind, HirExpressionKind::Literal(_)))).collect())),
                _ => None,
            }).collect(),
            async_arg_overrides: RefCell::new(FxHashMap::default()),
            console_modules: FxHashSet::default(),
            console_operations: FxHashMap::default(),
            clock_modules: FxHashSet::default(),
            clock_sleeps: FxHashMap::default(),
            ordo_order: FxHashMap::default(),
            word_routes: FxHashMap::default(),
            struct_defs: FxHashSet::default(),
            struct_instance_fields: FxHashMap::default(),
            copy_mutable_fields: FxHashSet::default(),
            struct_type_params: FxHashMap::default(),
            struct_size_fields: FxHashMap::default(),
            generic_structs: FxHashSet::default(),
            json_genus_shapes: FxHashMap::default(),
            json_genus_requested: RefCell::new(Vec::new()),
            static_fields: FxHashSet::default(),
            enum_items: hir
                .items
                .iter()
                .filter_map(|item| match &item.kind {
                    HirItemKind::Enum(enum_item) => Some((item.def_id, enum_item.clone())),
                    _ => None,
                })
                .collect(),
            variant_fields: FxHashMap::default(),
            commune_fields: FxHashMap::default(),
            enum_variants: FxHashMap::default(),
            variant_parent: FxHashMap::default(),
            callable_labels: FxHashMap::default(),
            callable_param_tys: FxHashMap::default(),
            callable_ret_tys: FxHashMap::default(),
            callable_optional_params: FxHashMap::default(),
            struct_method_defs: FxHashMap::default(),
            interface_defs: FxHashSet::default(),
            struct_interfaces: FxHashMap::default(),
            param_bounds: FxHashMap::default(),
            binding_types: FxHashMap::default(),
            discard_exprs: FxHashSet::default(),
            optional_bindings: FxHashSet::default(),
            boxed_collection_locals: FxHashSet::default(),
            reassigned_boxed_locals: FxHashSet::default(),
            boxed_collection_fields: FxHashSet::default(),
            boxed_value_params: FxHashSet::default(),
            boxed_param_positions: FxHashMap::default(),
            boxed_return_fns: FxHashSet::default(),
            current_callable_def: Cell::new(None),
            suppress_boxed_call_id: Cell::new(None),
            refused_place_rebind_locals: FxHashSet::default(),
            promoted_wrapping_u64_locals: RefCell::new(FxHashSet::default()),
            promoted_assignment_target: Cell::new(None),
            boxed_inout_rebind_params: FxHashSet::default(),
            boxed_inout_rebind_positions: FxHashMap::default(),
            public_boxed_rebind_shims: FxHashSet::default(),
            active_boxed_inout_temp_args: RefCell::new(FxHashMap::default()),
            in_boxed_rebind_shim_call: Cell::new(false),
            reassigned_in_param_positions: FxHashMap::default(),
            known_local_callees: FxHashSet::default(),
            has_primitive_throws: Cell::new(false),
            uses_magnus: Cell::new(false),
            uses_regex_runtime: Cell::new(false),
            uses_clock_runtime: Cell::new(false),
            uses_ref_box: Cell::new(false),
            uses_float_display: Cell::new(false),
            uses_format_helper: Cell::new(false),
            uses_bits_helper: Cell::new(false),
            in_main_frame: Cell::new(false),
            entry_args_name: hir.entry_args_name,
            in_sync_generator: Cell::new(false),
            in_throwing_generator_walk: Cell::new(false),
            in_failable_fn: Cell::new(false),
            current_kernel: Cell::new(None),
            active_lane_launch: RefCell::new(None),
            lane_body: RefCell::new(None),
            uses_at_helper: Cell::new(false),
            uses_runtime_error: Cell::new(false),
            uses_trap_helpers: Cell::new(false),
            uses_try_bang: Cell::new(false),
            uses_sermo_runtime: Cell::new(false),
            has_installed_routes: Cell::new(false),
            imported_served_routes: Vec::new(),
            imported_external_routes: Vec::new(),
            in_call_default: Cell::new(false),
            struct_sink_methods: FxHashMap::default(),
            handler_depth: Cell::new(0),
            output_mode: OutputMode::Application,
            library_exports: false,
            module_name: None,
            alias_namespaces: std::collections::HashMap::new(),
            selective_bindings: FxHashMap::default(),
            external_namespaces: FxHashMap::default(),
            failable_namespace_methods: FxHashSet::default(),
            pending_extensions: std::cell::RefCell::new(Vec::new()),
            package_imports_elided: false,
            needs_seed: SwiftNeeds::default(),
            runtime_helper_seed: RuntimeHelpers::default(),
        };
        codegen.failable_defs = radix_hir::failable::derive_failable_defs(hir, Some(types));
        crate::sermo::strip_recovered_route_only_failables(&mut codegen.failable_defs, hir);
        codegen.generic_alias_defs = hir
            .items
            .iter()
            .filter(|item| match &item.kind {
                HirItemKind::TypeAlias(alias) => {
                    radix_hir::HirTypeParam::typus_params(&alias.type_params)
                        .next()
                        .is_some()
                }
                _ => false,
            })
            .map(|item| item.def_id)
            .collect();
        codegen.function_err_types = collect_function_err_types(hir);
        codegen.conversion_rows = sermo::collect_conversion_rows(hir, interner);
        codegen.size_parameter_names.extend(
            codegen
                .function_type_params
                .values()
                .flatten()
                .filter(|param| param.kind == radix_syntax::GenericParamKind::Size)
                .map(|param| (param.def_id, param.name)),
        );
        codegen.collect_struct_defs(hir);
        codegen.collect_variant_info(hir);
        codegen.collect_callable_labels(hir);
        codegen.collect_struct_method_defs(hir);
        codegen.collect_param_bounds(hir);
        codegen.collect_binding_types(hir);
        codegen.collect_boxed_collection_locals(hir);
        codegen
    }

    /// Prepare stable named carriers for structural record types.
    pub(crate) fn perge_routes(&self) -> &radix_codegen_shared::breakable::PergeRoutes {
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

    pub(crate) fn enter_carried_loop(
        &self,
        loop_id: radix_hir::HirId,
    ) -> Option<Option<radix_hir::HirId>> {
        let mut guard = self.carried_step.borrow_mut();
        let context = guard.as_mut()?;
        if context.bodies.iter().any(|(id, _)| *id == loop_id) {
            Some(context.active_loop.replace(loop_id))
        } else {
            None
        }
    }

    pub(crate) fn leave_carried_loop(&self, previous: Option<Option<radix_hir::HirId>>) {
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

    pub(crate) fn product_entry(
        &self,
        source_id: HirId,
    ) -> Option<crate::expr::product::HeldEntry> {
        let frames = self.product_frames.borrow();
        for frame in frames.iter().rev() {
            if let Some(entry) = frame.get(source_id) {
                return Some(entry.clone());
            }
        }
        None
    }

    pub(crate) fn push_product_frame(&self, frame: crate::expr::product::ProductFrame) {
        self.product_frames.borrow_mut().push(frame);
    }

    pub(crate) fn pop_product_frame(&self) {
        self.product_frames.borrow_mut().pop();
    }

    pub(crate) fn prepare_record_type_names(&self) {
        let types = self.types;
        let mut names = self.record_type_names.borrow_mut();
        names.clear();
        let mut next = 0u32;
        for index in 0..types.type_count() {
            let type_id = TypeId(u32::try_from(index).unwrap_or(u32::MAX));
            if let Type::Record(fields) = types.get(type_id) {
                // A source spelling that still holds an element hole leaves a
                // second, partially-solved record in the table; the binding is
                // typed with the solved record's `TypeId`. Naming the partial
                // one would make `type_to_swift` render its `Infer` field.
                if fields
                    .values()
                    .any(|field_ty| Self::type_holds_unsolved_hole(types, *field_ty))
                {
                    continue;
                }
                names.insert(type_id, format!("__FaberRecord{next}"));
                next += 1;
            }
        }
    }

    pub(crate) fn record_type_name(&self, type_id: TypeId) -> Option<String> {
        self.record_type_names.borrow().get(&type_id).cloned()
    }

    /// Whether `type_id` still contains an unsolved inference hole anywhere
    /// inside its structure (`Infer`, `InferUnion`, `MarkerHole`). Cycles are
    /// closed by the seen-set.
    fn type_holds_unsolved_hole(types: &TypeTable, type_id: TypeId) -> bool {
        fn walk(types: &TypeTable, type_id: TypeId, seen: &mut FxHashSet<TypeId>) -> bool {
            if !seen.insert(type_id) {
                return false;
            }
            match types.get(type_id) {
                Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. } => true,
                Type::Array(inner)
                | Type::BoundedArray { element: inner, .. }
                | Type::Queue(inner)
                | Type::BoundedQueue { element: inner, .. }
                | Type::Stack(inner)
                | Type::BoundedStack { element: inner, .. }
                | Type::Option(inner)
                | Type::Set(inner)
                | Type::Atomic(inner)
                | Type::Range(inner, _)
                | Type::Cursor(inner)
                | Type::Promise(inner)
                | Type::Ref(_, inner)
                | Type::Alias(_, inner) => walk(types, *inner, seen),
                Type::Map(key, value)
                | Type::Ledger(key, value)
                | Type::PromiseFailable(key, value)
                | Type::AsyncCursor(key, value) => {
                    walk(types, *key, seen) || walk(types, *value, seen)
                }
                Type::Record(fields) => fields.values().any(|field| walk(types, *field, seen)),
                Type::Tuple(elems) | Type::Union(elems) | Type::Intersection(elems) => {
                    elems.iter().any(|elem| walk(types, *elem, seen))
                }
                Type::Applied(base, args) => {
                    walk(types, *base, seen)
                        || args.iter().any(|arg| match arg {
                            AppliedArg::Type(inner) => walk(types, *inner, seen),
                            AppliedArg::Size(_) | AppliedArg::Policy(_) => false,
                        })
                }
                _ => false,
            }
        }
        walk(types, type_id, &mut FxHashSet::default())
    }

    pub(crate) fn record_type_declarations(&self) -> Vec<(TypeId, String)> {
        let mut declarations = self
            .record_type_names
            .borrow()
            .iter()
            .map(|(type_id, name)| (*type_id, name.clone()))
            .collect::<Vec<_>>();
        declarations.sort_by_key(|(type_id, _)| type_id.0);
        declarations
    }

    pub(crate) fn has_description_field_record(&self) -> bool {
        self.record_type_names.borrow().keys().any(|type_id| {
            matches!(
                self.types.get(*type_id),
                Type::Record(fields) if types::record_has_description_field(self, fields)
            )
        })
    }

    pub(crate) fn record_describable_method(&self) -> String {
        let mut name = "__faber_description".to_owned();
        while self.record_type_names.borrow().keys().any(|type_id| {
            matches!(
                self.types.get(*type_id),
                Type::Record(fields)
                    if fields
                        .keys()
                        .any(|field| self.resolve_ident(*field) == name)
            )
        }) {
            name.push('_');
        }
        name
    }

    /// Declared HIR type of a binding (parameter or local). `None` when the
    /// binding is unknown to the codegen (e.g. a foreign cross-unit symbol).
    pub(crate) fn binding_type(&self, def_id: DefId) -> Option<TypeId> {
        self.binding_types.get(&def_id).copied()
    }

    /// Whether a binding's Swift storage is an optional (`T?`): a nullable
    /// parameter (`T ∪ none`) or a `sponte` parameter omission (`T? = nil`).
    pub(crate) fn is_optional_binding(&self, def_id: DefId) -> bool {
        self.optional_bindings.contains(&def_id)
    }

    /// Collect the declared HIR type of every parameter and local. Nullable
    /// bindings declare `Option(T)` — the storage shape the narrowed-use
    /// unwrap keys on.
    fn collect_binding_types(&mut self, hir: &HirModule) {
        struct BindingTypeCollector {
            bindings: FxHashMap<DefId, TypeId>,
            optional_bindings: FxHashSet<DefId>,
            params: Vec<(DefId, TypeId)>,
        }

        use radix_hir::visit::walk_local;

        impl HirVisitor for BindingTypeCollector {
            fn visit_param(&mut self, param: &radix_hir::HirParam) {
                self.bindings.insert(param.def_id, param.ty);
                self.params.push((param.def_id, param.ty));
                if param.sponte && param.default.is_none() {
                    self.optional_bindings.insert(param.def_id);
                }
            }

            fn visit_local(&mut self, local: &radix_hir::HirLocal) {
                if let Some(ty) = local.ty {
                    self.bindings.insert(local.def_id, ty);
                }
                walk_local(self, local);
            }

            fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
                if let radix_hir::HirExpressionKind::CarriedReduce {
                    carry: (def_id, _),
                    state_ty: Some(ty),
                    ..
                } = &expr.kind
                {
                    self.bindings.insert(*def_id, *ty);
                }
                radix_hir::visit::walk_expr(self, expr);
            }
        }

        let mut collector = BindingTypeCollector {
            bindings: FxHashMap::default(),
            optional_bindings: FxHashSet::default(),
            params: Vec::new(),
        };
        HirVisitor::visit_program(&mut collector, hir);
        // A nullable parameter (`T ∪ none`) has `T?` storage just as a
        // defaultless `sponte` parameter does.
        for (def_id, ty) in &collector.params {
            if crate::expr::is_swift_optional_type(self, *ty) {
                collector.optional_bindings.insert(*def_id);
            }
        }
        self.binding_types = collector.bindings;
        self.optional_bindings = collector.optional_bindings;
    }

    /// Collect mutable value-collection locals and parameters that participate
    /// Collect value-collection locals, class fields, parameters, and return
    /// slots that participate in collection sharing so they lower through a
    /// shared `FaberRef<T>` box, plus any non-boxed place-aliased collection
    /// locals that are rebound.
    fn collect_boxed_collection_locals(&mut self, hir: &HirModule) {
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        enum BoxNode {
            Binding(DefId),
            Field(DefId, Symbol),
            Return(DefId),
        }

        fn is_non_slice_place_expr(expr: &HirExpression) -> bool {
            if matches!(
                &expr.kind,
                HirExpressionKind::Index(_, index)
                    if matches!(index.kind, HirExpressionKind::Range { .. })
            ) {
                return false;
            }
            matches!(
                &expr.kind,
                HirExpressionKind::Field(..)
                    | HirExpressionKind::Index(..)
                    | HirExpressionKind::NonNull(..)
            )
        }

        fn is_copy_or_own_expr(expr: &HirExpression) -> bool {
            let mut cur = expr;
            while let HirExpressionKind::Marked { marker, expr: next } = &cur.kind {
                if matches!(
                    marker,
                    radix_hir::HirArgMarker::Copy | radix_hir::HirArgMarker::Own
                ) {
                    return true;
                }
                cur = next;
            }
            false
        }

        fn peel_non_copy_marks(mut expr: &HirExpression) -> Option<&HirExpression> {
            while let HirExpressionKind::Marked { marker, expr: next } = &expr.kind {
                if matches!(
                    marker,
                    radix_hir::HirArgMarker::Copy | radix_hir::HirArgMarker::Own
                ) {
                    return None;
                }
                expr = next;
            }
            Some(expr)
        }

        struct BoxedCollectionCollector<'a> {
            codegen: &'a SwiftCodegen<'a>,
            candidates: FxHashSet<DefId>,
            immutable_locals: FxHashSet<DefId>,
            candidate_fields: FxHashSet<(DefId, Symbol)>,
            candidate_params: FxHashSet<DefId>,
            candidate_returns: FxHashSet<DefId>,
            param_owner: FxHashMap<DefId, (DefId, usize)>,
            callable_param_defs: FxHashMap<DefId, Vec<DefId>>,
            protocol_struct_methods: FxHashSet<DefId>,
            escaped_fn_values: FxHashSet<DefId>,
            fn_value_escapes: FxHashSet<DefId>,
            shim_eligible_public_fns: FxHashSet<DefId>,
            init_edges: Vec<(DefId, DefId)>,
            assign_edges: Vec<(DefId, DefId)>,
            flow_edges: Vec<(BoxNode, BoxNode)>,
            place_init_locals: FxHashMap<DefId, Option<(DefId, Symbol)>>,
            reassigned_locals: FxHashSet<DefId>,
            place_assigned_locals: FxHashMap<DefId, Option<(DefId, Symbol)>>,
            in_mode_params: FxHashSet<DefId>,
            non_inout_boxable_params: FxHashSet<DefId>,
            known_local_callees: FxHashSet<DefId>,
            local_callables: Vec<(DefId, Vec<(usize, DefId)>)>,
            mut_call_edges: Vec<(DefId, DefId, usize)>,
            mut_field_call_edges: Vec<((DefId, Symbol), DefId, usize)>,
            current_fn: Option<DefId>,
        }

        impl BoxedCollectionCollector<'_> {
            fn is_inout_collection_param(&self, param: &radix_hir::HirParam) -> bool {
                let (marker, payload) = self.codegen.types.peel_access_marker(param.ty);
                let mut inner = payload;
                while let Type::Alias(_, next) = self.codegen.types.get(inner) {
                    inner = *next;
                }
                (matches!(param.mode, radix_hir::HirParamMode::Mut)
                    || matches!(marker, Some(radix_types::AccessMarker::Mut)))
                    && stmt::is_value_collection(self.codegen, inner)
            }

            fn is_boxable_value_param(&self, param: &radix_hir::HirParam) -> bool {
                if param.sponte || param.default.is_some() {
                    return false;
                }
                let (marker, payload) = self.codegen.types.peel_access_marker(param.ty);
                if matches!(
                    marker,
                    Some(radix_types::AccessMarker::Copy | radix_types::AccessMarker::Own)
                ) {
                    return false;
                }
                let mut inner = payload;
                while let Type::Alias(_, next) = self.codegen.types.get(inner) {
                    inner = *next;
                }
                stmt::is_value_collection(self.codegen, inner)
            }

            fn is_boxable_return(&self, func: &radix_hir::HirFunction) -> bool {
                if func.is_generator || func.body.is_none() {
                    return false;
                }
                let Some(ret_ty) = func.ret_ty else {
                    return false;
                };
                let (marker, payload) = self.codegen.types.peel_access_marker(ret_ty);
                if matches!(
                    marker,
                    Some(radix_types::AccessMarker::Copy | radix_types::AccessMarker::Own)
                ) {
                    return false;
                }
                let mut inner = payload;
                while let Type::Alias(_, next) = self.codegen.types.get(inner) {
                    inner = *next;
                }
                stmt::is_value_collection(self.codegen, inner)
            }

            fn expr_to_node(&self, expr: &HirExpression) -> Option<BoxNode> {
                let inner = peel_non_copy_marks(expr)?;
                match &inner.kind {
                    HirExpressionKind::Path(def_id) => Some(BoxNode::Binding(*def_id)),
                    HirExpressionKind::Field(object, field) => self
                        .codegen
                        .struct_def_of_expr(object)
                        .map(|struct_def| BoxNode::Field(struct_def, *field)),
                    HirExpressionKind::Call(callee, ..) => match &callee.kind {
                        HirExpressionKind::Path(def_id) => Some(BoxNode::Return(*def_id)),
                        _ => None,
                    },
                    HirExpressionKind::MethodCall(receiver, method, ..) => self
                        .codegen
                        .struct_def_of_expr(receiver)
                        .and_then(|struct_def| self.codegen.method_def_id(struct_def, *method))
                        .map(BoxNode::Return),
                    _ => None,
                }
            }

            fn record_return_flow(&mut self, fn_def: DefId, expr: &HirExpression) {
                if peel_non_copy_marks(expr).is_some_and(|inner| {
                    matches!(
                        inner.kind,
                        HirExpressionKind::If { .. } | HirExpressionKind::Match { .. }
                    )
                }) {
                    // Branching values cannot yet forward their branch boxes.
                    self.candidate_returns.remove(&fn_def);
                } else if let Some(src) = self.expr_to_node(expr) {
                    self.flow_edges.push((src, BoxNode::Return(fn_def)));
                }
            }

            fn field_place(&self, expr: &HirExpression) -> Option<(DefId, Symbol)> {
                if let HirExpressionKind::Field(object, field) = &expr.kind {
                    return self
                        .codegen
                        .struct_def_of_expr(object)
                        .map(|struct_def| (struct_def, *field));
                }
                None
            }

            fn record_callable(&mut self, def_id: DefId, func: &radix_hir::HirFunction) {
                if func.body.is_none() {
                    return;
                }
                self.known_local_callees.insert(def_id);
                let params = func
                    .params
                    .iter()
                    .enumerate()
                    .filter(|(_, param)| self.is_inout_collection_param(param))
                    .map(|(idx, param)| (idx, param.def_id))
                    .collect();
                self.local_callables.push((def_id, params));
                self.callable_param_defs.insert(
                    def_id,
                    func.params.iter().map(|param| param.def_id).collect(),
                );
                if !self.protocol_struct_methods.contains(&def_id) {
                    for (idx, param) in func.params.iter().enumerate() {
                        if self.is_boxable_value_param(param) {
                            self.candidate_params.insert(param.def_id);
                            self.param_owner.insert(param.def_id, (def_id, idx));
                        }
                    }
                    if self.is_boxable_return(func) {
                        self.candidate_returns.insert(def_id);
                    }
                }
            }

            fn record_call_flow_edges(
                &mut self,
                callee_def: Option<DefId>,
                args: &[radix_hir::HirCallArg],
                labels: Option<&[Option<Symbol>]>,
            ) {
                let Some(callee_def) = callee_def else {
                    return;
                };
                let Some(param_defs) = self.callable_param_defs.get(&callee_def).cloned() else {
                    return;
                };
                for (arg_idx, arg) in args.iter().enumerate() {
                    if matches!(
                        arg.marker,
                        Some(radix_hir::HirArgMarker::Copy | radix_hir::HirArgMarker::Own)
                    ) {
                        continue;
                    }
                    let target_idx = match arg.name {
                        Some(label) => {
                            labels.and_then(|ls| ls.iter().position(|l| *l == Some(label)))
                        }
                        None => Some(arg_idx),
                    };
                    let Some(param_def) = target_idx.and_then(|idx| param_defs.get(idx)).copied()
                    else {
                        continue;
                    };
                    if let Some(src) = self.expr_to_node(&arg.expr) {
                        self.flow_edges.push((src, BoxNode::Binding(param_def)));
                    }
                }
            }

            fn record_call_mut_edges(
                &mut self,
                callee_def: Option<DefId>,
                args: &[radix_hir::HirCallArg],
                labels: Option<&[Option<Symbol>]>,
                param_tys: Option<&[TypeId]>,
                param_modes: Option<&[radix_types::SemanticParamMode]>,
            ) {
                for (arg_idx, arg) in args.iter().enumerate() {
                    let mut has_mut_marker =
                        matches!(arg.marker, Some(radix_hir::HirArgMarker::Mut));
                    let mut inner = &arg.expr;
                    while let HirExpressionKind::Marked { marker, expr: next } = &inner.kind {
                        if matches!(marker, radix_hir::HirArgMarker::Mut) {
                            has_mut_marker = true;
                        }
                        inner = next;
                    }
                    let target_idx = match arg.name {
                        Some(label) => {
                            labels.and_then(|ls| ls.iter().position(|l| *l == Some(label)))
                        }
                        None => Some(arg_idx),
                    };
                    let is_mutable = (has_mut_marker
                        || target_idx
                            .and_then(|idx| param_modes.and_then(|modes| modes.get(idx)))
                            .is_some_and(|mode| *mode == radix_types::SemanticParamMode::MutRef)
                        || target_idx
                            .and_then(|idx| param_tys.and_then(|tys| tys.get(idx)))
                            .is_some_and(|ty| {
                                self.codegen.types.peel_access_marker(*ty).0
                                    == Some(radix_types::AccessMarker::Mut)
                            }))
                        && target_idx
                            .and_then(|idx| param_tys.and_then(|tys| tys.get(idx)))
                            .is_none_or(|ty| crate::types::payload_needs_inout(self.codegen, *ty));
                    if !is_mutable {
                        continue;
                    }
                    match &inner.kind {
                        HirExpressionKind::Path(arg_def) => {
                            if let (Some(target_def), Some(idx)) = (callee_def, target_idx) {
                                self.mut_call_edges.push((*arg_def, target_def, idx));
                            } else {
                                self.reassigned_locals.insert(*arg_def);
                            }
                        }
                        HirExpressionKind::Field(object, field) => {
                            if let (Some(struct_def), Some(target_def), Some(idx)) = (
                                self.codegen.struct_def_of_expr(object),
                                callee_def,
                                target_idx,
                            ) {
                                self.mut_field_call_edges.push((
                                    (struct_def, *field),
                                    target_def,
                                    idx,
                                ));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        impl HirVisitor for BoxedCollectionCollector<'_> {
            fn visit_item(&mut self, item: &radix_hir::HirItem) {
                match &item.kind {
                    radix_hir::HirItemKind::Function(func) => {
                        let prev_fn = self.current_fn.replace(item.def_id);
                        radix_hir::visit::walk_item(self, item);
                        if let Some(body) = &func.body
                            && let Some(tail) = &body.expr
                        {
                            self.record_return_flow(item.def_id, tail);
                        }
                        self.current_fn = prev_fn;
                        return;
                    }
                    _ => {}
                }
                radix_hir::visit::walk_item(self, item);
            }

            fn visit_method(&mut self, method: &radix_hir::HirMethod) {
                let prev_fn = self.current_fn.replace(method.def_id);
                radix_hir::visit::walk_method(self, method);
                if let Some(body) = &method.func.body
                    && let Some(tail) = &body.expr
                {
                    self.record_return_flow(method.def_id, tail);
                }
                self.current_fn = prev_fn;
            }

            fn visit_param(&mut self, param: &radix_hir::HirParam) {
                if self.is_inout_collection_param(param) {
                    self.candidates.insert(param.def_id);
                    self.in_mode_params.insert(param.def_id);
                    if param.sponte || param.default.is_some() {
                        self.non_inout_boxable_params.insert(param.def_id);
                    }
                }
            }

            fn visit_local(&mut self, local: &radix_hir::HirLocal) {
                if stmt::is_boxed_collection_candidate(self.codegen, local) {
                    self.candidates.insert(local.def_id);
                    if !local.mutable {
                        self.immutable_locals.insert(local.def_id);
                    }
                    if let Some(init) = local.init.as_ref() {
                        if let HirExpressionKind::Path(src) = &init.kind {
                            self.init_edges.push((local.def_id, *src));
                        } else if is_non_slice_place_expr(init) {
                            self.place_init_locals
                                .insert(local.def_id, self.field_place(init));
                        }
                        if !is_copy_or_own_expr(init)
                            && !matches!(
                                &init.kind,
                                HirExpressionKind::Index(_, index)
                                    if matches!(index.kind, HirExpressionKind::Range { .. })
                            )
                            && let Some(src) = self.expr_to_node(init)
                        {
                            self.flow_edges.push((src, BoxNode::Binding(local.def_id)));
                        }
                    }
                }
                radix_hir::visit::walk_local(self, local);
            }

            fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
                if let radix_hir::HirStatementKind::Return(Some(expr)) = &stmt.kind
                    && let Some(fn_def) = self.current_fn
                {
                    self.record_return_flow(fn_def, expr);
                }
                radix_hir::visit::walk_stmt(self, stmt);
            }

            fn visit_expr(&mut self, expr: &HirExpression) {
                match &expr.kind {
                    HirExpressionKind::Path(def_id) => {
                        if self.known_local_callees.contains(def_id) {
                            self.escaped_fn_values.insert(*def_id);
                            self.fn_value_escapes.insert(*def_id);
                        }
                    }
                    HirExpressionKind::Assign(lhs, rhs) => {
                        if let HirExpressionKind::Path(l) = &lhs.kind {
                            self.reassigned_locals.insert(*l);
                            if let HirExpressionKind::Path(r) = &rhs.kind {
                                self.assign_edges.push((*l, *r));
                            } else if is_non_slice_place_expr(rhs) {
                                self.place_assigned_locals.insert(*l, self.field_place(rhs));
                            }
                            if let Some(src) = self.expr_to_node(rhs) {
                                self.flow_edges.push((src, BoxNode::Binding(*l)));
                            }
                        } else if let HirExpressionKind::Field(object, field) = &lhs.kind
                            && let Some(struct_def) = self.codegen.struct_def_of_expr(object)
                            && let Some(src) = self.expr_to_node(rhs)
                        {
                            self.flow_edges
                                .push((src, BoxNode::Field(struct_def, *field)));
                        }
                    }
                    HirExpressionKind::ConversionAssign { target, .. } => {
                        if let HirExpressionKind::Path(l) = &target.kind {
                            self.reassigned_locals.insert(*l);
                        }
                    }
                    HirExpressionKind::Struct(def_id, fields) => {
                        for (field_name, value) in fields {
                            if let Some(src) = self.expr_to_node(value) {
                                self.flow_edges
                                    .push((src, BoxNode::Field(*def_id, *field_name)));
                            }
                        }
                    }
                    HirExpressionKind::Ascribe {
                        target,
                        entries: Some(fields),
                        ..
                    } => {
                        let struct_def = match self.codegen.ty(*target) {
                            Type::Struct(def_id) => Some(*def_id),
                            Type::Applied(base, _) => match self.codegen.ty(*base) {
                                Type::Struct(def_id) => Some(*def_id),
                                _ => None,
                            },
                            _ => None,
                        };
                        if let Some(struct_def) = struct_def {
                            for field in fields {
                                if let (
                                    radix_hir::HirObjectKey::Ident(name)
                                    | radix_hir::HirObjectKey::String(name),
                                    Some(value),
                                ) = (&field.key, &field.value)
                                    && let Some(src) = self.expr_to_node(value)
                                {
                                    self.flow_edges
                                        .push((src, BoxNode::Field(struct_def, *name)));
                                }
                            }
                        }
                    }
                    HirExpressionKind::Call(callee, _, args, _) => {
                        let callee_def = match &callee.kind {
                            HirExpressionKind::Path(def_id) => Some(*def_id),
                            _ => None,
                        };
                        let labels = callee_def.and_then(|id| self.codegen.callable_labels(id));
                        let mut func_param_tys = None;
                        let mut func_param_modes = None;
                        let param_tys = callee_def
                            .and_then(|id| self.codegen.callable_param_tys(id))
                            .or_else(|| {
                                let ty = callee.ty?;
                                match self.codegen.ty(ty) {
                                    Type::Func(sig) => {
                                        func_param_modes = Some(
                                            sig.params.iter().map(|p| p.mode).collect::<Vec<_>>(),
                                        );
                                        func_param_tys = Some(
                                            sig.params.iter().map(|p| p.ty).collect::<Vec<_>>(),
                                        );
                                        func_param_tys.as_deref()
                                    }
                                    _ => None,
                                }
                            });
                        self.record_call_mut_edges(
                            callee_def,
                            args,
                            labels,
                            param_tys,
                            func_param_modes.as_deref(),
                        );
                        self.record_call_flow_edges(callee_def, args, labels);
                        // Walk arguments (and non-Path callee) without marking
                        // a direct `Path(callee_def)` as an escaped fn value.
                        if !matches!(callee.kind, HirExpressionKind::Path(_)) {
                            self.visit_expr(callee);
                        }
                        for arg in args {
                            self.visit_expr(&arg.expr);
                        }
                        return;
                    }
                    HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                        let receiver_def = self
                            .codegen
                            .struct_def_of_expr(receiver)
                            .or_else(|| self.codegen.receiver_interface_def(receiver));
                        let callee_def = receiver_def
                            .and_then(|def_id| self.codegen.method_def_id(def_id, *method));
                        let labels = receiver_def
                            .and_then(|def_id| self.codegen.method_labels(def_id, *method))
                            .or_else(|| self.codegen.bound_method_labels(receiver, *method));
                        let param_tys = receiver_def
                            .and_then(|def_id| self.codegen.method_param_tys(def_id, *method))
                            .or_else(|| self.codegen.bound_method_param_tys(receiver, *method));
                        self.record_call_mut_edges(callee_def, args, labels, param_tys, None);
                        self.record_call_flow_edges(callee_def, args, labels);
                    }
                    HirExpressionKind::OptionalChain(
                        _,
                        radix_hir::HirOptionalChainKind::Call(args),
                    ) => {
                        self.record_call_mut_edges(None, args, None, None, None);
                    }
                    _ => {}
                }
                radix_hir::visit::walk_expr(self, expr);
            }
        }

        let mut collector = BoxedCollectionCollector {
            codegen: self,
            candidates: FxHashSet::default(),
            immutable_locals: FxHashSet::default(),
            candidate_fields: FxHashSet::default(),
            candidate_params: FxHashSet::default(),
            candidate_returns: FxHashSet::default(),
            param_owner: FxHashMap::default(),
            callable_param_defs: FxHashMap::default(),
            protocol_struct_methods: FxHashSet::default(),
            escaped_fn_values: FxHashSet::default(),
            fn_value_escapes: FxHashSet::default(),
            shim_eligible_public_fns: FxHashSet::default(),
            init_edges: Vec::new(),
            assign_edges: Vec::new(),
            flow_edges: Vec::new(),
            place_init_locals: FxHashMap::default(),
            reassigned_locals: FxHashSet::default(),
            place_assigned_locals: FxHashMap::default(),
            in_mode_params: FxHashSet::default(),
            non_inout_boxable_params: FxHashSet::default(),
            known_local_callees: FxHashSet::default(),
            local_callables: Vec::new(),
            mut_call_edges: Vec::new(),
            mut_field_call_edges: Vec::new(),
            current_fn: None,
        };

        // Pre-pass: register all module struct fields and local callables so
        // forward calls and struct initializers resolve during the HIR walk.
        for item in &hir.items {
            match &item.kind {
                radix_hir::HirItemKind::Struct(strukt) => {
                    for field in &strukt.fields {
                        if !field.is_static() && stmt::is_value_collection(self, field.ty) {
                            collector.candidate_fields.insert((item.def_id, field.name));
                        }
                    }
                    if !strukt.implements.is_empty() {
                        for method in &strukt.methods {
                            collector.protocol_struct_methods.insert(method.def_id);
                        }
                    }
                    for method in &strukt.methods {
                        collector.record_callable(method.def_id, &method.func);
                    }
                }
                radix_hir::HirItemKind::Function(func) => {
                    collector.record_callable(item.def_id, func);
                    let is_public = item
                        .annotations
                        .iter()
                        .any(|ann| matches!(self.resolve_symbol(ann.family), "publica" | "public"));
                    if is_public {
                        collector.escaped_fn_values.insert(item.def_id);
                        if func.test.is_none()
                            && !func.is_generator
                            && func.cli_args.is_none()
                            && self.return_only_size_params(item.def_id).is_empty()
                        {
                            collector.shim_eligible_public_fns.insert(item.def_id);
                        }
                    }
                }
                _ => {}
            }
        }

        HirVisitor::visit_program(&mut collector, hir);

        // Functions used as first-class values keep plain Swift ABI signatures.
        for escaped in &collector.escaped_fn_values {
            collector.candidate_returns.remove(escaped);
            if let Some(params) = collector.callable_param_defs.get(escaped) {
                for p in params {
                    collector.candidate_params.remove(p);
                }
            }
        }

        fn is_valid_node(collector: &BoxedCollectionCollector<'_>, node: BoxNode) -> bool {
            match node {
                BoxNode::Binding(id) => {
                    collector.candidates.contains(&id) || collector.candidate_params.contains(&id)
                }
                BoxNode::Field(s, f) => collector.candidate_fields.contains(&(s, f)),
                BoxNode::Return(fn_def) => collector.candidate_returns.contains(&fn_def),
            }
        }

        let mut boxed_fields: FxHashSet<(DefId, Symbol)> = FxHashSet::default();
        let mut boxed_value_params: FxHashSet<DefId> = FxHashSet::default();
        let mut boxed_returns: FxHashSet<DefId> = FxHashSet::default();
        let mut boxed: FxHashSet<DefId> = FxHashSet::default();

        // Seed 1: cross-boundary sharing (class fields, returns, non-mut params).
        for &(src, dst) in &collector.flow_edges {
            if !is_valid_node(&collector, src) || !is_valid_node(&collector, dst) {
                continue;
            }
            let seed_both = match (src, dst) {
                // Storing any collection node into a class field shares storage.
                (_, BoxNode::Field(..)) => true,
                // Returning a class field or parameter preserves identity across return.
                (BoxNode::Field(..) | BoxNode::Binding(_), BoxNode::Return(_))
                    if matches!(src, BoxNode::Field(..))
                        || matches!(src, BoxNode::Binding(id) if collector.candidate_params.contains(&id)) =>
                {
                    true
                }
                // Reading a class field into an immutable `let` local cannot use
                // Swift's mutable computed forwarding property.
                (BoxNode::Field(..), BoxNode::Binding(l))
                    if collector.immutable_locals.contains(&l) =>
                {
                    true
                }
                // Non-mut parameter aliased by a local must arrive as FaberRef.
                (BoxNode::Binding(p), BoxNode::Binding(l))
                    if collector.candidate_params.contains(&p)
                        && !collector.in_mode_params.contains(&p)
                        && collector.candidates.contains(&l) =>
                {
                    true
                }
                _ => false,
            };
            if seed_both {
                for node in [src, dst] {
                    match node {
                        BoxNode::Field(s, f) => {
                            boxed_fields.insert((s, f));
                        }
                        BoxNode::Return(fn_def) => {
                            boxed_returns.insert(fn_def);
                        }
                        BoxNode::Binding(id) => {
                            if collector.candidate_params.contains(&id) {
                                boxed_value_params.insert(id);
                            }
                            boxed.insert(id);
                        }
                    }
                }
            }
        }

        // Fixed-point propagation across flow edges for fields, returns, params,
        // and locals participating in cross-boundary sharing.
        loop {
            let mut changed = false;
            for &(src, dst) in &collector.flow_edges {
                if !is_valid_node(&collector, src) || !is_valid_node(&collector, dst) {
                    continue;
                }
                let src_boxed = match src {
                    BoxNode::Field(s, f) => boxed_fields.contains(&(s, f)),
                    BoxNode::Return(fn_def) => boxed_returns.contains(&fn_def),
                    BoxNode::Binding(id) => {
                        if collector.param_owner.contains_key(&id) {
                            boxed_value_params.contains(&id)
                        } else {
                            boxed.contains(&id)
                        }
                    }
                };
                let dst_boxed = match dst {
                    BoxNode::Field(s, f) => boxed_fields.contains(&(s, f)),
                    BoxNode::Return(fn_def) => boxed_returns.contains(&fn_def),
                    BoxNode::Binding(id) => {
                        if collector.param_owner.contains_key(&id) {
                            boxed_value_params.contains(&id)
                        } else {
                            boxed.contains(&id)
                        }
                    }
                };
                if dst_boxed && !src_boxed {
                    match src {
                        BoxNode::Field(s, f) => changed |= boxed_fields.insert((s, f)),
                        BoxNode::Return(fn_def) => changed |= boxed_returns.insert(fn_def),
                        BoxNode::Binding(id) => {
                            if collector.candidate_params.contains(&id) {
                                changed |= boxed_value_params.insert(id);
                                changed |= boxed.insert(id);
                            } else if collector.candidates.contains(&id) {
                                changed |= boxed.insert(id);
                            }
                        }
                    }
                }
                // Forward-propagate from a boxed source to a local, field, or
                // return (not unconditionally to an unboxed read-only param).
                if src_boxed && !dst_boxed {
                    match dst {
                        BoxNode::Field(s, f) => changed |= boxed_fields.insert((s, f)),
                        BoxNode::Return(fn_def) => changed |= boxed_returns.insert(fn_def),
                        BoxNode::Binding(id)
                            if !collector.param_owner.contains_key(&id)
                                && collector.candidates.contains(&id) =>
                        {
                            changed |= boxed.insert(id);
                        }
                        BoxNode::Binding(_) => {}
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Only non-boxed field/index/non-null places form forwarding `place_rooted`
        // locals (keeping plain field-place forwarding untouched when the field
        // never participates in FaberRef sharing).
        let mut place_rooted: FxHashSet<DefId> = collector
            .place_init_locals
            .iter()
            .filter_map(|(id, field)| {
                let is_boxed_field = field.is_some_and(|key| boxed_fields.contains(&key));
                (!is_boxed_field).then_some(*id)
            })
            .collect();
        loop {
            let mut changed = false;
            for (lhs, rhs) in &collector.init_edges {
                if place_rooted.contains(rhs)
                    && collector.candidates.contains(lhs)
                    && place_rooted.insert(*lhs)
                {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        collector.candidates.retain(|id| !place_rooted.contains(id));

        // Seed 2 (existing): local-to-local and inout-param-to-local aliasing.
        for (lhs, rhs) in collector
            .init_edges
            .iter()
            .chain(collector.assign_edges.iter())
        {
            if collector.candidates.contains(lhs) && collector.candidates.contains(rhs) {
                boxed.insert(*lhs);
                boxed.insert(*rhs);
            }
        }
        // Re-propagate once more so a local boxed by local-to-local aliasing
        // propagates to any return/field/local connected to it.
        loop {
            let mut changed = false;
            for &(src, dst) in &collector.flow_edges {
                if !is_valid_node(&collector, src) || !is_valid_node(&collector, dst) {
                    continue;
                }
                let src_boxed = match src {
                    BoxNode::Field(s, f) => boxed_fields.contains(&(s, f)),
                    BoxNode::Return(fn_def) => boxed_returns.contains(&fn_def),
                    BoxNode::Binding(id) => {
                        if collector.param_owner.contains_key(&id) {
                            boxed_value_params.contains(&id)
                        } else {
                            boxed.contains(&id)
                        }
                    }
                };
                let dst_boxed = match dst {
                    BoxNode::Field(s, f) => boxed_fields.contains(&(s, f)),
                    BoxNode::Return(fn_def) => boxed_returns.contains(&fn_def),
                    BoxNode::Binding(id) => {
                        if collector.param_owner.contains_key(&id) {
                            boxed_value_params.contains(&id)
                        } else {
                            boxed.contains(&id)
                        }
                    }
                };
                if dst_boxed && !src_boxed {
                    match src {
                        BoxNode::Field(s, f) => changed |= boxed_fields.insert((s, f)),
                        BoxNode::Return(fn_def) => changed |= boxed_returns.insert(fn_def),
                        BoxNode::Binding(id) => {
                            if collector.candidate_params.contains(&id) {
                                changed |= boxed_value_params.insert(id);
                                changed |= boxed.insert(id);
                            } else if collector.candidates.contains(&id) {
                                changed |= boxed.insert(id);
                            }
                        }
                    }
                }
                if src_boxed && !dst_boxed {
                    match dst {
                        BoxNode::Field(s, f) => changed |= boxed_fields.insert((s, f)),
                        BoxNode::Return(fn_def) => changed |= boxed_returns.insert(fn_def),
                        BoxNode::Binding(id)
                            if !collector.param_owner.contains_key(&id)
                                && collector.candidates.contains(&id) =>
                        {
                            changed |= boxed.insert(id);
                        }
                        BoxNode::Binding(_) => {}
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let mut refused = FxHashSet::default();
        for (def_id, field) in collector.place_assigned_locals {
            let is_boxed_field = field.is_some_and(|key| boxed_fields.contains(&key));
            if !is_boxed_field && (boxed.contains(&def_id) || place_rooted.contains(&def_id)) {
                refused.insert(def_id);
            }
        }
        for (lhs, rhs) in &collector.assign_edges {
            if boxed.contains(lhs) && place_rooted.contains(rhs) {
                refused.insert(*lhs);
            }
        }
        let mut reassigned_in_param_positions: FxHashMap<DefId, FxHashSet<usize>> =
            FxHashMap::default();
        for (callee_def, params) in &collector.local_callables {
            for &(idx, param_def) in params {
                if collector.reassigned_locals.contains(&param_def) {
                    reassigned_in_param_positions
                        .entry(*callee_def)
                        .or_default()
                        .insert(idx);
                }
            }
        }
        loop {
            let mut changed = false;
            for &(arg_def, target_def, target_idx) in &collector.mut_call_edges {
                let target_may_rebind = !collector.known_local_callees.contains(&target_def)
                    || reassigned_in_param_positions
                        .get(&target_def)
                        .is_some_and(|set| set.contains(&target_idx));
                if target_may_rebind && collector.reassigned_locals.insert(arg_def) {
                    changed = true;
                }
            }
            for (callee_def, params) in &collector.local_callables {
                for &(idx, param_def) in params {
                    if collector.reassigned_locals.contains(&param_def)
                        && reassigned_in_param_positions
                            .entry(*callee_def)
                            .or_default()
                            .insert(idx)
                    {
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let mut boxed_inout_rebind_params: FxHashSet<DefId> = FxHashSet::default();
        let mut boxed_inout_rebind_positions: FxHashMap<DefId, FxHashSet<usize>> =
            FxHashMap::default();
        let mut public_boxed_rebind_shims: FxHashSet<DefId> = FxHashSet::default();
        let mut call_site_boxed_mut_positions: FxHashMap<DefId, FxHashSet<usize>> =
            FxHashMap::default();
        loop {
            let mut changed = false;
            // Collect call-site `(callee_def, idx)` slots that receive a boxed arg.
            for &(arg_def, target_def, target_idx) in &collector.mut_call_edges {
                if (boxed.contains(&arg_def) || boxed_value_params.contains(&arg_def))
                    && reassigned_in_param_positions
                        .get(&target_def)
                        .is_some_and(|set| set.contains(&target_idx))
                {
                    changed |= call_site_boxed_mut_positions
                        .entry(target_def)
                        .or_default()
                        .insert(target_idx);
                }
            }
            for &((struct_def, field), target_def, target_idx) in &collector.mut_field_call_edges {
                if boxed_fields.contains(&(struct_def, field))
                    && reassigned_in_param_positions
                        .get(&target_def)
                        .is_some_and(|set| set.contains(&target_idx))
                {
                    changed |= call_site_boxed_mut_positions
                        .entry(target_def)
                        .or_default()
                        .insert(target_idx);
                }
            }
            // Promote eligible rebinding `mut` collection parameters to
            // `inout FaberRef<T>`. Non-escaped, non-protocol callables convert
            // directly when their param is boxed or receives a boxed arg;
            // eligible `@ public` free functions emit an internal `_fabboxfn_`
            // twin only when a local caller passes a boxed arg to a rebinding param.
            for (callee_def, params) in &collector.local_callables {
                let is_direct_eligible = !collector.escaped_fn_values.contains(callee_def)
                    && !collector.protocol_struct_methods.contains(callee_def);
                let is_public_shim_eligible = !collector.fn_value_escapes.contains(callee_def)
                    && collector.shim_eligible_public_fns.contains(callee_def);
                let has_public_boxed_call = is_public_shim_eligible
                    && call_site_boxed_mut_positions
                        .get(callee_def)
                        .is_some_and(|set| !set.is_empty());
                if has_public_boxed_call {
                    let all_rebind_params_eligible = params
                        .iter()
                        .filter(|(_, param_def)| collector.reassigned_locals.contains(param_def))
                        .all(|(_, param_def)| {
                            !collector.non_inout_boxable_params.contains(param_def)
                        });
                    if all_rebind_params_eligible {
                        changed |= public_boxed_rebind_shims.insert(*callee_def);
                    }
                }
                let use_boxed_inout_abi =
                    is_direct_eligible || public_boxed_rebind_shims.contains(callee_def);
                if !use_boxed_inout_abi {
                    continue;
                }
                for &(idx, param_def) in params {
                    if collector.non_inout_boxable_params.contains(&param_def)
                        || !collector.reassigned_locals.contains(&param_def)
                    {
                        continue;
                    }
                    let wants_boxed_inout = boxed.contains(&param_def)
                        || call_site_boxed_mut_positions
                            .get(callee_def)
                            .is_some_and(|set| set.contains(&idx));
                    if wants_boxed_inout {
                        changed |= boxed_inout_rebind_params.insert(param_def);
                        changed |= boxed.insert(param_def);
                        boxed_value_params.remove(&param_def);
                        changed |= boxed_inout_rebind_positions
                            .entry(*callee_def)
                            .or_default()
                            .insert(idx);
                    }
                }
            }
            // Propagate boxing backwards to candidate local arguments passed to
            // a `boxed_inout_rebind_positions` parameter so regular locals pass
            // `&_fabbox_<name>` directly without a call-site wrapper.
            for &(arg_def, target_def, target_idx) in &collector.mut_call_edges {
                let target_is_boxed_inout = boxed_inout_rebind_positions
                    .get(&target_def)
                    .is_some_and(|set| set.contains(&target_idx));
                if target_is_boxed_inout
                    && collector.candidates.contains(&arg_def)
                    && boxed.insert(arg_def)
                {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for def_id in place_rooted {
            if collector.reassigned_locals.contains(&def_id) {
                refused.insert(def_id);
            }
        }
        let mut boxed_param_positions: FxHashMap<DefId, FxHashSet<usize>> = FxHashMap::default();
        for &param_def in &boxed_value_params {
            if let Some(&(callee_def, idx)) = collector.param_owner.get(&param_def) {
                boxed_param_positions
                    .entry(callee_def)
                    .or_default()
                    .insert(idx);
            }
        }
        let known_local_callees = collector.known_local_callees;
        let reassigned_boxed_locals: FxHashSet<DefId> = collector
            .reassigned_locals
            .into_iter()
            .filter(|def_id| boxed.contains(def_id))
            .collect();
        self.boxed_collection_locals = boxed;
        self.reassigned_boxed_locals = reassigned_boxed_locals;
        self.boxed_collection_fields = boxed_fields;
        self.boxed_value_params = boxed_value_params;
        self.boxed_param_positions = boxed_param_positions;
        self.boxed_return_fns = boxed_returns;
        self.refused_place_rebind_locals = refused;
        self.boxed_inout_rebind_params = boxed_inout_rebind_params;
        self.boxed_inout_rebind_positions = boxed_inout_rebind_positions;
        self.public_boxed_rebind_shims = public_boxed_rebind_shims;
        self.reassigned_in_param_positions = reassigned_in_param_positions;
        self.known_local_callees = known_local_callees;
    }

    /// Collect the `DefId`s of all product type (genus) declarations.
    fn collect_struct_defs(&mut self, hir: &HirModule) {
        self.json_genus_shapes = json_genus::collect_shapes(self, hir);
        for item in &hir.items {
            if let HirItemKind::Struct(strukt) = &item.kind {
                self.struct_defs.insert(item.def_id);
                if !strukt.type_params.is_empty() {
                    self.generic_structs.insert(item.def_id);
                }
                for field in &strukt.fields {
                    if !field.is_static() && !field.is_fixum() {
                        self.copy_mutable_fields.insert((item.def_id, field.name));
                    }
                }
                self.struct_instance_fields.insert(
                    item.def_id,
                    strukt
                        .fields
                        .iter()
                        .filter(|field| !field.is_static())
                        .map(|field| (field.name, field.ty, field.sponte))
                        .collect(),
                );
                let sizes = nominal_size::fields(self, strukt);
                if !sizes.is_empty() {
                    self.size_parameter_names
                        .extend(sizes.iter().map(|(index, _)| {
                            let param = &strukt.type_params[*index];
                            (param.def_id, param.name)
                        }));
                    self.struct_size_fields.insert(item.def_id, sizes);
                }
                self.struct_type_params.insert(
                    item.def_id,
                    radix_hir::HirTypeParam::typus_params(&strukt.type_params)
                        .map(|param| param.name)
                        .collect(),
                );
                self.static_fields.extend(
                    strukt
                        .fields
                        .iter()
                        .filter(|field| field.is_static())
                        .map(|field| (item.def_id, field.name)),
                );
                for method in &strukt.methods {
                    self.struct_defs.insert(method.def_id);
                }
                let protocols = strukt
                    .implements
                    .iter()
                    .filter(|contract| contract.args.is_empty())
                    .map(|contract| contract.contract)
                    .collect();
                self.struct_interfaces.insert(item.def_id, protocols);
            }
        }
    }

    /// Populate variant payload and parent-enum maps from HIR enum declarations.
    fn collect_variant_info(&mut self, hir: &HirModule) {
        for item in &hir.items {
            if let HirItemKind::Enum(enum_item) = &item.kind {
                let enum_def_id = item.def_id;
                let commune: Vec<(Symbol, TypeId)> = enum_item
                    .commune_fields
                    .iter()
                    .map(|field| (field.name, field.ty))
                    .collect();
                if !commune.is_empty() {
                    self.commune_fields.insert(enum_def_id, commune.clone());
                }
                let mut variants = Vec::with_capacity(enum_item.variants.len());
                for variant in &enum_item.variants {
                    variants.push(variant.def_id);
                    self.variant_fields.insert(
                        variant.def_id,
                        commune
                            .iter()
                            .map(|(name, _)| *name)
                            .chain(variant.fields.iter().map(|field| field.name))
                            .collect(),
                    );
                    self.variant_parent.insert(variant.def_id, enum_def_id);
                }
                self.enum_variants.insert(enum_def_id, variants);
            }
        }
    }

    /// Collect source-order external labels for every callable (free
    /// functions and struct methods) so call sites can resolve labels for
    /// positional arguments.
    fn collect_callable_labels(&mut self, hir: &'a HirModule) {
        for_each_hir_function(hir, |def_id, func| {
            // A name-hole parameter has no source call label; callers supply its
            // positional argument just as they do for a genuinely unlabeled slot.
            let labels = func
                .params
                .iter()
                .map(|param| (self.names.resolve_symbol(param.name) != "?").then_some(param.name))
                .collect();
            self.callable_labels.insert(def_id, labels);
            self.callable_param_tys
                .insert(def_id, func.params.iter().map(|p| p.ty).collect());
            if let Some(ret_ty) = func.ret_ty {
                self.callable_ret_tys.insert(def_id, ret_ty);
            }
            self.callable_optional_params.insert(
                def_id,
                func.params
                    .iter()
                    .map(|p| {
                        (p.sponte && p.default.is_none())
                            || crate::expr::is_swift_optional_type(self, p.ty)
                    })
                    .collect(),
            );
        });
        // Protocol requirements declare their parameter names as external
        // labels, so calls through a contract-typed value must spell them.
        for item in &hir.items {
            if let HirItemKind::Interface(interface) = &item.kind {
                for method in &interface.methods {
                    let labels = method
                        .params
                        .iter()
                        .map(|param| {
                            (self.names.resolve_symbol(param.name) != "?").then_some(param.name)
                        })
                        .collect();
                    self.callable_labels.insert(method.def_id, labels);
                    self.callable_param_tys
                        .insert(method.def_id, method.params.iter().map(|p| p.ty).collect());
                    if let Some(ret_ty) = method.ret_ty {
                        self.callable_ret_tys.insert(method.def_id, ret_ty);
                    }
                    self.callable_optional_params.insert(
                        method.def_id,
                        method
                            .params
                            .iter()
                            .map(|p| {
                                (p.sponte && p.default.is_none())
                                    || crate::expr::is_swift_optional_type(self, p.ty)
                            })
                            .collect(),
                    );
                }
            }
        }
    }

    /// Collect the contracts bounding each named type parameter.
    fn collect_param_bounds(&mut self, hir: &HirModule) {
        let mut bounds: FxHashMap<Symbol, Vec<DefId>> = FxHashMap::default();
        for_each_hir_function(hir, |_, func| {
            for param in &func.type_params {
                if let radix_hir::HirTypeParamConstraint::Implements(contracts) = &param.constraint
                {
                    bounds
                        .entry(param.name)
                        .or_default()
                        .extend(contracts.iter().map(|bound| bound.contract));
                }
            }
        });
        self.param_bounds = bounds;
    }

    /// Source-order external labels for `method` called on a receiver typed
    /// by a bounded type parameter, resolved through the bounding contracts.
    pub(crate) fn bound_method_labels(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<&[Option<Symbol>]> {
        let Type::Param(name) = self.types.get(receiver.ty?) else {
            return None;
        };
        self.param_bounds
            .get(name)?
            .iter()
            .find_map(|contract| self.method_labels(*contract, method))
    }

    /// Declared parameter types of `method` called on a receiver typed by a
    /// bounded type parameter, resolved through the bounding contracts.
    pub(crate) fn bound_method_param_tys(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<&[TypeId]> {
        let Type::Param(name) = self.types.get(receiver.ty?) else {
            return None;
        };
        self.param_bounds
            .get(name)?
            .iter()
            .find_map(|contract| self.method_param_tys(*contract, method))
    }

    /// Collect struct-method lookups: (struct `DefId`, method symbol) →
    /// method `DefId`, so method calls can resolve their callee's parameter
    /// labels.
    fn collect_struct_method_defs(&mut self, hir: &HirModule) {
        for item in &hir.items {
            if let HirItemKind::Interface(interface) = &item.kind {
                self.interface_defs.insert(item.def_id);
                for method in &interface.methods {
                    self.struct_method_defs
                        .insert((item.def_id, method.name), method.def_id);
                }
            }
            if let HirItemKind::Struct(strukt) = &item.kind {
                for method in &strukt.methods {
                    self.struct_method_defs
                        .insert((item.def_id, method.func.name), method.def_id);
                    // The `⇇` contract send targets the struct's `Sink`
                    // implementation method; its source spelling is the
                    // catalog's sink stem (`sink` en, `immerge` la).
                    if self.names.resolve_symbol(method.func.name) == "sink"
                        || radix_intrinsics::IntrinsicId::from_canonical_key(
                            self.names.resolve_symbol(method.func.name),
                        ) == Some(radix_intrinsics::IntrinsicId::Sink)
                    {
                        self.struct_sink_methods
                            .insert(item.def_id, method.func.name);
                    }
                }
            }
        }
    }

    /// Whether `def_id` is an interface declared in this module.
    pub(crate) fn is_interface_def(&self, def_id: DefId) -> bool {
        self.interface_defs.contains(&def_id)
    }

    /// Whether the union is represented by Swift's optional carrier.
    fn is_nullable_union(&self, members: &[TypeId]) -> bool {
        members.len() == 2
            && members
                .iter()
                .filter(|member| {
                    matches!(self.types.get(**member), Type::Primitive(Primitive::None))
                })
                .count()
                == 1
    }

    /// Whether `members` lowers to a synthesized tagged value-union enum
    /// carrier (rather than an optional carrier or a shared-protocol
    /// existential).
    pub(crate) fn is_tagged_union(&self, members: &[TypeId]) -> bool {
        !members.is_empty()
            && !self.is_nullable_union(members)
            && self.shared_protocol_for_union(members).is_none()
    }

    /// Return the synthesized carrier for a union after the optional and
    /// shared-protocol representations have had first choice.
    pub(crate) fn union_carrier_name_for(&self, members: &[TypeId]) -> Option<String> {
        if !self.is_tagged_union(members) {
            return None;
        }
        let mut canonical = members.to_vec();
        canonical.sort_unstable_by_key(|member| member.0);
        let mut names = Vec::with_capacity(canonical.len());
        let mut used = FxHashSet::default();
        for member in &canonical {
            let base = self.union_member_case_base(*member);
            let mut name = base.clone();
            let mut suffix = 2usize;
            while !used.insert(name.clone()) {
                name = format!("{base}_{suffix}");
                suffix += 1;
            }
            names.push(name);
        }
        let mut carrier = String::from("__U");
        for name in names {
            carrier.push('_');
            carrier.push_str(&name);
        }
        let mut registry = self.union_carrier_names.borrow_mut();
        let result = registry.entry(canonical).or_insert(carrier).clone();
        Some(result)
    }

    /// Union members behind a transparent alias/reference carrier.
    pub(crate) fn union_members_for_type(&self, mut ty: TypeId) -> Option<Vec<TypeId>> {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Union(members) => return Some(members.clone()),
                _ => return None,
            }
        }
    }

    /// Synthesized carrier declarations discovered while spelling types.
    pub(crate) fn union_carrier_entries(&self) -> Vec<(Vec<TypeId>, String)> {
        self.union_carrier_names
            .borrow()
            .iter()
            .map(|(members, name)| (members.clone(), name.clone()))
            .collect()
    }

    /// Find a destination union's case for a member-typed source.
    pub(crate) fn union_case_for_types(
        &self,
        destination: TypeId,
        source: TypeId,
    ) -> Option<(String, String)> {
        let members = self.union_members_for_type(destination)?;
        let carrier = self.union_carrier_name_for(&members)?;
        let source = self.peel_union_member_aliases(source);
        for member in &members {
            if self
                .types
                .equals(self.peel_union_member_aliases(*member), source)
            {
                let case = self.union_member_case_name(&members, *member)?;
                return Some((carrier, case));
            }
        }
        None
    }

    fn peel_union_member_aliases(&self, mut ty: TypeId) -> TypeId {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                _ => return ty,
            }
        }
    }

    /// The case name corresponding to `member` in a synthesized union carrier.
    pub(crate) fn union_member_case_name(
        &self,
        members: &[TypeId],
        member: TypeId,
    ) -> Option<String> {
        self.union_carrier_name_for(members)?;
        let mut canonical = members.to_vec();
        canonical.sort_unstable_by_key(|item| item.0);
        let mut used = FxHashSet::default();
        for candidate in canonical {
            let base = self.union_member_case_base(candidate);
            let mut name = base.clone();
            let mut suffix = 2usize;
            while !used.insert(name.clone()) {
                name = format!("{base}_{suffix}");
                suffix += 1;
            }
            if candidate == member {
                return Some(name);
            }
        }
        None
    }

    /// A Swift-safe base name for a synthesized union case.
    fn union_member_case_base(&self, member: TypeId) -> String {
        let raw = match self.types.get(member) {
            Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => {
                self.resolve_def_raw(*def_id).to_owned()
            }
            Type::Primitive(primitive) => match primitive {
                Primitive::Ascii => "ascii",
                Primitive::String => "textus",
                Primitive::Int => "numerus",
                Primitive::Float => "fractus",
                Primitive::Bool => "bivalens",
                Primitive::None => "nihil",
                Primitive::Void => "vacuum",
                Primitive::Never => "numquam",
                Primitive::Json => "json",
                Primitive::Unknown => "ignotum",
                Primitive::Value => "valor",
                Primitive::Bytes => "octeti",
                Primitive::Regex => "regex",
                Primitive::Match => "match",
                Primitive::Instant => "instans",
                Primitive::Signed | Primitive::Unsigned | Primitive::Decimal => {
                    primitive.canonical_name()
                }
            }
            .to_owned(),
            _ => types::type_to_swift(self, member).unwrap_or_else(|_| format!("Type{}", member.0)),
        };
        let mut name = String::new();
        for ch in raw.chars() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                name.push(ch);
            } else {
                name.push('_');
            }
        }
        if name.is_empty() || name.as_bytes()[0].is_ascii_digit() {
            name.insert(0, '_');
        }
        name
    }

    /// Find an unparameterized protocol implemented by every nominal class in
    /// a closed union. Swift can carry that union as the protocol existential,
    /// preserving the methods and shared class identity available on all
    /// alternatives.
    pub(crate) fn shared_protocol_for_union(&self, members: &[TypeId]) -> Option<DefId> {
        let mut common: Option<Vec<DefId>> = None;
        for member in members {
            let Type::Struct(def_id) = self.types.get(*member) else {
                return None;
            };
            let implemented = self.struct_interfaces.get(def_id)?;
            if let Some(common) = &mut common {
                common.retain(|candidate| implemented.contains(candidate));
            } else {
                common = Some(implemented.clone());
            }
        }
        common?
            .into_iter()
            .find(|def_id| self.is_interface_def(*def_id))
    }

    /// Fill the locale's `true`, `false` and `none` display words into a
    /// runtime helper prologue written with `@@TRUE@@`, `@@FALSE@@` and
    /// `@@NONE@@` placeholders.
    fn localize_display_tokens(&self, helper: &str) -> String {
        let tokens = self.display_tokens();
        let describable_arm = if self.has_description_field_record() {
            format!(
                "\n    case let d as __FaberRecordDescribable: return .textus(d.{}())",
                self.record_describable_method()
            )
        } else {
            String::new()
        };
        helper
            .replace("@@TRUE@@", &tokens.true_)
            .replace("@@FALSE@@", &tokens.false_)
            .replace("@@NONE@@", &tokens.none)
            .replace("@@RECORD_DESCRIBABLE_ARM@@", &describable_arm)
    }

    /// Instance fields of a local genus in declaration order.
    pub(crate) fn struct_instance_fields(
        &self,
        def_id: DefId,
    ) -> Option<&[(Symbol, TypeId, bool)]> {
        self.struct_instance_fields.get(&def_id).map(Vec::as_slice)
    }

    /// The genus's declared type parameters, in order.
    pub(crate) fn struct_type_params(&self, def_id: DefId) -> Option<&[Symbol]> {
        self.struct_type_params.get(&def_id).map(Vec::as_slice)
    }

    /// The json wire shape of a local genus.
    pub(crate) fn json_genus_shape(&self, def_id: DefId) -> Option<&json_genus::JsonGenusShape> {
        self.json_genus_shapes.get(&def_id)
    }

    /// Whether the genus `def_id` is declared with type parameters.
    pub(crate) fn generic_genus(&self, def_id: DefId) -> bool {
        self.generic_structs.contains(&def_id)
    }

    /// Returns `true` when `field` of the genus `def_id` is static (`generis`).
    pub(crate) fn is_static_field(&self, def_id: DefId, field: Symbol) -> bool {
        self.static_fields.contains(&(def_id, field))
    }

    /// Returns `true` when `def_id` is a product type (genus) declaration.
    pub(crate) fn is_struct_def(&self, def_id: DefId) -> bool {
        self.struct_defs.contains(&def_id)
    }

    /// Whether generated code imports `FaberRuntime`: generated code names a
    /// runtime carrier/helper, or a primitive `throw` needs its error wrapper.
    pub(crate) fn uses_faber_runtime(&self) -> bool {
        self.runtime_helper_seed.uses_faber_runtime
            || self.uses_magnus.get()
            || self.has_primitive_throws.get()
            || self.uses_regex_runtime.get()
            || self.uses_ref_box.get()
            || self.uses_at_helper.get()
            || self.uses_runtime_error.get()
    }

    /// Scan the HIR for `throw` expressions with primitive (non-Error-conforming) values.
    pub(crate) fn scan_primitive_throws(&self, hir: &HirModule) {
        struct PrimitiveThrowFinder<'a, 'b> {
            found: bool,
            types: &'a TypeTable,
            codegen: &'a SwiftCodegen<'b>,
        }
        impl HirVisitor for PrimitiveThrowFinder<'_, '_> {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if self.found {
                    return;
                }
                if let HirExpressionKind::Throw(value) = &expr.kind
                    && value.ty.is_some_and(|mut ty_id| {
                        loop {
                            match self.types.get(self.types.peel_access_marker(ty_id).1) {
                                Type::Alias(_, inner) => ty_id = *inner,
                                Type::Struct(_) | Type::Enum(_) | Type::Interface(_) => {
                                    break false;
                                }
                                _ => break true,
                            }
                        }
                    })
                {
                    self.found = true;
                    return;
                }
                // An `at` read throws a `FaberRuntimeError` (need 65f5bb07).
                if let HirExpressionKind::MethodCall(receiver, method, ..) = &expr.kind
                    && crate::expr::at_read_kind(self.codegen, receiver, *method).is_some()
                {
                    self.found = true;
                    return;
                }
                // A checked list window/count throws a `FaberRuntimeError`
                // (need 7797c432), so it needs the runtime import.
                if let HirExpressionKind::MethodCall(receiver, method, _, args, None) = &expr.kind {
                    let name = self.codegen.resolve_symbol(*method);
                    let is_list = receiver.ty.is_some_and(|ty| {
                        matches!(
                            self.types.get(self.types.peel_access_marker(ty).1),
                            Type::Array(_)
                        )
                    });
                    let is_float = receiver.ty.is_some_and(|ty| {
                        matches!(
                            self.types.get(self.types.peel_access_marker(ty).1),
                            Type::Primitive(Primitive::Float)
                                | Type::SizedNumeric(Primitive::Float, _)
                        )
                    });
                    let is_text = receiver.ty.is_some_and(|ty| {
                        matches!(
                            self.types.get(self.types.peel_access_marker(ty).1),
                            Type::Primitive(Primitive::String | Primitive::Ascii)
                                | Type::BoundedString { .. }
                                | Type::BoundedAscii { .. }
                        )
                    });
                    let intrinsic = radix_intrinsics::IntrinsicId::from_canonical_key(name);
                    let is_slice =
                        intrinsic == Some(radix_intrinsics::IntrinsicId::Slice) && args.len() == 2;
                    let is_trim = matches!(
                        intrinsic,
                        Some(
                            radix_intrinsics::IntrinsicId::Take
                                | radix_intrinsics::IntrinsicId::TakeLast
                                | radix_intrinsics::IntrinsicId::Drop
                        )
                    ) && args.len() == 1;
                    if (is_list && (is_slice || is_trim))
                        || (is_text && is_slice)
                        || (is_float
                            && args.is_empty()
                            && matches!(
                                intrinsic,
                                Some(
                                    radix_intrinsics::IntrinsicId::Floor
                                        | radix_intrinsics::IntrinsicId::Round
                                        | radix_intrinsics::IntrinsicId::Ceiling
                                        | radix_intrinsics::IntrinsicId::Truncate
                                )
                            ))
                    {
                        self.found = true;
                        return;
                    }
                }
                walk_expr(self, expr);
            }
        }
        let mut finder = PrimitiveThrowFinder {
            found: false,
            types: self.types,
            codegen: self,
        };
        finder.visit_program(hir);
        self.has_primitive_throws.set(finder.found);
    }

    /// Returns `true` when `def_id` is a value variant.
    pub(crate) fn is_variant_def(&self, def_id: DefId) -> bool {
        self.variant_parent.contains_key(&def_id)
    }

    /// Return the source-order field names for a variant payload.
    pub(crate) fn variant_fields(&self, def_id: DefId) -> Option<&[Symbol]> {
        self.variant_fields.get(&def_id).map(Vec::as_slice)
    }

    pub(crate) fn commune_field(&self, enum_def: DefId, field: Symbol) -> Option<TypeId> {
        self.commune_fields.get(&enum_def).and_then(|fields| {
            fields
                .iter()
                .find(|(name, _)| *name == field)
                .map(|(_, ty)| *ty)
        })
    }

    pub(crate) fn enum_variants(&self, enum_def: DefId) -> &[DefId] {
        self.enum_variants.get(&enum_def).map_or(&[], Vec::as_slice)
    }

    /// Source-order external labels for a callable `DefId`. `None` at a
    /// position marks a genuinely unnamed parameter (`_` in the declaration,
    /// no label at the call site). Returns `None` for unknown callables.
    pub(crate) fn callable_labels(&self, def_id: DefId) -> Option<&[Option<Symbol>]> {
        self.callable_labels.get(&def_id).map(Vec::as_slice)
    }

    /// Declared parameter types of a free function or struct method.
    pub(crate) fn callable_param_tys(&self, def_id: DefId) -> Option<&[TypeId]> {
        self.callable_param_tys.get(&def_id).map(Vec::as_slice)
    }

    /// Declared result type of a free function or struct method.
    pub(crate) fn callable_ret_ty(&self, def_id: DefId) -> Option<TypeId> {
        self.callable_ret_tys.get(&def_id).copied()
    }

    pub(crate) fn nominal_size_fields(&self, def: DefId) -> &[(usize, String)] {
        self.struct_size_fields.get(&def).map_or(&[], Vec::as_slice)
    }

    /// Sizes needed by the result that neither the formal tensor axes nor a
    /// nominal argument supply. Those travel as trailing Swift `Int` values.
    pub(crate) fn return_only_size_params(&self, def_id: DefId) -> Vec<Symbol> {
        let Some(ret) = self.callable_ret_ty(def_id) else {
            return Vec::new();
        };
        let shape = tensor_shape(self.types, ret);
        let Some(params) = self.function_type_params.get(&def_id) else {
            return Vec::new();
        };
        let bindings = self.shape_function_size_bindings(def_id);
        let param_tys = self.callable_param_tys(def_id);
        params
            .iter()
            .enumerate()
            .filter_map(|(ordinal, param)| {
                let name = param.name;
                if param.kind != radix_syntax::GenericParamKind::Size
                    || !(shape.is_some_and(|shape| {
                        shape_boundary::index_mentions_param(self.types, shape, name)
                    }) || nominal_size::mentions(self.types, ret, name))
                {
                    return None;
                }
                let ordinal = u32::try_from(ordinal).ok()?;
                if bindings.iter().any(|binding| binding.parameter == ordinal) {
                    return None;
                }
                if param_tys.is_some_and(|tys| {
                    tys.iter().enumerate().any(|(index, ty)| {
                        shape_boundary::type_mentions_param(self.types, *ty, name)
                            || (!self.callable_optional_param(def_id, index)
                                && nominal_size::parameter_witness(self, *ty, name).is_some())
                    })
                }) {
                    return None;
                }
                Some(name)
            })
            .collect()
    }

    /// Whether a callable's parameter at `index` is optional in Swift: a
    /// nullable parameter (`T ∪ none`) or a defaultless `sponte` (`T? = nil`).
    pub(crate) fn callable_optional_param(&self, def_id: DefId, index: usize) -> bool {
        self.callable_optional_params
            .get(&def_id)
            .and_then(|positions| positions.get(index))
            .copied()
            .unwrap_or(false)
    }

    /// The `DefId` of a struct or interface method, resolved via the
    /// `(struct, method-name)` lookup.
    pub(crate) fn method_def_id(&self, struct_def: DefId, method: Symbol) -> Option<DefId> {
        self.struct_method_defs.get(&(struct_def, method)).copied()
    }

    /// Source-order external labels for a struct method call, resolved via
    /// the (struct, method-name) lookup.
    pub(crate) fn method_labels(
        &self,
        struct_def: DefId,
        method: Symbol,
    ) -> Option<&[Option<Symbol>]> {
        let method_def = self.struct_method_defs.get(&(struct_def, method))?;
        self.callable_labels.get(method_def).map(Vec::as_slice)
    }

    /// Declared parameter types for a struct or interface method call,
    /// resolved via the (struct, method-name) lookup.
    pub(crate) fn method_param_tys(&self, struct_def: DefId, method: Symbol) -> Option<&[TypeId]> {
        let method_def = self.struct_method_defs.get(&(struct_def, method))?;
        self.callable_param_tys(*method_def)
    }

    /// The `DefId` of the failable struct method `method` called on
    /// `receiver`, when the receiver's genus is known.
    pub(crate) fn failable_method_def(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<DefId> {
        let struct_def = self.receiver_struct_def(receiver)?;
        let def_id = *self.struct_method_defs.get(&(struct_def, method))?;
        self.failable_defs.contains(&def_id).then_some(def_id)
    }

    fn peel_receiver_type(&self, ty: TypeId) -> TypeId {
        let mut payload = self.types.peel_access_marker(ty).1;
        loop {
            match self.types.get(payload) {
                Type::Alias(_, next)
                | Type::Ref(_, next)
                | Type::Applied(next, _)
                | Type::Option(next) => {
                    payload = self.types.peel_access_marker(*next).1;
                }
                _ => return payload,
            }
        }
    }

    /// Resolve the contract (protocol) `DefId` of a contract-typed receiver.
    pub(crate) fn receiver_interface_def(&self, receiver: &HirExpression) -> Option<DefId> {
        let payload = self.peel_receiver_type(receiver.ty?);
        match self.types.get(payload) {
            Type::Interface(def_id) => Some(*def_id),
            _ => None,
        }
    }

    /// Resolve the struct `DefId` a method call targets, from a `self`-path
    /// receiver or the receiver's type annotation.
    pub(crate) fn receiver_struct_def(&self, receiver: &HirExpression) -> Option<DefId> {
        if let HirExpressionKind::Path(def_id) = &receiver.kind
            && self.is_struct_def(*def_id)
        {
            return Some(*def_id);
        }
        let payload = self.peel_receiver_type(receiver.ty?);
        match self.types.get(payload) {
            Type::Struct(def_id) => Some(*def_id),
            _ => None,
        }
    }

    /// Return the owning struct `DefId` of a concrete or applied struct expression.
    pub(crate) fn struct_def_of_expr(&self, receiver: &HirExpression) -> Option<DefId> {
        if let Some(def_id) = self.receiver_struct_def(receiver) {
            return Some(def_id);
        }
        let payload = self.peel_receiver_type(receiver.ty?);
        match self.types.get(payload) {
            Type::Applied(base, _) => match self.types.get(*base) {
                Type::Struct(def_id) => Some(*def_id),
                _ => None,
            },
            _ => None,
        }
    }

    pub(crate) fn is_boxed_field(&self, struct_def: DefId, field: Symbol) -> bool {
        self.boxed_collection_fields.contains(&(struct_def, field))
    }

    pub(crate) fn is_boxed_param_at(&self, callee: Option<DefId>, idx: usize) -> bool {
        callee.is_some_and(|def_id| {
            self.boxed_param_positions
                .get(&def_id)
                .is_some_and(|set| set.contains(&idx))
        })
    }

    pub(crate) fn is_boxed_inout_rebind_param_at(&self, callee: Option<DefId>, idx: usize) -> bool {
        callee.is_some_and(|def_id| {
            self.boxed_inout_rebind_positions
                .get(&def_id)
                .is_some_and(|set| set.contains(&idx))
        })
    }

    pub(crate) fn boxed_inout_rebind_helper_name(&self, def_id: DefId) -> String {
        format!("_fabboxfn_{}", self.resolve_def_raw(def_id))
    }

    pub(crate) fn call_returns_boxed_collection(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Call(callee, ..) => match &callee.kind {
                HirExpressionKind::Path(def_id) => self.boxed_return_fns.contains(def_id),
                _ => false,
            },
            HirExpressionKind::MethodCall(receiver, method, ..) => self
                .struct_def_of_expr(receiver)
                .and_then(|struct_def| self.method_def_id(struct_def, *method))
                .is_some_and(|def_id| self.boxed_return_fns.contains(&def_id)),
            _ => false,
        }
    }

    pub(crate) fn replace_current_callable_def(&self, def_id: Option<DefId>) -> Option<DefId> {
        self.current_callable_def.replace(def_id)
    }

    pub(crate) fn current_callable_def(&self) -> Option<DefId> {
        self.current_callable_def.get()
    }

    /// Return the parent enum definition of a local enum variant.
    pub(crate) fn variant_parent(&self, variant_def: DefId) -> Option<DefId> {
        self.variant_parent.get(&variant_def).copied()
    }

    /// Return the fully-qualified Swift enum-case reference for a variant.
    pub(crate) fn variant_qualified_name(&self, def_id: DefId) -> String {
        let enum_name = self
            .variant_parent
            .get(&def_id)
            .map_or(Cow::Borrowed("Unknown"), |&eid| {
                Cow::Owned(self.qualified_nominal_name(eid))
            });
        let variant_name = self.resolve_def(def_id);
        format!("{enum_name}.{variant_name}")
    }

    /// A nominal's Swift spelling: the provider namespace prefix for a
    /// cross-file definition (`Kit.Signal`), the bare name otherwise.
    pub(crate) fn qualified_nominal_name(&self, def_id: DefId) -> String {
        let name = self.resolve_def(def_id);
        match self.external_namespaces.get(&def_id) {
            Some(namespace) => format!("{namespace}.{name}"),
            None => name.into_owned(),
        }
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

    /// Install semantic call/function shape obligations from the matching analysis.
    pub fn set_shape_obligations(&mut self, obligations: shape_boundary::SwiftShapeObligations) {
        self.shape_obligations = obligations;
    }

    pub(crate) fn shape_call_relations(
        &self,
        call: radix_hir::HirId,
    ) -> &[shape_boundary::ShapeRelation] {
        self.shape_obligations.call_relations(call)
    }

    pub(crate) fn shape_call_size_bindings(
        &self,
        call: radix_hir::HirId,
    ) -> &[shape_boundary::RuntimeSizeBinding] {
        self.shape_obligations.call_size_bindings(call)
    }

    pub(crate) fn shape_function_size_bindings(
        &self,
        function: DefId,
    ) -> &[shape_boundary::RuntimeSizeBinding] {
        self.shape_obligations.function_size_bindings(function)
    }

    pub(crate) fn current_function_parameter(&self, ordinal: u32) -> Option<(DefId, TypeId)> {
        self.current_function_params
            .borrow()
            .get(ordinal as usize)
            .copied()
    }

    pub(crate) fn replace_current_function_params(
        &self,
        params: &[radix_hir::HirParam],
    ) -> Vec<(DefId, TypeId)> {
        std::mem::replace(
            &mut *self.current_function_params.borrow_mut(),
            params
                .iter()
                .map(|param| (param.def_id, param.ty))
                .collect(),
        )
    }

    pub(crate) fn restore_current_function_params(&self, params: Vec<(DefId, TypeId)>) {
        *self.current_function_params.borrow_mut() = params;
    }

    pub(crate) fn replace_current_return_type(&self, ty: Option<TypeId>) -> Option<TypeId> {
        self.current_return_type.replace(ty)
    }

    pub(crate) fn current_return_type(&self) -> Option<TypeId> {
        self.current_return_type.get()
    }

    /// Size-witness `let` names the current callable's prologue binds; shape
    /// literals may reference exactly these names.
    pub(crate) fn replace_current_size_witness_names(&self, names: Vec<String>) -> Vec<String> {
        std::mem::replace(&mut *self.current_size_witness_names.borrow_mut(), names)
    }

    pub(crate) fn restore_current_size_witness_names(&self, names: Vec<String>) {
        *self.current_size_witness_names.borrow_mut() = names;
    }

    /// Whether a `magnitudo N` extent names a witness the prologue binds; a
    /// shape literal may only use the name when its `let` line exists.
    pub(crate) fn current_function_has_size_witness(&self, name: Symbol) -> bool {
        let name = self.resolve_ident(name);
        self.current_size_witness_names
            .borrow()
            .iter()
            .any(|witness| *witness == name.as_ref())
    }

    pub(crate) fn shape_call_size_binding(
        &self,
        call: radix_hir::HirId,
        parameter: u32,
    ) -> Option<radix_types::IndexId> {
        self.shape_obligations
            .call_size_bindings(call)
            .iter()
            .find(|binding| binding.parameter == parameter)
            .map(|binding| binding.witness)
    }

    /// The descriptor ordinal a shape expression's `Param` name resolves to.
    /// Only the method-local descriptors participate: call-site size bindings
    /// are recorded against the callee's declared signature, which carries no
    /// appended owner descriptors, so an owner name has no call witness to
    /// match an appended ordinal against.
    pub(crate) fn function_size_parameter_ordinal(
        &self,
        function: DefId,
        name: Symbol,
    ) -> Option<u32> {
        self.function_type_params
            .get(&function)?
            .iter()
            .enumerate()
            .find(|(_, param)| {
                param.name == name && param.kind == radix_syntax::GenericParamKind::Size
            })
            .and_then(|(ordinal, _)| u32::try_from(ordinal).ok())
    }

    /// The generic descriptor at `ordinal` in the callable's shape-descriptor
    /// list: the method-local parameters first, then — when typecheck appended
    /// owner descriptors for a forwarded associated-size supply — the
    /// unshadowed genus parameters in declaration order.
    pub(crate) fn function_size_parameter(
        &self,
        function: DefId,
        ordinal: u32,
    ) -> Option<&radix_hir::HirTypeParam> {
        self.function_type_params
            .get(&function)?
            .iter()
            .chain(
                self.function_owner_type_params
                    .get(&function)
                    .into_iter()
                    .flatten(),
            )
            .nth(ordinal as usize)
    }

    /// Install module-level `ordo` comparison rows from semantic analysis.
    pub fn set_ordo_order_rows(
        &mut self,
        comparisons: &FxHashMap<radix_hir::HirId, Vec<(DefId, i64)>>,
    ) {
        self.ordo_order.clone_from(comparisons);
    }

    /// Declared discriminant rows for an `ordo` comparison's left operand.
    pub(crate) fn ordo_order_rows(&self, lhs: radix_hir::HirId) -> Option<&[(DefId, i64)]> {
        self.ordo_order.get(&lhs).map(Vec::as_slice)
    }

    /// Install module-level word operand routes from semantic analysis.
    pub fn set_word_routes(
        &mut self,
        routes: &FxHashMap<radix_hir::HirId, radix_hir::WordRouteFact>,
    ) {
        self.word_routes.clone_from(routes);
    }

    /// The shared word-operand route for a checked division/remainder expression.
    pub(crate) fn word_route(&self, site: radix_hir::HirId) -> Option<radix_hir::WordRouteFact> {
        self.word_routes.get(&site).copied()
    }

    /// Install upstream failable facts from the analyzed-application contract.
    pub fn set_failable_facts(&mut self, facts: &FailableFacts) {
        self.failable_defs.clone_from(&facts.failable);
        self.function_err_types.clone_from(&facts.err_tys);
    }

    /// Install import-binding to package-namespace routes.
    pub fn set_alias_namespaces(&mut self, routes: &std::collections::HashMap<DefId, String>) {
        self.alias_namespaces.clone_from(routes);
    }

    /// Replace resolved selective-import bindings.
    pub fn set_selective_bindings(
        &mut self,
        bindings: impl IntoIterator<Item = (DefId, SelectiveBinding)>,
    ) {
        self.selective_bindings = bindings.into_iter().collect();
    }

    /// Extend resolved selective-import bindings without overwriting existing entries.
    pub fn extend_selective_bindings(
        &mut self,
        bindings: impl IntoIterator<Item = (DefId, SelectiveBinding)>,
    ) {
        for (def_id, binding) in bindings {
            self.selective_bindings.entry(def_id).or_insert(binding);
        }
    }

    /// Resolved selective-import binding for `def_id`, when installed.
    pub(crate) fn selective_binding(&self, def_id: DefId) -> Option<&SelectiveBinding> {
        self.selective_bindings.get(&def_id)
    }

    /// Register a cross-file definition the local HIR does not declare.
    ///
    /// A package unit references types and variants declared by a sibling
    /// module; those `DefId`s have no collected name row, so the package
    /// adapters register the provider's canonical spelling here before
    /// emission. Local rows are never overwritten.
    pub fn register_external_def(&mut self, def_id: DefId, name: Symbol) {
        self.names.register_def(def_id, name);
    }

    /// Register a cross-file variant with its parent enum and payload labels.
    ///
    /// The variant is a sibling module's declaration, so no local enum
    /// declaration supplies its parent, field list, or `is_variant_def` row.
    pub fn register_external_variant(
        &mut self,
        variant_def: DefId,
        parent_enum: DefId,
        fields: Vec<Symbol>,
    ) {
        self.variant_fields.insert(variant_def, fields);
        self.variant_parent.insert(variant_def, parent_enum);
        let variants = self.enum_variants.entry(parent_enum).or_default();
        if !variants.contains(&variant_def) {
            variants.push(variant_def);
        }
    }

    /// Route a cross-file nominal `DefId` through its provider's package
    /// namespace (`Kit.Signal`). A variant is named through its parent, so it
    /// needs no route of its own; local definitions are never routed.
    pub fn register_external_namespace(&mut self, def_id: DefId, namespace: &str) {
        self.external_namespaces
            .entry(def_id)
            .or_insert_with(|| namespace.to_owned());
    }

    /// Seed the generated prelude with requirements collected from sibling units.
    pub fn set_runtime_helper_seed(&mut self, needs: &SwiftNeeds, helpers: RuntimeHelpers) {
        self.needs_seed = needs.clone();
        self.uses_try_bang.set(helpers.uses_try_bang);
        self.uses_at_helper.set(helpers.formatting.uses_at_helper);
        self.uses_ref_box.set(helpers.uses_ref_box);
        self.uses_runtime_error.set(helpers.uses_runtime_error);
        self.has_primitive_throws.set(helpers.has_primitive_throws);
        self.uses_sermo_runtime.set(helpers.uses_faber_runtime);
        self.runtime_helper_seed = helpers;
    }

    /// Install served and external route descriptors collected from sibling package members.
    pub fn set_imported_routes(
        &mut self,
        served: Vec<sermo::ServedRouteInfo>,
        external: Vec<sermo::ExternalRouteInfo>,
    ) {
        self.imported_served_routes = served;
        self.imported_external_routes = external;
    }

    /// Elide resolved sibling imports while emitting a linked package entry unit.
    pub fn set_package_imports_elided(&mut self, elide: bool) {
        self.package_imports_elided = elide;
    }

    /// Whether emission is inside a package namespace enum.
    pub(crate) fn is_package_member_mode(&self) -> bool {
        self.output_mode == OutputMode::PackageMember
    }

    /// The spelling of a declaration's type from file scope: a package member
    /// nests its types in the namespace enum, so file-scope text names them
    /// through it.
    pub(crate) fn file_scope_type_name(&self, name: &str) -> String {
        match (self.is_package_member_mode(), self.module_name.as_deref()) {
            (true, Some(namespace)) => format!("{namespace}.{name}"),
            _ => name.to_owned(),
        }
    }

    /// Write an extension declaration. A package member's extensions follow
    /// its namespace enum at file scope, where Swift accepts them; every
    /// other mode writes it in place.
    pub(crate) fn emit_extension(&self, writer: &mut CodeWriter, text: &str) {
        if self.is_package_member_mode() {
            self.pending_extensions.borrow_mut().push(text.to_owned());
        } else {
            writer.write(text);
        }
    }

    /// Set the output mode (application, library, or package member).
    pub fn set_output_mode(&mut self, mode: OutputMode, module_name: Option<&str>) {
        self.output_mode = mode;
        self.module_name = module_name.map(str::to_owned);
    }

    /// Returns `true` when emitting library-mode output.
    /// Emit `public` visibility for declarations even when `output_mode` is
    /// `PackageMember`, so multi-module `--library` packages keep cross-module
    /// member types accessible from `public protocol FaberHost` and entry types.
    pub fn set_library_exports(&mut self, enabled: bool) {
        self.library_exports = enabled;
    }

    pub(crate) fn is_library_mode(&self) -> bool {
        self.output_mode == OutputMode::Library || self.library_exports
    }

    /// Marks the `main` body while it is emitted (D17.8).
    pub(crate) fn replace_in_main_frame(&self, in_main: bool) -> bool {
        self.in_main_frame.replace(in_main)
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
                    self.ty(ty),
                    Type::Array(element)
                        if matches!(self.ty(*element), Type::Primitive(Primitive::String))
                )
            })
    }

    /// Runs `emit` with one more open `do { } catch { }` handler body.
    pub(crate) fn within_handler<T>(&self, emit: impl FnOnce() -> T) -> T {
        self.handler_depth.set(self.handler_depth.get() + 1);
        let result = emit();
        self.handler_depth.set(self.handler_depth.get() - 1);
        result
    }

    /// Runs `emit` inside a throwing closure body (`{ () throws -> ... in ... }`).
    ///
    /// An enclosing `try?` from `call ⊥ default` does not extend across a Swift
    /// closure boundary, so throwing sub-expressions inside the closure body
    /// must spell `try ` (propagating out to the outer `try?`), never omit
    /// `try` and never wrap in `faberTryBang`.
    pub(crate) fn within_throwing_closure<T>(&self, emit: impl FnOnce() -> T) -> T {
        let prev_default = self.in_call_default.replace(false);
        let result = if prev_default {
            self.within_handler(emit)
        } else {
            emit()
        };
        self.in_call_default.set(prev_default);
        result
    }

    /// Marks a failable function body while it is emitted.
    pub(crate) fn replace_in_failable_fn(&self, failable: bool) -> bool {
        self.in_failable_fn.replace(failable)
    }

    /// Declared alternate-exit type of the active callable or handler body, when known.
    pub(crate) fn current_err_ty(&self) -> Option<TypeId> {
        self.current_err_ty.get()
    }

    /// Replaces the active alternate-exit type and returns the previous value.
    pub(crate) fn replace_current_err_ty(&self, ty: Option<TypeId>) -> Option<TypeId> {
        self.current_err_ty.replace(ty)
    }

    /// Declared alternate-exit type for `def_id`, when known.
    pub(crate) fn function_err_type(&self, def_id: DefId) -> Option<TypeId> {
        self.function_err_types.get(&def_id).copied()
    }

    /// Sets the kernel-role function whose body is being emitted and returns
    /// the previous one.
    pub(crate) fn replace_current_kernel(&self, kernel: Option<Symbol>) -> Option<Symbol> {
        self.current_kernel.replace(kernel)
    }

    /// Whether the body being emitted belongs to a plain kernel function.
    pub(crate) fn current_kernel(&self) -> Option<Symbol> {
        self.current_kernel.get()
    }

    /// Sets the lane launch whose closure body is being emitted and returns
    /// the previous one.
    pub(crate) fn replace_lane_launch(
        &self,
        state: Option<crate::expr::lane_launch::LaneLaunchState>,
    ) -> Option<crate::expr::lane_launch::LaneLaunchState> {
        self.active_lane_launch.replace(state)
    }

    /// The lane launch whose closure body is being emitted, when any.
    pub(crate) fn lane_launch(&self) -> Option<crate::expr::lane_launch::LaneLaunchState> {
        self.active_lane_launch.borrow().clone()
    }

    /// Marks a synchronous generator producer closure while it is emitted.
    pub(crate) fn replace_in_sync_generator(&self, in_generator: bool) -> bool {
        self.in_sync_generator.replace(in_generator)
    }

    /// Whether statement emission is inside a synchronous generator body.
    pub(crate) fn in_sync_generator(&self) -> bool {
        self.in_sync_generator.get()
    }

    /// Marks the throwing pull loop of a failable generator while its source
    /// expression is emitted: the one consumer position that names the
    /// carrier.
    pub(crate) fn replace_in_throwing_generator_walk(&self, in_walk: bool) -> bool {
        self.in_throwing_generator_walk.replace(in_walk)
    }

    /// Whether emission is writing a failable generator's pull loop.
    pub(crate) fn in_throwing_generator_walk(&self) -> bool {
        self.in_throwing_generator_walk.get()
    }

    /// The `try` prefix an `at` read needs here: `try ` where the failure is
    /// caught or propagated (a handler body or a failable function), `try! `
    /// elsewhere, where an unhandled failure aborts (D17.8). Inside a
    /// `call ⊥ default` body an enclosing `((try? ` already covers the
    /// expression, so inner throwing calls emit no redundant `try` / `try?`.
    pub(crate) fn at_read_try(&self) -> &'static str {
        if self.in_call_default.get() {
            ""
        } else if self.handler_depth.get() > 0 {
            "try "
        } else if self.in_main_frame.get() {
            "try! "
        } else if self.in_failable_fn.get() {
            "try "
        } else {
            "try! "
        }
    }

    /// The `Sink` implementation method of a genus declaration, when one
    /// exists: the target of the `⇇` contract send.
    pub(crate) fn sink_method(&self, struct_def: DefId) -> Option<Symbol> {
        self.struct_sink_methods.get(&struct_def).copied()
    }

    /// Whether the current emission sits inside a `do { } catch` handler or
    /// a `throws` function where `FaberRuntimeError` can propagate or be caught.
    pub(crate) fn can_throw(&self) -> bool {
        self.handler_depth.get() > 0 || self.in_failable_fn.get()
    }

    /// D17.8: a failable call here has no handler and sits directly in
    /// `main`, so it aborts on the error (`try!`).
    pub(crate) fn unhandled_call_aborts(&self) -> bool {
        self.in_main_frame.get() && self.handler_depth.get() == 0
    }

    /// The `try` keyword a throwing runtime call needs here: `try ` inside a
    /// `do { } catch { }` body, `try! ` directly in `main` with no handler
    /// (the failure aborts, D17.8), `try ` in a `⇥` function, where the call
    /// propagates the failure through the frame's `throws` (the runtime
    /// throws `FaberRuntimeError.error(...)`, which a textus catch unwraps),
    /// and `None` anywhere else, where no frame can carry the failure.
    pub(crate) fn throwing_call_try(&self) -> Option<&'static str> {
        if self.handler_depth.get() > 0 {
            Some("try ")
        } else if self.in_main_frame.get() {
            Some("try! ")
        } else if self.in_failable_fn.get() {
            Some("try ")
        } else {
            None
        }
    }

    pub fn strip_recovered_route_only_failables(&mut self, hir: &HirModule) {
        crate::sermo::strip_recovered_route_only_failables(&mut self.failable_defs, hir);
    }

    /// Returns `true` when `def_id` is a failable function that emits `throws`.
    /// A payload that cannot conform to `Error` (a primitive such as a
    /// `string`) travels in the `FaberRuntimeError` wrapper at the `throw`
    /// site, so every failable function takes this one route.
    pub(crate) fn is_failable_def(&self, def_id: DefId) -> bool {
        self.failable_defs.contains(&def_id)
    }

    /// Returns `true` when `def_id` is a generic type alias. A generic alias
    /// emits no Swift declaration: `type_to_swift` renders every applied use
    /// as its already-substituted body, so the alias name is never spelled.
    pub(crate) fn is_generic_alias(&self, def_id: DefId) -> bool {
        self.generic_alias_defs.contains(&def_id)
    }

    /// Returns `true` when `def_id` is an error type that needs `: Error` conformance.
    pub(crate) fn is_error_type(&self, def_id: DefId) -> bool {
        self.error_type_defs.borrow().contains(&def_id)
    }

    /// Collect `DefId`s of error types that need `: Error` protocol conformance.
    ///
    /// Failable functions contribute their declared error types; handler
    /// (`cape`) bindings contribute theirs as well, because a handler-only
    /// channel — a `ConversioFault` caught in a plain function or in `main`,
    /// never named by a `⇥` signature — still throws that type, and the throw
    /// only compiles when its declaration conforms to `Error`. Alias and
    /// reference wrappers peel to the nominal they name; a union channel
    /// contributes its validated `ConversioFault` member, the one member a
    /// conversion site throws directly (the catch reconstruction re-wraps it
    /// into the union carrier).
    pub(crate) fn collect_error_type_defs(&self, hir: &HirModule) {
        fn insert_error_type(
            codegen: &SwiftCodegen<'_>,
            defs: &mut FxHashSet<DefId>,
            ty: TypeId,
            seen: &mut FxHashSet<TypeId>,
        ) {
            if !seen.insert(ty) {
                return;
            }
            match codegen.types.get(ty) {
                Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => {
                    defs.insert(*def_id);
                }
                Type::Alias(def_id, inner) => {
                    defs.insert(*def_id);
                    insert_error_type(codegen, defs, *inner, seen);
                }
                Type::Ref(_, inner) => insert_error_type(codegen, defs, *inner, seen),
                Type::Union(members) => {
                    for member in members.clone() {
                        if crate::expr::conversio_fault::fault_target_for_enum(codegen, member)
                            .is_some()
                        {
                            insert_error_type(codegen, defs, member, seen);
                        }
                    }
                }
                _ => {}
            }
        }

        let mut defs = FxHashSet::default();
        let mut seen = FxHashSet::default();
        for &err_ty in self.function_err_types.values() {
            insert_error_type(self, &mut defs, err_ty, &mut seen);
        }

        struct HandlerCollector<'a> {
            codegen: &'a SwiftCodegen<'a>,
            defs: FxHashSet<DefId>,
            seen: FxHashSet<TypeId>,
        }
        impl HirVisitor for HandlerCollector<'_> {
            fn visit_cape(&mut self, cape: &HirCatch) {
                if let Some(binding_ty) = cape.binding_ty {
                    insert_error_type(self.codegen, &mut self.defs, binding_ty, &mut self.seen);
                }
                radix_hir::visit::walk_cape(self, cape);
            }
        }
        let mut collector = HandlerCollector {
            codegen: self,
            defs,
            seen,
        };
        collector.visit_program(hir);
        *self.error_type_defs.borrow_mut() = collector.defs;
    }

    /// Record the initializer expressions of positional `?` name-hole
    /// bindings, so a dropped value is emitted as `_ = …` instead of a bare
    /// expression statement.
    pub fn set_discard_bindings(&mut self, discards: impl IntoIterator<Item = HirId>) {
        self.discard_exprs.extend(discards);
    }

    /// Whether `id` is a name-hole binding's dropped initializer.
    pub(crate) fn is_discard_expr(&self, id: HirId) -> bool {
        self.discard_exprs.contains(&id)
    }

    /// Raw source spelling of a definition, for text positions (messages,
    /// string bodies). Identifier positions use [`Self::resolve_def`].
    pub(crate) fn resolve_def_raw(&self, def_id: DefId) -> &str {
        self.names
            .resolve_def(def_id)
            .unwrap_or_else(|err| panic!("F-055: DefId({}) not found in NameCatalog", err.def_id.0))
    }

    /// Pick a temporary disjoint from lexical bindings (`l_` / `p_`) and
    /// unprefixed declarations and package namespace names.
    fn reduction_raw_binding_name(&self, def_id: DefId) -> String {
        let mut name = format!("_fabreduce_raw_{}", def_id.0);
        while self
            .names
            .registered_defs()
            .any(|id| self.resolve_def_raw(id) == name)
            || self
                .alias_namespaces
                .values()
                .any(|namespace| *namespace == name)
            || self
                .external_namespaces
                .values()
                .any(|namespace| *namespace == name)
            || self.selective_bindings.values().any(|binding| {
                matches!(
                    binding,
                    SelectiveBinding::NamespaceMember { namespace, .. } if *namespace == name
                )
            })
        {
            name.push('_');
        }
        name
    }

    /// Swift identifier spelling of a definition.
    ///
    /// Parameters and locals are classified bindings: they carry their kind
    /// prefix (`p_`/`l_`) before the original name and are never backtick
    /// escaped, since a prefixed name cannot be a Swift keyword. A positional
    /// `?` name-hole takes a unique valid identifier keyed by `DefId`; `_` is
    /// a wildcard only in a pattern, so a hole-local's shape guard cannot name
    /// it. Parameter holes write `_` directly in the signature.
    /// Fields, items, methods, variants, and type parameters keep the original
    /// spelling, backticked when the source name is a Swift reserved keyword.
    pub(crate) fn resolve_def(&self, def_id: DefId) -> Cow<'_, str> {
        if let Some((id, name)) = self.reduction_raw_binding.borrow().as_ref()
            && *id == def_id
        {
            return Cow::Owned(name.clone());
        }
        if let Some(SelectiveBinding::NamespaceMember { namespace, member }) =
            self.selective_bindings.get(&def_id)
        {
            return Cow::Owned(format!("{namespace}.{}", ident::swift_ident(member)));
        }
        match self.names.binding_kind(def_id) {
            Some(kind) => {
                let name = self.resolve_def_raw(def_id);
                if name == "?" {
                    Cow::Owned(format!("_discarded_{}", def_id.0))
                } else {
                    Cow::Owned(prefixed_binding_name(kind, name))
                }
            }
            None => ident::swift_ident(self.resolve_def_raw(def_id)),
        }
    }

    /// Emit one top-level HIR item (function, type, const, import).
    ///
    /// # Errors
    ///
    /// Returns `CodegenError` when the item contains an unsupported form or
    /// type shape that the Swift backend cannot emit.
    pub fn generate_item(
        &self,
        item: &HirItem,
        writer: &mut CodeWriter,
    ) -> Result<(), CodegenError> {
        match &item.kind {
            HirItemKind::Space(_) => {}
            HirItemKind::Function(func) => {
                if func.field_walk_template || item.is_external_route(self.names.interner()) {
                    return Ok(());
                }
                decl::generate_function(self, item.def_id, func, writer)?;
            }
            HirItemKind::Struct(strukt) => {
                decl::generate_struct(self, item.def_id, strukt, writer)?;
            }
            HirItemKind::Enum(enum_item) => {
                decl::generate_enum(self, enum_item, item.def_id, writer)?;
            }
            HirItemKind::Interface(interface) => {
                decl::generate_interface(self, interface, writer)?;
            }
            HirItemKind::TypeAlias(alias) => {
                decl::generate_type_alias(self, item.def_id, alias, writer)?;
            }
            HirItemKind::Schema(_) => {
                return Err(CodegenError::not_yet(
                    "schema declaration emission is not yet supported in the Swift backend"
                        .to_owned(),
                    vec![DiagnosticArg::new("issue", "swift_schema_unsupported")],
                ));
            }
            // A module-level constant (D5.8/D5.9, st1) arrives with its
            // initializer already folded to a compile-time constant, so it is
            // a plain global `let`. Every top-level `Constant` is one:
            // SEM062 rejects the other binding forms before codegen.
            HirItemKind::Constant(konst) => {
                if self.is_library_mode() {
                    writer.write("public ");
                }
                if self.is_package_member_mode() {
                    writer.write("static ");
                }
                writer.write("let ");
                writer.write(&self.resolve_def(item.def_id));
                let ty = konst.ty.or(konst.value.ty);
                if let Some(ty) = ty {
                    writer.write(": ");
                    writer.write(&types::type_to_swift(self, ty)?);
                }
                writer.write(" = ");
                stmt::write_local_init(self, &konst.value, ty, writer)?;
                writer.newline();
            }
            HirItemKind::Import(import)
                if !import.items.is_empty()
                    && import.items.iter().all(|item| {
                        self.console_modules.contains(&item.def_id)
                            || self.clock_modules.contains(&item.def_id)
                    }) => {}
            HirItemKind::Import(import)
                if import.selective
                    && import.target.is_none()
                    && !import.items.is_empty()
                    && import
                        .items
                        .iter()
                        .all(|item| self.selective_bindings.contains_key(&item.def_id)) => {}
            HirItemKind::Import(import)
                if (self.is_package_member_mode() || self.package_imports_elided)
                    && !import.selective => {}
            HirItemKind::Import(import) => {
                return Err(CodegenError::not_yet(
                    "import emission is not yet supported in the Swift backend".to_owned(),
                    vec![
                        DiagnosticArg::new("issue", "swift_import_unsupported"),
                        DiagnosticArg::new("specifier", self.resolve_symbol(import.path)),
                    ],
                ));
            }
        }
        Ok(())
    }

    /// Install resolved Norma console namespaces and their canonical operations.
    pub fn set_console_bindings(
        &mut self,
        modules: impl IntoIterator<Item = DefId>,
        operations: impl IntoIterator<Item = ((DefId, Symbol), ConsoleOperation)>,
    ) {
        self.console_modules = modules.into_iter().collect();
        self.console_operations = operations.into_iter().collect();
    }

    /// Install resolved Norma timer wrappers and the namespaces whose import
    /// they replace.
    pub fn set_clock_sleeps(
        &mut self,
        modules: impl IntoIterator<Item = DefId>,
        sleeps: impl IntoIterator<Item = ((DefId, Symbol), ClockSleep)>,
    ) {
        self.clock_modules = modules.into_iter().collect();
        self.clock_sleeps = sleeps.into_iter().collect();
    }

    pub fn set_failable_namespace_methods(
        &mut self,
        methods: impl IntoIterator<Item = (String, String)>,
    ) {
        self.failable_namespace_methods = methods.into_iter().collect();
    }

    pub(crate) fn is_failable_namespace_method(&self, namespace: &str, method: &str) -> bool {
        self.failable_namespace_methods
            .contains(&(namespace.to_owned(), method.to_owned()))
    }

    /// An installed import-binding route selects namespace emission, independent of output mode.
    pub(crate) fn alias_namespace(&self, def_id: DefId) -> Option<&str> {
        self.alias_namespaces.get(&def_id).map(String::as_str)
    }

    /// Resolve a source symbol to its raw source text, for text positions
    /// (literal bodies, key strings, name comparisons, sort keys).
    /// Identifier positions use [`Self::resolve_ident`].
    pub(crate) fn resolve_symbol(&self, sym: Symbol) -> &str {
        self.names.resolve_symbol(sym)
    }

    pub(crate) fn interner(&self) -> &Interner {
        self.names.interner()
    }

    /// The local enum declaration for a definition, when one exists.
    pub(crate) fn enum_item(&self, def_id: DefId) -> Option<&HirEnum> {
        self.enum_items.get(&def_id)
    }

    /// Resolve a source symbol to its Swift identifier spelling: backticked
    /// when the name is a Swift reserved keyword.
    pub(crate) fn resolve_ident(&self, sym: Symbol) -> Cow<'_, str> {
        ident::swift_ident(self.resolve_symbol(sym))
    }
}

impl SwiftCodegen<'_> {
    /// The entry record's semantic type under a CLI program, when installed.
    pub(crate) fn cli_entry_record(&self) -> Option<TypeId> {
        *self.cli_entry_record.borrow()
    }

    /// Whether `local` is the entry's raw `args` binding typed as the CLI
    /// record: the parser fills it, not the process argv list.
    pub(crate) fn is_cli_entry_args_local(&self, local: &HirLocal) -> bool {
        local.init.is_none()
            && self.entry_args_name == Some(local.name)
            && local
                .ty
                .is_some_and(|ty| self.cli_entry_record() == Some(ty))
    }

    /// A command function's `argumenta` record type, when registered.
    pub(crate) fn cli_command_args_type(&self, function: Symbol) -> Option<TypeId> {
        self.cli_command_args.borrow().get(&function).copied()
    }

    /// Install the CLI record facts from one analyzed program: the entry
    /// record (the entry's runtime-provided binding) and each command
    /// function's `argumenta` record. Symbols belong to the matching interner.
    fn prepare_cli_records(&self, hir: &HirModule, program: &cli_ir::CliProgram) {
        if let Some(entry) = &hir.entry {
            for stmt in &entry.statements {
                let HirStatementKind::Local(local) = &stmt.kind else {
                    continue;
                };
                if local.init.is_none()
                    && self.resolve_symbol(local.name) == program.entry_args
                    && local.ty.is_some()
                {
                    *self.cli_entry_record.borrow_mut() = local.ty;
                    break;
                }
            }
        }
        for item in &hir.items {
            let HirItemKind::Function(func) = &item.kind else {
                continue;
            };
            let Some(command) = program
                .commands
                .iter()
                .find(|command| command.function_symbol == func.name)
            else {
                continue;
            };
            if command.args_binding.is_some()
                && let Some(param) = &func.cli_args
            {
                self.cli_command_args
                    .borrow_mut()
                    .insert(func.name, param.ty);
            }
        }
    }

    /// Emit a CLI entry program: the ordinary module body plus the Swift CLI
    /// support (parse helpers, help, parsers, dispatcher) and a CLI-parsed
    /// entry binding.
    ///
    /// # Errors
    ///
    /// Returns [`CodegenError`] when the CLI surface is beyond the narrow
    /// slice ([`crate::cli::generate_cli_support`]) or ordinary module
    /// emission fails.
    pub fn generate_cli(
        &self,
        hir: &HirModule,
        _types: &TypeTable,
        _interner: &Interner,
        cli_program: &cli_ir::CliProgram,
    ) -> Result<SwiftOutput, CodegenError> {
        self.emit_module_with_cli(hir, Some(cli_program))
    }
}

impl Codegen for SwiftCodegen<'_> {
    type Output = SwiftOutput;

    /// Emits a complete Swift compilation unit from checked HIR.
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
    ) -> Result<SwiftOutput, CodegenError> {
        self.emit_module(hir)
    }
}

#[derive(Clone, Copy)]
struct StdoutPrologue {
    unbuffers_stdout: bool,
    entry_exits: bool,
}

/// Each runtime helper is independently selected by HIR feature discovery.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RuntimeHelpers {
    pub formatting: RuntimeFormattingHelpers,
    pub support: RuntimeSupportHelpers,
    pub text: RuntimeTextHelpers,
    pub uses_format_helper: bool,
    pub uses_json: bool,
    pub uses_try_bang: bool,
    pub uses_faber_runtime: bool,
    pub uses_ref_box: bool,
    pub uses_runtime_error: bool,
    pub has_primitive_throws: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RuntimeFormattingHelpers {
    pub uses_float_display: bool,
    pub uses_bits_helper: bool,
    pub uses_at_helper: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RuntimeSupportHelpers {
    pub uses_trap_helpers: bool,
    pub uses_valor: bool,
}

/// The trap and abort helpers (the `contract::trap` cross-route contract).
/// A Faber-raised failure prints exactly one stderr line, `error: <text>`,
/// and exits with its class (conversion 65, program logic 70). Explicit aborts
/// keep their `abort: <text>` line; a registered fault code before the first
/// Unicode whitespace selects that code's class, and all other reasons use
/// the ProgramLogic class. The unhandled-call `abort:` wording is retained.
/// `faberFailOr` re-enters the same trap with the result type the call site
/// asks for: the `??` coalesce's autoclosure does not apply the `Never`-to-`T`
/// conversion, so a bare `faberFail` cannot type-check on its right-hand side.
fn trap_helpers() -> String {
    let mut helpers = String::from(
        r#"func faberFail(_ message: String, _ status: Int32) -> Never {
    fputs("error: \(message)\n", stderr)
    exit(status)
}
func faberFailOr<T>(_ message: String, _ status: Int32) -> T {
    faberFail(message, status)
}
"#,
    );
    // WHY: a bracket window's bounds keep their own fixed-width Faber integer
    // types, so they cannot be compared against an `Int` count or advanced by
    // one in place (an inclusive narrow end at its type's maximum is a legal
    // half-open bound one past it). The bounds are normalized here: checked
    // negative first, widened exactly to `Int`, and only then is an inclusive
    // end advanced and compared. A bound past `Int` is outside any collection,
    // and an end whose successor no Swift integer holds is spelled as decimal
    // digits.
    helpers.push_str(&format!(
        r#"func faberWindowBounds<S: FixedWidthInteger, E: FixedWidthInteger>(
    _ lo: S, _ end: E, inclusive: Bool, _ count: Int, _ kind: String
) -> Range<Int> {{
    if lo < 0 || end < 0 {{ faberFail({negative:?}, 70) }}
    if let lo = Int(exactly: lo), let wideEnd = Int(exactly: end) {{
        let added = wideEnd.addingReportingOverflow(1)
        let hi = inclusive ? added.partialValue : wideEnd
        if !(inclusive && added.overflow), lo <= hi, hi <= count {{
            return lo..<hi
        }}
    }}
    faberFail("\(kind) range \(lo)‥\(inclusive ? faberWindowEndSuccessor(end) : String(end)) outside 0‥\(count)", 70)
}}
func faberWindowStep<S: BinaryInteger>(_ step: S, _ count: Int) -> Int {{
    min(Int(exactly: step) ?? Int.max, max(1, count))
}}
private func faberWindowEndSuccessor<S: BinaryInteger>(_ value: S) -> String {{
    var digits = Array(String(value).utf8)
    var index = digits.count - 1
    while index >= 0 {{
        if digits[index] == 57 {{
            digits[index] = 48
            index -= 1
        }} else {{
            digits[index] += 1
            return String(decoding: digits, as: UTF8.self)
        }}
    }}
    return "1" + String(decoding: digits, as: UTF8.self)
}}
"#,
        negative = radix_runtime_contract::trap::text::NEGATIVE_INDEX,
    ));
    helpers.push_str("private let faberAbortClassTable: [String: Int32] = [\n");
    for fault in FAULT_CODES {
        let Some(kind) = trap::fault_code_kind(fault.code) else {
            continue;
        };
        helpers.push_str(&format!(
            "    \"{}\": {},\n",
            fault.code,
            trap::exit_class(kind)
        ));
    }
    helpers.push_str("]\nprivate let faberWhitespace: Set<UInt32> = [\n    ");
    let whitespace = (0..=0x3000)
        .filter(|value| char::from_u32(*value).is_some_and(char::is_whitespace))
        .map(|value| format!("0x{value:X}"))
        .collect::<Vec<_>>();
    helpers.push_str(&whitespace.join(", "));
    helpers.push_str(&format!(
        r#"
]
private func faberAbortClass(_ message: String) -> Int32 {{
    var code = ""
    for scalar in message.unicodeScalars {{
        if faberWhitespace.contains(scalar.value) {{
            return faberAbortClassTable[code] ?? {}
        }}
        code.append(String(scalar))
    }}
    return {}
}}
func faberAbort(_ message: String) -> Never {{
    fputs("abort: \(message)\n", stderr)
    exit(faberAbortClass(message))
}}
"#,
        trap::exit_class(TrapKind::ProgramLogic),
        trap::exit_class(TrapKind::ProgramLogic),
    ));
    helpers.push_str(
        r#"extension Optional {
    var faberUnwrapped: Wrapped {
        get {
            guard let unwrapped = self else { faberAbort("unwrap of none") }
            return unwrapped
        }
        _modify {
            guard self != nil else { faberAbort("unwrap of none") }
            yield &self!
        }
    }
    var faberMapValue: Wrapped {
        get {
            guard let unwrapped = self else { faberFail("map missing key", 70) }
            return unwrapped
        }
        _modify {
            guard self != nil else { faberFail("map missing key", 70) }
            yield &self!
        }
    }
}
extension Array {
    subscript(faberChecked index: Int) -> Element {
        get {
            guard index >= 0 && index < count else { faberFail("array index out of bounds", 70) }
            return self[index]
        }
        _modify {
            guard index >= 0 && index < count else { faberFail("array index out of bounds", 70) }
            yield &self[index]
        }
    }
    subscript(faberChecked index: Int128) -> Element {
        get {
            guard let i = Int(exactly: index), i >= 0 && i < count else { faberFail("array index out of bounds", 70) }
            return self[i]
        }
        _modify {
            guard let i = Int(exactly: index), i >= 0 && i < count else { faberFail("array index out of bounds", 70) }
            yield &self[i]
        }
    }
}"#,
    );
    helpers
}

/// The JSON object-root carrier used by `json` values. JSON objects retain
/// source member order so their display matches the runner without relying on
/// Swift dictionary iteration order.
const JSON_HELPERS: &str = r#"indirect enum FaberJSONValue {
    case object([(String, FaberJSONValue)])
    case array([FaberJSONValue])
    case string(String)
    case number(String)
    case bool(Bool)
    case null
}
struct FaberJSON: CustomStringConvertible {
    let members: [(String, FaberJSONValue)]
    var description: String { faberJSONRender(.object(members)) }
}
private func faberJSONShow(_ value: FaberJSON) -> String { value.description }
private func faberJSONQuote(_ value: String) -> String {
    let data = try! JSONSerialization.data(withJSONObject: value, options: [.fragmentsAllowed])
    return String(data: data, encoding: .utf8)!
}
private func faberJSONRender(_ value: FaberJSONValue) -> String {
    switch value {
    case .object(let members):
        return "{" + members.map { faberJSONQuote($0.0) + ": " + faberJSONRender($0.1) }.joined(separator: ", ") + "}"
    case .array(let elements):
        return "[" + elements.map(faberJSONRender).joined(separator: ", ") + "]"
    case .string(let text): return faberJSONQuote(text)
    case .number(let text): return text
    case .bool(let value): return value ? "@@TRUE@@" : "@@FALSE@@"
    case .null: return "@@NONE@@"
    }
}
"#;

/// Convert the ordered JSON carrier to dynamic valor without losing nested
/// collection structure.
const JSON_VALOR_HELPERS: &str = r#"private func faberJSONValueToValor(_ value: FaberJSONValue) -> FaberValor {
    switch value {
    case .object(let members):
        return .tabula(Dictionary(uniqueKeysWithValues: members.map { ($0.0, faberJSONValueToValor($0.1)) }))
    case .array(let elements):
        return .lista(elements.map(faberJSONValueToValor))
    case .string(let text):
        return .textus(text)
    case .number(let text):
        if let integer = Int128(text) { return .numerus(integer) }
        if let floating = Double(text) { return .fractus(floating) }
        faberFail("JSON number is outside the value range", @@CONVERSION_EXIT_CLASS@@)
    case .bool(let value):
        return .bivalens(value)
    case .null:
        return .nihil
    }
}
private func faberValorValueToJSON(_ value: FaberValor) -> FaberJSONValue? {
    switch value {
    case .nihil:
        return .null
    case .numerus(let number):
        return .number(String(number))
    case .magnus(let number):
        return .number(number.description)
    case .fractus(let number) where number.isFinite:
        return .number(faberFractus64(number))
    case .fractus:
        return nil
    case .textus(let text):
        return .string(text)
    case .bivalens(let boolean):
        return .bool(boolean)
    case .lista(let elements):
        var values: [FaberJSONValue] = []
        for element in elements {
            guard let json = faberValorValueToJSON(element) else { return nil }
            values.append(json)
        }
        return .array(values)
    case .tabula(let members):
        var values: [(String, FaberJSONValue)] = []
        for key in members.keys.sorted() {
            guard let member = members[key], let json = faberValorValueToJSON(member) else { return nil }
            values.append((key, json))
        }
        return .object(values)
    case .instans:
        return nil
    }
}
func faberValorBox(_ value: FaberJSON) -> FaberValor {
    faberJSONValueToValor(.object(value.members))
}
func faberValorToJSON(_ value: FaberValor) -> FaberJSON? {
    guard case .tabula(let members) = value else { return nil }
    var values: [(String, FaberJSONValue)] = []
    for key in members.keys.sorted() {
        guard let member = members[key], let json = faberValorValueToJSON(member) else { return nil }
        values.append((key, json))
    }
    return FaberJSON(members: values)
}
"#;

fn json_valor_helpers() -> String {
    JSON_VALOR_HELPERS.replace(
        "@@CONVERSION_EXIT_CLASS@@",
        &trap::exit_class(TrapKind::Conversion).to_string(),
    )
}

/// The dynamic value carrier and the instant helpers. Extraction is strict
/// per case — a `.text` payload does not parse into a `number` — except
/// the `number → float` widening, which is the runner's rule. Boxing
/// walks one level of Swift collections (a byte list boxes as a number
/// list, matching the runner's byte values); tabula keys are text keys.
const VALOR_HELPERS: &str = r#"enum FaberValor: Equatable {
    case nihil
    case numerus(Int128)
    case magnus(Magnus)
    case fractus(Double)
    case textus(String)
    case bivalens(Bool)
    case lista([FaberValor])
    case tabula([String: FaberValor])
    case instans(FaberSizedInstans)

    static func == (lhs: FaberValor, rhs: FaberValor) -> Bool {
        switch (lhs, rhs) {
        case (.nihil, .nihil): return true
        case let (.numerus(a), .numerus(b)): return a == b
        case let (.magnus(a), .magnus(b)): return a == b
        case let (.magnus(a), .numerus(b)), let (.numerus(b), .magnus(a)):
            return a == Magnus(signedHigh: Int64(truncatingIfNeeded: b >> 64), low: UInt64(truncatingIfNeeded: b))
        case let (.fractus(a), .fractus(b)): return a == b
        case let (.textus(a), .textus(b)): return a == b
        case let (.bivalens(a), .bivalens(b)): return a == b
        case let (.lista(a), .lista(b)): return a == b
        case let (.tabula(a), .tabula(b)): return a == b
        case let (.instans(a), .instans(b)): return a == b
        default: return false
        }
    }
}
func faberValorBox(_ v: Any) -> FaberValor {
    switch v {
    case let b as Bool: return .bivalens(b)
    case let m as Magnus: return .magnus(m)
    case let n as Int128: return .numerus(n)
    case let i as Int: return .numerus(Int128(i))
    case let u as UInt8: return .numerus(Int128(u))
    case let u as UInt32: return .numerus(Int128(u))
    case let u as UInt64: return .numerus(Int128(u))
    case let i as Int64: return .numerus(Int128(i))
    case let i as Int32: return .numerus(Int128(i))
    case let i as Int16: return .numerus(Int128(i))
    case let f as Double: return .fractus(f)
    case let f as Float: return .fractus(Double(f))
    case let s as String: return .textus(s)
    case let d as Date: return .instans(FaberSizedInstans(sec: Int64(floor(d.timeIntervalSince1970)), nsec: 0, digits: 0))
    case let si as FaberSizedInstans: return .instans(si)
    case let bytes as [UInt8]: return .lista(bytes.map { .numerus(Int128($0)) })
    case let l as [FaberValor]: return .lista(l)
    case let l as [Any]: return .lista(l.map { faberValorBox($0) })
    case let m as [String: FaberValor]: return .tabula(m)
    case let m as [String: Any]: return .tabula(m.mapValues { faberValorBox($0) })@@RECORD_DESCRIBABLE_ARM@@
    default: return .textus(String(describing: v))
    }
}
func faberValorShow(_ v: FaberValor) -> String {
    switch v {
    case .nihil: return "@@NONE@@"
    case .numerus(let n): return String(n)
    case .magnus(let m): return m.description
    case .fractus(let f): return faberFractus64(f)
    case .textus(let s): return s
    case .bivalens(let b): return b ? "@@TRUE@@" : "@@FALSE@@"
    case .lista(let l): return "[" + l.map { faberValorShow($0) }.joined(separator: ", ") + "]"
    case .tabula(let m): return "{" + m.map { "\($0): \(faberValorShow($1))" }.sorted { $0 < $1 }.joined(separator: ", ") + "}"
    case .instans(let i): return i.description
    }
}
extension FaberValor: CustomStringConvertible {
    var description: String { faberValorShow(self) }
}
func faberValorN(_ v: FaberValor) -> Int128? {
    if case .numerus(let n) = v { return n }
    if case .magnus(let m) = v, let n = m.toInt64() { return Int128(n) }
    return nil
}
func faberValorF(_ v: FaberValor) -> Double? {
    switch v {
    case .fractus(let f): return f
    case .numerus(let n): return Double(n)
    case .magnus(let m): return m.toDouble()
    default: return nil
    }
}
func faberValorS(_ v: FaberValor) -> String? {
    if case .textus(let s) = v { return s }
    return nil
}
func faberValorB(_ v: FaberValor) -> Bool? {
    if case .bivalens(let b) = v { return b }
    return nil
}
func faberValorL(_ v: FaberValor) -> [FaberValor]? {
    if case .lista(let l) = v { return l }
    return nil
}
func faberValorM(_ v: FaberValor) -> [String: FaberValor]? {
    if case .tabula(let m) = v { return m }
    return nil
}
func faberValorD(_ v: FaberValor) -> Date? {
    switch v {
    case .instans(let i): return Date(timeIntervalSince1970: Double(i.sec))
    // A text payload converts: the ISO-8601 parse, like `textus ↦ instans`.
    case .textus(let s): return faberInstansParse(s)
    default: return nil
    }
}
func faberValorSizedD(_ v: FaberValor, _ digits: Int) -> FaberSizedInstans? {
    switch v {
    case .instans(let i): return i.truncated(toDigits: digits)
    case .textus(let s): return faberSizedInstansParse(s, digits)
    default: return nil
    }
}
func faberValorSizedD3(_ v: FaberValor) -> FaberSizedInstans? { faberValorSizedD(v, 3) }
func faberValorSizedD6(_ v: FaberValor) -> FaberSizedInstans? { faberValorSizedD(v, 6) }
func faberValorSizedD9(_ v: FaberValor) -> FaberSizedInstans? { faberValorSizedD(v, 9) }
func faberValorIsNihil(_ v: FaberValor) -> Bool { if case .nihil = v { return true }; return false }
func faberValorIsN(_ v: FaberValor) -> Bool { if case .numerus = v { return true }; if case .magnus = v { return true }; return false }
func faberValorIsF(_ v: FaberValor) -> Bool { if case .fractus = v { return true }; return false }
func faberValorIsS(_ v: FaberValor) -> Bool { if case .textus = v { return true }; return false }
func faberValorIsB(_ v: FaberValor) -> Bool { if case .bivalens = v { return true }; return false }
func faberValorIsL(_ v: FaberValor) -> Bool { if case .lista = v { return true }; return false }
func faberValorIsM(_ v: FaberValor) -> Bool { if case .tabula = v { return true }; return false }
func faberValorIsD(_ v: FaberValor) -> Bool { if case .instans = v { return true }; return false }
func faberInstansMakeFormat(_ fractional: Bool = false) -> ISO8601DateFormatter {
    let f = ISO8601DateFormatter()
    f.formatOptions = fractional ? [.withInternetDateTime, .withFractionalSeconds] : [.withInternetDateTime]
    return f
}
func faberInstansParse(_ s: String) -> Date? {
    guard let d = faberInstansMakeFormat(true).date(from: s) ?? faberInstansMakeFormat(false).date(from: s) else {
        return nil
    }
    return Date(timeIntervalSince1970: floor(d.timeIntervalSince1970))
}
func faberInstansText(_ d: Date) -> String {
    faberInstansMakeFormat(false).string(from: d)
}
struct FaberSizedInstans: Equatable, Hashable, Comparable, CustomStringConvertible {
    let sec: Int64
    let nsec: Int32
    let digits: Int
    init(sec: Int64, nsec: Int32, digits: Int) {
        self.sec = sec
        self.nsec = nsec
        self.digits = digits
    }
    static func == (lhs: FaberSizedInstans, rhs: FaberSizedInstans) -> Bool {
        lhs.sec == rhs.sec && lhs.nsec == rhs.nsec
    }
    func hash(into hasher: inout Hasher) {
        hasher.combine(sec)
        hasher.combine(nsec)
    }
    static func < (lhs: FaberSizedInstans, rhs: FaberSizedInstans) -> Bool {
        lhs.sec < rhs.sec || (lhs.sec == rhs.sec && lhs.nsec < rhs.nsec)
    }
    var description: String {
        digits > 0 ? faberSizedInstansText(self, digits) : faberInstansText(Date(timeIntervalSince1970: Double(sec)))
    }
    static func fromIntegerUnits<T: BinaryInteger>(_ units: T, _ unitsPerSecond: Int64, digits: Int) -> FaberSizedInstans {
        let wide = Int128(units)
        let ups = Int128(unitsPerSecond)
        if ups <= 1 { return FaberSizedInstans(sec: Int64(wide), nsec: 0, digits: digits) }
        let q = wide / ups
        let r = wide % ups
        let scale = Int128(1_000_000_000) / ups
        if r < 0 {
            return FaberSizedInstans(sec: Int64(q - 1), nsec: Int32((r + ups) * scale), digits: digits)
        }
        return FaberSizedInstans(sec: Int64(q), nsec: Int32(r * scale), digits: digits)
    }
    static func fromEpochUnits(_ value: Double, _ unitsPerSec: Int64, digits: Int) -> FaberSizedInstans {
        fromIntegerUnits(Int128(value), unitsPerSec, digits: digits)
    }
    var wholeSeconds: Int64 { sec }
    func truncated(toDigits digits: Int) -> FaberSizedInstans {
        let quantum: Int32 = digits == 3 ? 1_000_000 : (digits == 6 ? 1_000 : 1)
        return FaberSizedInstans(sec: sec, nsec: (nsec / quantum) * quantum, digits: digits)
    }
}
func faberInstansCompareValue(_ value: Date, _ digits: Int) -> FaberSizedInstans {
    FaberSizedInstans(sec: Int64(floor(value.timeIntervalSince1970)), nsec: 0, digits: 0)
}
func faberInstansCompareValue(_ value: FaberSizedInstans, _ digits: Int) -> FaberSizedInstans {
    if digits == 0 { return FaberSizedInstans(sec: value.sec, nsec: 0, digits: 0) }
    return value.truncated(toDigits: digits)
}
func faberSizedInstansParse(_ s: String, _ digits: Int) -> FaberSizedInstans? {
    var baseStr = s
    var subsecNanos: Int32 = 0
    if let tIdx = s.firstIndex(where: { $0 == "T" || $0 == "t" }),
       let dotIdx = s[tIdx...].firstIndex(of: ".") {
        var idx = s.index(after: dotIdx)
        var fracDigits: [Character] = []
        while idx < s.endIndex && s[idx].isASCII && s[idx].isNumber {
            if fracDigits.count < 9 { fracDigits.append(s[idx]) }
            idx = s.index(after: idx)
        }
        if fracDigits.isEmpty { return nil }
        while fracDigits.count < 9 { fracDigits.append("0") }
        guard let parsedSub = Int32(String(fracDigits)) else { return nil }
        subsecNanos = parsedSub
        baseStr = String(s[..<dotIdx]) + String(s[idx...])
    }
    guard let d = faberInstansMakeFormat(false).date(from: baseStr) else { return nil }
    let sec = Int64(d.timeIntervalSince1970.rounded())
    let quantum: Int32 = digits == 3 ? 1_000_000 : (digits == 6 ? 1_000 : 1)
    let truncSub = (subsecNanos / quantum) * quantum
    return FaberSizedInstans(sec: sec, nsec: truncSub, digits: digits)
}
func faberSizedInstansText(_ v: FaberSizedInstans, _ digits: Int) -> String {
    var iso = faberInstansMakeFormat(false).string(from: Date(timeIntervalSince1970: Double(v.sec)))
    let quantum: Int32 = digits == 3 ? 1_000_000 : (digits == 6 ? 1_000 : 1)
    var fracStr = String(v.nsec / quantum)
    if fracStr.count < digits {
        fracStr = String(repeating: "0", count: digits - fracStr.count) + fracStr
    }
    if iso.hasSuffix("Z") { iso.removeLast() }
    return iso + "." + fracStr + "Z"
}
func faberSizedInstansFormat(_ value: FaberSizedInstans, _ preset: String) -> String {
    let iso = value.digits > 0
        ? faberSizedInstansText(value, value.digits)
        : faberInstansText(Date(timeIntervalSince1970: Double(value.sec)))
    switch preset {
    case "date": return String(iso.prefix(while: { $0 != "T" }))
    case "time":
        guard let marker = iso.firstIndex(of: "T") else { return "" }
        return String(iso[iso.index(after: marker)...].prefix(8))
    default: return iso
    }
}
"#;

/// The unhandled-failable-call wrapper: emitted only with the
/// `FaberRuntime` import, whose `FaberRuntimeError` it reads for the failure
/// message.
const TRY_BANG_HELPER: &str = "func faberTryBang<T>(_ body: () throws -> T) -> T {\n    do { return try body() } catch {\n        faberFail(FaberRuntimeError.message(from: error), 70)\n    }\n}\nfunc faberTryBang<T, R>(_ value: T, _ body: (T) throws -> R) -> R {\n    faberTryBang { try body(value) }\n}";

impl SwiftCodegen<'_> {
    /// Inherent module emission over the construction-installed fact tables.
    fn emit_module(&self, hir: &HirModule) -> Result<SwiftOutput, CodegenError> {
        self.emit_module_with_cli(hir, None)
    }

    /// Module emission with an optional analyzed CLI program: the CLI route
    /// installs the record facts, emits the argv support after the items, and
    /// wires the entry to the parser or dispatcher.
    fn emit_module_with_cli(
        &self,
        hir: &HirModule,
        cli: Option<&cli_ir::CliProgram>,
    ) -> Result<SwiftOutput, CodegenError> {
        // Fail closed before expression or control-flow paths can inspect type
        // kind directly and bypass `type_to_swift` rejection.
        radix_codegen_shared::unsupported::reject_genus_collection_keys(
            self.types,
            radix_codegen_shared::unsupported::Target::HirSwift,
        )?;
        reject_hir_promissum(self, hir)?;

        radix_codegen_shared::reject_hir_errors(hir)?;
        radix_codegen_shared::reject_space_loop(hir, self.types, radix_target::Target::HirSwift)?;
        radix_codegen_shared::reject_complex_type(
            self.types,
            radix_codegen_shared::unsupported::Target::HirSwift,
        )?;
        radix_codegen_shared::reject_param_float_type(
            self.types,
            radix_codegen_shared::unsupported::Target::HirSwift,
        )?;
        radix_codegen_shared::reject_param_decimal_type(
            self.types,
            radix_codegen_shared::unsupported::Target::HirSwift,
        )?;
        radix_codegen_shared::reject_tensor_lift_with_emitter_policy(
            hir,
            self.types,
            self.names.interner(),
            radix_codegen_shared::unsupported::Target::HirSwift,
            |expr| {
                expr::tensor_lift::classify_lift(self, expr).is_some()
                    || expr::tensor_lift::classify_select(self, expr).is_some()
            },
        )?;
        expr::inf::reject_unlowered_inf(self, hir)?;

        self.collect_error_type_defs(hir);
        self.scan_primitive_throws(hir);
        if let Some(program) = cli {
            self.prepare_cli_records(hir, program);
        }
        self.prepare_record_type_names();

        let mut needs = needs::collect_swift_needs(self, hir);
        needs.merge(&self.needs_seed);
        if cli.is_some() {
            // The generated parser and dispatcher print errors through
            // `fputs`/`stderr` and exit through libc.
            needs.imports.darwin = true;
        }
        self.uses_regex_runtime.set(needs.imports.regex_runtime);
        // The body is emitted first: whether the float display helper is
        // needed is known only once every show site has been generated.
        let mut body = CodeWriter::new();
        types::generate_record_type_declarations(self, &mut body)?;
        if !self.record_type_declarations().is_empty() {
            body.newline();
        }

        for item in &hir.items {
            self.generate_item(item, &mut body)?;
            body.newline();
        }

        if self.is_package_member_mode() {
            decl::generate_union_carriers(self, &mut body)?;
            let namespace = self.module_name.as_deref().unwrap_or("FaberModule");
            let declarations = body.finish();
            let mut wrapped = CodeWriter::new();
            if self.is_library_mode() {
                wrapped.write("public ");
            }
            wrapped.write("enum ");
            wrapped.write(namespace);
            wrapped.writeln(" {");
            wrapped.indented(|writer| writer.write(&declarations));
            wrapped.writeln("}");
            body = wrapped;
            let extensions = self.pending_extensions.borrow().join("");
            body.write(&extensions);
        }

        let unbuffers_stdout =
            !self.is_library_mode() && !self.is_package_member_mode() && hir.entry.is_some();
        // The CLI support always exits the process (parse errors, help,
        // version, dispatch), so `exit` must be imported.
        let entry_exits = unbuffers_stdout
            && (cli.is_some()
                || hir.entry.as_ref().is_some_and(|entry| {
                    radix_codegen_shared::entry_exit::entry_exit_expr(entry, self.types).is_some()
                }));
        if let Some(program) = cli {
            // The argv support follows the items: it names the record types
            // (declared above) and the command functions the items emitted.
            let entry_record = self
                .cli_entry_record()
                .and_then(|ty| self.record_type_name(ty))
                .unwrap_or_else(|| "Void".to_owned());
            let command_names = |symbol: radix_lexer::Symbol| {
                hir.items.iter().find_map(|item| {
                    let HirItemKind::Function(func) = &item.kind else {
                        return None;
                    };
                    (func.name == symbol).then(|| self.resolve_ident(func.name).into_owned())
                })
            };
            cli::generate_cli_support(
                program,
                &entry_record,
                |command| {
                    hir.items.iter().find_map(|item| {
                        let HirItemKind::Function(func) = &item.kind else {
                            return None;
                        };
                        if func.name == command.function_symbol {
                            self.cli_command_args_type(func.name)
                                .and_then(|ty| self.record_type_name(ty))
                        } else {
                            None
                        }
                    })
                },
                |command| {
                    command_names(command.function_symbol)
                        .unwrap_or_else(|| command.function.clone())
                },
                &mut body,
            )?;
            body.newline();
        }
        let local_served = sermo::collect_served_routes(
            self,
            hir,
            self.is_package_member_mode()
                .then(|| self.module_name.as_deref())
                .flatten(),
        )?;
        let local_external = sermo::collect_external_routes(
            self,
            hir,
            self.is_package_member_mode()
                .then(|| self.module_name.as_deref())
                .flatten(),
        )?;
        let mut all_served = self.imported_served_routes.clone();
        all_served.extend(local_served.iter().cloned());
        let mut all_external = self.imported_external_routes.clone();
        all_external.extend(local_external.iter().cloned());

        let (has_served_routes, has_external_routes) = if !self.is_package_member_mode() {
            sermo::generate_route_support(self, &all_served, &all_external, &mut body)
        } else {
            (false, false)
        };
        self.has_installed_routes.set(has_served_routes);
        let route_only_host_module =
            hir.entry.is_none() && (has_served_routes || has_external_routes);

        if !self.is_library_mode()
            && !self.is_package_member_mode()
            && let Some(entry) = &hir.entry
        {
            // Subcommand mode: the entry body never runs — the dispatcher
            // parses and routes before calling the selected command.
            if cli.is_some_and(|program| program.mode == cli_ir::CliMode::Subcommand) {
                body.writeln("struct Main {");
                body.indented(|writer| {
                    writer.writeln("static func main() {");
                    writer.indented(|writer| {
                        writer.writeln("setvbuf(stdout, nil, _IONBF, 0)");
                        if has_served_routes {
                            writer.writeln("faberInstallRoutes()");
                        }
                        writer.writeln("faberCliDispatch()");
                    });
                    writer.writeln("}");
                });
                body.writeln("}");
                body.newline();
                body.writeln("Main.main()");
            } else {
                stmt::generate_incipit(
                    self,
                    entry,
                    hir.entry_is_async,
                    cli.and_then(|program| program.exit.as_ref()),
                    &mut body,
                )?;
            }
        } else if !self.is_library_mode()
            && !self.is_package_member_mode()
            && !route_only_host_module
            && hir.entry.is_none()
        {
            // A runnable unit with no `incipit` refuses at startup, like the
            // runner, C and sexp: `faberFail` prints `error: <text>` and exits
            // with the ProgramLogic class. Library, package-member, and
            // host-driven route modules carry no executable entry.
            body.writeln(&format!(
                "faberFail(\"{}\", 70)",
                radix_codegen_shared::entry_exit::NO_ENTRY_FUNCTION
            ));
        }
        if !self.is_package_member_mode() {
            decl::generate_union_carriers(self, &mut body)?;
        }

        // The json conversion helpers follow every conversion site, so they
        // are written once the body has named the genus it converts.
        let json_helpers = json_genus::write_helpers(self);
        if !self.is_package_member_mode() {
            body.write(&json_helpers);
        }
        let uses_float_display = self.uses_float_display.get();
        let uses_format_helper = self.uses_format_helper.get();
        let uses_bits_helper = self.uses_bits_helper.get();
        let uses_at_helper = self.uses_at_helper.get();
        // The trap and abort helpers ship whenever the emitted body spells
        // one of them; the static helper blocks (`faberX*`, bits, decimal)
        // spell their faults through `faberFail` too. Scanning the finished
        // body keeps every emission site covered without per-site flags.
        let body_text = body.finish();
        needs.helpers.bounded_string |= body_text.contains("FaberBoundedString");
        needs.helpers.sync_throwing_generator |= body_text.contains("FaberSyncThrowingGenerator<");
        self.uses_ref_box
            .set(self.uses_ref_box.get() || body_text.contains("FaberRef<"));
        // The dynamic-value and instant helpers ship when the body names
        // their carriers; `Date`/`ISO8601DateFormatter` need Foundation.
        let uses_valor = body_text.contains("FaberValor")
            || body_text.contains("faberValor")
            || body_text.contains("faberInstans")
            || body_text.contains("FaberSizedInstans")
            || body_text.contains("faberSizedInstans")
            || body_text.contains("faberFractusShow")
            || self.runtime_helper_seed.support.uses_valor;
        let needs_json = body_text.contains("FaberJSON")
            || body_text.contains("faberValorToJSON")
            || self.runtime_helper_seed.uses_json;
        let uses_trap_helpers = self.uses_trap_helpers.get()
            || needs.helpers.exact_int
            || needs.helpers.magnus
            || needs.helpers.decimal
            || uses_bits_helper
            || (uses_valor && needs_json)
            || [
                "faberFail(",
                "faberAbort(",
                ".faberUnwrapped",
                ".faberMapValue",
                "[faberChecked:",
            ]
            .iter()
            .any(|name| body_text.contains(name));
        needs.imports.foundation |= needs_json;
        let runtime_helpers = RuntimeHelpers {
            formatting: RuntimeFormattingHelpers {
                uses_float_display: uses_float_display
                    || self.runtime_helper_seed.formatting.uses_float_display,
                uses_bits_helper: uses_bits_helper
                    || self.runtime_helper_seed.formatting.uses_bits_helper,
                uses_at_helper: uses_at_helper
                    || self.runtime_helper_seed.formatting.uses_at_helper,
            },
            support: RuntimeSupportHelpers {
                uses_trap_helpers: uses_trap_helpers
                    || self.runtime_helper_seed.support.uses_trap_helpers,
                uses_valor,
            },
            text: RuntimeTextHelpers::detect(&body_text, self.runtime_helper_seed.text),
            uses_format_helper: uses_format_helper || self.runtime_helper_seed.uses_format_helper,
            uses_json: needs_json,
            uses_try_bang: self.uses_try_bang.get() || self.runtime_helper_seed.uses_try_bang,
            uses_faber_runtime: self.uses_faber_runtime()
                || self.uses_clock_runtime.get()
                || self.uses_sermo_runtime.get()
                || uses_valor
                || uses_format_helper
                || self.runtime_helper_seed.uses_format_helper
                || self.runtime_helper_seed.uses_faber_runtime,
            uses_ref_box: self.uses_ref_box.get(),
            uses_runtime_error: self.uses_runtime_error.get()
                || self.runtime_helper_seed.uses_runtime_error,
            has_primitive_throws: self.has_primitive_throws.get()
                || self.runtime_helper_seed.has_primitive_throws,
        };
        let mut writer = CodeWriter::new();
        if !self.is_package_member_mode() {
            self.write_module_prologue(
                &mut writer,
                &needs,
                needs_json,
                StdoutPrologue {
                    unbuffers_stdout,
                    entry_exits,
                },
                &runtime_helpers,
            );
        }
        writer.write(&body_text);

        let failable_exports = if let Some(ns) = self.module_name.as_deref()
            && self.is_package_member_mode()
        {
            hir.items
                .iter()
                .filter_map(|item| {
                    let HirItemKind::Function(func) = &item.kind else {
                        return None;
                    };
                    if self.is_failable_def(item.def_id) {
                        Some((ns.to_owned(), self.resolve_symbol(func.name).to_owned()))
                    } else {
                        None
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        Ok(SwiftOutput {
            code: writer.finish(),
            needs,
            runtime_helpers,
            served_routes: local_served,
            external_routes: local_external,
            failable_exports,
        })
    }

    /// Emit imports and runtime helpers before the generated module body.
    fn write_module_prologue(
        &self,
        writer: &mut CodeWriter,
        needs: &SwiftNeeds,
        needs_json: bool,
        stdout: StdoutPrologue,
        helpers: &RuntimeHelpers,
    ) {
        writer.writeln("// Generated by radix - do not edit");
        writer.newline();

        if self.is_library_mode() {
            let module = self.module_name.as_deref().unwrap_or("FaberModule");
            writer.write("// Swift module: ");
            writer.writeln(module);
            writer.newline();
        }

        if needs.helpers.bounded_string {
            // Swift imports need not precede declarations.
            writer.writeln(expr::bounded_string::SUPPORT);
            writer.newline();
        }
        if needs.imports.foundation || helpers.support.uses_valor || helpers.uses_format_helper {
            writer.writeln("import Foundation");
            writer.newline();
        }
        if needs.helpers.sync_generator || needs.helpers.sync_throwing_generator {
            writer.writeln("import Dispatch");
            writer.newline();
        }

        // `faberFail` traps and native arithmetic overflow must not lose earlier
        // `print` output when stdout is piped: `main` unbuffers stdout.
        // libc lives in `Darwin` on Apple platforms and `Glibc` on Linux.
        if needs.imports.darwin {
            writer.writeln("#if canImport(Darwin)");
            writer.writeln("import Darwin");
            writer.writeln("#else");
            writer.writeln("import Glibc");
            writer.writeln("#endif");
            writer.newline();
        } else if stdout.unbuffers_stdout {
            // Item imports only: a full `import Darwin` would put libc names
            // (`nan`, `exp`, ...) in scope of user identifiers.
            writer.writeln("#if canImport(Darwin)");
            writer.writeln("import func Darwin.setvbuf");
            writer.writeln("import var Darwin.stdout");
            writer.writeln("import var Darwin._IONBF");
            if stdout.entry_exits {
                writer.writeln("import func Darwin.exit");
            }
            writer.writeln("#else");
            writer.writeln("import func Glibc.setvbuf");
            writer.writeln("import var Glibc.stdout");
            writer.writeln("import var Glibc._IONBF");
            if stdout.entry_exits {
                writer.writeln("import func Glibc.exit");
            }
            writer.writeln("#endif");
            writer.newline();
        }

        if needs.helpers.sync_generator {
            for line in SYNC_GENERATOR_HELPER.lines() {
                writer.writeln(line);
            }
            writer.newline();
        }
        if needs.helpers.sync_throwing_generator {
            for line in SYNC_THROWING_GENERATOR_HELPER.lines() {
                writer.writeln(line);
            }
            writer.newline();
        }
        // decimal-widths D5: round-half-even rescale helper for decimal
        // carriers, emitted into the prologue when any decimal type is used.
        if needs.helpers.exact_int {
            exact_int::generate_exact_int_helper(writer);
            writer.newline();
        }
        if needs.helpers.magnus {
            magnus::generate_magnus_helper(writer);
            if helpers.support.uses_valor {
                magnus::generate_valor_magnus_helper(writer);
            }
            writer.newline();
        }
        if needs.helpers.decimal {
            write_decimal_helper(writer);
            writer.newline();
        }
        if helpers.uses_format_helper {
            for line in format_value::HELPERS.lines() {
                writer.writeln(line);
            }
            writer.newline();
        }
        if helpers.formatting.uses_float_display {
            for line in float_display::FLOAT_DISPLAY_HELPER.lines() {
                writer.writeln(line);
            }
            writer.newline();
        }
        if helpers.formatting.uses_at_helper {
            for line in AT_READ_HELPER.lines() {
                writer.writeln(line);
            }
            writer.newline();
        }
        text_helpers::write_helpers(helpers.text, writer);
        if helpers.formatting.uses_bits_helper {
            for line in bits::BITS_HELPER.lines() {
                writer.writeln(line);
            }
            writer.newline();
        }
        // The value show reads the float display helper.
        if helpers.support.uses_valor && !helpers.formatting.uses_float_display {
            for line in float_display::FLOAT_DISPLAY_HELPER.lines() {
                writer.writeln(line);
            }
            writer.newline();
        }
        if needs_json {
            for line in self.localize_display_tokens(JSON_HELPERS).lines() {
                writer.writeln(line);
            }
            writer.newline();
        }
        // The dynamic-value and instant helpers (strict-extraction
        // `FaberValor`, ISO-8601 `Date` conversion, and the float display the
        // value show reads).
        if helpers.support.uses_valor {
            for line in self.localize_display_tokens(VALOR_HELPERS).lines() {
                writer.writeln(line);
            }
            writer.newline();
            if needs_json {
                for line in json_valor_helpers().lines() {
                    writer.writeln(line);
                }
                writer.newline();
            }
        }
        // The trap and abort helpers (`contract::trap` cross-route contract):
        // `faberFail` prints `error: <text>` and exits with the failure's
        // class, `faberAbort` the explicit abort's `abort: <text>` line, and
        // `faberTryBang` reports an unhandled failable call in `main` as an
        // error with the thrown message and program-logic exit class. They need
        // libc `fputs`/`stderr`/`exit` beyond the setvbuf import block.
        if helpers.support.uses_trap_helpers {
            writer.writeln("#if canImport(Darwin)");
            writer.writeln("import func Darwin.fputs");
            writer.writeln("import var Darwin.stderr");
            writer.writeln("import func Darwin.exit");
            writer.writeln("#else");
            writer.writeln("import func Glibc.fputs");
            writer.writeln("import var Glibc.stderr");
            writer.writeln("import func Glibc.exit");
            writer.writeln("#endif");
            writer.newline();
            for line in trap_helpers().lines() {
                writer.writeln(line);
            }
            writer.newline();
        }
        // `FaberRuntimeError`, `FaberRef`, and other package carriers live in
        // the materialized `FaberRuntime` SwiftPM package (`faber/runtime/swift`);
        // generated code imports it when an emitted item names one. The
        // primitive-throw wrapper, regex namespace, `at`/checked-list helpers,
        // `faberTryBang`, and the `FaberLaneLaunch` kernel executor also use
        // this package.
        if helpers.uses_faber_runtime
            || self.uses_try_bang.get()
            || needs.helpers.lane_launch
            || needs.helpers.exact_int
        {
            writer.writeln("import FaberRuntime");
            if self.uses_try_bang.get() {
                writer.newline();
                for line in TRY_BANG_HELPER.lines() {
                    writer.writeln(line);
                }
            }
            writer.newline();
        }
    }
}

/// The tensor shape of `ty` after peeling access markers, `ref` views, and
/// aliases; `None` for any other type.
pub(crate) fn tensor_shape(types: &TypeTable, ty: TypeId) -> Option<radix_types::IndexId> {
    let mut current = types.peel_access_marker(ty).1;
    loop {
        match types.get(current) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => current = *inner,
            Type::Tensor(_, shape) => return Some(*shape),
            _ => return None,
        }
    }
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

fn collect_function_err_types(hir: &HirModule) -> FxHashMap<DefId, TypeId> {
    let mut err_types = FxHashMap::default();
    for_each_hir_function(hir, |def_id, func| {
        if let Some(err_ty) = func.err_ty {
            err_types.insert(def_id, err_ty);
        }
    });
    err_types
}

/// Reject HIR that contains Promissum types before any expression or
/// control-flow emission runs.
///
/// `type_to_swift` already rejects `Type::Promissum` at the type-conversion
/// boundary, but several expression and statement codegen paths check type
/// kind directly (e.g. `expr/control.rs` treats Promissum as an optional for
/// `try?` unwrap). This pre-pass closes that gap by failing closed at the
/// public entry point, before any module that bypasses `type_to_swift` can
/// run.
///
/// # Errors
///
/// Returns `CodegenError` when a promise is used outside an immediately
/// awaited call or an adjacent single-use stored failable call.
pub(crate) fn reject_hir_promissum(
    codegen: &SwiftCodegen<'_>,
    hir: &HirModule,
) -> Result<(), CodegenError> {
    struct PromissumFinder<'a, 'b> {
        codegen: &'a SwiftCodegen<'b>,
        permitted: FxHashSet<HirId>,
        found: bool,
        stored: FxHashSet<DefId>,
        allowed: FxHashSet<DefId>,
    }
    impl PromissumFinder<'_, '_> {
        fn visit_awaited(&mut self, expr: &HirExpression) {
            if self.permitted.contains(&expr.id)
                && (expr::async_call::directly_awaitable(self.codegen, expr)
                    || matches!(expr.kind, HirExpressionKind::Path(def) if self.stored.contains(&def)))
            {
                walk_expr(self, expr);
            } else {
                self.found = true;
            }
        }
    }
    impl HirVisitor for PromissumFinder<'_, '_> {
        fn visit_block(&mut self, block: &radix_hir::HirBlock) {
            self.allowed
                .extend(expr::async_call::linear_stored(block, self.codegen));
            radix_hir::visit::walk_block(self, block);
        }

        fn visit_local(&mut self, local: &HirLocal) {
            if self.allowed.contains(&local.def_id)
                && !local.is_await
                && !local.mutable
                && local.await_store.is_none()
                && let Some(init) = &local.init
                && expr::async_call::stored_call(self.codegen, init)
            {
                self.stored.insert(local.def_id);
                walk_expr(self, init);
            } else if local.is_await
                && let Some(init) = &local.init
            {
                self.visit_awaited(init);
            } else {
                radix_hir::visit::walk_local(self, local);
            }
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if let HirExpressionKind::Await(call) | HirExpressionKind::ReturnAwait(call) =
                &expr.kind
            {
                self.visit_awaited(call);
            } else if expr.ty.is_some_and(|ty| {
                matches!(
                    self.codegen.types.get(ty),
                    Type::Promise(_) | Type::PromiseFailable(..)
                )
            }) {
                self.found = true;
            } else {
                walk_expr(self, expr);
            }
        }
    }
    let mut finder = PromissumFinder {
        codegen,
        permitted: expr::async_call::direct_await_operands(hir),
        found: false,
        stored: FxHashSet::default(),
        allowed: FxHashSet::default(),
    };
    finder.visit_program(hir);
    if finder.found {
        Err(expr::async_call::unsupported())
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod at_read_test;
#[cfg(test)]
mod bounded_ascii_test;
#[cfg(test)]
mod bounded_scalar_index_test;
#[cfg(test)]
mod discard_binding_test;
#[cfg(test)]
mod entry_args_emit_test;
#[cfg(test)]
mod kernel_admission_test;
#[cfg(test)]
mod marked_copy_test;
#[cfg(test)]
mod mut_param_rebind_test;
#[cfg(test)]
mod no_entry_guard_test;
#[cfg(test)]
mod not_yet_issue_test;
#[cfg(test)]
mod read_emit_test;
#[cfg(test)]
mod sermo_test;
#[cfg(test)]
#[path = "lib_test.rs"]
mod tests;
#[cfg(test)]
mod trap_helpers_test;

/// Swift text of the decimal text parse: `faberDecimalParseChecked` is the
/// bounded, non-trapping form (`nil` on malformed or out-of-carrier text; the
/// `⊥` arm takes its fallback from it); `faberDecimalParse` is the trapping
/// form for a conversion without `⊥`. Accumulation is `Int128` with overflow
/// checks, so the valid carrier minimum (magnitude `2^63`) parses and no step
/// of the parse can trap.
const DECIMAL_PARSE_HELPER: &str = r#"func faberDecimalParseCore(_ text: String, _ scaleDigits: Int, _ invalid: inout Bool) -> Int64? {
    invalid = true
    var negative = false
    var rest = Substring(text)
    if rest.hasPrefix("-") { negative = true; rest.removeFirst() } else if rest.hasPrefix("+") { rest.removeFirst() }
    var mantissa: Int128 = 0
    var exp10 = 0
    var seenDigit = false
    var overflow = false
    func accumulate(_ digit: UInt8) {
        let (scaled, mulOverflow) = mantissa.multipliedReportingOverflow(by: 10)
        let (sum, addOverflow) = scaled.addingReportingOverflow(Int128(digit - 48))
        if mulOverflow || addOverflow { overflow = true } else { mantissa = sum }
    }
    while let first = rest.first, let digit = first.asciiValue, digit >= 48, digit <= 57 {
        accumulate(digit)
        seenDigit = true
        rest.removeFirst()
    }
    if rest.hasPrefix(".") {
        rest.removeFirst()
        while let first = rest.first, let digit = first.asciiValue, digit >= 48, digit <= 57 {
            accumulate(digit)
            exp10 -= 1
            seenDigit = true
            rest.removeFirst()
        }
    }
    if let first = rest.first, first == "e" || first == "E" {
        rest.removeFirst()
        var sign = 1
        if rest.hasPrefix("-") { sign = -1; rest.removeFirst() } else if rest.hasPrefix("+") { rest.removeFirst() }
        if rest.isEmpty { return nil }
        var e = 0
        for c in rest {
            guard let digit = c.asciiValue, digit >= 48, digit <= 57 else { return nil }
            e = min(e * 10 + Int(digit - 48), 100000)
        }
        exp10 += sign * e
    } else if !rest.isEmpty {
        return nil
    }
    if !seenDigit { return nil }
    invalid = false
    if overflow { return nil }
    if negative { mantissa = -mantissa }
    if mantissa == 0 { return 0 }
    let shift = exp10 + scaleDigits
    var scaled: Int128 = mantissa
    if shift >= 0 {
        if shift > 38 { return nil }
        var factor: Int128 = 1
        for _ in 0..<shift { factor *= 10 }
        let (product, productOverflow) = mantissa.multipliedReportingOverflow(by: factor)
        if productOverflow { return nil }
        scaled = product
    } else if -shift > 38 {
        scaled = 0
    } else {
        var divisor: Int128 = 1
        for _ in 0..<(-shift) { divisor *= 10 }
        scaled = faberDecimalRhe(mantissa, divisor)
    }
    return Int64(exactly: scaled)
}

func faberDecimalParseChecked(_ text: String, _ scaleDigits: Int) -> Int64? {
    var invalid = false
    return faberDecimalParseCore(text, scaleDigits, &invalid)
}

func faberDecimalParse(_ text: String, _ scaleDigits: Int) -> Int64 {
    var invalid = false
    guard let value = faberDecimalParseCore(text, scaleDigits, &invalid) else {
        faberFail(invalid ? "text to integer conversion failed" : "text to integer conversion out of range", 65)
    }
    return value
}"#;

/// Round-half-even quotient and fixed-scale decimal-text parse for decimal
/// carriers (decimal-widths D5). Mirrors the MIR runner's
/// `round_half_even_division` and `decimal_text_to_carrier`.
fn write_decimal_helper(writer: &mut CodeWriter) {
    for line in decimal_helper::DECIMAL_EXACT_HELPER.lines() {
        writer.writeln(line);
    }
    writer.newline();
    writer.writeln("func faberDecimalRhe(_ numerator: Int128, _ denominator: Int128) -> Int128 {");
    writer.indented(|writer| {
        writer.writeln("if denominator == 0 { faberFail(\"integer division failed\", 70) }");
        writer.writeln("let quotient = numerator / denominator");
        writer.writeln("let remainder = numerator % denominator");
        writer.writeln("if remainder == 0 { return quotient }");
        writer.writeln("let remainderAbs = Swift.abs(remainder)");
        writer.writeln("let denominatorAbs = Swift.abs(denominator)");
        writer.writeln("let rounds = remainderAbs * 2 > denominatorAbs || (remainderAbs * 2 == denominatorAbs && quotient % 2 != 0)");
        writer.writeln("if !rounds { return quotient }");
        writer.writeln("let step: Int128 = (numerator < 0) == (denominator < 0) ? 1 : -1");
        writer.writeln("return quotient + step");
    });
    writer.writeln("}");
    writer.newline();
    for line in DECIMAL_PARSE_HELPER.lines() {
        writer.writeln(line);
    }
}

fn collect_mutable_loop_binders(hir: &HirModule) -> FxHashSet<DefId> {
    struct Collector(FxHashSet<DefId>);
    impl HirVisitor for Collector {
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
                    self.0.extend(bindings.iter().map(|(id, _)| *id));
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut collector = Collector(FxHashSet::default());
    collector.visit_program(hir);
    collector.0
}
#[cfg(test)]
#[path = "selective_import_test.rs"]
mod selective_import_test;

pub mod build;
pub mod document;
pub mod loaded_adapter;
pub mod package;
pub mod protocol;

pub mod in_process;
/// Static in-process emitter plugin handle for registration in Faber binaries.
pub static PLUGIN: in_process::Emitter = in_process::Emitter;

#[cfg(test)]
#[path = "conversion_assign_test.rs"]
mod conversion_assign_test;
