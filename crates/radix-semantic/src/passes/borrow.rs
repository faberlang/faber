//! Access-mode, storage-alias, and approximate borrow checking after HIR typechecking.
//!
//! This pass owns diagnostics for declared access markers, ownership transfers,
//! overlapping argument storage, and read-only tensor views. `borrow_own_arg.rs`
//! supplies dead-name, branch-join, loop, and closure-capture bookkeeping. Type
//! compatibility belongs to `typecheck`; initialization and binding write
//! discipline belong to `definite_assignment`, which runs after this pass in
//! `crate::analyze_with_cli`.
//!
//! Inputs are resolved HIR after typechecking and any retained HIR rewrites,
//! with the matching `Resolver`, `TypeTable`, and `Interner`. The coordinator
//! also invokes this pass on recovered HIR when earlier diagnostics exist;
//! callers must retain those diagnostics. Arena coherence is assumed, not
//! checked, and invalid type IDs can panic through arena indexing. Missing
//! use-site types can fall back to declaration facts; unknown call contracts
//! leave arguments traversable without proving destination access compatibility.
//!
//! `analyze_modes` enforces target-neutral access rules; `analyze` additionally
//! enables the retained Rust-oriented approximation for unmarked values. Their
//! `_with_regions` forms borrow optional `borrow_region::RegionFacts` from the
//! same HIR snapshot. This module neither infers regions nor publishes a borrow
//! table: only diagnostics leave the pass. HIR and semantic arena entries are
//! unchanged, though type comparisons can populate the type table's internal
//! equality cache.
//!
//! Ownership and borrow state use root `DefId`s, so moving or borrowing a field,
//! index, or dereference generally affects the whole binding. Separate alias
//! tables connect bindings that share storage; `CopyInto` additionally compares
//! field paths. Blocks and selected calls delimit borrows. Borrows associated
//! with a local consult supplied region liveness at the current statement;
//! absent facts, regions, or locations keep the borrow live until scope exit.
//! This fallback is not fail-closed admission: the coordinator separately
//! retains region-inference failures and decides whether analysis succeeded.
//!
//! Findings accumulate without stopping at the first violation. `Err` contains
//! errors, warnings, or both; the caller must inspect diagnostic severity before
//! rejecting a program. Parameter-mode lints run even in mode-only analysis.
//! No files are read or written and no processes are launched. Success means
//! no findings from the selected traversal, not a proof of precise lifetimes
//! or complete control-flow coverage. The legacy simulation does not replace
//! Rust's borrow checker; the separate `analyze_rust_lifetime` qualification
//! hook is currently a no-op.

#[path = "borrow_own_arg.rs"]
mod own_arg;

use self::own_arg::OwnArgState;
use super::borrow_region::RegionFacts;
use super::borrow_region_cfg::CfgNodeId;

use crate::scope::ImportedFileInterfaceMethod;
use crate::{
    AccessMarker, FuncSig, ISSUE_ASSIGN_THROUGH_REF, ISSUE_ASSIGN_TO_DE_PARAMETER,
    ISSUE_MUT_INTO_OWN, ISSUE_MUT_LOCAL, ISSUE_REF_TO_MUT_OR_OWN_POSITION, ISSUE_UNMARKED_INTO_OWN,
    ParamType, Primitive, Resolver, SUGGESTION_COPY, SemanticError, SemanticErrorKind,
    SemanticParamMode, Type, TypeId, TypeTable, WarningKind,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirFunction, HirItem,
    HirItemKind, HirIteraMode, HirModule, HirParamMode, HirStatement, HirStatementKind,
};
use radix_intrinsics::{is_mutating_receiver, lookup_method_for_type_id};
use radix_lexer::Interner;

/// Whether `ty` is a byte-list carrier (`lista<b8>` or `octeti`).
fn is_byte_list(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Array(element) | Type::BoundedArray { element, .. } => {
            matches!(types.get(*element), Type::Bits(radix_types::BitsWidth::B8))
        }
        Type::Primitive(Primitive::Octeti) | Type::BoundedOcteti { .. } => true,
        _ => false,
    }
}

// Stable issue keys keep diagnostic identity independent of rendering locale.
// Warning keys share this namespace because warnings use the same result list.
const ISSUE_BORROW_OF_MOVED: &str = "borrow_of_moved";
const ISSUE_CANNOT_MOVE_WHILE_BORROWED: &str = "cannot_move_while_borrowed";
const ISSUE_DE_TO_IN_OR_EX_POSITION: &str = "de_to_in_or_ex_position";
const ISSUE_MUTABLE_BORROW_CONFLICT: &str = "mutable_borrow_conflict";
const ISSUE_SHARED_BORROW_CONFLICT: &str = "shared_borrow_conflict";
const ISSUE_UNUSED_OWN_PARAMETER: &str = "unused_own_parameter";
const ISSUE_UNUSED_MUT_PARAMETER: &str = "unused_mut_parameter";
const ISSUE_USE_AFTER_MOVE: &str = "use_after_move";
const ISSUE_USE_WHILE_MUTABLY_BORROWED: &str = "use_while_mutably_borrowed";
const ISSUE_WRITE_WHILE_BORROWED: &str = "write_while_borrowed";
const ISSUE_TENSOR_VIEW_ESCAPE: &str = "tensor_view_escape";
const ISSUE_BOUNDED_BUFFER_CAPTURE: &str = "bounded_buffer_capture";
const ISSUE_TENSOR_VIEW_READ_ONLY: &str = "tensor_view_read_only";
/// The left side of `⇇` is a view, which is never writable storage.
const ISSUE_COPY_INTO_TARGET_VIEW: &str = "copy_into_target_view";
/// The left side of `⇇` is not a named storage place.
const ISSUE_COPY_INTO_TARGET_NOT_STORAGE: &str = "copy_into_target_not_storage";
/// The right side of `⇇` reads the storage the left side writes.
const ISSUE_COPY_INTO_ALIAS: &str = "copy_into_alias";
/// A whole tensor is rebound into a `mut` tensor parameter by `←` inside a kernel.
const ISSUE_MUT_TENSOR_PARAM_REBIND: &str = "mut_tensor_param_rebind";
const ISSUE_ASSIGN_TO_NONMUT_TENSOR_PARAM: &str = "assign_to_nonmut_tensor_param";
const ISSUE_IMMUTABLE_SECOND_ASSIGNMENT: &str = "immutable_second_assignment";
const ISSUE_MUT_ARGUMENT_NOT_WRITABLE: &str = "mut_argument_not_writable";
/// A writable kernel argument overlaps another argument of the same call.
const ISSUE_KERNEL_ARGUMENT_OVERLAP: &str = "kernel_argument_overlap";
const ISSUE_MUTATING_METHOD_ON_IMMUTABLE: &str =
    "imperativus_operator_method_requires_varia_receiver";

/// A named storage place in this module's definition and symbol namespaces.
///
/// The field path is ordered from the root outward; an empty path names the
/// whole binding. Unlike borrow roots, these keys distinguish sibling fields
/// for `CopyInto`, call-argument borrows, and kernel argument exclusivity.
/// Indexes and dereferences have no key, so a projection through them names
/// its whole root.
type PlaceKey = (DefId, Vec<radix_lexer::Symbol>);

/// Storage provenance recorded for one field path of a record root.
#[derive(Clone)]
enum FieldProvenance {
    /// Storage places the field currently aliases; empty means known-fresh
    /// (a literal, `copy`, `materialize()`, or a fresh call/conversion result).
    Known(Vec<PlaceKey>),
    /// Initialized or assigned from an expression whose storage provenance
    /// could not be determined, so the field conservatively overlaps siblings.
    Unknown,
}

/// A record root's row for one field: the field path and its recorded storage
/// provenance.
type FieldRow = (Vec<radix_lexer::Symbol>, FieldProvenance);

/// One declared field of an indexed record.
///
/// `mutable` reads the authored field modifier: source `varia` (en `mut`)
/// lowers to `FieldModifier::Varia`, while `sit` and `fixum` are read-only
/// after construction and an unmarked field has no modifier. A `mut` access
/// marker on the field type also makes the field writable.
#[derive(Clone)]
struct RecordField {
    /// Field name used by struct literals and field paths.
    name: radix_lexer::Symbol,
    /// Declared type after access-marker peeling; used for tensor and
    /// storage-sharing classification at a divergence point.
    ty: TypeId,
    /// The field is a tensor, so a sibling tensor field may not share it.
    tensor: bool,
    /// The field is writable (`varia` or a `mut` view).
    mutable: bool,
}

/// Check declared access rules without the legacy Rust lifetime approximation.
///
/// Supply resolved `hir` after typechecking and its retained rewrites, with the
/// resolver, type arena, and interner from the same analysis. Keep any upstream
/// diagnostics: this pass can traverse recovered HIR but cannot certify its
/// validity. Checks include move/use validity, read-only access, storage
/// overlap, tensor-view escape, and parameter-mode lints. HIR and semantic arena
/// entries are unchanged; type comparisons may populate internal equality
/// caches. The result carries no borrow-state side table. Missing call
/// signatures are not diagnosed here, so `Ok(())` cannot replace typechecking.
///
/// Borrows associated with locals use block scopes because this entry point
/// has no region facts. The semantic driver uses [`analyze_modes_with_regions`]
/// after region inference to release those conflicts at inferred last uses.
///
/// # Errors
///
/// Returns a nonempty list of findings when any check or lint fires, including
/// when all findings are warnings. Inspect `SemanticError::is_error` to decide
/// fatality; diagnostic order is not guaranteed. `Ok(())` means no findings,
/// including for an empty module without an entry block.
///
/// # Panics
///
/// Can panic if a type ID used by HIR or a call contract is outside `types`.
/// Arena identity is the caller's obligation; foreign IDs that happen to be in
/// range are not detected.
pub fn analyze_modes(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
) -> Result<(), Vec<SemanticError>> {
    run(resolver, hir, types, interner, false, None)
}

/// Check target-neutral access rules using optional inferred borrow lifetimes.
///
/// Has the input, cache-effect, and result contract of [`analyze_modes`].
/// `Some(regions)` must describe the same HIR IDs and definitions, after any HIR
/// rewrites. The facts are borrowed read-only, not recomputed or checked for
/// coherence. For borrows tied to a borrowing local, liveness is queried at the
/// most recently visited statement's CFG node; entering expressions or leaving
/// nested blocks does not select or restore a location. `None`, a missing
/// region, or a missing statement location retains the scope approximation.
/// Call-argument borrows still end at their call in this mode.
///
/// This function does not report unavailable region inference. The coordinator
/// must retain any failure diagnostic from `borrow_region` before calling it.
///
/// # Errors
///
/// Returns a nonempty list of access findings and parameter-mode warnings, even
/// if there are no error-severity diagnostics. `Ok(())` means no findings.
///
/// # Panics
///
/// Can panic on out-of-range type IDs, as described by [`analyze_modes`].
pub fn analyze_modes_with_regions(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    regions: Option<&RegionFacts>,
) -> Result<(), Vec<SemanticError>> {
    run(resolver, hir, types, interner, false, regions)
}

/// Check declared access rules and the retained Rust-oriented approximation.
///
/// Requires the same coherent, post-typecheck inputs as [`analyze_modes`] and
/// preserves their HIR and arena entries, with the same possible cache effects.
/// Beyond declared access checks, this enables explicit borrows of unmarked
/// roots and consumption of unmarked move-mode arguments.
/// Typed-callee argument borrows can remain live until block exit; named calls
/// without a callee type retain call-scoped argument borrows. No region facts
/// are supplied, so local borrows also retain the scope approximation.
///
/// `PassConfig::for_target` selects this combined policy for its legacy Rust
/// route. It is distinct from [`analyze_rust_lifetime`], which does no checking.
/// This approximation is not a replacement for Rust's own borrow checker.
///
/// # Errors
///
/// Returns all accumulated access/borrow findings and parameter-mode warnings,
/// including a warning-only list. `Ok(())` means no findings, not precise
/// lifetime validation. Diagnostic order is not guaranteed.
///
/// # Panics
///
/// Can panic on out-of-range type IDs, as described by [`analyze_modes`].
pub fn analyze(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
) -> Result<(), Vec<SemanticError>> {
    run(resolver, hir, types, interner, true, None)
}

/// Run combined access and legacy borrow checks with optional region facts.
///
/// Has the coherent-input and result requirements of [`analyze`]. As in
/// [`analyze_modes_with_regions`], `Some(regions)` must come from the same HIR
/// snapshot and controls liveness for borrows tied to borrowing locals. `None`
/// or missing region/location information retains scope-based liveness. The
/// legacy simulation's typed-callee borrows remain block-scoped; region facts
/// do not make that simulation a precise Rust lifetime analysis.
///
/// # Errors
///
/// Returns a nonempty list of access/borrow findings and parameter-mode warnings
/// when any are found, even when all are warnings. `Ok(())` means no findings.
///
/// # Panics
///
/// Can panic on out-of-range type IDs, as described by [`analyze_modes`].
pub fn analyze_with_regions(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    regions: Option<&RegionFacts>,
) -> Result<(), Vec<SemanticError>> {
    run(resolver, hir, types, interner, true, regions)
}

/// Preserve the target-qualification API without simulating Rust lifetimes.
///
/// `crate::qualify_rust_borrow` delegates here, but this hook ignores every
/// argument and performs no validation or mutation. It does not require an
/// interner because it emits no diagnostics. Callers must separately run the
/// declared access checks through [`analyze_modes`] or its region-aware form;
/// generated Rust and its compiler own precise target lifetime checking. Unlike
/// the checking entry points, this hook does not dereference IDs, populate type
/// caches, or require coherence between its ignored inputs.
///
/// # Errors
///
/// Always returns `Ok(())`. The fallible result is retained for API compatibility
/// and conveys no additional ownership or lifetime guarantee.
pub fn analyze_rust_lifetime(
    _hir: &HirModule,
    _resolver: &Resolver,
    _types: &TypeTable,
) -> Result<(), Vec<SemanticError>> {
    Ok(())
}

/// Share one traversal across the public policies; warnings also make the
/// findings list nonempty and therefore use the `Err` channel.
fn run(
    resolver: &Resolver,
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    rust_lifetime: bool,
    regions: Option<&RegionFacts>,
) -> Result<(), Vec<SemanticError>> {
    let mut checker = BorrowChecker::new(resolver, types, interner, rust_lifetime, regions);
    checker.check_program(hir);

    if checker.errors.is_empty() {
        Ok(())
    } else {
        Err(checker.errors)
    }
}

/// How a binding's `bind_alias_roots` entry is written.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Rebind {
    /// A new declaration: no earlier name or entry exists.
    Fresh,
    /// A rebind that runs whenever control reaches it.
    Must,
    /// A rebind that may not run, or whose effect may not stay local.
    May,
}

/// Per-definition ownership state tracked at the root value level.
///
/// Moves and region borrows stay whole-root: a moved root or a live region
/// borrow conflicts with every field path on it. Whole-root shared and
/// exclusive borrows keep their flags; field borrows are tracked per root by
/// field path in `field_borrows`, so sibling paths of one record root can
/// carry simultaneous borrows while whole-root access still conflicts with
/// each of them.
#[derive(Clone, Default)]
struct BorrowState {
    /// A whole-root transfer has made this binding unavailable until revived.
    moved: bool,
    /// Scope-retained shared borrows without a borrowing-local region key.
    shared: u32,
    /// A scope-retained exclusive borrow without a borrowing-local region key.
    mutable: bool,
    /// Scope-retained borrows of one field path of this root, registered with
    /// [`ScopeBorrow::FlaggedField`] and released by path at scope exit.
    /// Whole-root borrows never land here, so paths are non-empty.
    field_borrows: Vec<(Vec<radix_lexer::Symbol>, BorrowKind)>,
    /// Borrows keyed by the borrowing local, including tensor-view binds.
    /// Supplied regions can shorten their conflicts; missing region facts
    /// conservatively retain them to scope exit.
    region_borrows: Vec<TrackedRegionBorrow>,
}

impl BorrowState {
    /// Whole-root exclusive access, or any outstanding field borrow carrying
    /// it: whole-root reads, writes, moves and new whole-root borrows conflict.
    fn any_mutable(&self) -> bool {
        self.mutable
            || self
                .field_borrows
                .iter()
                .any(|(_, kind)| matches!(kind, BorrowKind::Mutable))
    }

    /// A whole-root shared borrow, or any outstanding field borrow carrying it.
    fn any_shared(&self) -> bool {
        self.shared > 0
            || self
                .field_borrows
                .iter()
                .any(|(_, kind)| matches!(kind, BorrowKind::Shared))
    }
}

/// One borrow tied to a borrowing local, retained on the source's `BorrowState`.
#[derive(Clone, PartialEq, Eq)]
struct TrackedRegionBorrow {
    /// Local whose inferred region determines when the borrow stops conflicting.
    borrower: DefId,
    /// Root of the borrowed value; matched against region provenance.
    source: DefId,
    /// Field path on `source` (`[]` for a whole-root borrow).
    source_path: Vec<radix_lexer::Symbol>,
    /// Shared borrows block writes; mutable borrows also block reads.
    kind: BorrowKind,
}

/// Access demand of a retained borrow, independent of the source's type marker.
///
/// The direct-root checks enforce these exclusions. Cross-alias queries use
/// `conflicting_borrow_on_storage`, whose region handling is narrower.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BorrowKind {
    /// Allows other shared borrows of the root but excludes mutation.
    Shared,
    /// Excludes both shared and mutable access to the root.
    Mutable,
}

/// A borrow registered against the innermost `BorrowScope`.
///
/// `Region` entries borrow the block-scope lifetime (they are dropped when
/// the block exits) but their conflict decision while in scope belongs to the
/// region engine.
#[derive(Clone)]
enum ScopeBorrow {
    /// Release a counter/flag borrow from the source root at scope exit.
    Flagged(DefId, BorrowKind),
    /// Remove the first recorded `(path, kind)` field borrow from the source
    /// root at scope exit; registration and release are one-to-one.
    FlaggedField(DefId, Vec<radix_lexer::Symbol>, BorrowKind),
    /// Remove tracked entries stored on `source` for `borrower` at scope exit;
    /// the source/borrower pair is the release key, not a region-vector index.
    Region { source: DefId, borrower: DefId },
}

/// Release ledger for one HIR block, branch arm, closure, or call scope.
///
/// Only borrow registrations are undone at exit; moves, aliases, and usage
/// summaries are not rolled back by popping a scope.
struct BorrowScope {
    /// Successful borrows made in this scope; empty means no release work.
    borrows: Vec<ScopeBorrow>,
}

/// Per-run diagnostic accumulator with per-body flow state and module indexes.
///
/// Declaration and imported-method indexes survive `reset`, as do diagnostics
/// and module-constant identities in `own`. Other state belongs to the current
/// function, method, constant initializer, or entry block. Branch helpers in
/// `own_arg` restore/join dead-name facts, not every table in this checker.
struct BorrowChecker<'a> {
    /// Semantic type table produced before analysis; call signatures determine
    /// whether each argument is read, borrowed, or moved.
    types: &'a TypeTable,
    /// Resolves method-call symbols so receiver writes key on the intrinsic
    /// registry (`is_mutating_receiver`), not on the call's return type.
    interner: &'a Interner,
    /// Legacy Rust-lifetime approximation: explicit refs of unmarked values,
    /// typed-callee argument borrows, and unmarked Move-mode consumption.
    /// [`analyze`] sets it; target-neutral [`analyze_modes`] does not.
    rust_lifetime: bool,
    /// Root state, created lazily as well as for declarations; absence is unused state.
    states: FxHashMap<DefId, BorrowState>,
    /// Nested release ledgers, innermost last. Registration outside a scope
    /// stays in `states` until the next body reset.
    scopes: Vec<BorrowScope>,
    /// Current function's parameter demands used for access-mode warnings.
    param_usage: FxHashMap<DefId, ParamUsage>,
    /// Source names of parameters and locals, so conflict diagnostics can name
    /// the place whose borrow is live.
    names: FxHashMap<DefId, radix_lexer::Symbol>,
    /// Bindings whose declared type carries a `ref` access fact.
    ref_roots: FxHashSet<DefId>,
    /// Bindings whose declared type carries a `mut` access fact.
    mut_roots: FxHashSet<DefId>,
    /// Bindings whose declared type is an exclusive `own`/`copy` value.
    own_roots: FxHashSet<DefId>,
    /// Named places visible at the current lexical location. Capture checks use
    /// this to recognize bounded values projected from a record or container.
    named_roots: FxHashSet<DefId>,
    /// Named bounded-buffer places visible before entering a closure.
    bounded_buffer_roots: FxHashSet<DefId>,
    /// Parameter identities, including closure parameters, for return checks.
    bounded_return_params: FxHashSet<DefId>,
    /// Bindings whose declared type acquires a duplicate-then-own `copy` value.
    copy_roots: FxHashSet<DefId>,
    /// Unmarked sources used as an own-bind RHS; a later use proves them live.
    unmarked_own_binds: FxHashMap<DefId, radix_lexer::Span>,
    /// `own` call-argument rules: dead names, unpassable bindings, closures.
    own: OwnArgState,
    /// Nonexclusive reference-model locals bound from a `de` parameter or
    /// another such alias. The alias carries the source's
    /// read-only access, so mutation through it is rejected like direct
    /// mutation of the parameter.
    de_aliases: FxHashSet<DefId>,
    /// Read-only tensor view locals mapped to possible backing roots. Chained
    /// views and immutable aliases retain these roots; materialization is not
    /// classified as a view, so its result retains no entry here.
    tensor_view_roots: FxHashMap<DefId, FxHashSet<DefId>>,
    /// Bindings with storage-sharing types mapped to possible source places.
    /// Ordinary place binds and recognized call results contribute edges;
    /// optional carriers preserve them. Places are expanded when recorded, and
    /// `storage_places` / `storage_names` also follow reverse edges to recover
    /// the alias group. Exclusive destinations and value types do not add
    /// source edges.
    bind_alias_roots: FxHashMap<DefId, FxHashSet<PlaceKey>>,
    /// Declared record fields keyed by struct `DefId`: `(name, ty, tensor,
    /// mutable)` in declaration order. Generic records are referenced by
    /// applied types, so a divergence point resolves its applied type back to
    /// this index. Module-wide; `reset` does not clear it.
    record_fields: FxHashMap<DefId, Vec<RecordField>>,
    /// Per record root, the places each field currently holds: field path and
    /// the places naming that field's storage. Literal initialization and
    /// whole-root rebinds replace rows on a must-rebind and union them on a
    /// may-rebind; a field write replaces (must) or unions (may) its own row.
    /// An absent row means the field's storage is unknown, not fresh. Cleared
    /// by `reset`; a scope exit leaves it alone, like `bind_alias_roots`.
    field_storage: FxHashMap<DefId, Vec<FieldRow>>,
    /// The declared record type of roots whose projections appear in field
    /// provenance. Divergent paths must be classified by this root type, never
    /// by the destination record whose field check caused the comparison.
    /// Cleared by `reset` alongside field provenance.
    record_root_types: FxHashMap<DefId, DefId>,
    /// Record bindings initialized or rebound from a non-literal expression
    /// (such as a function call) whose field provenance is unknown. Divergent
    /// field paths on these roots conservatively overlap under `SEM052`/`SEM057`.
    /// Cleared by `reset` and by a must-rebind to a record literal.
    unknown_field_provenance: FxHashSet<DefId>,
    /// Containers initialized from list or tuple literals, mapped to storage
    /// shared by their elements. Reads conservatively union all listed roots;
    /// this table does not distinguish element positions. Spread literals can
    /// forward known element roots, but binding a container place does not copy
    /// its row: lookups reach that row through ordinary storage aliases.
    /// Calls and element writes do not directly update element provenance.
    element_alias_roots: FxHashMap<DefId, FxHashSet<DefId>>,
    /// Alias-update nesting counter: non-assignment statements and assignment
    /// subexpressions increase it; block tails inherit the enclosing depth.
    /// An assignment entered at zero selects `Rebind::Must`, otherwise `May`.
    /// Mutable parameters are treated as may-rebinds regardless of this depth.
    flow_depth: u32,
    /// Consumed by the next expression visit; only value-producing branches rearm it.
    return_expr: bool,
    /// Parameters declared `mut` (`in` mode or a `mut` access marker).
    mut_params: FxHashSet<DefId>,
    /// Active `page P` generic type parameter names in the current function.
    page_params: FxHashSet<radix_lexer::Symbol>,
    /// The current function is a kernel or kernel fragment. Its tensor
    /// parameters name device buffers rather than host bindings to rebind.
    in_kernel: bool,
    /// Tensor parameters written without any access marker (not `mut`, `own`,
    /// `copy`, `ref`, `in` or `de`): read-only, so no write reaches the caller.
    nonmut_tensor_params: FxHashSet<DefId>,
    /// Nonexclusive tensor `←` aliases of a non-`mut` tensor parameter (directly or
    /// through another alias), mapped to that parameter: a write through the
    /// alias is a write to the read-only parameter.
    nonmut_tensor_aliases: FxHashMap<DefId, DefId>,
    /// Non-tensor aggregate parameters (list, map, set, object, contract)
    /// without any access marker: shared read-only, like the tensor case. A
    /// direct write is rejected by typecheck; the borrow pass owns the alias
    /// shapes that slip past it.
    nonmut_agg_params: FxHashSet<DefId>,
    /// Nonexclusive `←` aliases of a non-`mut` aggregate parameter (directly or
    /// through another alias), mapped to that parameter.
    nonmut_agg_aliases: FxHashMap<DefId, DefId>,
    /// Aggregate aliases bound `const`: typecheck already rejects every write
    /// through them, so the alias write checks skip them (chains still pass
    /// through).
    const_agg_aliases: FxHashSet<DefId>,
    /// Locals declared `const`/`fixum`: not a writable place, so they cannot be
    /// passed to a `mut` parameter.
    immutable_locals: FxHashSet<DefId>,
    /// Parameters with no access marker (read-only to the callee): not a
    /// writable place either.
    unmarked_params: FxHashSet<DefId>,
    /// Function param contracts keyed by callee `DefId` (named calls leave
    /// `callee.ty` unset; this index supplies own-param dest facts).
    func_params: FxHashMap<DefId, Vec<ParamType>>,
    /// User-function return provenance keyed by function definition. A row is
    /// present only when every explicit value return names one of its own
    /// parameters directly; absent rows retain the conservative type heuristic.
    function_return_params: FxHashMap<DefId, FxHashSet<usize>>,
    /// User-method return provenance keyed by receiver class and method name.
    method_return_params: FxHashMap<(DefId, radix_lexer::Symbol), FxHashSet<usize>>,
    /// Kernel and kernel-fragment functions of this unit, keyed by callee
    /// `DefId`: their arguments are device buffers live simultaneously for a
    /// whole launch, so their call sites run the kernel argument exclusivity
    /// rule before per-argument borrow checking.
    kernel_fns: FxHashSet<DefId>,
    /// Declared class-method param contracts keyed by `(class, method name)`: a
    /// user `MethodCall` carries no callee expression, so the call-site rules
    /// resolve its parameters from the receiver's class.
    method_params: FxHashMap<(DefId, radix_lexer::Symbol), Vec<ParamType>>,
    /// Imported class-method contracts keyed like `method_params`. Classes
    /// and contracts arriving through file interfaces resolve here rather
    /// than through the local declaration index, preserving call-site checks.
    imported_method_params: FxHashMap<(DefId, radix_lexer::Symbol), Vec<ParamType>>,
    /// Resolved names and imported file interfaces of the analyzed unit.
    resolver: &'a Resolver,
    /// Inferred region facts consumed (never reconstructed) for local-borrow
    /// conflict decisions; `None` keeps the block-scope approximation.
    regions: Option<&'a RegionFacts>,
    /// Most recently selected statement's CFG node for region-liveness queries.
    /// Nested statements replace it; block exit does not restore an outer node.
    /// `None` (or a missing region) is conservatively "live".
    stmt_node: Option<CfgNodeId>,
    /// Findings for the whole module, including warning-kind diagnostics.
    errors: Vec<SemanticError>,
}

/// Collect call-argument positions that can supply every explicit value return
/// in a function body. Straight-line name bindings and rebindings are followed;
/// fresh collection literals contribute no input source, while control-flow
/// rebindings and other returns leave the summary unavailable so call-site
/// analysis keeps its conservative type-based fallback.
fn returned_parameter_indexes(func: &HirFunction) -> Option<FxHashSet<usize>> {
    let body = func.body.as_ref()?;
    let parameters = func
        .params
        .iter()
        .enumerate()
        .map(|(index, param)| (param.def_id, index))
        .collect::<FxHashMap<_, _>>();
    let bindings = parameters
        .iter()
        .map(|(def_id, index)| {
            let mut source = FxHashSet::default();
            source.insert(*index);
            (*def_id, source)
        })
        .collect();
    let mut collector = ReturnedParameterCollector {
        bindings,
        complete: true,
        ..ReturnedParameterCollector::default()
    };
    collector.visit_block(body);
    (collector.saw_value_return && collector.complete).then_some(collector.sources)
}

#[derive(Default)]
struct ReturnedParameterCollector {
    /// Current parameter-source possibilities for named bindings. Straight-line
    /// assignments replace the prior set; nested rebindings invalidate the
    /// summary rather than pretending visitor order is control-flow order.
    bindings: FxHashMap<DefId, FxHashSet<usize>>,
    sources: FxHashSet<usize>,
    saw_value_return: bool,
    /// Every value return seen so far resolved to a tracked parameter source or
    /// a known-fresh collection literal.
    complete: bool,
    /// Root function body is depth one; deeper blocks may execute conditionally.
    block_depth: usize,
}

impl ReturnedParameterCollector {
    fn expression_sources(&self, expression: &HirExpression) -> Option<FxHashSet<usize>> {
        if let Some(root) = BorrowChecker::root_def_id(expression) {
            return self.bindings.get(&root).cloned();
        }
        // A collection literal allocates a new container. Its elements can be
        // borrowed values, but the container itself does not alias a list
        // argument passed to the function.
        matches!(expression.kind, HirExpressionKind::Array(_)).then(FxHashSet::default)
    }

    fn update_binding(&mut self, binding: DefId, value: &HirExpression) {
        if let Some(sources) = self.expression_sources(value) {
            self.bindings.insert(binding, sources);
        } else {
            self.bindings.remove(&binding);
        }
    }
}

impl HirVisitor for ReturnedParameterCollector {
    fn visit_block(&mut self, block: &HirBlock) {
        self.block_depth += 1;
        radix_hir::visit::walk_block(self, block);
        self.block_depth -= 1;
    }

    fn visit_stmt(&mut self, statement: &HirStatement) {
        match &statement.kind {
            HirStatementKind::Local(local) => {
                if let Some(init) = &local.init {
                    self.update_binding(local.def_id, init);
                } else {
                    self.bindings.remove(&local.def_id);
                }
            }
            HirStatementKind::Expr(expression)
                if let HirExpressionKind::Assign(target, value) = &expression.kind
                    && self.block_depth == 1 =>
            {
                if let Some((binding, path)) = BorrowChecker::place_key(target)
                    && path.is_empty()
                {
                    self.update_binding(binding, value);
                }
                self.visit_expr(value);
                return;
            }
            HirStatementKind::Redde(value) => {
                if let Some(value) = value {
                    self.saw_value_return = true;
                    if let Some(sources) = self.expression_sources(value) {
                        self.sources.extend(sources);
                    } else {
                        self.complete = false;
                    }
                } else {
                    self.complete = false;
                }
            }
            _ => {}
        }
        radix_hir::visit::walk_stmt(self, statement);
    }

    fn visit_expr(&mut self, expression: &HirExpression) {
        if matches!(expression.kind, HirExpressionKind::Clausura(..)) {
            return;
        }
        if matches!(expression.kind, HirExpressionKind::Assign(..)) {
            // An assignment nested in a branch, expression, or non-root block
            // cannot be applied in visitor order without a control-flow join.
            self.complete = false;
        }
        walk_expr(self, expression);
    }
}

/// Usage summary for one function parameter after traversing its body.
///
/// This is policy state rather than ownership state: it decides whether the
/// declared access fact is stronger than the function actually needs.
#[derive(Clone, Copy)]
struct ParamUsage {
    /// Authored parameter mode, used for `de` protection and forwarding demand.
    mode: HirParamMode,
    /// Declared type access marker; `None` means unmarked, not unknown.
    marker: Option<AccessMarker>,
    /// Parameter declaration span, where unused-mode warnings are attached.
    span: radix_lexer::Span,
    /// Independent parameter-use observations, packed as a compact fact set.
    facts: ParamUsageFacts,
}

#[derive(Clone, Copy, Default)]
struct ParamUsageFacts(u8);

impl ParamUsageFacts {
    const MUTATED: u8 = 1 << 0;
    const SHARED_INTO_VAR: u8 = 1 << 1;
    const PASSED_IN_OR_EX: u8 = 1 << 2;
    const PASSED_EX: u8 = 1 << 3;
    const RETURNED: u8 = 1 << 4;
    const MOVED: u8 = 1 << 5;

    fn record(&mut self, fact: u8) {
        self.0 |= fact;
    }

    fn contains(self, fact: u8) -> bool {
        self.0 & fact != 0
    }
}

impl<'a> BorrowChecker<'a> {
    /// Start with empty diagnostics and indexes; borrow all companion arenas
    /// rather than cloning or extending the analyzed module's semantic facts.
    fn new(
        resolver: &'a Resolver,
        types: &'a TypeTable,
        interner: &'a Interner,
        rust_lifetime: bool,
        regions: Option<&'a RegionFacts>,
    ) -> Self {
        Self {
            types,
            interner,
            rust_lifetime,
            states: FxHashMap::default(),
            scopes: Vec::new(),
            param_usage: FxHashMap::default(),
            names: FxHashMap::default(),
            ref_roots: FxHashSet::default(),
            mut_roots: FxHashSet::default(),
            own_roots: FxHashSet::default(),
            named_roots: FxHashSet::default(),
            bounded_buffer_roots: FxHashSet::default(),
            bounded_return_params: FxHashSet::default(),
            copy_roots: FxHashSet::default(),
            unmarked_own_binds: FxHashMap::default(),
            own: OwnArgState::default(),
            de_aliases: FxHashSet::default(),
            tensor_view_roots: FxHashMap::default(),
            bind_alias_roots: FxHashMap::default(),
            record_fields: FxHashMap::default(),
            field_storage: FxHashMap::default(),
            record_root_types: FxHashMap::default(),
            unknown_field_provenance: FxHashSet::default(),
            element_alias_roots: FxHashMap::default(),
            flow_depth: 0,
            return_expr: false,
            mut_params: FxHashSet::default(),
            page_params: FxHashSet::default(),
            in_kernel: false,
            nonmut_tensor_params: FxHashSet::default(),
            nonmut_tensor_aliases: FxHashMap::default(),
            nonmut_agg_params: FxHashSet::default(),
            nonmut_agg_aliases: FxHashMap::default(),
            const_agg_aliases: FxHashSet::default(),
            immutable_locals: FxHashSet::default(),
            unmarked_params: FxHashSet::default(),
            func_params: FxHashMap::default(),
            function_return_params: FxHashMap::default(),
            method_return_params: FxHashMap::default(),
            kernel_fns: FxHashSet::default(),
            method_params: FxHashMap::default(),
            imported_method_params: FxHashMap::default(),
            resolver,
            regions,
            stmt_node: None,
            errors: Vec::new(),
        }
    }

    /// Index declarations before visiting bodies so forward calls have the same
    /// parameter facts as calls to earlier declarations. Each body is isolated;
    /// the optional executable entry is checked last without parameter lints.
    /// Defaults and other item payloads are not visited by this dispatch.
    fn check_program(&mut self, hir: &HirModule) {
        self.index_imported_methods();
        for item in &hir.items {
            self.index_item(item);
        }
        for item in &hir.items {
            self.check_item(item);
        }

        if let Some(entry) = &hir.entry {
            self.reset();
            self.check_block(entry);
        }
    }

    /// Retain function/method parameter rows and module-constant identities.
    /// Other item kinds have no body or call contract handled by this pass.
    fn index_item(&mut self, item: &HirItem) {
        match &item.kind {
            HirItemKind::Function(func) => self.index_function(item.def_id, func),
            HirItemKind::Struct(strukt) => {
                self.record_fields.insert(
                    item.def_id,
                    strukt
                        .fields
                        .iter()
                        .map(|field| RecordField {
                            name: field.name,
                            ty: field.ty,
                            tensor: matches!(self.types.get(field.ty), Type::Tensor(_, _)),
                            mutable: field.modifier == Some(radix_syntax::FieldModifier::Varia)
                                || self.types.is_mut_view(field.ty),
                        })
                        .collect(),
                );
                for method in &strukt.methods {
                    self.index_function(method.def_id, &method.func);
                    if let Some(sources) = returned_parameter_indexes(&method.func) {
                        self.method_return_params
                            .insert((item.def_id, method.func.name), sources);
                    }
                    self.method_params.insert(
                        (item.def_id, method.func.name),
                        Self::declared_params(&method.func),
                    );
                }
            }
            HirItemKind::Constant(_) => self.own.note_module_const(item.def_id),
            _ => {}
        }
    }

    /// Record call contracts even for declarations without bodies; kernel and
    /// fragment identities additionally enable launch-wide argument checks.
    fn index_function(&mut self, def_id: DefId, func: &HirFunction) {
        self.func_params.insert(def_id, Self::declared_params(func));
        if let Some(sources) = returned_parameter_indexes(func) {
            self.function_return_params.insert(def_id, sources);
        }
        if func.is_kernel {
            self.kernel_fns.insert(def_id);
        }
    }

    /// Seed `imported_method_params` from the resolver's file interfaces.
    ///
    /// Both the consumer-locale surface spelling and the canonical library
    /// name key a row, mirroring `Resolver::imported_method_canonical_name`:
    /// the HIR method-call symbol is the source spelling, and either may be
    /// requested.
    fn index_imported_methods(&mut self) {
        let seed = |imported: &mut FxHashMap<(DefId, radix_lexer::Symbol), Vec<ParamType>>,
                    class: DefId,
                    methods: &[ImportedFileInterfaceMethod]| {
            for method in methods {
                let params = method.sig.params.clone();
                imported
                    .entry((class, method.surface_name))
                    .or_insert(params.clone());
                imported.entry((class, method.name)).or_insert(params);
            }
        };
        for (class, _, methods, _) in self.resolver.imported_file_structs() {
            seed(&mut self.imported_method_params, class, &methods);
        }
        for (class, methods) in self.resolver.imported_file_interfaces() {
            seed(&mut self.imported_method_params, class, &methods);
        }
    }

    /// Reconstruct call-facing parameter modes from HIR declarations when a
    /// named callee lacks an expression type. Preserve access-marked type IDs.
    fn declared_params(func: &HirFunction) -> Vec<ParamType> {
        func.params
            .iter()
            .map(|param| ParamType {
                ty: param.ty,
                mode: match param.mode {
                    HirParamMode::Owned | HirParamMode::Axis => SemanticParamMode::Owned,
                    HirParamMode::De => SemanticParamMode::Ref,
                    HirParamMode::In => SemanticParamMode::MutRef,
                    HirParamMode::Ex => SemanticParamMode::Move,
                },
                optional: param.optional,
                sponte: param.sponte,
            })
            .collect()
    }

    /// Check functions, struct methods, and constant initializers independently;
    /// unsupported item kinds are left to their owning semantic passes.
    fn check_item(&mut self, item: &HirItem) {
        match &item.kind {
            HirItemKind::Function(func) => self.check_function(func),
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    self.check_function(&method.func);
                }
            }
            HirItemKind::Constant(const_item) => {
                self.reset();
                self.check_expr(&const_item.value);
            }
            _ => {}
        }
    }

    /// Seed parameter access roots before checking the body so writes and
    /// forwarding see declared restrictions. Body-less declarations get no
    /// unused-mode warnings because their implementation is unavailable here.
    fn check_function(&mut self, func: &HirFunction) {
        if func.field_walk_template {
            return;
        }
        self.reset();
        for tp in &func.type_params {
            if tp.constraint == radix_hir::HirTypeParamConstraint::Page {
                self.page_params.insert(tp.name);
            }
        }
        self.in_kernel = func.is_kernel;
        for param in &func.params {
            self.names.insert(param.def_id, param.name);
            self.named_roots.insert(param.def_id);
            self.bounded_return_params.insert(param.def_id);
            if self.types.is_explicit_value(param.ty) {
                self.bounded_buffer_roots.insert(param.def_id);
            }
            self.ensure_state(param.def_id);
            self.note_ref_root(param.def_id, param.ty);
            self.note_mut_root(param.def_id, param.ty);
            self.note_copy_root(param.def_id, param.ty);
            self.note_own_root(param.def_id, param.ty);
            if matches!(param.mode, HirParamMode::In) || self.types.is_mut_view(param.ty) {
                self.mut_params.insert(param.def_id);
            }
            let (marker, inner) = self.types.peel_access_marker(param.ty);
            if matches!(param.mode, HirParamMode::Owned | HirParamMode::Axis) && marker.is_none() {
                self.unmarked_params.insert(param.def_id);
                self.own.note_unmarked_param(param.def_id);
            }
            if matches!(param.mode, HirParamMode::Owned | HirParamMode::Axis)
                && marker.is_none()
                && matches!(self.types.get(inner), Type::Tensor(_, _))
            {
                self.nonmut_tensor_params.insert(param.def_id);
            }
            if matches!(param.mode, HirParamMode::Owned | HirParamMode::Axis)
                && marker.is_none()
                && !matches!(self.types.get(inner), Type::Tensor(_, _))
                && self.is_aliasing_type(inner)
            {
                self.nonmut_agg_params.insert(param.def_id);
            }
            self.param_usage.insert(
                param.def_id,
                ParamUsage {
                    mode: param.mode,
                    marker,
                    span: param.span,
                    facts: ParamUsageFacts::default(),
                },
            );
        }
        if let Some(body) = &func.body {
            // The tail is a result even when the function's return type is inferred.
            // Individual terminal expressions are checked using their typed HIR.
            self.check_return_block(body);
            self.emit_mode_lints();
        }
    }

    /// Forget body-local flow, aliases, and borrow locations, but preserve
    /// module-wide call indexes, module constants, and accumulated findings.
    fn reset(&mut self) {
        self.states.clear();
        self.scopes.clear();
        self.param_usage.clear();
        self.names.clear();
        self.ref_roots.clear();
        self.mut_roots.clear();
        self.own_roots.clear();
        self.named_roots.clear();
        self.bounded_buffer_roots.clear();
        self.bounded_return_params.clear();
        self.copy_roots.clear();
        self.unmarked_own_binds.clear();
        self.own.reset();
        self.de_aliases.clear();
        self.tensor_view_roots.clear();
        self.bind_alias_roots.clear();
        self.field_storage.clear();
        self.record_root_types.clear();
        self.unknown_field_provenance.clear();
        self.element_alias_roots.clear();
        self.flow_depth = 0;
        self.mut_params.clear();
        self.page_params.clear();
        self.in_kernel = false;
        self.nonmut_tensor_params.clear();
        self.nonmut_tensor_aliases.clear();
        self.nonmut_agg_params.clear();
        self.nonmut_agg_aliases.clear();
        self.const_agg_aliases.clear();
        self.immutable_locals.clear();
        self.unmarked_params.clear();
        self.stmt_node = None;
    }

    /// Keep a block's borrows through its tail expression, then release them.
    /// Dead-name and alias facts intentionally outlive the release ledger.
    /// All stored statements are visited, including those after a transfer;
    /// callers handle syntactic branch/loop divergence separately rather than
    /// treating this walk as a reachability analysis.
    fn check_block(&mut self, block: &HirBlock) {
        self.check_block_result(block, false);
    }

    fn check_return_block(&mut self, block: &HirBlock) {
        self.check_block_result(block, true);
    }

    fn check_block_result(&mut self, block: &HirBlock, returns: bool) {
        let named_roots = self.named_roots.clone();
        let bounded_buffer_roots = self.bounded_buffer_roots.clone();
        self.push_scope();
        for stmt in &block.statements {
            self.check_stmt(stmt);
        }
        if let Some(expr) = &block.expr {
            if returns {
                self.check_return_expr(expr);
            } else {
                self.check_expr(expr);
            }
        }
        self.pop_scope();
        self.named_roots = named_roots;
        self.bounded_buffer_roots = bounded_buffer_roots;
    }

    /// Distinguish unconditional statement rebinds from guarded/nested ones so
    /// alias replacement does not erase storage still reachable on another path.
    fn check_stmt(&mut self, stmt: &HirStatement) {
        // A statement-level `name ← value` keeps the depth: it is the one
        // statement shape whose rebind is a must-rebind. Any other statement
        // may guard what it contains, so everything nested in it is deeper.
        let straight = matches!(
            &stmt.kind,
            HirStatementKind::Expr(expr) if matches!(expr.kind, HirExpressionKind::Assign(..))
        );
        if !straight {
            self.flow_depth += 1;
        }
        self.check_stmt_inner(stmt);
        if !straight {
            self.flow_depth -= 1;
        }
    }

    /// Select the statement's region location before its access events. Return
    /// statements check for tracked tensor views escaping the function boundary;
    /// only result tails are visited in return context.
    fn check_stmt_inner(&mut self, stmt: &HirStatement) {
        self.stmt_node = self
            .regions
            .and_then(|facts| facts.cfg().node_for_hir_id(stmt.id));
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                self.check_local_decl(local, stmt.span);
                if let Some(init) = &local.init {
                    self.check_local_init(local, init);
                }
            }
            HirStatementKind::Expr(expr) => {
                self.check_statement_fill(expr);
                self.check_expr(expr);
            }
            HirStatementKind::Redde(value) => {
                if let Some(expr) = value {
                    // Kernel return values are written to the caller's output
                    // buffer by device lowering, so a view-producing expression
                    // is materialized at this boundary rather than escaping as
                    // an alias into the function's storage.
                    if self.stores_tensor_view(expr) && !self.in_kernel {
                        self.error(
                            SemanticErrorKind::ModeMismatch,
                            ISSUE_TENSOR_VIEW_ESCAPE,
                            expr.span,
                        );
                    }
                    if let Some(def_id) = Self::root_def_id(expr)
                        && let Some(usage) = self.param_usage.get_mut(&def_id)
                    {
                        usage.facts.record(ParamUsageFacts::RETURNED);
                    }
                    self.check_return_expr(expr);
                }
            }
            HirStatementKind::ReddeFilum(value) => {
                if let Some(expr) = value {
                    self.check_expr(expr);
                }
            }
            HirStatementKind::ReduceNext(expr) => self.check_expr(expr),
            HirStatementKind::ReduceStop
            | HirStatementKind::Siste
            | HirStatementKind::Rumpe
            | HirStatementKind::Perge
            | HirStatementKind::Tacet => {}
            HirStatementKind::IncDec(inc_dec) => self.check_lvalue(&inc_dec.target),
            HirStatementKind::Custodi(custodi) => {
                for clause in &custodi.clauses {
                    self.check_expr(&clause.cond);
                    self.check_block(&clause.body);
                }
            }
        }
    }

    /// Register writability and type markers before the initializer. A closure
    /// local records only already-known roots as possible captured outer names.
    fn check_local_decl(&mut self, local: &radix_hir::HirLocal, stmt_span: radix_lexer::Span) {
        self.names.insert(local.def_id, local.name);
        self.named_roots.insert(local.def_id);
        if local
            .ty
            .or_else(|| local.init.as_ref().and_then(|init| init.ty))
            .is_some_and(|ty| self.types.is_explicit_value(ty))
        {
            self.bounded_buffer_roots.insert(local.def_id);
        }
        if !local.mutable {
            self.immutable_locals.insert(local.def_id);
        }
        self.ensure_state(local.def_id);
        if let Some(HirExpression {
            kind: HirExpressionKind::Clausura(_, _, _, closure_body),
            ..
        }) = &local.init
        {
            let known = self.states.keys().copied().collect();
            self.note_closure_captures(local.def_id, closure_body, &known);
        }
        if let Some(ty) = local.ty {
            self.note_ref_root(local.def_id, ty);
            self.note_mut_root(local.def_id, ty);
            self.note_copy_root(local.def_id, ty);
            self.note_own_root(local.def_id, ty);
            if self.types.is_mut_view(ty) {
                self.warn_mut_local(stmt_span);
            }
        }
    }

    fn check_return_expr(&mut self, expr: &HirExpression) {
        self.return_expr = true;
        self.visit_expr(expr);
    }

    /// A projection or a parameter is not a movable local return.
    fn check_bounded_return(&mut self, value: &HirExpression) {
        if let Some(root) = Self::bounded_return_root(value)
            && (!matches!(value.kind, HirExpressionKind::Path(_))
                || self.bounded_return_params.contains(&root))
        {
            self.report_bounded_named_place(value, root);
        }
    }

    /// Returned places stop at calls, whose results are fresh values.
    fn bounded_return_root(expr: &HirExpression) -> Option<DefId> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => Some(*def_id),
            HirExpressionKind::Field(inner, _)
            | HirExpressionKind::Index(inner, _)
            | HirExpressionKind::Deref(inner)
            | HirExpressionKind::NonNull(
                inner,
                radix_hir::HirNonNullKind::Value
                | radix_hir::HirNonNullKind::Member(_)
                | radix_hir::HirNonNullKind::Index(_),
            ) => Self::bounded_return_root(inner),
            _ => None,
        }
    }

    /// Refuse implicit acquisition of an inline bounded value from a place.
    fn check_bounded_named_place(&mut self, value: &HirExpression) {
        if let Some(source) = Self::root_def_id(value)
            && self.named_roots.contains(&source)
        {
            self.report_bounded_named_place(value, source);
        }
    }

    fn report_bounded_named_place(&mut self, value: &HirExpression, source: DefId) {
        if value.ty.is_some_and(|ty| self.types.is_explicit_value(ty)) {
            let mut error =
                SemanticError::structured(SemanticErrorKind::BoundedBufferCapture, value.span)
                    .with_arg("issue", "bounded_buffer_named_place");
            if let Some(name) = self.def_spelling(source) {
                error = error.with_arg("name", name);
            }
            self.errors.push(error);
        }
    }

    /// Apply acquisition semantics before recording ordinary storage aliases.
    /// Tensor views may only bind as immutable, nonexclusive views with known
    /// backing roots; aggregates containing views are refused as escapes.
    /// Borrowing locals supply a region key; ordinary reads and ownership
    /// acquisitions do not create a borrow just because they initialize a local.
    fn check_local_init(&mut self, local: &radix_hir::HirLocal, init: &HirExpression) {
        if local.ty.is_some_and(|ty| self.types.is_mut_view(ty))
            && let Some(param) = Self::root_def_id(init).and_then(|d| self.nonmut_tensor_origin(d))
        {
            self.nonmut_tensor_write_error(param, init.span);
        }
        if local.ty.is_some_and(|ty| self.types.is_mut_view(ty))
            && let Some(param) = Self::root_def_id(init).and_then(|d| self.nonmut_agg_origin(d))
        {
            self.nonmut_agg_write_error(param, init.span);
        }
        // Initializer arguments may write storage. Retaining the resulting
        // view's borrow before evaluating them would create a self-conflict.
        // Each possible backing root needs its own source/borrower entry.
        if self.stores_tensor_view(init) {
            if !self.is_tensor_view(init) {
                self.error(
                    SemanticErrorKind::ModeMismatch,
                    ISSUE_TENSOR_VIEW_ESCAPE,
                    init.span,
                );
                self.check_expr(init);
                return;
            }
            if local.mutable || local.ty.is_some_and(|ty| self.types.is_mut_or_own_view(ty)) {
                self.error(
                    SemanticErrorKind::ModeMismatch,
                    ISSUE_TENSOR_VIEW_ESCAPE,
                    init.span,
                );
                self.check_expr(init);
                return;
            }
            let roots = self.tensor_view_origins(init);
            if roots.is_empty() {
                self.error(
                    SemanticErrorKind::ModeMismatch,
                    ISSUE_TENSOR_VIEW_ESCAPE,
                    init.span,
                );
                self.check_expr(init);
                return;
            }
            self.tensor_view_roots.insert(local.def_id, roots.clone());
            self.check_expr(init);
            for root in roots {
                self.borrow_shared_with(root, Some(local.def_id), init.span);
            }
            return;
        }
        // Region-routed explicit-ref bind of a marked root: the
        // borrowing local's region releases the conflict at last
        // use instead of the old block-exit approximation.
        if let HirExpressionKind::Ref(kind, inner) = &init.kind
            && let Some(source) = Self::root_def_id(inner)
            && self.tracks_explicit_ref(source)
            && (self.mut_roots.contains(&source) || self.ref_roots.contains(&source))
        {
            self.check_projection_inputs(inner);
            match kind {
                radix_hir::HirRefKind::Shared => {
                    self.borrow_shared_with(source, Some(local.def_id), init.span);
                }
                radix_hir::HirRefKind::Mutable => {
                    self.borrow_mut_with(source, Some(local.def_id), init.span);
                }
            }
            return;
        }
        if local.ty.is_some_and(|ty| self.types.is_copy_view(ty)) {
            self.bind_copy_from(init);
        } else if local.ty.is_some_and(|ty| self.types.is_own_view(ty)) {
            self.bind_own_from(init);
        } else if local.ty.is_some_and(|ty| self.types.is_mut_view(ty)) {
            self.bind_mut_from(init, Some(local.def_id));
        } else if local.ty.is_some_and(|ty| self.types.is_ref_view(ty)) {
            self.bind_ref_from(init, Some(local.def_id));
        } else {
            self.check_expr(init);
        }
        self.note_de_alias(local.def_id, local.ty, init);
        self.note_bind_alias(local.def_id, local.ty, init, Rebind::Fresh);
        if !local.mutable {
            self.const_agg_aliases.insert(local.def_id);
        } else if let Some(roots) = self.bind_alias_roots.get(&local.def_id).cloned() {
            // A `varia` cell just bound from a parameter's plain place read
            // shares that parameter's state: WARN008 must not advise removing
            // a `mut` the bind needs (SEM065 would reject the bind after it).
            for (root, _) in roots {
                if let Some(usage) = self.param_usage.get_mut(&root) {
                    usage.facts.record(ParamUsageFacts::SHARED_INTO_VAR);
                }
            }
        }
    }

    /// Enter the access-aware visitor rather than bypassing its special cases
    /// with the generic HIR walker.
    fn check_expr(&mut self, expr: &HirExpression) {
        self.visit_expr(expr);
    }

    /// Recognize a function type directly or under one alias layer. `None`
    /// means no usable call signature here, not a diagnosed type error.
    fn callee_signature(types: &TypeTable, ty: TypeId) -> Option<&FuncSig> {
        match types.get(ty) {
            Type::Func(sig) => Some(sig),
            Type::Alias(_, resolved) => match types.get(*resolved) {
                Type::Func(sig) => Some(sig),
                _ => None,
            },
            _ => None,
        }
    }

    /// Prefer a typed callee's signature; only an untyped named path falls back
    /// to the declaration index. `Some([])` denotes a zero-parameter signature,
    /// while `None` makes the caller visit arguments without destination checks.
    fn call_params(&self, callee: &HirExpression) -> Option<Vec<ParamType>> {
        if let Some(ty) = callee.ty {
            return Self::callee_signature(self.types, ty).map(|sig| sig.params.clone());
        }
        match &callee.kind {
            HirExpressionKind::Path(def_id) => self.func_params.get(def_id).cloned(),
            // Imported namespace members are represented as `namespace.member` in HIR.
            // They have no local function declaration to index, and may have no
            // expression type, so recover the remapped contract from the resolver.
            HirExpressionKind::Field(namespace, member) => {
                self.namespace_function_params(namespace, *member)
            }
            _ => None,
        }
    }

    /// Apply a known callee's access contract, with the additional overlap rule
    /// for locally indexed kernels. Unknown callees still check argument reads
    /// and explicit `own` markers but supply no destination access facts.
    fn check_call_args(&mut self, callee: &HirExpression, args: &[HirCallArg]) {
        let Some(params) = self.call_params(callee) else {
            for arg in args {
                self.check_arg_expr(arg);
            }
            return;
        };
        if matches!(&callee.kind, HirExpressionKind::Path(def_id)
            if self.kernel_fns.contains(def_id))
        {
            self.check_kernel_argument_exclusivity(&params, args);
        }
        // Named function paths leave `callee.ty` unset. Their access-mode
        // borrows must end with the call rather than inheriting the legacy
        // typed-callee simulation's block lifetime; a later statement may use
        // the storage again. Ownership transfers still run below.
        self.check_args_against(&params, callee.ty.is_some(), args);
    }

    /// The parameters a user `MethodCall` is checked against: the receiver's
    /// class declares the method in this module, or the class arrived through
    /// an imported file interface. `None` means no matching receiver/parameter row.
    fn user_method_params(
        &self,
        receiver: &HirExpression,
        method: radix_lexer::Symbol,
    ) -> Option<Vec<ParamType>> {
        let class = self.receiver_class_def(receiver.ty?)?;
        if let Some(params) = self.method_params.get(&(class, method)) {
            return Some(params.clone());
        }
        self.imported_method_params.get(&(class, method)).cloned()
    }

    /// Resolve an imported namespace function's signature using the canonical
    /// resolver query also used by the call checker. Namespace calls lower to
    /// `MethodCall`, not `Call`, so they do not pass through `call_params`.
    fn namespace_function_params(
        &self,
        namespace: &HirExpression,
        member: radix_lexer::Symbol,
    ) -> Option<Vec<ParamType>> {
        let HirExpressionKind::Path(namespace_def) = &namespace.kind else {
            return None;
        };
        let namespace_name = self.resolver.get_symbol(*namespace_def)?.name;
        self.resolver
            .namespace_file_function_canonical(namespace_name, member)
            .map(|sig| sig.params.clone())
    }

    /// Definition a receiver type names for method lookup: the genus behind
    /// it, or the contract (`implendum`) when the receiver is contract-typed.
    ///
    /// `method_receiver_mutation::class_def` reports genera only, so an
    /// imported contract receiver (`Type::Interface`) would miss the
    /// contract's own parameter row seeded by `index_imported_methods`.
    fn receiver_class_def(&self, ty: TypeId) -> Option<DefId> {
        super::method_receiver_mutation::class_def(self.types, ty)
            .or_else(|| Self::contract_def(self.types, ty))
    }

    /// Contract definition behind a receiver type, peeling the same access
    /// markers, aliases, and generic applications `class_def` peels.
    fn contract_def(types: &TypeTable, ty: TypeId) -> Option<DefId> {
        match types.get(ty) {
            Type::Interface(def) => Some(*def),
            Type::Ref(_, inner) | Type::Alias(_, inner) => Self::contract_def(types, *inner),
            Type::Applied(base, _) => Self::contract_def(types, *base),
            _ => None,
        }
    }

    /// Check positional argument/parameter pairs, preserving borrows across
    /// arguments so simultaneous access can conflict. The loop zips available
    /// pairs: it neither matches argument names nor expands spreads, and excess
    /// arguments get no per-argument traversal here. Typechecking owns arity and
    /// argument admissibility; success here does not establish either.
    /// `rust_sim` selects the typed-callee legacy path only when the checker
    /// also has `rust_lifetime` enabled. Copy acquisition precedes own transfer;
    /// neither is treated as a retained argument borrow.
    fn check_args_against(&mut self, params: &[ParamType], rust_sim: bool, args: &[HirCallArg]) {
        self.check_tensor_view_arg_aliasing(args, params);
        let language_call_borrows = !(rust_sim && self.rust_lifetime);
        // Access-mode borrows must survive all arguments of this call, but not
        // the next statement. Only the legacy typed-callee path omits the call
        // scope and retains its argument borrows in the surrounding block.
        let call_scoped = !rust_sim;
        if language_call_borrows || call_scoped {
            self.push_scope();
        }

        for (index, (arg, param)) in args.iter().zip(params.iter()).enumerate() {
            if self.dest_is_mut(param) {
                self.check_mut_argument_writable(&arg.expr, index);
            }
            self.check_arg_use(arg, param);
            let dest_copy = self.types.is_copy_view(param.ty);
            let dest_own = self.types.is_own_view(param.ty);
            if self.arg_is_mut_view(&arg.expr) && dest_own {
                self.error(
                    SemanticErrorKind::ModeMismatch,
                    ISSUE_MUT_INTO_OWN,
                    arg.expr.span,
                );
            }
            if dest_copy {
                self.bind_copy_from(&arg.expr);
                continue;
            }
            if own_arg::is_own_marked(arg) {
                self.own_argument(arg);
                continue;
            }
            if dest_own && self.arg_is_exclusive(&arg.expr) {
                self.move_from_expr(&arg.expr);
                continue;
            }
            if language_call_borrows {
                if self.dest_is_mut(param) {
                    self.borrow_arg_storage(&arg.expr, BorrowKind::Mutable);
                } else if self.dest_is_ref(param) {
                    self.borrow_arg_storage(&arg.expr, BorrowKind::Shared);
                } else {
                    self.check_expr(&arg.expr);
                }
                continue;
            }
            match param.mode {
                SemanticParamMode::Ref => {
                    if self.rust_lifetime {
                        self.borrow_from_expr(&arg.expr, BorrowKind::Shared, None);
                    } else {
                        // Mode-only: treat as a read of the root value.
                        if let Some(def_id) = Self::root_def_id(&arg.expr) {
                            self.check_projection_inputs(&arg.expr);
                            self.read_use(def_id, arg.expr.span);
                        } else {
                            self.check_expr(&arg.expr);
                        }
                    }
                }
                SemanticParamMode::MutRef => {
                    if self.rust_lifetime {
                        self.borrow_from_expr(&arg.expr, BorrowKind::Mutable, None);
                    } else if let Some(def_id) = Self::root_def_id(&arg.expr) {
                        self.check_projection_inputs(&arg.expr);
                        // Mutate demand without registering a Rust borrow scope.
                        self.read_use(def_id, arg.expr.span);
                    } else {
                        self.check_expr(&arg.expr);
                    }
                }
                SemanticParamMode::Move => {
                    // Language: only exclusive values move. Rust lifetime still
                    // consumes every Move-mode argument (existing simulation).
                    if self.rust_lifetime || self.arg_is_exclusive(&arg.expr) {
                        self.move_from_expr(&arg.expr);
                    } else {
                        self.check_expr(&arg.expr);
                    }
                }
                SemanticParamMode::Owned if dest_own => {
                    if self.arg_is_exclusive(&arg.expr) {
                        self.move_from_expr(&arg.expr);
                    } else {
                        self.check_expr(&arg.expr);
                    }
                }
                SemanticParamMode::Owned => self.check_expr(&arg.expr),
            }
        }
        if language_call_borrows || call_scoped {
            self.pop_scope();
        }
    }

    /// Reject passing a stored view to mutable/owning access, or alongside a
    /// mutable/owning argument sharing its known backing storage. Compare all
    /// positions before acquiring argument borrows so argument order cannot
    /// hide a view overlap.
    fn check_tensor_view_arg_aliasing(&mut self, args: &[HirCallArg], params: &[ParamType]) {
        for (index, arg) in args.iter().enumerate() {
            if !self.stores_tensor_view(&arg.expr) {
                continue;
            }
            if params
                .get(index)
                .is_some_and(|param| self.dest_is_mut_or_own(param))
            {
                self.error(
                    SemanticErrorKind::ModeMismatch,
                    ISSUE_TENSOR_VIEW_READ_ONLY,
                    arg.expr.span,
                );
            }
            let roots = self.tensor_view_origins(&arg.expr);
            if roots.is_empty() {
                continue;
            }
            let view_storage = self.storage_of_roots(&roots);
            for (other_index, other) in args.iter().enumerate() {
                if other_index == index
                    || !params
                        .get(other_index)
                        .is_some_and(|param| self.dest_is_mut_or_own(param))
                {
                    continue;
                }
                let mut other_storage =
                    self.storage_of_roots(&self.tensor_view_origins(&other.expr));
                if let Some(other_root) = Self::root_def_id(&other.expr) {
                    other_storage.extend(self.storage_names(other_root));
                }
                if view_storage.is_disjoint(&other_storage) {
                    continue;
                }
                self.error(
                    SemanticErrorKind::ModeMismatch,
                    ISSUE_TENSOR_VIEW_READ_ONLY,
                    arg.expr.span,
                );
            }
        }
    }

    /// Compare launch-wide tensor and record storage at a known kernel or fragment call.
    ///
    /// Device-buffer arguments are live simultaneously for the launch, so a
    /// writable argument (`mut`, `own`) must not overlap another argument's
    /// tracked storage places. Root identities, field paths, recorded field
    /// storage, ordinary aliases, record arguments, and known view origins
    /// contribute to the comparison via `same_root_structurally_overlaps`: sibling
    /// fields of one record are disjoint unless backed by overlapping storage,
    /// while the same field, a prefix path, a whole record beside one of its
    /// fields, or a divergence through record-typed fields overlap. Read-only
    /// duplicates are allowed. This is not a runtime buffer-overlap test or a
    /// proof about unknown roots.
    ///
    /// Views are skipped in both directions because the earlier view-specific
    /// check owns their diagnostics. Values that are neither tensor/matrix nor
    /// record-typed and unrooted temporaries without known view origins
    /// contribute empty sets. Each writable position reports at most one
    /// overlap; a writable/writable pair is only eligible at its earlier
    /// position, so the scan need not enumerate every overlapping pair in a
    /// call.
    fn check_kernel_argument_exclusivity(&mut self, params: &[ParamType], args: &[HirCallArg]) {
        for arg in args {
            self.seed_place_root(&arg.expr);
        }
        let storages: Vec<FxHashSet<PlaceKey>> = args
            .iter()
            .map(|arg| self.kernel_arg_places(&arg.expr))
            .collect();
        for (index, arg) in args.iter().enumerate() {
            if !params
                .get(index)
                .is_some_and(|param| self.dest_is_mut_or_own(param))
                || self.stores_tensor_view(&arg.expr)
            {
                continue;
            }
            for other in 0..args.len() {
                if other == index || self.stores_tensor_view(&args[other].expr) {
                    continue;
                }
                if !self.place_sets_overlap(&storages[index], &storages[other]) {
                    continue;
                }
                if params
                    .get(other)
                    .is_some_and(|param| self.dest_is_mut_or_own(param))
                    && other < index
                {
                    continue;
                }
                self.kernel_argument_overlap_error(&arg.expr, index, other);
                break;
            }
        }
    }

    /// Storage places one typed tensor/matrix or record argument can name: its
    /// ordinary storage place aliases, recorded field storage provenance, and
    /// known tensor-view origins. Missing or other result types yield an empty
    /// set even if a root exists; empty is not proof that an arbitrary
    /// argument's runtime storage is independent.
    fn kernel_arg_places(&self, expr: &HirExpression) -> FxHashSet<PlaceKey> {
        let record = expr.ty.and_then(|ty| self.record_def_id(ty));
        if !self.has_tensor_value_type(expr) && record.is_none() {
            return FxHashSet::default();
        }
        let mut storage = FxHashSet::default();
        for root in self.tensor_view_origins(expr) {
            storage.extend(self.storage_places(&(root, Vec::new())));
        }
        if let Some(place) = Self::place_key(expr) {
            storage.extend(self.storage_places(&place));
        } else if let Some(root) = Self::root_def_id(expr) {
            storage.extend(self.storage_places(&(root, Vec::new())));
        }
        storage
    }

    /// Report one offending pair with one-based argument positions and an
    /// optional source binding name; internal indexes remain zero-based.
    fn kernel_argument_overlap_error(
        &mut self,
        arg: &HirExpression,
        position: usize,
        overlap: usize,
    ) {
        let mut error = SemanticError::structured(SemanticErrorKind::ModeMismatch, arg.span)
            .with_arg("issue", ISSUE_KERNEL_ARGUMENT_OVERLAP)
            .with_arg("position", (position + 1).to_string())
            .with_arg("overlap", (overlap + 1).to_string());
        if let Some(spelling) = Self::root_def_id(arg).and_then(|root| self.def_spelling(root)) {
            error = error.with_arg("binding", spelling);
        }
        self.errors.push(error);
    }

    /// Record an explicit call-site `mut` marker as a use of the argument
    /// parameter's mutability. A call whose callee contract is unavailable
    /// (a function value through `?` or `!`, an unresolved method, or a
    /// provider kernel) still states at the call site that it writes the
    /// argument, so WARN008 must not call that parameter's `mut` unused.
    fn note_mut_forwarding(&mut self, args: &[HirCallArg]) {
        for arg in args {
            if !matches!(arg.marker, Some(radix_hir::HirArgMarker::Mut)) {
                continue;
            }
            let Some(def_id) = Self::root_def_id(&arg.expr) else {
                continue;
            };
            if let Some(usage) = self.param_usage.get_mut(&def_id) {
                usage.facts.record(ParamUsageFacts::PASSED_IN_OR_EX);
            }
        }
    }

    /// Record parameter forwarding demand and reject read-only sources in
    /// incompatible destinations before acquisition or transfer is attempted.
    /// These checks use both legacy parameter modes and type access markers.
    fn check_arg_use(&mut self, arg: &HirCallArg, param: &ParamType) {
        if let Some(arg_def_id) = Self::root_def_id(&arg.expr)
            && let Some(arg_usage) = self.param_usage.get_mut(&arg_def_id)
        {
            if matches!(
                param.mode,
                SemanticParamMode::MutRef | SemanticParamMode::Move
            ) {
                arg_usage.facts.record(ParamUsageFacts::PASSED_IN_OR_EX);
            }
            if matches!(param.mode, SemanticParamMode::Move) {
                arg_usage.facts.record(ParamUsageFacts::PASSED_EX);
            }
            if matches!(arg_usage.mode, HirParamMode::De)
                && matches!(
                    param.mode,
                    SemanticParamMode::MutRef | SemanticParamMode::Move
                )
            {
                self.error(
                    SemanticErrorKind::ModeMismatch,
                    ISSUE_DE_TO_IN_OR_EX_POSITION,
                    arg.expr.span,
                );
            }
        }
        if let Some(arg_def_id) = Self::root_def_id(&arg.expr)
            && self.de_aliases.contains(&arg_def_id)
            && matches!(
                param.mode,
                SemanticParamMode::MutRef | SemanticParamMode::Move
            )
        {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_DE_TO_IN_OR_EX_POSITION,
                arg.expr.span,
            );
        }
        if let Some(origin) = Self::root_def_id(&arg.expr)
            .and_then(|arg_def_id| self.nonmut_tensor_origin(arg_def_id))
            && self.dest_is_mut(param)
        {
            self.nonmut_tensor_write_error(origin, arg.expr.span);
        }
        if let Some(origin) = Self::root_def_id(&arg.expr).and_then(|d| self.nonmut_agg_origin(d))
            && self.dest_is_mut(param)
        {
            self.nonmut_agg_write_error(origin, arg.expr.span);
        }
        if self.arg_is_ref_view(&arg.expr) && self.dest_is_mut_or_own(param) {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_REF_TO_MUT_OR_OWN_POSITION,
                arg.expr.span,
            );
        }
    }

    /// Refuse writes through tensor-view origins, then check ordinary access
    /// demands. Plain rebinding and writes through projections are distinct.
    fn check_lvalue(&mut self, target: &HirExpression) {
        if !self.tensor_view_origins(target).is_empty() {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_TENSOR_VIEW_READ_ONLY,
                target.span,
            );
        }
        self.check_lvalue_access(target);
    }

    /// Access rules for writing `target`, shared by assignment and `⇇`.
    fn check_lvalue_access(&mut self, target: &HirExpression) {
        // One fault, one diagnostic: a write through an explicit `ref` view (a
        // `ref` binding or `ref` parameter) is `assign_through_ref`; a write
        // through a bare parameter or an alias of a `ref`/bare parameter is
        // `assign_to_de_parameter`. Re-pointing the name itself is legal. A
        // name that already took one of these read-only-through diagnostics
        // does not also take the non-`mut` alias row — the alias error is for
        // names whose own cell is writable (`mut alias of a bare parameter`),
        // not for a `ref` cursor that is read-only through on its own account.
        let mut refused_through_ref = false;
        if Self::is_projection(target)
            && let Some(def_id) = Self::root_def_id(target)
        {
            if self.ref_roots.contains(&def_id) {
                self.error(
                    SemanticErrorKind::AssignToImmutableBorrow,
                    ISSUE_ASSIGN_THROUGH_REF,
                    target.span,
                );
                refused_through_ref = true;
            } else if self.is_de_param(def_id) || self.de_aliases.contains(&def_id) {
                self.error(
                    SemanticErrorKind::AssignToImmutableBorrow,
                    ISSUE_ASSIGN_TO_DE_PARAMETER,
                    target.span,
                );
                refused_through_ref = true;
            }
        }
        if let Some(def_id) = Self::root_def_id(target) {
            if Self::is_projection(target)
                && let Some(origin) = self.nonmut_tensor_origin(def_id)
            {
                self.nonmut_tensor_write_error(origin, target.span);
            }
            if !refused_through_ref
                && Self::is_projection(target)
                && let Some(origin) = self.nonmut_agg_alias_origin(def_id)
            {
                self.nonmut_agg_write_error(origin, target.span);
            }
            self.check_projection_inputs(target);
            self.write_use(def_id, target.span);
        } else {
            self.check_expr(target);
        }
    }

    /// Track parameter access for statement-form `fill` (result dropped).
    /// The registry row is `TensorFill`, whose bound form returns a fresh tensor
    /// and is not marked receiver-mutating. This statement-only hook rejects
    /// read-only tensor origins and records parameter mutation for mode lints;
    /// it does not call `write_use` or acquire a borrow. Ordinary method
    /// traversal still runs afterwards.
    fn check_statement_fill(&mut self, expr: &HirExpression) {
        let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind else {
            return;
        };
        let is_fill = receiver
            .ty
            .zip(self.interner.strings().get(method.0 as usize))
            .and_then(|(ty, name)| lookup_method_for_type_id(ty, self.types, name, args.len()))
            .is_some_and(|entry| {
                matches!(
                    entry.mir_kind,
                    radix_intrinsics::IntrinsicMirKind::Collection(
                        radix_types::MirCollectionOp::TensorFill
                    )
                )
            });
        if !is_fill {
            return;
        }
        let Some(root) = Self::root_def_id(receiver) else {
            return;
        };
        if let Some(origin) = self.nonmut_tensor_origin(root) {
            self.nonmut_tensor_write_error(origin, expr.span);
            return;
        }
        if let Some(usage) = self.param_usage.get_mut(&root) {
            usage.facts.record(ParamUsageFacts::MUTATED);
        }
    }

    /// Classify known non-writable arguments to a `mut` parameter.
    ///
    /// Reject `const` locals, unmarked parameters, and recognized temporary
    /// literal/construction/operator/call shapes. Rooted bindings outside those
    /// sets and other non-rooted shapes receive no writability judgment here;
    /// this is not a positive proof that every accepted shape is writable.
    /// Read-only tensor or aggregate origins keep the alias rules' diagnostics
    /// rather than receiving this second diagnostic. `position` is zero-based
    /// internally and rendered one-based in the finding.
    fn check_mut_argument_writable(&mut self, arg: &HirExpression, position: usize) {
        let origin = if let Some(root) = Self::root_def_id(arg) {
            let covered =
                self.nonmut_tensor_origin(root).is_some() || self.nonmut_agg_origin(root).is_some();
            if covered
                || !(self.immutable_locals.contains(&root) || self.unmarked_params.contains(&root))
            {
                return;
            }
            Some(root)
        } else if !matches!(
            arg.kind,
            HirExpressionKind::Literal(_)
                | HirExpressionKind::Array(_)
                | HirExpressionKind::Struct(..)
                | HirExpressionKind::Verte { .. }
                | HirExpressionKind::Tuple(..)
                | HirExpressionKind::Binary(..)
                | HirExpressionKind::Unary(..)
                | HirExpressionKind::Call(..)
                | HirExpressionKind::MethodCall(..)
        ) {
            return;
        } else {
            None
        };
        let mut error = SemanticError::structured(SemanticErrorKind::ImmutableAssignment, arg.span)
            .with_arg("issue", ISSUE_MUT_ARGUMENT_NOT_WRITABLE)
            .with_arg("position", (position + 1).to_string());
        if let Some(spelling) = origin.and_then(|root| self.def_spelling(root)) {
            error = error.with_arg("binding", spelling);
        }
        self.errors.push(error);
    }

    /// The non-`mut` tensor parameter a binding is or aliases, if any.
    fn nonmut_tensor_origin(&self, def_id: DefId) -> Option<DefId> {
        if self.nonmut_tensor_params.contains(&def_id) {
            return Some(def_id);
        }
        self.nonmut_tensor_aliases.get(&def_id).copied()
    }

    /// The non-`mut` aggregate parameter a binding is or aliases, if any.
    fn nonmut_agg_origin(&self, def_id: DefId) -> Option<DefId> {
        if self.nonmut_agg_params.contains(&def_id) {
            return Some(def_id);
        }
        self.nonmut_agg_aliases.get(&def_id).copied()
    }

    /// Like `nonmut_agg_origin`, but only for aliases: a direct write through
    /// the parameter itself is already rejected by typecheck.
    fn nonmut_agg_alias_origin(&self, def_id: DefId) -> Option<DefId> {
        if self.const_agg_aliases.contains(&def_id) {
            return None;
        }
        self.nonmut_agg_aliases.get(&def_id).copied()
    }

    /// Source spelling of a recorded local or parameter. `None` means the
    /// definition was not named here or its symbol is absent from the interner;
    /// callers omit the name argument or supply their own empty sentinel.
    fn def_spelling(&self, def_id: DefId) -> Option<String> {
        self.names
            .get(&def_id)
            .and_then(|name| self.interner.strings().get(name.0 as usize))
            .map(ToString::to_string)
    }

    /// A write through an aggregate alias, using the immutable-write issue.
    /// The origin is intentionally not included in this diagnostic's arguments;
    /// the caller supplies the offending write's span, not the parameter span.
    fn nonmut_agg_write_error(&mut self, _origin: DefId, span: radix_lexer::Span) {
        self.error(
            SemanticErrorKind::ImmutableAssignment,
            ISSUE_IMMUTABLE_SECOND_ASSIGNMENT,
            span,
        );
    }

    /// An in-place method call through a non-`mut` aggregate alias. `binding`
    /// names its origin, or is empty when no spelling is available; `method`
    /// is omitted if its symbol cannot be resolved.
    fn nonmut_agg_method_error(
        &mut self,
        origin: DefId,
        method: radix_lexer::Symbol,
        span: radix_lexer::Span,
    ) {
        let mut error = SemanticError::structured(SemanticErrorKind::ImmutableAssignment, span)
            .with_arg("issue", ISSUE_MUTATING_METHOD_ON_IMMUTABLE)
            .with_arg("binding", self.def_spelling(origin).unwrap_or_default());
        if let Some(name) = self.interner.strings().get(method.0 as usize) {
            error = error.with_arg("method", name.clone());
        }
        self.errors.push(error);
    }

    /// A write through a tensor parameter that is not marked `mut`: the
    /// diagnostic names the parameter.
    fn nonmut_tensor_write_error(&mut self, def_id: DefId, span: radix_lexer::Span) {
        let mut error = SemanticError::structured(SemanticErrorKind::AssignToImmutableBorrow, span)
            .with_arg("issue", ISSUE_ASSIGN_TO_NONMUT_TENSOR_PARAM);
        if let Some(spelling) = self.def_spelling(def_id) {
            error = error.with_arg("name", spelling);
        }
        self.errors.push(error);
    }

    /// The binding and field path of a named storage place (`out`, `self.buf`).
    /// `None` excludes indexes, dereferences, optional chains, and temporaries;
    /// this is intentionally narrower than the roots used for borrow state.
    fn place_key(expr: &HirExpression) -> Option<PlaceKey> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => Some((*def_id, Vec::new())),
            HirExpressionKind::Field(object, name) => {
                let (root, mut path) = Self::place_key(object)?;
                path.push(*name);
                Some((root, path))
            }
            _ => None,
        }
    }

    /// Recognize a tensor after peeling access/alias wrappers; absent type
    /// information is not sufficient to apply tensor-only restrictions.
    fn is_tensor_typed(&self, expr: &HirExpression) -> bool {
        expr.ty.is_some_and(|ty| {
            let (_, inner) = self.types.peel_access_marker(ty);
            matches!(self.types.get(inner), Type::Tensor(_, _))
        })
    }

    // Storage provenance is separate from availability: alias edges connect
    // possible shared objects, while move/borrow state remains on named roots.

    /// Record that a binding initialized from a place of an aliasing type
    /// shares that place's storage. `c ← a` makes `c` another name for `a`'s
    /// value, so `c` and `a` overlap for the call-site borrow rule and the
    /// `⇇` alias rule. Exclusive (`own`/`copy`) bindings use their acquisition
    /// rules instead of entering this table, and value types copy.
    ///
    /// The table is flow-aware in two steps. A must-rebind (`Rebind::Must`)
    /// replaces `local`'s entry and detaches `local` from every entry that
    /// named it, since those entries keep the storage `local` used to name.
    /// A may-rebind (`Rebind::May`, selected by the traversal's nesting depth,
    /// or a must-rebind of a `mut` parameter) keeps the old entry and adds the
    /// new roots, so both possible storages stay overlapping names. This depth
    /// heuristic does not perform a CFG join; block tails inherit their depth.
    ///
    /// Prefer the declared destination type, falling back to the initializer's.
    /// If both are absent, discovery stops without a missing-type diagnostic.
    /// The read-only-origin maps are cleared even for may-rebinds; only the
    /// ordinary storage and element maps retain earlier possibilities.
    fn note_bind_alias(
        &mut self,
        local: DefId,
        ty: Option<TypeId>,
        init: &HirExpression,
        rebind: Rebind,
    ) {
        let must = match rebind {
            Rebind::Fresh => true,
            Rebind::Must => !self.mut_params.contains(&local),
            Rebind::May => false,
        };
        if must {
            self.bind_alias_roots.remove(&local);
            self.element_alias_roots.remove(&local);
            self.field_storage.remove(&local);
            self.unknown_field_provenance.remove(&local);
            if rebind == Rebind::Must {
                self.detach_storage_name(local);
            }
        }
        if let Some((record, _)) = self.record_literal(init) {
            if must {
                self.record_root_types.insert(local, record);
            } else {
                self.record_root_types.entry(local).or_insert(record);
            }
            let mut prefix = Vec::new();
            let mut rows = Vec::new();
            self.collect_record_literal_rows(&mut prefix, init, &mut rows);
            let entry = self.field_storage.entry(local).or_default();
            for (path, prov) in rows {
                Self::merge_field_row(entry, path, prov);
            }
        } else if ty
            .or(init.ty)
            .is_some_and(|bound_ty| self.record_def_id(bound_ty).is_some())
        {
            self.unknown_field_provenance.insert(local);
        }
        let elements = self.element_sources(init);
        if !elements.is_empty() {
            self.element_alias_roots
                .entry(local)
                .or_default()
                .extend(elements);
        }
        self.nonmut_tensor_aliases.remove(&local);
        self.nonmut_agg_aliases.remove(&local);
        self.const_agg_aliases.remove(&local);
        let Some(ty) = ty.or(init.ty) else { return };
        if self.types.is_exclusive_value(ty) || !self.is_aliasing_type(ty) {
            return;
        }
        let element_storage = self
            .element_read_root_def_id(init)
            .map(|root| self.element_storage_names(root))
            .unwrap_or_default();
        let place = if element_storage.is_empty() {
            Self::place_key(init)
        } else {
            None
        };
        if place.is_some() {
            self.seed_place_root(init);
        }
        let sources: Vec<PlaceKey> = if let Some(source) = place.clone() {
            vec![source]
        } else {
            let mut sources = self.call_result_sources(init);
            sources.extend(element_storage);
            sources.into_iter().map(|id| (id, Vec::new())).collect()
        };
        if sources.is_empty() {
            return;
        }
        let mut roots = FxHashSet::default();
        for (source, path) in sources {
            if let Some(named) = self.bind_alias_roots.get(&source) {
                for (base_root, base_path) in named {
                    let mut combined = base_path.clone();
                    combined.extend(path.iter().copied());
                    roots.insert((*base_root, combined));
                }
            }
            roots.insert((source, path));
        }
        if let Some(prior) = self.bind_alias_roots.get(&local) {
            roots.extend(prior.iter().cloned());
        }
        self.bind_alias_roots.insert(local, roots);
        let Some((source, _)) = place else {
            return;
        };
        if self.is_tensor_typed(init)
            && let Some(origin) = self.nonmut_tensor_origin(source)
            && origin != local
        {
            self.nonmut_tensor_aliases.insert(local, origin);
        } else if !self.is_tensor_typed(init)
            && let Some(origin) = self.nonmut_agg_origin(source)
            && origin != local
        {
            self.nonmut_agg_aliases.insert(local, origin);
        }
    }

    /// An element binder of `for from xs` names an element of `xs`, so a
    /// read-only collection (a `const` local, a non-`mut` aggregate parameter,
    /// or an alias of one) makes the binder a read-only alias of that origin:
    /// const protects all the way down. A bare rebind of the binder is not a
    /// projection and stays legal.
    fn note_itera_binder_alias(
        &mut self,
        binding: DefId,
        mode: HirIteraMode,
        iter: &HirExpression,
        mutable: bool,
    ) {
        if !self.itera_element_can_alias(mode, iter) {
            return;
        }
        let Some(root) = Self::root_def_id(iter) else {
            return;
        };
        // A mutable element binder does not inherit this read-only alias
        // classification unless the collection is itself a const local.
        // That exception preserves deep const protection through iteration.
        if mutable && !self.immutable_locals.contains(&root) {
            return;
        }
        let origin = match self.nonmut_agg_origin(root) {
            Some(origin) => origin,
            None if self.immutable_locals.contains(&root) => root,
            None => return,
        };
        if origin != binding {
            self.nonmut_agg_aliases.insert(binding, origin);
        }
    }

    /// Whether the binder of an `itera` over `iter` can hold shared storage.
    /// `de` binds an index or key. `ex` over a list, set or map binds an
    /// element or value, which must itself alias; any other iterable keeps the
    /// alias, since a scalar binder has no projection to write through.
    fn itera_element_can_alias(&self, mode: HirIteraMode, iter: &HirExpression) -> bool {
        if !matches!(mode, HirIteraMode::Ex) {
            return false;
        }
        let Some(ty) = iter.ty else { return true };
        let (_, inner) = self.types.peel_access_marker(ty);
        match self.types.get(inner) {
            Type::Array(element) | Type::Set(element) | Type::Map(_, element) => {
                self.is_aliasing_type(*element)
            }
            _ => true,
        }
    }

    /// Whether a value of type `ty` shares storage when it is bound or listed
    /// (reference model); exclusive values and scalars copy.
    fn shares_storage(&self, ty: TypeId) -> bool {
        !self.types.is_exclusive_value(ty) && self.is_aliasing_type(ty)
    }

    /// The bindings whose storage the elements of a list or tuple literal
    /// share: each listed place of an aliasing type (with the bindings it
    /// already aliases), each listed call result's sources, and the elements
    /// of nested literals and spread places. Anything else is empty.
    fn element_sources(&self, init: &HirExpression) -> Vec<DefId> {
        let mut out = Vec::new();
        match &init.kind {
            HirExpressionKind::Array(elements) => {
                for element in elements {
                    match element {
                        radix_hir::HirArrayElement::Expr(expr) => {
                            self.collect_element_sources(expr, &mut out);
                        }
                        radix_hir::HirArrayElement::Spread(expr) => {
                            if let Some((root, _)) = Self::place_key(expr) {
                                for name in self.storage_names(root) {
                                    if let Some(roots) = self.element_alias_roots.get(&name) {
                                        out.extend(roots.iter().copied());
                                    }
                                }
                            }
                        }
                        radix_hir::HirArrayElement::Infer(_) => {}
                    }
                }
            }
            HirExpressionKind::Tuple(elements, _) => {
                for expr in elements {
                    self.collect_element_sources(expr, &mut out);
                }
            }
            _ => {}
        }
        out
    }

    /// Flatten nested literals, but retain only typed storage-sharing elements.
    /// A plain place contributes all aliases; a call contributes possible
    /// result sources. Repetitions are harmless because consumers build sets.
    fn collect_element_sources(&self, expr: &HirExpression, out: &mut Vec<DefId>) {
        if matches!(
            expr.kind,
            HirExpressionKind::Array(_) | HirExpressionKind::Tuple(..)
        ) {
            out.extend(self.element_sources(expr));
            return;
        }
        if !expr.ty.is_some_and(|ty| self.shares_storage(ty)) {
            return;
        }
        match Self::place_key(expr) {
            Some((root, _)) => out.extend(self.storage_names(root)),
            None => out.extend(self.call_result_sources(expr)),
        }
    }

    /// The bindings an element read `xs[i]` (or a tuple position) can share
    /// storage with: the element aliases recorded for any name of the
    /// container's storage.
    fn element_storage_names(&self, root: DefId) -> FxHashSet<DefId> {
        let mut names = FxHashSet::default();
        for holder in self.storage_names(root) {
            if let Some(roots) = self.element_alias_roots.get(&holder) {
                for element in roots {
                    names.extend(self.storage_names(*element));
                }
            }
        }
        names
    }

    /// Reject an element read whose recorded element storage has a flagged
    /// mutable borrow, like reading that storage directly. This helper does not
    /// query region entries; the normal expression walk still checks the base.
    fn read_element_storage(&mut self, expr: &HirExpression) {
        let Some(root) = self.element_read_root_def_id(expr) else {
            return;
        };
        let borrowed = self
            .element_storage_names(root)
            .into_iter()
            .find(|name| self.states.get(name).is_some_and(BorrowState::any_mutable));
        if let Some(name) = borrowed {
            self.conflict(ISSUE_USE_WHILE_MUTABLY_BORROWED, name, expr.span);
        }
    }

    /// Whether `expr` reads an element (index, tuple projection, or a
    /// container's `apud` method) rather than naming a binding itself.
    fn element_read_root_def_id(&self, expr: &HirExpression) -> Option<DefId> {
        match &expr.kind {
            HirExpressionKind::Field(..) | HirExpressionKind::Index(..) => Self::root_def_id(expr),
            HirExpressionKind::MethodCall(receiver, method, _, args, _)
                if self.is_container_element_read_method(receiver, *method, args.len()) =>
            {
                Self::root_def_id(receiver)
            }
            HirExpressionKind::Deref(inner) | HirExpressionKind::NonNull(inner, _) => {
                self.element_read_root_def_id(inner)
            }
            _ => None,
        }
    }

    /// Identify a registered container element read by its canonical intrinsic
    /// row, not by a localized spelling or a method name alone.
    fn is_container_element_read_method(
        &self,
        receiver: &HirExpression,
        method: radix_lexer::Symbol,
        arity: usize,
    ) -> bool {
        receiver
            .ty
            .zip(self.interner.strings().get(method.0 as usize))
            .and_then(|(ty, name)| lookup_method_for_type_id(ty, self.types, name, arity))
            .is_some_and(|entry| entry.faber_name == "apud")
    }

    /// Conservative call-result aliases inferred from parameter/result types.
    ///
    /// A paired argument can supply the result when its nonexclusive parameter
    /// has the same carrier type, ignoring access, aliases, and option wrappers.
    /// For local functions and methods with a complete return-source summary,
    /// only returned parameter positions are candidates; fresh collection
    /// literals contribute no source. Other bodies retain this type-based
    /// fallback. Move-mode and `copy`/`own` parameters are excluded. Nested
    /// argument calls contribute their sources recursively.
    ///
    /// Missing signatures/types and non-call shapes return no sources. A spread
    /// ends the paired scan, leaving earlier sources intact; method receivers
    /// are not treated as result sources. An absent summary falls back to the
    /// type heuristic; an empty summary proves no tracked parameter supplies the
    /// returned value.
    fn call_result_sources(&self, call: &HirExpression) -> Vec<DefId> {
        let Some(result) = call.ty else {
            return Vec::new();
        };
        if self.types.is_exclusive_value(result) || !self.is_aliasing_type(result) {
            return Vec::new();
        }
        let (params, args, returned_params) = match &call.kind {
            HirExpressionKind::Call(callee, _, args, _) => (
                self.call_params(callee),
                args,
                match &callee.kind {
                    HirExpressionKind::Path(def_id) => self.function_return_params.get(def_id),
                    _ => None,
                },
            ),
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                let class = receiver.ty.and_then(|ty| self.receiver_class_def(ty));
                (
                    self.user_method_params(receiver, *method),
                    args,
                    class.and_then(|class| self.method_return_params.get(&(class, *method))),
                )
            }
            _ => return Vec::new(),
        };
        let Some(params) = params else {
            return Vec::new();
        };
        let carrier = self.alias_carrier(result);
        let mut sources = Vec::new();
        for (index, (arg, param)) in args.iter().zip(&params).enumerate() {
            if arg.spread {
                break;
            }
            if returned_params.is_some_and(|sources| !sources.contains(&index))
                || matches!(param.mode, SemanticParamMode::Move)
                || self.types.is_exclusive_value(param.ty)
                || !self.types.equals(self.alias_carrier(param.ty), carrier)
            {
                continue;
            }
            match Self::place_key(&arg.expr) {
                Some((root, _)) => sources.push(root),
                None => sources.extend(self.call_result_sources(&arg.expr)),
            }
        }
        sources
    }

    /// The storage-carrying type under access markers, aliases and `∪ nihil`.
    fn alias_carrier(&self, ty: TypeId) -> TypeId {
        let (_, mut inner) = self.types.peel_access_marker(ty);
        while let Type::Option(next) = self.types.get(inner) {
            inner = self.types.peel_access_marker(*next).1;
        }
        inner
    }

    /// `name` was rebound to a new place: the entries that named `name` keep
    /// naming its old storage, so one of them takes `name`'s place in the
    /// others and `name` leaves every entry.
    ///
    /// The lowest remaining holder ID supplies a deterministic representative.
    /// Without a holder, element rows simply forget `name`: there is no separate
    /// storage identity to preserve after its last binding name is detached.
    fn detach_storage_name(&mut self, name: DefId) {
        let mut holders: Vec<DefId> = self
            .bind_alias_roots
            .iter()
            .filter(|(holder, roots)| {
                **holder != name && roots.iter().any(|(root, _)| *root == name)
            })
            .map(|(holder, _)| *holder)
            .collect();
        let rep = holders.iter().min_by_key(|holder| holder.0).copied();
        for roots in self.element_alias_roots.values_mut() {
            if roots.remove(&name)
                && let Some(rep) = rep
            {
                roots.insert(rep);
            }
        }
        let field_rep: Option<PlaceKey> = if rep.is_some() {
            None
        } else {
            self.field_storage
                .iter()
                .flat_map(|(holder, rows)| {
                    rows.iter().filter_map(move |(row_path, prov)| match prov {
                        FieldProvenance::Known(places)
                            if places.iter().any(|(root, _)| *root == name) =>
                        {
                            Some((*holder, row_path.clone()))
                        }
                        _ => None,
                    })
                })
                .min_by(|(h1, p1), (h2, p2)| {
                    (h1.0, p1.iter().map(|s| s.0).collect::<Vec<_>>())
                        .cmp(&(h2.0, p2.iter().map(|s| s.0).collect::<Vec<_>>()))
                })
        };
        for (holder, rows) in &mut self.field_storage {
            for (row_path, prov) in rows.iter_mut() {
                let FieldProvenance::Known(places) = prov else {
                    continue;
                };
                if let Some(rep) = rep {
                    for place in places.iter_mut() {
                        if place.0 == name {
                            place.0 = rep;
                        }
                    }
                } else if let Some((rep_root, rep_path)) = &field_rep {
                    if *holder == *rep_root && row_path == rep_path {
                        places.retain(|place| place.0 != name);
                    } else {
                        for place in places.iter_mut() {
                            if place.0 == name {
                                let mut combined = rep_path.clone();
                                combined.extend(place.1.iter().copied());
                                *place = (*rep_root, combined);
                            }
                        }
                    }
                } else {
                    places.retain(|place| place.0 != name);
                }
            }
        }
        let Some(rep) = rep else {
            return;
        };
        holders.retain(|holder| *holder != rep);
        for holder in holders {
            if let Some(roots) = self.bind_alias_roots.get_mut(&holder) {
                let updated: FxHashSet<PlaceKey> = roots
                    .iter()
                    .map(|(root, path)| {
                        if *root == name {
                            (rep, path.clone())
                        } else {
                            (*root, path.clone())
                        }
                    })
                    .collect();
                *roots = updated;
            }
        }
        if let Some(roots) = self.bind_alias_roots.get_mut(&rep) {
            roots.retain(|(root, _)| *root != name);
        }
    }

    /// The bindings whose storage a binding names: itself plus every binding
    /// that names the same storage. `bind_alias_roots` rows point from a
    /// binding to the places it was bound from, so the reverse edges are
    /// walked too: `x ← b` and `b ← a` put `x`, `b` and `a` in one set no
    /// matter which of them a conflict check starts from. The result always
    /// contains `def_id`, including for an unknown definition. The visited set
    /// both deduplicates the worklist and terminates cycles created by rebinding.
    fn storage_names(&self, def_id: DefId) -> FxHashSet<DefId> {
        let mut names = FxHashSet::default();
        let mut pending = vec![def_id];
        names.insert(def_id);
        while let Some(name) = pending.pop() {
            if let Some(roots) = self.bind_alias_roots.get(&name) {
                for (root, _) in roots {
                    if names.insert(*root) {
                        pending.push(*root);
                    }
                }
            }
            for (holder, roots) in &self.bind_alias_roots {
                if roots.iter().any(|(root, _)| *root == name) && names.insert(*holder) {
                    pending.push(*holder);
                }
            }
        }
        names
    }

    /// Maximum field-path depth expanded while walking alias and provenance
    /// edges in [`Self::storage_places`], preventing unbounded path growth on
    /// cyclic alias graphs.
    const MAX_STORAGE_PLACE_PATH_LEN: usize = 32;

    /// Record a candidate storage place if its field path stays within the
    /// expansion cap and it has not been visited yet.
    fn enqueue_storage_place(
        places: &mut FxHashSet<PlaceKey>,
        pending: &mut Vec<PlaceKey>,
        place: PlaceKey,
    ) {
        if place.1.len() <= Self::MAX_STORAGE_PLACE_PATH_LEN && places.insert(place.clone()) {
            pending.push(place);
        }
    }

    /// Walk outgoing `bind_alias_roots` edges from `(cur_root, cur_path)`,
    /// prepending each alias base path ahead of `cur_path`.
    fn expand_forward_alias_places(
        &self,
        cur_root: DefId,
        cur_path: &[radix_lexer::Symbol],
        places: &mut FxHashSet<PlaceKey>,
        pending: &mut Vec<PlaceKey>,
    ) {
        let Some(roots) = self.bind_alias_roots.get(&cur_root) else {
            return;
        };
        for (base_root, base_path) in roots {
            let mut next_path = base_path.clone();
            next_path.extend(cur_path.iter().copied());
            Self::enqueue_storage_place(places, pending, (*base_root, next_path));
        }
    }

    /// Walk incoming `bind_alias_roots` edges targeting `cur_root`, translating
    /// any structurally overlapping path onto each aliasing holder.
    fn expand_reverse_alias_places(
        &self,
        cur_root: DefId,
        cur_path: &[radix_lexer::Symbol],
        places: &mut FxHashSet<PlaceKey>,
        pending: &mut Vec<PlaceKey>,
    ) {
        for (holder, roots) in &self.bind_alias_roots {
            for (base_root, base_path) in roots {
                if *base_root != cur_root
                    || !self.same_root_structurally_overlaps(cur_root, cur_path, base_path)
                {
                    continue;
                }
                let holder_path = cur_path
                    .strip_prefix(base_path.as_slice())
                    .map_or_else(Vec::new, <[radix_lexer::Symbol]>::to_vec);
                Self::enqueue_storage_place(places, pending, (*holder, holder_path));
            }
        }
    }

    /// Append `suffix` onto every known provenance target and enqueue each
    /// resulting place within the path-length cap.
    fn expand_known_field_targets(
        targets: &[PlaceKey],
        suffix: &[radix_lexer::Symbol],
        places: &mut FxHashSet<PlaceKey>,
        pending: &mut Vec<PlaceKey>,
    ) {
        for (target_root, target_path) in targets {
            let mut next_path = target_path.clone();
            next_path.extend(suffix.iter().copied());
            Self::enqueue_storage_place(places, pending, (*target_root, next_path));
        }
    }

    /// Walk recorded `field_storage` provenance rows for `cur_root`, expanding
    /// both deeper projections under a recorded field and enclosing record
    /// places whose fields point to known storage targets.
    fn expand_field_storage_places(
        &self,
        cur_root: DefId,
        cur_path: &[radix_lexer::Symbol],
        places: &mut FxHashSet<PlaceKey>,
        pending: &mut Vec<PlaceKey>,
    ) {
        let Some(rows) = self.field_storage.get(&cur_root) else {
            return;
        };
        for (row_path, prov) in rows {
            if let Some(suffix) = cur_path.strip_prefix(row_path.as_slice()) {
                match prov {
                    FieldProvenance::Known(targets) => {
                        Self::expand_known_field_targets(targets, suffix, places, pending);
                    }
                    FieldProvenance::Unknown => {
                        Self::enqueue_storage_place(places, pending, (cur_root, Vec::new()));
                    }
                }
            } else if row_path.starts_with(cur_path)
                && let FieldProvenance::Known(targets) = prov
            {
                Self::expand_known_field_targets(targets, &[], places, pending);
            }
        }
    }

    /// The storage places that overlap `place`, walking `bind_alias_roots`
    /// forward and backward (preserving field paths) and `field_storage`
    /// forward (so record fields and local bindings of record fields resolve to
    /// the storage they hold, and whole records include their fields' storage).
    fn storage_places(&self, place: &PlaceKey) -> FxHashSet<PlaceKey> {
        let mut places = FxHashSet::default();
        let mut pending = vec![place.clone()];
        places.insert(place.clone());
        while let Some((cur_root, cur_path)) = pending.pop() {
            self.expand_forward_alias_places(cur_root, &cur_path, &mut places, &mut pending);
            self.expand_reverse_alias_places(cur_root, &cur_path, &mut places, &mut pending);
            self.expand_field_storage_places(cur_root, &cur_path, &mut places, &mut pending);
        }
        places
    }

    /// The place whose live borrow conflicts with a use, write or new borrow
    /// of `def_id` by `acting`: another name of the same storage that is
    /// flagged borrowed or carries a live region borrow. `mutable_only`
    /// selects the read rule: ignore flagged shared borrows. This alias helper
    /// considers only mutable region borrows in either mode; direct-root
    /// checks separately consider shared regions for writes/new mutable borrows.
    /// A region borrow held by `acting` itself is that binding's own access
    /// and is skipped here. `None` means no conflict in these tracked facts,
    /// not a general proof of memory independence.
    fn conflicting_borrow_on_storage(
        &self,
        def_id: DefId,
        acting: DefId,
        mutable_only: bool,
    ) -> Option<DefId> {
        self.conflicting_borrow_on_place(&(def_id, Vec::new()), acting, mutable_only)
    }

    /// Field-path-aware variant of [`Self::conflicting_borrow_on_storage`].
    fn conflicting_borrow_on_place(
        &self,
        place: &PlaceKey,
        acting: DefId,
        mutable_only: bool,
    ) -> Option<DefId> {
        let target_places = self.storage_places(place);
        for (name, _) in &target_places {
            let Some(state) = self.states.get(name) else {
                continue;
            };
            if state.mutable {
                return Some(*name);
            }
            if !mutable_only && state.shared > 0 {
                return Some(*name);
            }
            for (fb_path, fb_kind) in &state.field_borrows {
                if (!mutable_only || matches!(fb_kind, BorrowKind::Mutable))
                    && self.place_sets_overlap(
                        &target_places,
                        &self.storage_places(&(*name, fb_path.clone())),
                    )
                {
                    return Some(*name);
                }
            }
            for tracked in &state.region_borrows {
                if tracked.borrower == acting {
                    continue;
                }
                if !self.tracked_region_live(tracked.source, &tracked.source_path, tracked.borrower)
                {
                    continue;
                }
                if !matches!(tracked.kind, BorrowKind::Mutable) {
                    continue;
                }
                if self.place_sets_overlap(
                    &target_places,
                    &self.storage_places(&(tracked.source, tracked.source_path.clone())),
                ) {
                    return Some(tracked.source);
                }
            }
        }
        // A borrow recorded on a record root (such as `p.a`) also covers the
        // storage places its fields hold (such as `t` when `p = Pair { a = t }`).
        for (rec_root, rows) in &self.field_storage {
            let Some(state) = self.states.get(rec_root) else {
                continue;
            };
            if !state.mutable
                && (mutable_only || state.shared == 0)
                && state.field_borrows.is_empty()
                && state.region_borrows.is_empty()
            {
                continue;
            }
            let matches_record = rows.iter().any(|(row_path, _)| {
                self.place_sets_overlap(
                    &target_places,
                    &self.storage_places(&(*rec_root, row_path.clone())),
                )
            });
            if !matches_record {
                continue;
            }
            if state.mutable {
                return Some(*rec_root);
            }
            if !mutable_only && state.shared > 0 {
                return Some(*rec_root);
            }
            for (fb_path, fb_kind) in &state.field_borrows {
                if (!mutable_only || matches!(fb_kind, BorrowKind::Mutable))
                    && self.place_sets_overlap(
                        &target_places,
                        &self.storage_places(&(*rec_root, fb_path.clone())),
                    )
                {
                    return Some(*rec_root);
                }
            }
            for tracked in &state.region_borrows {
                if tracked.borrower == acting {
                    continue;
                }
                if !self.tracked_region_live(tracked.source, &tracked.source_path, tracked.borrower)
                {
                    continue;
                }
                if !matches!(tracked.kind, BorrowKind::Mutable) {
                    continue;
                }
                if self.place_sets_overlap(
                    &target_places,
                    &self.storage_places(&(tracked.source, tracked.source_path.clone())),
                ) {
                    return Some(tracked.source);
                }
            }
        }
        None
    }

    /// The storage names of a set of view-origin roots: every root plus the
    /// bindings aliasing it.
    fn storage_of_roots(&self, roots: &FxHashSet<DefId>) -> FxHashSet<DefId> {
        roots
            .iter()
            .flat_map(|root| self.storage_names(*root))
            .collect()
    }

    /// Call-site borrow of an argument place. Overlap is judged on storage,
    /// not on the argument's own binding: the borrow is registered against
    /// every storage place reachable from the argument (itself first), so a
    /// `mut` argument conflicts with another argument naming the same tensor
    /// through `←` aliases or record-field provenance exactly as it does for
    /// the direct spelling. A field-path argument such as `p.a` borrows its
    /// field path on the root instead of the whole root, so a sibling field
    /// path with disjoint provenance can carry its own argument borrow.
    /// Element projections additionally borrow known element storage.
    /// The first failed registration stops this argument's expansion to avoid
    /// duplicates; successful registrations before that failure stay until the
    /// call scope is popped. Hash iteration gives no stable order after the
    /// root.
    fn borrow_arg_storage(&mut self, expr: &HirExpression, kind: BorrowKind) {
        self.seed_place_root(expr);
        let element_storage = self
            .element_read_root_def_id(expr)
            .map(|root| self.element_storage_names(root))
            .unwrap_or_default();
        if element_storage.is_empty()
            && let Some(place) = Self::place_key(expr)
        {
            self.check_projection_inputs(expr);
            let storage = self.storage_places(&place);
            let mut places = vec![place.clone()];
            places.extend(storage.into_iter().filter(|p| *p != place));
            for (name, path) in places {
                if path.is_empty() {
                    if !self.borrow_arg_name(name, kind, expr.span) {
                        break;
                    }
                } else {
                    let before = self.errors.len();
                    self.borrow_field_with(name, path, kind, expr.span);
                    if self.errors.len() != before {
                        break;
                    }
                }
            }
            return;
        }
        let Some(root) = self
            .element_read_root_def_id(expr)
            .or_else(|| Self::root_def_id(expr))
        else {
            self.check_expr(expr);
            return;
        };
        self.check_projection_inputs(expr);
        let mut storage = self.storage_names(root);
        storage.extend(element_storage);
        let mut names = vec![root];
        names.extend(storage.into_iter().filter(|n| *n != root));
        if expr.ty.is_some_and(|ty| self.record_def_id(ty).is_some()) {
            let field_roots: Vec<DefId> = self
                .storage_places(&(root, Vec::new()))
                .into_iter()
                .map(|(place_root, _)| place_root)
                .collect();
            for place_root in field_roots {
                if !names.contains(&place_root) {
                    names.push(place_root);
                }
            }
        }
        if let Some((_, path)) = Self::place_key(expr).filter(|(_, path)| !path.is_empty()) {
            let before = self.errors.len();
            self.borrow_field_with(root, path, kind, expr.span);
            if self.errors.len() != before {
                return;
            }
            for name in names.into_iter().skip(1) {
                if !self.borrow_arg_name(name, kind, expr.span) {
                    break;
                }
            }
            return;
        }
        for name in names {
            if !self.borrow_arg_name(name, kind, expr.span) {
                break;
            }
        }
    }

    /// One whole-name borrow of an argument's storage, as arguments have
    /// always been registered: `false` when it reported, so the caller stops
    /// this argument's expansion.
    fn borrow_arg_name(&mut self, name: DefId, kind: BorrowKind, span: radix_lexer::Span) -> bool {
        let before = self.errors.len();
        match kind {
            BorrowKind::Shared => self.borrow_shared_with(name, None, span),
            BorrowKind::Mutable => self.borrow_mut_with(name, None, span),
        }
        self.errors.len() == before
    }

    /// The places a `⇇` value reads through: the value itself when it is a
    /// named place, the receiver place of a view chain, or the view origins.
    fn copy_into_value_places(&self, value: &HirExpression, out: &mut Vec<PlaceKey>) {
        if let HirExpressionKind::Path(def_id) = &value.kind
            && let Some(roots) = self.tensor_view_roots.get(def_id)
        {
            out.extend(roots.iter().map(|root| (*root, Vec::new())));
            return;
        }
        if let Some(key) = Self::place_key(value) {
            out.push(key);
            return;
        }
        if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &value.kind
            && self
                .tensor_view_method(receiver, *method, args.len())
                .is_some_and(Self::is_view_method)
        {
            self.copy_into_value_places(receiver, out);
            return;
        }
        out.extend(
            self.tensor_view_origins(value)
                .into_iter()
                .map(|root| (root, Vec::new())),
        );
    }

    /// Whether writing `target` can change what `value` reads. Storage places
    /// expand through `←` aliases and recorded record-field provenance; on one
    /// binding, one field path prefixing the other overlaps. No recognized RHS
    /// places means no overlap found, not general expression-level independence.
    fn copy_into_overlaps(&self, target: &PlaceKey, value: &HirExpression) -> bool {
        let mut places = Vec::new();
        self.copy_into_value_places(value, &mut places);
        let target_places = self.storage_places(target);
        places.iter().any(|place| {
            let value_places = self.storage_places(place);
            target_places.iter().any(|a| {
                value_places.iter().any(|b| {
                    if a.0 != b.0 {
                        return false;
                    }
                    let shared = a.1.len().min(b.1.len());
                    a.1[..shared] == b.1[..shared]
                })
            })
        })
    }

    /// The struct `DefId` a record-shaped type names, following applied type
    /// arguments, aliases, access markers, and option wrappers.
    fn record_def_id(&self, ty: TypeId) -> Option<DefId> {
        let (_, mut inner) = self.types.peel_access_marker(ty);
        loop {
            match self.types.get(inner) {
                Type::Struct(def_id) => return Some(*def_id),
                Type::Applied(base, _) => inner = *base,
                Type::Alias(_, next) => inner = *next,
                Type::Option(next) => inner = self.types.peel_access_marker(*next).1,
                _ => return None,
            }
        }
    }

    /// The indexed declaration of one record field.
    fn record_field(&self, record: DefId, name: radix_lexer::Symbol) -> Option<&RecordField> {
        self.record_fields
            .get(&record)
            .and_then(|fields| fields.iter().find(|field| field.name == name))
    }

    /// The indexed record type of a named place's root, resolved from the
    /// root expression rather than from the record receiving the value.
    fn place_root_record(&self, place: &HirExpression) -> Option<(DefId, DefId)> {
        let (root, _) = Self::place_key(place)?;
        let mut root_expr = place;
        while let HirExpressionKind::Field(object, _) = &root_expr.kind {
            root_expr = object;
        }
        Some((root, self.record_def_id(root_expr.ty?)?))
    }

    /// Register the declared record type of a place's root, as
    /// `record_value_places` does for record values. Call-argument field
    /// borrows classify sibling paths through this table; without a row,
    /// `places_overlap` conservatively treats every sibling pair on the root
    /// as overlapping.
    fn seed_place_root(&mut self, expr: &HirExpression) {
        if let Some((root, record)) = self.place_root_record(expr) {
            self.record_root_types.entry(root).or_insert(record);
        }
    }

    /// The record and `(field, value)` entries of a construction literal.
    /// Lowering keeps an authored constructor as a `Verte` with extracted
    /// field entries; a `Struct` node arrives through imported or serialized
    /// HIR. Entries without a value (shorthand) and copy-with-changes sources
    /// contribute no checkable field here.
    fn record_literal<'e>(
        &self,
        expr: &'e HirExpression,
    ) -> Option<(DefId, Vec<(radix_lexer::Symbol, &'e HirExpression)>)> {
        match &expr.kind {
            HirExpressionKind::Struct(record, fields) => Some((
                *record,
                fields.iter().map(|(name, value)| (*name, value)).collect(),
            )),
            HirExpressionKind::Verte {
                target,
                entries: Some(entries),
                ..
            } => {
                let record = self.record_def_id(*target)?;
                let fields = entries
                    .iter()
                    .filter_map(|entry| match (&entry.key, entry.value.as_ref()) {
                        (radix_hir::HirObjectKey::Ident(name), Some(value)) => Some((*name, value)),
                        _ => None,
                    })
                    .collect();
                Some((record, fields))
            }
            _ => None,
        }
    }

    /// The record reached by walking `path` from `record`'s fields. `None`
    /// leaves a projection through an unindexed or non-record field unresolved.
    fn record_at_path(&self, record: DefId, path: &[radix_lexer::Symbol]) -> Option<DefId> {
        let mut current = record;
        for name in path {
            let field = self.record_field(current, *name)?;
            current = self.record_def_id(field.ty)?;
        }
        Some(current)
    }

    /// Whether two storage places can name overlapping storage.
    ///
    /// Both places expand through `←` aliases and recorded record-field
    /// provenance (`storage_places`), then compare matching roots via
    /// [`Self::same_root_structurally_overlaps`]. Sibling fields with disjoint
    /// provenance stay disjoint; shared provenance (`Pair { a = t, b = t }`),
    /// prefix paths (`ws` vs `ws.a`), unknown provenance, and struct-typed
    /// divergences overlap.
    fn places_overlap(&self, a: &PlaceKey, b: &PlaceKey) -> bool {
        let places_a = self.storage_places(a);
        let places_b = self.storage_places(b);
        self.place_sets_overlap(&places_a, &places_b)
    }

    /// Whether two expanded storage-place sets contain any overlapping pair.
    fn place_sets_overlap(&self, a: &FxHashSet<PlaceKey>, b: &FxHashSet<PlaceKey>) -> bool {
        a.iter().any(|pa| {
            b.iter()
                .any(|pb| pa.0 == pb.0 && self.same_root_structurally_overlaps(pa.0, &pa.1, &pb.1))
        })
    }

    /// Whether two field paths on the same root structurally overlap, before
    /// considering recorded `field_storage` provenance. Non-recursive so
    /// `storage_places` and `places_overlap` cannot cycle.
    fn same_root_structurally_overlaps(
        &self,
        root: DefId,
        a: &[radix_lexer::Symbol],
        b: &[radix_lexer::Symbol],
    ) -> bool {
        let shared = a.len().min(b.len());
        if a[..shared] == b[..shared] {
            return true;
        }
        if self.unknown_field_provenance.contains(&root) {
            return true;
        }
        let Some(record) = self.record_root_types.get(&root).copied() else {
            return true;
        };
        let diverge = a.iter().zip(b).position(|(x, y)| x != y).unwrap_or(shared);
        let Some(container) = self.record_at_path(record, &a[..diverge]) else {
            return true;
        };
        let (Some(left), Some(right)) = (
            self.record_field(container, a[diverge]),
            self.record_field(container, b[diverge]),
        ) else {
            return true;
        };
        if left.tensor && right.tensor {
            return !(left.mutable || right.mutable);
        }
        if !left.tensor
            && !right.tensor
            && !self.is_aliasing_type(left.ty)
            && !self.is_aliasing_type(right.ty)
        {
            return false;
        }
        true
    }

    /// Storage places a value can hand to a record field. A named place keeps
    /// its field path; index/deref projections name their whole root. Call
    /// results, tensor-view origins, and record-typed call arguments add their
    /// roots. `None` means no recognized source, which stays conservative as
    /// [`FieldProvenance::Unknown`]; an empty vector is a known-fresh value
    /// (a literal, `copy`, `materialize()`, a fresh tensor conversion, or a
    /// call with no aliasing source).
    fn record_value_places(&mut self, value: &HirExpression) -> Option<Vec<PlaceKey>> {
        match &value.kind {
            HirExpressionKind::Marked {
                marker: radix_hir::HirArgMarker::Copy,
                ..
            } => return Some(Vec::new()),
            HirExpressionKind::Marked { expr, .. } => return self.record_value_places(expr),
            HirExpressionKind::NonNull(inner, radix_hir::HirNonNullKind::Value) => {
                return self.record_value_places(inner);
            }
            HirExpressionKind::Block(block) => {
                return block
                    .expr
                    .as_deref()
                    .and_then(|tail| self.record_value_places(tail));
            }
            HirExpressionKind::Binary(radix_hir::HirBinOp::Coalesce, left, right) => {
                let mut places = self.record_value_places(left)?;
                places.extend(self.record_value_places(right)?);
                return Some(places);
            }
            HirExpressionKind::Si {
                then_block,
                else_block,
                ..
            } => {
                let mut places = then_block
                    .expr
                    .as_deref()
                    .and_then(|tail| self.record_value_places(tail))?;
                if let Some(else_block) = else_block {
                    let else_places = else_block
                        .expr
                        .as_deref()
                        .and_then(|tail| self.record_value_places(tail))?;
                    places.extend(else_places);
                }
                return Some(places);
            }
            HirExpressionKind::CallDefault { body, default, .. } => {
                let mut places = body
                    .expr
                    .as_deref()
                    .and_then(|tail| self.record_value_places(tail))?;
                places.extend(self.record_value_places(default)?);
                return Some(places);
            }
            _ => {}
        }
        if let Some((root, record)) = self.place_root_record(value) {
            self.record_root_types.entry(root).or_insert(record);
        }
        let mut places = Vec::new();
        if let Some(key) = Self::place_key(value) {
            places.push(key);
        } else if let Some(root) = Self::root_def_id(value) {
            places.push((root, Vec::new()));
        }
        for root in self.call_result_sources(value) {
            places.push((root, Vec::new()));
        }
        for root in self.tensor_view_origins(value) {
            places.push((root, Vec::new()));
        }
        let args: &[HirCallArg] = match &value.kind {
            HirExpressionKind::Call(_, _, args, _)
            | HirExpressionKind::MethodCall(_, _, _, args, _) => args,
            _ => &[],
        };
        for arg in args {
            if arg
                .expr
                .ty
                .is_none_or(|ty| self.record_def_id(ty).is_none())
            {
                continue;
            }
            if let Some(root) = Self::root_def_id(&arg.expr) {
                places.push((root, Vec::new()));
            }
        }
        if !places.is_empty() {
            return Some(places);
        }
        match &value.kind {
            HirExpressionKind::Struct(..)
            | HirExpressionKind::Verte { .. }
            | HirExpressionKind::Array(_)
            | HirExpressionKind::Tuple(_, _)
            | HirExpressionKind::Call(..)
            | HirExpressionKind::MethodCall(..) => Some(Vec::new()),
            HirExpressionKind::Conversio { source, .. }
                if self.has_tensor_value_type(value) && !self.has_tensor_value_type(source) =>
            {
                Some(Vec::new())
            }
            _ => None,
        }
    }

    /// Recursively collect field-provenance rows from a record literal (and
    /// any nested record literals inside its fields).
    fn collect_record_literal_rows(
        &mut self,
        prefix: &mut Vec<radix_lexer::Symbol>,
        expr: &HirExpression,
        out: &mut Vec<FieldRow>,
    ) {
        let Some((_, fields)) = self.record_literal(expr) else {
            return;
        };
        for (name, value) in fields {
            prefix.push(name);
            if self.record_literal(value).is_some() {
                self.collect_record_literal_rows(prefix, value, out);
            } else {
                let prov = match self.record_value_places(value) {
                    Some(places) => FieldProvenance::Known(places),
                    None => FieldProvenance::Unknown,
                };
                out.push((prefix.clone(), prov));
            }
            prefix.pop();
        }
    }

    /// Merge one field provenance update into an existing row list, unioning
    /// known storage places and letting `Unknown` win conservatively.
    fn merge_field_row(
        rows: &mut Vec<FieldRow>,
        path: Vec<radix_lexer::Symbol>,
        prov: FieldProvenance,
    ) {
        if let Some((_, existing)) = rows.iter_mut().find(|(row_path, _)| *row_path == path) {
            match (existing, prov) {
                (FieldProvenance::Unknown, _) => {}
                (slot, FieldProvenance::Unknown) => *slot = FieldProvenance::Unknown,
                (FieldProvenance::Known(cur), FieldProvenance::Known(new_places)) => {
                    for place in new_places {
                        if !cur.contains(&place) {
                            cur.push(place);
                        }
                    }
                }
            }
        } else {
            rows.push((path, prov));
        }
    }

    /// Record the provenance a field write leaves in a field row. A must-rebind
    /// replaces any rows at or below `path`; a may-rebind (including writes to
    /// `mut` parameters) unions into the row while retaining prior storage.
    fn note_field_write(
        &mut self,
        root: DefId,
        path: &[radix_lexer::Symbol],
        value: &HirExpression,
        rebind: Rebind,
    ) {
        let mut updates = Vec::new();
        if self.record_literal(value).is_some() {
            let mut prefix = path.to_vec();
            self.collect_record_literal_rows(&mut prefix, value, &mut updates);
        } else {
            let prov = match self.record_value_places(value) {
                Some(places) => FieldProvenance::Known(places),
                None => FieldProvenance::Unknown,
            };
            updates.push((path.to_vec(), prov));
        }
        let must = match rebind {
            Rebind::Fresh => true,
            Rebind::Must => !self.mut_params.contains(&root),
            Rebind::May => false,
        };
        let rows = self.field_storage.entry(root).or_default();
        if must {
            rows.retain(|(existing, _)| !existing.starts_with(path));
            for (row_path, prov) in updates {
                Self::merge_field_row(rows, row_path, prov);
            }
        } else {
            for (row_path, prov) in updates {
                let exists = rows.iter().any(|(existing, _)| *existing == row_path);
                if exists {
                    Self::merge_field_row(rows, row_path, prov);
                } else {
                    let seeded = match prov {
                        FieldProvenance::Known(mut places) => {
                            let prior = (root, row_path.clone());
                            if !places.contains(&prior) {
                                places.push(prior);
                            }
                            FieldProvenance::Known(places)
                        }
                        FieldProvenance::Unknown => FieldProvenance::Unknown,
                    };
                    rows.push((row_path, seeded));
                }
            }
        }
    }

    /// `target ⇇ value`: copy the values of `value` into the existing storage
    /// of `target`.
    ///
    /// The target must be a named storage place (a binding or a field path
    /// under one), never a view. The value must not read the storage the target
    /// names. Check parameter and alias read-only restrictions, then record
    /// a write against the root's outstanding borrow/move state. These are
    /// storage writes even when the target is a bare path, unlike rebinding.
    /// Target and overlap diagnostics do not stop traversal: RHS reads precede
    /// the target write event, and an invalid non-place target is still visited
    /// for its own access events. This pass validates; it performs no copying.
    fn check_copy_into(&mut self, target: &HirExpression, value: &HirExpression) {
        let key = Self::place_key(target);
        if !self.tensor_view_origins(target).is_empty() || self.is_tensor_view(target) {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_COPY_INTO_TARGET_VIEW,
                target.span,
            );
        } else if key.is_none() {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_COPY_INTO_TARGET_NOT_STORAGE,
                target.span,
            );
        }
        if let Some(key) = &key
            && self.copy_into_overlaps(key, value)
        {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_COPY_INTO_ALIAS,
                value.span,
            );
        }
        self.visit_expr(value);
        let Some((root, _)) = key else {
            self.visit_expr(target);
            return;
        };
        if self.is_de_param(root) || self.de_aliases.contains(&root) {
            self.error(
                SemanticErrorKind::AssignToImmutableBorrow,
                ISSUE_ASSIGN_TO_DE_PARAMETER,
                target.span,
            );
        }
        if self.ref_roots.contains(&root) && !self.param_usage.contains_key(&root) {
            self.error(
                SemanticErrorKind::AssignToImmutableBorrow,
                ISSUE_ASSIGN_THROUGH_REF,
                target.span,
            );
        }
        if let Some(origin) = self.nonmut_tensor_origin(root) {
            self.nonmut_tensor_write_error(origin, target.span);
        }
        if let Some(origin) = self.nonmut_agg_alias_origin(root) {
            self.nonmut_agg_write_error(origin, target.span);
        }
        self.check_projection_inputs(target);
        self.write_use(root, target.span);
    }

    /// Reject a plain `←` of a whole tensor into a `mut` tensor parameter inside
    /// a kernel. Its tensor parameters name device buffers, so replacing the
    /// whole binding is not a host-style rebind. `⇇` writes the existing buffer;
    /// element/projection writes do not match this whole-path restriction.
    fn check_mut_tensor_param_rebind(&mut self, target: &HirExpression) {
        if self.in_kernel
            && let HirExpressionKind::Path(def_id) = &target.kind
            && self.mut_params.contains(def_id)
            && self.is_tensor_typed(target)
        {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_MUT_TENSOR_PARAM_REBIND,
                target.span,
            );
        }
    }

    // Root operations intentionally avoid partial-move state. Projection side
    // inputs still run, but reading the base as well would add a false demand.

    /// Borrow the whole root while still checking index/optional-chain inputs.
    /// `Some(borrower)` records a local whose region may shorten the conflict;
    /// `None` retains a counter/flag until scope exit. Non-places are visited
    /// for their own access events and create no borrow here.
    fn borrow_from_expr(
        &mut self,
        expr: &HirExpression,
        kind: BorrowKind,
        borrower: Option<DefId>,
    ) {
        self.seed_place_root(expr);
        if let Some((def_id, path)) = Self::place_key(expr) {
            self.check_projection_inputs(expr);
            match kind {
                BorrowKind::Shared => {
                    self.borrow_shared_place_with(def_id, path, borrower, expr.span);
                }
                BorrowKind::Mutable => {
                    self.borrow_mut_place_with(def_id, path, borrower, expr.span);
                }
            }
        } else if let Some(def_id) = Self::root_def_id(expr) {
            self.check_projection_inputs(expr);
            match kind {
                BorrowKind::Shared => self.borrow_shared_with(def_id, borrower, expr.span),
                BorrowKind::Mutable => self.borrow_mut_with(def_id, borrower, expr.span),
            }
        } else {
            self.check_expr(expr);
        }
    }

    /// Transfer a whole root, including for a projection. Fresh/non-place
    /// expressions only evaluate their children and have no root to mark moved.
    fn move_from_expr(&mut self, expr: &HirExpression) {
        if let Some(def_id) = Self::root_def_id(expr) {
            self.check_projection_inputs(expr);
            self.move_use(def_id, expr.span);
        } else {
            self.check_expr(expr);
        }
    }

    /// Collapse projections and non-null chains to their named base. `None`
    /// denotes an expression without a recognizable root, not an invalid HIR ID.
    #[allow(clippy::only_used_in_recursion)]
    fn root_def_id(expr: &HirExpression) -> Option<DefId> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => Some(*def_id),
            HirExpressionKind::Field(object, _) | HirExpressionKind::Index(object, _) => {
                Self::root_def_id(object)
            }
            HirExpressionKind::Deref(inner) | HirExpressionKind::NonNull(inner, _) => {
                Self::root_def_id(inner)
            }
            _ => None,
        }
    }

    /// Visit side inputs such as indexes and optional-call arguments without
    /// reading the base again: the caller applies its read/write/borrow demand
    /// to that root exactly once.
    fn check_projection_inputs(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Field(object, _) | HirExpressionKind::Deref(object) => {
                self.check_projection_inputs(object);
            }
            HirExpressionKind::Index(object, index) => {
                self.check_projection_inputs(object);
                self.check_expr(index);
            }
            HirExpressionKind::NonNull(object, chain) => {
                self.check_projection_inputs(object);
                match chain {
                    radix_hir::HirNonNullKind::Index(index) => self.check_expr(index),
                    radix_hir::HirNonNullKind::Call(args) => {
                        for arg in args {
                            self.check_expr(&arg.expr);
                        }
                    }
                    radix_hir::HirNonNullKind::Value | radix_hir::HirNonNullKind::Member(_) => {}
                }
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _)
                if self.is_container_element_read_method(receiver, *method, args.len()) =>
            {
                self.check_projection_inputs(receiver);
                for arg in args {
                    self.check_expr(&arg.expr);
                }
            }
            _ => {}
        }
    }

    /// Introduce an available, unborrowed root without clearing earlier facts.
    fn ensure_state(&mut self, def_id: DefId) {
        self.states.entry(def_id).or_default();
    }

    /// Preserve a declared read-only marker even on later untyped path uses.
    fn note_ref_root(&mut self, def_id: DefId, ty: TypeId) {
        if self.types.is_ref_view(ty) {
            self.ref_roots.insert(def_id);
        }
    }

    /// Preserve a declared mutable-access marker for projection and ref checks.
    fn note_mut_root(&mut self, def_id: DefId, ty: TypeId) {
        if self.types.is_mut_view(ty) {
            self.mut_roots.insert(def_id);
        }
    }

    /// Remember duplicate-acquiring destinations when assignment lacks a type.
    fn note_copy_root(&mut self, def_id: DefId, ty: TypeId) {
        if self.types.is_copy_view(ty) {
            self.copy_roots.insert(def_id);
        }
    }

    /// Preserve read-only access when a nonexclusive bind aliases a `de` place.
    ///
    /// Only the reference-model types recognized by `is_aliasing_type` enter
    /// this set, also through `T ∪ nihil`. Scalars, text, and register-class
    /// vectors/matrices copy instead. Exclusive (`own`/`copy`) destinations
    /// follow their own bind rules. An absent local type records no alias.
    fn note_de_alias(&mut self, local: DefId, ty: Option<TypeId>, init: &HirExpression) {
        let Some(ty) = ty else { return };
        if self.types.is_exclusive_value(ty) || !self.is_aliasing_type(ty) {
            return;
        }
        let Some(source) = Self::root_def_id(init) else {
            return;
        };
        let from_de_param = self
            .param_usage
            .get(&source)
            .is_some_and(|usage| matches!(usage.mode, HirParamMode::De));
        if from_de_param || self.de_aliases.contains(&source) {
            self.de_aliases.insert(local);
        }
    }

    /// A scalar place stores a copy of the assigned value, so assigning into
    /// it from another place retains no borrow of the source (`a ← b` on two
    /// `mut int` parameters reads `b`; it does not borrow it).
    fn is_scalar_place(&self, target: &HirExpression) -> bool {
        target.ty.is_some_and(|ty| {
            let (_, inner) = self.types.peel_access_marker(ty);
            self.types.is_scalar_for_access_marker(inner)
        })
    }

    /// Whether an unmarked bind of `ty` names the source's storage. A
    /// register-class `vector`/`matrix` does not: `b ← a` copies, so a later
    /// lane write through the binding does not reach the source.
    fn is_aliasing_type(&self, ty: TypeId) -> bool {
        let (_, inner) = self.types.peel_access_marker(ty);
        if self.types.binds_by_sharing_through_option(inner) {
            return true;
        }
        match self.types.get(inner) {
            Type::Struct(_) | Type::Interface(_) => true,
            Type::Param(sym) if self.page_params.contains(sym) => true,
            Type::Option(inner) | Type::Alias(_, inner) => self.is_aliasing_type(*inner),
            _ => false,
        }
    }

    /// Remember both `own` and `copy` as exclusive values for later transfers.
    fn note_own_root(&mut self, def_id: DefId, ty: TypeId) {
        if self.types.is_exclusive_value(ty) {
            self.own_roots.insert(def_id);
        }
    }

    /// Track explicit `&`/`&mut` for `mut` roots in every mode, and for other
    /// roots only in the legacy Rust approximation. A `ref` root alone does
    /// not enable this path in mode-only analysis.
    fn tracks_explicit_ref(&self, def_id: DefId) -> bool {
        self.rust_lifetime || self.mut_roots.contains(&def_id)
    }

    /// Exclusive-borrow bind of a `mut` local from a path (or projection root).
    ///
    /// `borrower` is the bound local; when present the conflict decision is
    /// region-routed through that local's inferred borrow region.
    fn bind_mut_from(&mut self, rhs: &HirExpression, borrower: Option<DefId>) {
        self.borrow_from_expr(rhs, BorrowKind::Mutable, borrower);
    }

    /// Shared-borrow bind of a `ref` local from a path (or projection root).
    /// `Some(borrower)` enables inferred-region lookup; `None` uses the scope
    /// counter even when region facts are available.
    fn bind_ref_from(&mut self, rhs: &HirExpression, borrower: Option<DefId>) {
        self.borrow_from_expr(rhs, BorrowKind::Shared, borrower);
    }

    /// Bind-site duplicate acquisition for a `copy` destination.
    ///
    /// No implicit source move is added for this destination. Evaluate the RHS
    /// for reads and any nested access events; this pass does not materialize a
    /// duplicate or discard the destination's exclusive classification.
    fn bind_copy_from(&mut self, rhs: &HirExpression) {
        self.check_expr(rhs);
    }

    /// Bind-site move tracking for an `own` destination.
    ///
    /// Whole exclusive paths transfer (SEM050 on later use). Unmarked paths
    /// are tentatively accepted as dead; a later access rejects the bind with a
    /// `copy` suggestion. Other RHS shapes, including projections, are visited
    /// without adding an implicit bind-site transfer of their root.
    fn bind_own_from(&mut self, rhs: &HirExpression) {
        match &rhs.kind {
            HirExpressionKind::Path(_) if self.arg_is_exclusive(rhs) => {
                self.move_from_expr(rhs);
            }
            HirExpressionKind::Path(def_id) => {
                self.check_expr(rhs);
                if self.live_borrow_blocks_move(*def_id) {
                    self.error(
                        SemanticErrorKind::CannotMoveOut,
                        ISSUE_CANNOT_MOVE_WHILE_BORROWED,
                        rhs.span,
                    );
                } else {
                    self.unmarked_own_binds.insert(*def_id, rhs.span);
                }
            }
            _ => self.check_expr(rhs),
        }
    }

    /// Recognize exclusivity from either the expression type or its declared
    /// root, so a missing use-site type does not silently turn a move into a read.
    fn arg_is_exclusive(&self, expr: &HirExpression) -> bool {
        if let Some(ty) = expr.ty
            && self.types.is_exclusive_value(ty)
        {
            return true;
        }
        match Self::root_def_id(expr) {
            Some(def_id) => self.own_roots.contains(&def_id),
            None => false,
        }
    }

    /// A later access disproves a tentative dead-source acquisition. Blame the
    /// original bind once, not this later use, and suggest explicit copying.
    fn note_live_unmarked_own_bind(&mut self, def_id: DefId) {
        if let Some(span) = self.unmarked_own_binds.remove(&def_id) {
            self.error_own_bind(ISSUE_UNMARKED_INTO_OWN, span);
        }
    }

    /// Both old-style mutable/move modes and type markers demand nonshared
    /// access. `copy` is not an owning destination here: it reads a duplicate.
    fn dest_is_mut_or_own(&self, param: &ParamType) -> bool {
        matches!(
            param.mode,
            SemanticParamMode::MutRef | SemanticParamMode::Move
        ) || self.types.is_mut_or_own_view(param.ty)
    }

    /// A mutable-reference mode or mutable type marker requires writable input.
    fn dest_is_mut(&self, param: &ParamType) -> bool {
        matches!(param.mode, SemanticParamMode::MutRef) || self.types.is_mut_view(param.ty)
    }

    /// A shared-reference mode or read-only type marker acquires shared access.
    fn dest_is_ref(&self, param: &ParamType) -> bool {
        matches!(param.mode, SemanticParamMode::Ref) || self.types.is_ref_view(param.ty)
    }

    /// Resolve a view-producing method's canonical intrinsic name, not its
    /// localized source spelling. `None` means an unknown receiver or no
    /// matching registry row; a method name alone never establishes view
    /// semantics.
    fn tensor_view_method(
        &self,
        receiver: &HirExpression,
        method: radix_lexer::Symbol,
        arity: usize,
    ) -> Option<&'static str> {
        let ty = receiver.ty?;
        let name = self.interner.strings().get(method.0 as usize)?;
        let entry = lookup_method_for_type_id(ty, self.types, name, arity)?;
        // A tensor/matrix receiver keeps the existing view methods. A byte
        // list also yields a borrowed view, but only through the sized byte
        // view row: the two-argument `sectio(lo, hi)` remains a fresh copy.
        if matches!(
            entry.mir_kind,
            radix_intrinsics::IntrinsicMirKind::ByteSliceView
        ) {
            let (_, inner) = self.types.peel_access_marker(ty);
            if is_byte_list(self.types, inner) {
                return Some(entry.faber_name);
            }
            return None;
        }
        let (_, inner) = self.types.peel_access_marker(ty);
        if !matches!(self.types.get(inner), Type::Tensor(_, _)) {
            return None;
        }
        Some(entry.faber_name)
    }

    /// Canonical tensor intrinsics that retain backing storage rather than
    /// allocating independent values. Materialization deliberately is not here.
    fn is_view_method(name: &str) -> bool {
        matches!(
            name,
            "sectio"
                | "disloco"
                | "transpose"
                | "__faber_glyph_transpose"
                | "reshape"
                | "expande"
                | "limes"
        )
    }

    /// Tensor or matrix results can carry tensor-view provenance through
    /// wrappers and branches; unknown result types do not enable that routing.
    fn has_tensor_value_type(&self, expr: &HirExpression) -> bool {
        expr.ty.is_some_and(|ty| {
            let (_, inner) = self.types.peel_access_marker(ty);
            matches!(
                self.types.get(inner),
                Type::Tensor(_, _) | Type::Matrix(_, _)
            )
        })
    }

    /// Whether this expression itself yields a borrowed tensor view. Element
    /// projections retain `tensor_view_origins`, but are not themselves views.
    fn is_tensor_view(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.tensor_view_roots.contains_key(def_id),
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => self
                .tensor_view_method(receiver, *method, args.len())
                .is_some_and(Self::is_view_method),
            HirExpressionKind::NonNull(object, radix_hir::HirNonNullKind::Value)
                if self.has_tensor_value_type(expr) =>
            {
                self.is_tensor_view(object)
            }
            HirExpressionKind::Block(block) if self.has_tensor_value_type(expr) => block
                .expr
                .as_deref()
                .is_some_and(|expr| self.is_tensor_view(expr)),
            HirExpressionKind::Binary(radix_hir::HirBinOp::Coalesce, left, right)
                if self.has_tensor_value_type(expr) =>
            {
                self.is_tensor_view(left) || self.is_tensor_view(right)
            }
            HirExpressionKind::Si {
                then_block,
                else_block,
                ..
            } if self.has_tensor_value_type(expr) => {
                then_block
                    .expr
                    .as_deref()
                    .is_some_and(|expr| self.is_tensor_view(expr))
                    || else_block.as_ref().is_some_and(|block| {
                        block
                            .expr
                            .as_deref()
                            .is_some_and(|expr| self.is_tensor_view(expr))
                    })
            }
            HirExpressionKind::CallDefault { body, default, .. }
                if self.has_tensor_value_type(expr) =>
            {
                body.expr
                    .as_deref()
                    .is_some_and(|expr| self.is_tensor_view(expr))
                    || self.is_tensor_view(default)
            }
            HirExpressionKind::Verte { source, .. }
            | HirExpressionKind::Conversio { source, .. }
                if self.has_tensor_value_type(expr) =>
            {
                self.is_tensor_view(source)
            }
            _ => false,
        }
    }

    /// Detect a view itself or a view nested in supported aggregate literals.
    /// Storing such an aggregate would hide a nonescaping borrow, so callers
    /// reject it instead of recording a shallow binding-to-view entry.
    fn stores_tensor_view(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Array(elements) => elements.iter().any(|element| match element {
                radix_hir::HirArrayElement::Expr(value)
                | radix_hir::HirArrayElement::Spread(value) => self.stores_tensor_view(value),
                radix_hir::HirArrayElement::Infer(_) => false,
            }),
            HirExpressionKind::Tuple(elements, _) => {
                elements.iter().any(|value| self.stores_tensor_view(value))
            }
            HirExpressionKind::Struct(_, fields) => fields
                .iter()
                .any(|(_, value)| self.stores_tensor_view(value)),
            HirExpressionKind::Verte {
                entries: Some(entries),
                ..
            } => entries.iter().any(|entry| {
                entry
                    .value
                    .as_ref()
                    .is_some_and(|value| self.stores_tensor_view(value))
            }),
            _ => self.is_tensor_view(expr),
        }
    }

    /// Backing roots recognized through view calls, wrappers, and branch tails.
    ///
    /// This is broader than `is_tensor_view`: an element projection inherits
    /// origins so a write through it can be refused, even though its result is
    /// not a view. Alternatives are unioned, not chosen by runtime conditions.
    /// Ordinary paths have no origins unless entered in `tensor_view_roots`;
    /// an empty set also covers unrecognized expressions or unrooted receivers.
    fn tensor_view_origins(&self, expr: &HirExpression) -> FxHashSet<DefId> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self
                .tensor_view_roots
                .get(def_id)
                .cloned()
                .unwrap_or_default(),
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                let mut roots = FxHashSet::default();
                let Some(name) = self.tensor_view_method(receiver, *method, args.len()) else {
                    return roots;
                };
                if Self::is_view_method(name) {
                    roots = self.tensor_view_origins(receiver);
                    if roots.is_empty()
                        && let Some(root) = Self::root_def_id(receiver)
                    {
                        roots.insert(root);
                    }
                }
                roots
            }
            HirExpressionKind::Block(HirBlock {
                expr: Some(object), ..
            })
            | HirExpressionKind::Field(object, _)
            | HirExpressionKind::Index(object, _)
            | HirExpressionKind::Deref(object)
            | HirExpressionKind::NonNull(object, _) => self.tensor_view_origins(object),
            HirExpressionKind::Binary(radix_hir::HirBinOp::Coalesce, left, right) => {
                let mut roots = self.tensor_view_origins(left);
                roots.extend(self.tensor_view_origins(right));
                roots
            }
            HirExpressionKind::Si {
                then_block,
                else_block,
                ..
            } => {
                let mut roots = then_block
                    .expr
                    .as_deref()
                    .map(|expr| self.tensor_view_origins(expr))
                    .unwrap_or_default();
                if let Some(expr) = else_block.as_ref().and_then(|block| block.expr.as_deref()) {
                    roots.extend(self.tensor_view_origins(expr));
                }
                roots
            }
            HirExpressionKind::CallDefault { body, default, .. } => {
                let mut roots = body
                    .expr
                    .as_deref()
                    .map(|expr| self.tensor_view_origins(expr))
                    .unwrap_or_default();
                roots.extend(self.tensor_view_origins(default));
                roots
            }
            HirExpressionKind::Verte { source, .. }
            | HirExpressionKind::Conversio { source, .. } => self.tensor_view_origins(source),
            _ => FxHashSet::default(),
        }
    }

    /// Recover read-only access from the argument type or any projection root.
    /// Missing use-site types do not discard a binding's declared restriction.
    fn arg_is_ref_view(&self, expr: &HirExpression) -> bool {
        if let Some(ty) = expr.ty
            && self.types.is_ref_view(ty)
        {
            return true;
        }
        if let Some(def_id) = Self::root_def_id(expr)
            && self.ref_roots.contains(&def_id)
        {
            return true;
        }
        match &expr.kind {
            HirExpressionKind::Field(object, _)
            | HirExpressionKind::Index(object, _)
            | HirExpressionKind::Deref(object) => self.arg_is_ref_view(object),
            _ => false,
        }
    }

    /// Recover mutable-view access from the expression type or declared root
    /// when deciding whether an ownership destination is incompatible.
    fn arg_is_mut_view(&self, expr: &HirExpression) -> bool {
        if let Some(ty) = expr.ty
            && self.types.is_mut_view(ty)
        {
            return true;
        }
        if let Some(def_id) = Self::root_def_id(expr)
            && self.mut_roots.contains(&def_id)
        {
            return true;
        }
        match &expr.kind {
            HirExpressionKind::Field(object, _)
            | HirExpressionKind::Index(object, _)
            | HirExpressionKind::Deref(object) => self.arg_is_mut_view(object),
            _ => false,
        }
    }

    /// Shapes treated as through-writes rather than binding reassignments.
    /// Unlike `root_def_id`, this predicate does not unwrap non-null chains.
    fn is_projection(expr: &HirExpression) -> bool {
        matches!(
            expr.kind,
            HirExpressionKind::Field(_, _)
                | HirExpressionKind::Index(_, _)
                | HirExpressionKind::Deref(_)
        )
    }

    /// Validate a root read against moves and live mutable borrows, including
    /// storage aliases. Resolve tentative unmarked ownership transfers first
    /// so their diagnostic points back to the acquisition, not just this use.
    fn read_use(&mut self, def_id: DefId, span: radix_lexer::Span) {
        self.note_live_unmarked_own_bind(def_id);
        self.note_live_own_arg(def_id);
        let (region_mut_live, _) = self.region_liveness(def_id);
        let state = self.states.entry(def_id).or_default();
        if state.moved {
            self.error(SemanticErrorKind::UseAfterMove, ISSUE_USE_AFTER_MOVE, span);
            return;
        }
        if state.any_mutable() || region_mut_live {
            self.conflict(ISSUE_USE_WHILE_MUTABLY_BORROWED, def_id, span);
            return;
        }
        if let Some(name) = self.conflicting_borrow_on_storage(def_id, def_id, true) {
            self.conflict(ISSUE_USE_WHILE_MUTABLY_BORROWED, name, span);
        }
    }

    /// Intrinsic metadata is authoritative even for value-returning mutators.
    /// Without a registry row, only a known `vacuum` result implies a write;
    /// unknown return types do not prove receiver mutation here.
    fn method_call_writes_receiver(
        &self,
        call: &HirExpression,
        receiver: &HirExpression,
        method: radix_lexer::Symbol,
        args: &[HirCallArg],
    ) -> bool {
        let registry_row = receiver
            .ty
            .zip(self.interner.strings().get(method.0 as usize))
            .and_then(|(ty, name)| lookup_method_for_type_id(ty, self.types, name, args.len()));
        match registry_row {
            Some(entry) => is_mutating_receiver(entry),
            None => call
                .ty
                .is_some_and(|ty| matches!(self.types.get(ty), Type::Primitive(Primitive::Vacuum))),
        }
    }

    /// Test the current function's declared `de` mode, not alias provenance or
    /// type-marker access (which are tracked separately).
    fn is_de_param(&self, def_id: DefId) -> bool {
        self.param_usage
            .get(&def_id)
            .is_some_and(|usage| matches!(usage.mode, HirParamMode::De))
    }

    /// Record write demand even if access fails, then reject moved or borrowed
    /// storage. A receiver write does not acquire a retained mutable borrow.
    fn write_use(&mut self, def_id: DefId, span: radix_lexer::Span) {
        self.note_live_unmarked_own_bind(def_id);
        self.note_live_own_arg(def_id);
        if let Some(usage) = self.param_usage.get_mut(&def_id)
            && !matches!(usage.mode, HirParamMode::De)
        {
            // `mut` writes the caller's value; `own`/`copy` write the
            // callee's own value. Either way the parameter is mutated.
            usage.facts.record(ParamUsageFacts::MUTATED);
        }
        // A write through one name reaches every name sharing its storage: a
        // plain bind of a shareable value aliases, so after `mut T b ← p` a
        // write through `b` writes the object the `mut` parameter `p` names.
        // WARN008 must not call that parameter's `mut` unused.
        if let Some(roots) = self.bind_alias_roots.get(&def_id).cloned() {
            for (root, _) in roots {
                if let Some(usage) = self.param_usage.get_mut(&root) {
                    usage.facts.record(ParamUsageFacts::MUTATED);
                }
            }
        }
        let (_region_mut_live, region_any_live) = self.region_liveness(def_id);
        let state = self.states.entry(def_id).or_default();
        if state.moved {
            self.error(SemanticErrorKind::UseAfterMove, ISSUE_USE_AFTER_MOVE, span);
            return;
        }
        if state.any_mutable() || state.any_shared() || region_any_live {
            self.conflict(ISSUE_WRITE_WHILE_BORROWED, def_id, span);
        } else if let Some(name) = self.conflicting_borrow_on_storage(def_id, def_id, false) {
            self.conflict(ISSUE_WRITE_WHILE_BORROWED, name, span);
        }
    }

    /// Mark a root unavailable only after its own outstanding borrows permit
    /// transfer. Parameter usage records the attempted move even on failure.
    fn move_use(&mut self, def_id: DefId, span: radix_lexer::Span) {
        self.note_live_unmarked_own_bind(def_id);
        self.note_live_own_arg(def_id);
        if let Some(usage) = self.param_usage.get_mut(&def_id) {
            usage.facts.record(ParamUsageFacts::MOVED);
        }
        let blocked = self.live_borrow_blocks_move(def_id);
        let state = self.states.entry(def_id).or_default();
        if state.moved {
            self.error(SemanticErrorKind::UseAfterMove, ISSUE_USE_AFTER_MOVE, span);
            return;
        }
        if blocked {
            self.error(
                SemanticErrorKind::CannotMoveOut,
                ISSUE_CANNOT_MOVE_WHILE_BORROWED,
                span,
            );
            return;
        }
        state.moved = true;
    }

    /// Retain a shared borrow to scope exit without a borrowing-local region key.
    fn borrow_shared(&mut self, def_id: DefId, span: radix_lexer::Span) {
        self.borrow_shared_with(def_id, None, span);
    }

    /// Acquire shared access unless the source is moved or mutably borrowed.
    /// A borrowing local creates a tracked region entry even with no region
    /// table; its missing facts then conservatively mean live until scope exit.
    /// Without a local, use the shared counter and scope release ledger.
    fn borrow_shared_with(
        &mut self,
        def_id: DefId,
        borrower: Option<DefId>,
        span: radix_lexer::Span,
    ) {
        self.borrow_shared_place_with(def_id, Vec::new(), borrower, span);
    }

    /// Field-path-aware shared borrow of `(def_id, path)`.
    fn borrow_shared_place_with(
        &mut self,
        def_id: DefId,
        path: Vec<radix_lexer::Symbol>,
        borrower: Option<DefId>,
        span: radix_lexer::Span,
    ) {
        let (region_mut_live, _) = self.region_liveness_for_place(def_id, &path);
        let alias_conflict = borrower.and_then(|acting| {
            self.conflicting_borrow_on_place(&(def_id, path.clone()), acting, true)
        });
        let state = self.states.entry(def_id).or_default();
        if state.moved {
            // Use-after-consume is language policy even without Rust lifetime.
            self.error(
                if self.rust_lifetime {
                    SemanticErrorKind::BorrowOfMoved
                } else {
                    SemanticErrorKind::UseAfterMove
                },
                if self.rust_lifetime {
                    ISSUE_BORROW_OF_MOVED
                } else {
                    ISSUE_USE_AFTER_MOVE
                },
                span,
            );
            return;
        }
        let field_mut_conflict = if path.is_empty() {
            state.any_mutable()
        } else {
            state.mutable
        };
        if field_mut_conflict || region_mut_live {
            self.conflict(ISSUE_SHARED_BORROW_CONFLICT, def_id, span);
            return;
        }
        if !path.is_empty() {
            let outstanding = state.field_borrows.clone();
            for (other_path, other_kind) in outstanding {
                if matches!(other_kind, BorrowKind::Mutable)
                    && self.places_overlap(&(def_id, path.clone()), &(def_id, other_path))
                {
                    self.conflict(ISSUE_SHARED_BORROW_CONFLICT, def_id, span);
                    return;
                }
            }
        }
        if let Some(name) = alias_conflict {
            self.conflict(ISSUE_SHARED_BORROW_CONFLICT, name, span);
            return;
        }
        let state = self.states.entry(def_id).or_default();
        if let Some(borrower) = borrower {
            state.region_borrows.push(TrackedRegionBorrow {
                borrower,
                source: def_id,
                source_path: path,
                kind: BorrowKind::Shared,
            });
            if let Some(scope) = self.scopes.last_mut() {
                scope.borrows.push(ScopeBorrow::Region {
                    source: def_id,
                    borrower,
                });
            }
        } else if path.is_empty() {
            state.shared = state.shared.saturating_add(1);
            if let Some(scope) = self.scopes.last_mut() {
                scope
                    .borrows
                    .push(ScopeBorrow::Flagged(def_id, BorrowKind::Shared));
            }
        } else {
            state.field_borrows.push((path.clone(), BorrowKind::Shared));
            if let Some(scope) = self.scopes.last_mut() {
                scope
                    .borrows
                    .push(ScopeBorrow::FlaggedField(def_id, path, BorrowKind::Shared));
            }
        }
    }

    /// Retain exclusive access to scope exit without a borrowing-local region key.
    fn borrow_mut(&mut self, def_id: DefId, span: radix_lexer::Span) {
        self.borrow_mut_with(def_id, None, span);
    }

    /// Acquire exclusive access only if the source is available and unborrowed.
    /// With a borrowing local, also check aliases while excluding that local's
    /// own borrow from alias conflicts. Successful acquisition is released by
    /// the scope ledger, with region liveness optionally shortening conflicts.
    fn borrow_mut_with(&mut self, def_id: DefId, borrower: Option<DefId>, span: radix_lexer::Span) {
        self.borrow_mut_place_with(def_id, Vec::new(), borrower, span);
    }

    /// Field-path-aware exclusive borrow of `(def_id, path)`.
    fn borrow_mut_place_with(
        &mut self,
        def_id: DefId,
        path: Vec<radix_lexer::Symbol>,
        borrower: Option<DefId>,
        span: radix_lexer::Span,
    ) {
        let (_, region_any_live) = self.region_liveness_for_place(def_id, &path);
        let alias_conflict = borrower.and_then(|acting| {
            self.conflicting_borrow_on_place(&(def_id, path.clone()), acting, false)
        });
        let state = self.states.entry(def_id).or_default();
        if state.moved {
            self.error(
                if self.rust_lifetime {
                    SemanticErrorKind::BorrowOfMoved
                } else {
                    SemanticErrorKind::UseAfterMove
                },
                if self.rust_lifetime {
                    ISSUE_BORROW_OF_MOVED
                } else {
                    ISSUE_USE_AFTER_MOVE
                },
                span,
            );
            return;
        }
        let whole_conflict = if path.is_empty() {
            state.any_mutable() || state.any_shared()
        } else {
            state.mutable || state.shared > 0
        };
        if whole_conflict || region_any_live {
            self.conflict(ISSUE_MUTABLE_BORROW_CONFLICT, def_id, span);
            return;
        }
        if !path.is_empty() {
            let outstanding = state.field_borrows.clone();
            for (other_path, _) in outstanding {
                if self.places_overlap(&(def_id, path.clone()), &(def_id, other_path)) {
                    self.conflict(ISSUE_MUTABLE_BORROW_CONFLICT, def_id, span);
                    return;
                }
            }
        }
        if let Some(name) = alias_conflict {
            self.conflict(ISSUE_MUTABLE_BORROW_CONFLICT, name, span);
            return;
        }
        let state = self.states.entry(def_id).or_default();
        if let Some(borrower) = borrower {
            state.region_borrows.push(TrackedRegionBorrow {
                borrower,
                source: def_id,
                source_path: path,
                kind: BorrowKind::Mutable,
            });
            if let Some(scope) = self.scopes.last_mut() {
                scope.borrows.push(ScopeBorrow::Region {
                    source: def_id,
                    borrower,
                });
            }
        } else if path.is_empty() {
            state.mutable = true;
            if let Some(scope) = self.scopes.last_mut() {
                scope
                    .borrows
                    .push(ScopeBorrow::Flagged(def_id, BorrowKind::Mutable));
            }
        } else {
            state
                .field_borrows
                .push((path.clone(), BorrowKind::Mutable));
            if let Some(scope) = self.scopes.last_mut() {
                scope
                    .borrows
                    .push(ScopeBorrow::FlaggedField(def_id, path, BorrowKind::Mutable));
            }
        }
    }

    /// Acquire access to one field path of a root, for a call argument spelled
    /// as a projection of that root. The conflict order mirrors the whole-root
    /// functions: a moved root reports the same moved diagnostic; the
    /// whole-root flags and live region borrows conflict under the same kind
    /// rules; then each outstanding field borrow on the same root whose place
    /// overlaps this path conflicts under those rules (two shared borrows
    /// never conflict). The diagnostic names the root, the place whose other
    /// field borrow is live. A successful registration is released through
    /// [`ScopeBorrow::FlaggedField`] at scope exit.
    fn borrow_field_with(
        &mut self,
        root: DefId,
        path: Vec<radix_lexer::Symbol>,
        kind: BorrowKind,
        span: radix_lexer::Span,
    ) {
        match kind {
            BorrowKind::Shared => self.borrow_shared_place_with(root, path, None, span),
            BorrowKind::Mutable => self.borrow_mut_place_with(root, path, None, span),
        }
    }

    /// Region-liveness flags for a source's outstanding region-routed borrows:
    /// `(mutable live, any live)`. Missing region facts or locations are
    /// treated as live, matching the old block-scope approximation.
    fn region_liveness(&self, def_id: DefId) -> (bool, bool) {
        self.region_liveness_for_place(def_id, &[])
    }

    /// Region-liveness flags filtered by `path` overlap on `def_id`.
    fn region_liveness_for_place(
        &self,
        def_id: DefId,
        path: &[radix_lexer::Symbol],
    ) -> (bool, bool) {
        let Some(state) = self.states.get(&def_id) else {
            return (false, false);
        };
        let mut mutable_live = false;
        let mut any_live = false;
        for tracked in &state.region_borrows {
            if self.tracked_region_live(tracked.source, &tracked.source_path, tracked.borrower)
                && (path.is_empty()
                    || tracked.source_path.is_empty()
                    || self.places_overlap(
                        &(def_id, path.to_vec()),
                        &(tracked.source, tracked.source_path.clone()),
                    ))
            {
                any_live = true;
                if matches!(tracked.kind, BorrowKind::Mutable) {
                    mutable_live = true;
                }
            }
        }
        (mutable_live, any_live)
    }

    /// Whether any outstanding borrow on `def_id` blocks a whole-value
    /// transfer: a live region-routed borrow, or a scope-retained shared or
    /// exclusive borrow (whole-root or field). The transfer paths —
    /// `move_use`, the unmarked own-bind destination and the `own`-argument
    /// tentative transfer — share this predicate so they cannot disagree on
    /// what blocks a move.
    pub(super) fn live_borrow_blocks_move(&self, def_id: DefId) -> bool {
        self.region_liveness(def_id).1
            || self
                .states
                .get(&def_id)
                .is_some_and(|s| s.any_mutable() || s.any_shared())
    }

    /// Query the first region matching both borrower and source. Any missing
    /// companion fact is conservatively live; an existing region with no live
    /// nodes is dead at every known location, not a missing-fact fallback.
    fn tracked_region_live(
        &self,
        source: DefId,
        source_path: &[radix_lexer::Symbol],
        borrower: DefId,
    ) -> bool {
        let Some(facts) = self.regions else {
            return true;
        };
        match facts
            .regions_for(borrower)
            .find(|region| region.source == source && region.source_path == source_path)
        {
            None => true,
            Some(region) => match self.stmt_node {
                None => true,
                Some(node) => region.is_live_at(node),
            },
        }
    }

    /// Start a borrow-release boundary without snapshotting move/alias state.
    fn push_scope(&mut self) {
        self.scopes.push(BorrowScope {
            borrows: Vec::new(),
        });
    }

    /// Undo successful borrow registrations, not writes or moves. An empty
    /// stack is tolerated. Saturating counters avoid underflow during recovery;
    /// all region entries for a recorded source/borrower pair are removed.
    fn pop_scope(&mut self) {
        let Some(scope) = self.scopes.pop() else {
            return;
        };
        for borrow in scope.borrows {
            match borrow {
                ScopeBorrow::Flagged(def_id, kind) => {
                    if let Some(state) = self.states.get_mut(&def_id) {
                        match kind {
                            BorrowKind::Shared => {
                                state.shared = state.shared.saturating_sub(1);
                            }
                            BorrowKind::Mutable => {
                                state.mutable = false;
                            }
                        }
                    }
                }
                ScopeBorrow::FlaggedField(def_id, path, kind) => {
                    if let Some(state) = self.states.get_mut(&def_id)
                        && let Some(index) =
                            state
                                .field_borrows
                                .iter()
                                .position(|(recorded, recorded_kind)| {
                                    *recorded_kind == kind && *recorded == path
                                })
                    {
                        state.field_borrows.remove(index);
                    }
                }
                ScopeBorrow::Region { source, borrower } => {
                    // The borrowing block exited; region liveness no longer
                    // decides this borrow, matching the old release point.
                    if let Some(state) = self.states.get_mut(&source) {
                        state
                            .region_borrows
                            .retain(|tracked| tracked.borrower != borrower);
                    }
                }
            }
        }
    }

    /// A borrow conflict on `def_id`: the diagnostic names the place whose
    /// borrow is live when its source name is known.
    fn conflict(&mut self, issue: &str, def_id: DefId, span: radix_lexer::Span) {
        let mut error = SemanticError::structured(SemanticErrorKind::MutableBorrowConflict, span)
            .with_arg("issue", issue);
        if let Some(spelling) = self.def_spelling(def_id) {
            error = error.with_arg("name", spelling);
        }
        self.errors.push(error);
    }

    /// Append a structured finding with a stable issue key, leaving rendering
    /// and admission policy to the caller. The kind already determines severity;
    /// this helper neither localizes prose nor emits the finding externally.
    fn error(&mut self, kind: SemanticErrorKind, issue: &str, span: radix_lexer::Span) {
        self.errors
            .push(SemanticError::structured(kind, span).with_arg("issue", issue));
    }

    /// Keep a discouraged mutable local traversable while reporting a warning,
    /// rather than treating its declaration as an immediate hard failure.
    fn warn_mut_local(&mut self, span: radix_lexer::Span) {
        self.errors.push(
            SemanticError::structured(
                SemanticErrorKind::Warning(WarningKind::DiscouragedMutLocal),
                span,
            )
            .with_arg("issue", ISSUE_MUT_LOCAL),
        );
    }

    /// Diagnose an acquisition whose source remained live, with an explicit
    /// copy suggestion attached to the original acquisition span.
    fn error_own_bind(&mut self, issue: &str, span: radix_lexer::Span) {
        self.errors.push(
            SemanticError::structured(SemanticErrorKind::ModeMismatch, span)
                .with_arg("issue", issue)
                .with_arg("suggestion", SUGGESTION_COPY),
        );
    }

    /// Suggest weaker declared `mut`/`own` markers only after the complete body
    /// has supplied direct, alias, forwarding, and return demands. Legacy modes
    /// without type markers get no warning here; `ref`/`copy` are not linted.
    fn emit_mode_lints(&mut self) {
        let mut warnings = Vec::new();
        for usage in self.param_usage.values() {
            match usage.marker {
                Some(AccessMarker::Mut) => {
                    if !usage.facts.contains(ParamUsageFacts::MUTATED)
                        && !usage.facts.contains(ParamUsageFacts::PASSED_IN_OR_EX)
                        && !usage.facts.contains(ParamUsageFacts::SHARED_INTO_VAR)
                    {
                        warnings.push(
                            SemanticError::structured(
                                SemanticErrorKind::Warning(WarningKind::UnusedMutRefParam),
                                usage.span,
                            )
                            .with_arg("issue", ISSUE_UNUSED_MUT_PARAMETER),
                        );
                    }
                }
                Some(AccessMarker::Own) => {
                    if !usage.facts.contains(ParamUsageFacts::PASSED_EX)
                        && !usage.facts.contains(ParamUsageFacts::RETURNED)
                        && !usage.facts.contains(ParamUsageFacts::MOVED)
                        && !usage.facts.contains(ParamUsageFacts::MUTATED)
                    {
                        warnings.push(
                            SemanticError::structured(
                                SemanticErrorKind::Warning(WarningKind::UnusedMoveParam),
                                usage.span,
                            )
                            .with_arg("issue", ISSUE_UNUSED_OWN_PARAMETER),
                        );
                    }
                }
                Some(AccessMarker::Ref | AccessMarker::Copy) | None => {}
            }
        }
        self.errors.extend(warnings);
    }
}

// Special traversal is required where generic child walks would treat a write
// as a read, lose an acquisition, or visit sibling branches with stale dead names.
impl HirVisitor for BorrowChecker<'_> {
    /// Route nested blocks through their borrow-release boundary.
    fn visit_block(&mut self, block: &HirBlock) {
        self.check_block(block);
    }

    /// Apply access events in the pass's HIR traversal order. Explicit cases
    /// own their recursive visits; all other shapes use the shared HIR walker.
    /// That fallback walks all structural alternatives, including short-circuit
    /// and recovery operands, without a dead-name snapshot/join. Only the
    /// explicit `Si` and `Discerne` cases below restore sibling flow marks.
    fn visit_expr(&mut self, expr: &HirExpression) {
        let returns = std::mem::take(&mut self.return_expr);
        if returns {
            self.check_bounded_return(expr);
        }
        match &expr.kind {
            HirExpressionKind::Block(block) if returns => self.check_return_block(block),
            HirExpressionKind::Path(def_id) => self.read_use(*def_id, expr.span),
            HirExpressionKind::Field(object, _) | HirExpressionKind::Index(object, _)
                if matches!(object.kind, HirExpressionKind::Path(_)) =>
            {
                self.read_element_storage(expr);
                walk_expr(self, expr);
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                self.note_mut_forwarding(args);
                self.visit_expr(callee);
                self.check_call_args(callee, args);
                self.check_closure_call(callee, expr.span);
            }
            HirExpressionKind::OptionalChain(_, radix_hir::HirOptionalChainKind::Call(args))
            | HirExpressionKind::NonNull(_, radix_hir::HirNonNullKind::Call(args)) => {
                self.note_mut_forwarding(args);
                walk_expr(self, expr);
            }
            HirExpressionKind::Discerne {
                scrutinees, arms, ..
            } => {
                // Each arm starts from the same dead-name facts: a move in one
                // alternative must not poison its sibling. Only fallthrough
                // arms contribute to the joined facts; aliases are not restored
                // by these snapshots, and borrow ledgers have their own scopes.
                for scrutinee in scrutinees {
                    self.visit_expr(scrutinee);
                }
                let base = self.flow_marks();
                let mut joined = Vec::new();
                for arm in arms {
                    self.restore_marks(&base);
                    self.push_scope();
                    if returns {
                        self.check_return_expr(&arm.body);
                    } else {
                        self.visit_expr(&arm.body);
                    }
                    self.pop_scope();
                    if !matches!(&arm.body.kind, HirExpressionKind::Block(block) if own_arg::block_diverges(block))
                    {
                        joined.push(self.flow_marks());
                    }
                }
                if joined.is_empty() {
                    joined.push(base);
                }
                self.join_marks(joined);
            }
            HirExpressionKind::Si {
                cond,
                then_block,
                then_catch,
                else_block,
            } => {
                self.visit_expr(cond);
                // A missing else is a fallthrough path with the incoming facts.
                // Syntactically diverging blocks do not constrain later uses.
                let base = self.flow_marks();
                if returns {
                    self.check_return_block(then_block);
                } else {
                    self.check_block(then_block);
                }
                if let Some(catch) = then_catch {
                    self.visit_cape(catch);
                }
                let mut joined = Vec::new();
                if !own_arg::block_diverges(then_block) {
                    joined.push(self.flow_marks());
                }
                self.restore_marks(&base);
                if let Some(else_block) = else_block {
                    if returns {
                        self.check_return_block(else_block);
                    } else {
                        self.check_block(else_block);
                    }
                    if !own_arg::block_diverges(else_block) {
                        joined.push(self.flow_marks());
                    }
                } else {
                    joined.push(self.flow_marks());
                }
                if joined.is_empty() {
                    joined.push(base);
                }
                self.join_marks(joined);
            }
            // Loop bodies are walked once, not to a dataflow fixed point. The
            // helper detects repeated transfers of roots known at loop entry;
            // region inference supplies liveness through cyclic control flow.
            HirExpressionKind::Dum(cond, block) => {
                self.visit_expr(cond);
                let entry = self.loop_entry();
                self.check_block(block);
                self.finish_loop(&entry, block);
            }
            HirExpressionKind::Loop(block) => {
                let entry = self.loop_entry();
                self.check_block(block);
                self.finish_loop(&entry, block);
            }
            HirExpressionKind::IteraRange { ranges, body, .. } => {
                for range in ranges {
                    self.visit_expr(range);
                }
                let entry = self.loop_entry();
                self.check_block(body);
                self.finish_loop(&entry, body);
            }
            HirExpressionKind::IteraLockstep {
                sources,
                bindings,
                body,
                ..
            } => {
                for source in sources {
                    self.visit_expr(source);
                }
                let named_roots = self.named_roots.clone();
                let bounded_buffer_roots = self.bounded_buffer_roots.clone();
                for (index, (binding, _)) in bindings.iter().enumerate() {
                    self.ensure_state(*binding);
                    self.named_roots.insert(*binding);
                    if sources
                        .get(index)
                        .and_then(|source| source.ty)
                        .and_then(|ty| iterable_element_type(ty, self.types))
                        .is_some_and(|ty| self.types.is_explicit_value(ty))
                    {
                        self.bounded_buffer_roots.insert(*binding);
                    }
                    self.own.note_loop_binder(*binding);
                }
                let entry = self.loop_entry();
                self.check_block(body);
                self.finish_loop(&entry, body);
                self.named_roots = named_roots;
                self.bounded_buffer_roots = bounded_buffer_roots;
            }
            HirExpressionKind::Itera {
                mode,
                binding,
                binding_ty,
                iter,
                body: block,
                mutable,
                ..
            } => {
                self.visit_expr(iter);
                let named_roots = self.named_roots.clone();
                let bounded_buffer_roots = self.bounded_buffer_roots.clone();
                self.named_roots.insert(*binding);
                if binding_ty.is_some_and(|ty| self.types.is_explicit_value(ty)) {
                    self.bounded_buffer_roots.insert(*binding);
                }
                self.ensure_state(*binding);
                self.note_itera_binder_alias(*binding, *mode, iter, *mutable);
                self.own.note_loop_binder(*binding);
                let entry = self.loop_entry();
                self.check_block(block);
                self.finish_loop(&entry, block);
                self.named_roots = named_roots;
                self.bounded_buffer_roots = bounded_buffer_roots;
            }
            HirExpressionKind::Assign(target, value) => {
                // Type checking already diagnoses bounded named assignment sources.
                let rebind = if self.flow_depth == 0 {
                    Rebind::Must
                } else {
                    Rebind::May
                };
                self.flow_depth += 1;
                // A whole-binding replacement can revive a dead name before
                // checking its new write. Projection writes cannot revive the
                // containing value, and nested assignments only may rebind.
                self.revive_on_assign(target);
                self.check_lvalue(target);
                if self.stores_tensor_view(value) {
                    self.error(
                        SemanticErrorKind::ModeMismatch,
                        ISSUE_TENSOR_VIEW_ESCAPE,
                        value.span,
                    );
                } else {
                    self.check_mut_tensor_param_rebind(target);
                }
                if let HirExpressionKind::Field(_, _) = &target.kind
                    && let Some((root, path)) = Self::place_key(target)
                    && !path.is_empty()
                {
                    if let Some((root, root_record)) = self.place_root_record(target) {
                        self.record_root_types.entry(root).or_insert(root_record);
                    }
                    self.note_field_write(root, &path, value, rebind);
                }
                if let HirExpressionKind::Path(def_id) = &target.kind {
                    self.note_bind_alias(*def_id, target.ty, value, rebind);
                }
                if target.ty.is_some_and(|ty| self.types.is_copy_view(ty))
                    || Self::root_def_id(target).is_some_and(|id| self.copy_roots.contains(&id))
                {
                    self.bind_copy_from(value);
                } else if target.ty.is_some_and(|ty| self.types.is_own_view(ty))
                    || Self::root_def_id(target).is_some_and(|id| self.own_roots.contains(&id))
                {
                    self.bind_own_from(value);
                } else if !self.is_scalar_place(target)
                    && (target.ty.is_some_and(|ty| self.types.is_mut_view(ty))
                        || Self::root_def_id(target).is_some_and(|id| self.mut_roots.contains(&id)))
                {
                    self.bind_mut_from(value, None);
                } else {
                    self.visit_expr(value);
                }
                self.flow_depth -= 1;
            }
            HirExpressionKind::Struct(_, fields) => {
                for (_, value) in fields {
                    self.check_bounded_named_place(value);
                    self.visit_expr(value);
                }
            }
            HirExpressionKind::Verte {
                entries: Some(entries),
                ..
            } => {
                for field in entries {
                    if let Some(value) = &field.value {
                        self.check_bounded_named_place(value);
                    }
                }
                walk_expr(self, expr);
            }
            HirExpressionKind::CopyInto { target, value } => {
                self.check_copy_into(target, value);
            }
            // `↤` writes the target place (declared ownership/access rules
            // apply) before visiting the conversion source and its `⇥`
            // recovery — no ordinary-assignment bypass.
            HirExpressionKind::ConversioAssign {
                target,
                source,
                recovery,
                ..
            } => {
                self.check_lvalue(target);
                if self.stores_tensor_view(source) {
                    self.error(
                        SemanticErrorKind::ModeMismatch,
                        ISSUE_TENSOR_VIEW_ESCAPE,
                        source.span,
                    );
                }
                self.visit_expr(source);
                if let Some(recovery) = recovery {
                    self.visit_expr(recovery);
                }
            }
            HirExpressionKind::Clausura(params, _, _, body) => {
                if closure_captures_tensor_view(body, &self.tensor_view_roots) {
                    self.error(
                        SemanticErrorKind::ModeMismatch,
                        ISSUE_TENSOR_VIEW_ESCAPE,
                        expr.span,
                    );
                }
                let mut captures = BoundedBufferCaptureFinder {
                    bounded_roots: &self.bounded_buffer_roots,
                    named_roots: &self.named_roots,
                    types: self.types,
                    captures: FxHashSet::default(),
                };
                captures.visit_expr(body);
                let mut captures = captures.captures.into_iter().collect::<Vec<_>>();
                captures.sort_by_key(|def_id| def_id.0);
                for def_id in captures {
                    let mut error = SemanticError::structured(
                        SemanticErrorKind::BoundedBufferCapture,
                        expr.span,
                    )
                    .with_arg("issue", ISSUE_BOUNDED_BUFFER_CAPTURE);
                    if let Some(name) = self.def_spelling(def_id) {
                        error = error.with_arg("name", name);
                    }
                    self.errors.push(error);
                }
                // Closure bodies share this checker's outer state and parameter
                // usage summaries; the new scope releases borrows, not moves.
                let named_roots = self.named_roots.clone();
                let bounded_buffer_roots = self.bounded_buffer_roots.clone();
                let bounded_return_params = self.bounded_return_params.clone();
                self.push_scope();
                for param in params {
                    self.names.insert(param.def_id, param.name);
                    self.named_roots.insert(param.def_id);
                    self.bounded_return_params.insert(param.def_id);
                    if self.types.is_explicit_value(param.ty) {
                        self.bounded_buffer_roots.insert(param.def_id);
                    }
                    self.ensure_state(param.def_id);
                    if matches!(param.mode, HirParamMode::Owned | HirParamMode::Axis)
                        && self.types.peel_access_marker(param.ty).0.is_none()
                    {
                        self.own.note_unmarked_param(param.def_id);
                    }
                }
                self.check_return_expr(body);
                self.pop_scope();
                self.named_roots = named_roots;
                self.bounded_buffer_roots = bounded_buffer_roots;
                self.bounded_return_params = bounded_return_params;
            }
            HirExpressionKind::Ref(kind, inner) => match Self::root_def_id(inner) {
                Some(def_id) if self.tracks_explicit_ref(def_id) => {
                    self.check_projection_inputs(inner);
                    match kind {
                        radix_hir::HirRefKind::Shared => self.borrow_shared(def_id, expr.span),
                        radix_hir::HirRefKind::Mutable => self.borrow_mut(def_id, expr.span),
                    }
                }
                _ => self.visit_expr(inner),
            },
            HirExpressionKind::MethodCall(receiver, method, _type_args, args, _) => {
                if self.is_container_element_read_method(receiver, *method, args.len()) {
                    self.read_element_storage(expr);
                }
                // A call is a receiver write when the registry marks the
                // intrinsic as mutating its receiver (value-returning in-place
                // mutators such as `remove_last` included). A method with no
                // registry row (a user method) keeps the Vacuum-return
                // heuristic. The call may conflict with an existing borrow,
                // but it does not keep a mutable borrow alive after the
                // statement.
                let is_mutating = self.method_call_writes_receiver(expr, receiver, *method, args);
                if is_mutating && !self.tensor_view_origins(receiver).is_empty() {
                    self.error(
                        SemanticErrorKind::ModeMismatch,
                        ISSUE_TENSOR_VIEW_READ_ONLY,
                        expr.span,
                    );
                }
                if is_mutating
                    && self.is_tensor_typed(receiver)
                    && let Some(origin) =
                        Self::root_def_id(receiver).and_then(|d| self.nonmut_tensor_origin(d))
                {
                    self.nonmut_tensor_write_error(origin, expr.span);
                }
                if is_mutating
                    && let Some(origin) =
                        Self::root_def_id(receiver).and_then(|d| self.nonmut_agg_alias_origin(d))
                {
                    self.nonmut_agg_method_error(origin, *method, expr.span);
                }
                if is_mutating && let Some(receiver_root) = Self::root_def_id(receiver) {
                    for arg in args {
                        if self.is_tensor_view(&arg.expr)
                            && self.tensor_view_origins(&arg.expr).contains(&receiver_root)
                        {
                            self.error(
                                SemanticErrorKind::ModeMismatch,
                                ISSUE_TENSOR_VIEW_READ_ONLY,
                                arg.expr.span,
                            );
                        }
                    }
                }
                if is_mutating {
                    if let Some(def_id) = Self::root_def_id(receiver) {
                        self.check_projection_inputs(receiver);
                        if self.is_de_param(def_id) || self.de_aliases.contains(&def_id) {
                            self.error(
                                SemanticErrorKind::AssignToImmutableBorrow,
                                ISSUE_ASSIGN_TO_DE_PARAMETER,
                                expr.span,
                            );
                        }
                        self.write_use(def_id, expr.span);
                    } else {
                        self.visit_expr(receiver);
                    }
                } else {
                    self.visit_expr(receiver);
                }
                // A declared class method is held to its parameter modes like
                // a named function: a `mut` argument may not overlap another.
                if let Some(params) = self
                    .user_method_params(receiver, *method)
                    .or_else(|| self.namespace_function_params(receiver, *method))
                {
                    self.check_args_against(&params, false, args);
                } else {
                    self.note_mut_forwarding(args);
                    for arg in args {
                        self.check_arg_expr(arg);
                    }
                }
            }
            HirExpressionKind::SinkInto { sink, item } => {
                if let Some(method) = self.interner.lookup("sink") {
                    let is_mutating = self.method_call_writes_receiver(expr, sink, method, &[]);
                    if is_mutating && !self.tensor_view_origins(sink).is_empty() {
                        self.error(
                            SemanticErrorKind::ModeMismatch,
                            ISSUE_TENSOR_VIEW_READ_ONLY,
                            expr.span,
                        );
                    }
                    if is_mutating
                        && self.is_tensor_typed(sink)
                        && let Some(origin) =
                            Self::root_def_id(sink).and_then(|d| self.nonmut_tensor_origin(d))
                    {
                        self.nonmut_tensor_write_error(origin, expr.span);
                    }
                    if is_mutating
                        && let Some(origin) =
                            Self::root_def_id(sink).and_then(|d| self.nonmut_agg_alias_origin(d))
                    {
                        self.nonmut_agg_method_error(origin, method, expr.span);
                    }
                    if is_mutating
                        && let Some(receiver_root) = Self::root_def_id(sink)
                        && self.is_tensor_view(item)
                        && self.tensor_view_origins(item).contains(&receiver_root)
                    {
                        self.error(
                            SemanticErrorKind::ModeMismatch,
                            ISSUE_TENSOR_VIEW_READ_ONLY,
                            item.span,
                        );
                    }
                    if is_mutating {
                        if let Some(def_id) = Self::root_def_id(sink) {
                            self.check_projection_inputs(sink);
                            if self.is_de_param(def_id) || self.de_aliases.contains(&def_id) {
                                self.error(
                                    SemanticErrorKind::AssignToImmutableBorrow,
                                    ISSUE_ASSIGN_TO_DE_PARAMETER,
                                    expr.span,
                                );
                            }
                            self.write_use(def_id, expr.span);
                        } else {
                            self.visit_expr(sink);
                        }
                    } else {
                        self.visit_expr(sink);
                    }
                } else {
                    self.visit_expr(sink);
                }
                self.visit_expr(item);
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// Infer an iteration binder type from a collection value, if its HIR row does not carry one.
fn iterable_element_type(ty: TypeId, types: &TypeTable) -> Option<TypeId> {
    let (_, carrier) = types.peel_access_marker(ty);
    match types.get(carrier) {
        Type::Alias(_, inner) => iterable_element_type(*inner, types),
        Type::Array(element)
        | Type::Queue(element)
        | Type::Stack(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
        | Type::BoundedQueue { element, .. }
        | Type::BoundedStack { element, .. } => Some(*element),
        _ => None,
    }
}

/// Find bounded-buffer places named by a closure body. Definition identities distinguish
/// outer captures from same-spelled closure parameters and locals; projected expressions are
/// included when their result type is bounded and their base is an in-scope named place.
struct BoundedBufferCaptureFinder<'a> {
    bounded_roots: &'a FxHashSet<DefId>,
    named_roots: &'a FxHashSet<DefId>,
    types: &'a TypeTable,
    captures: FxHashSet<DefId>,
}

impl HirVisitor for BoundedBufferCaptureFinder<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Path(def_id) = &expr.kind
            && self.bounded_roots.contains(def_id)
        {
            self.captures.insert(*def_id);
        }
        if expr.ty.is_some_and(|ty| self.types.is_explicit_value(ty))
            && let Some(root) = BorrowChecker::root_def_id(expr)
            && self.named_roots.contains(&root)
        {
            self.captures.insert(root);
        }
        walk_expr(self, expr);
    }
}

/// Detect references to already tracked view locals in a closure body.
///
/// Definition identities distinguish outer bindings from same-spelled locals;
/// this is a path search, not a general closure capture or escape analysis.
struct TensorViewCaptureFinder<'a> {
    /// Current body's immutable view bindings and their known backing roots.
    views: &'a FxHashMap<DefId, FxHashSet<DefId>>,
    /// Monotone result: at least one path named a tracked view binding.
    found: bool,
}

impl HirVisitor for TensorViewCaptureFinder<'_> {
    /// Include nested expressions/closures: hiding a view one level deeper
    /// must not permit it to escape through an outer closure value.
    fn visit_expr(&mut self, expr: &HirExpression) {
        if matches!(&expr.kind, HirExpressionKind::Path(def_id) if self.views.contains_key(def_id))
        {
            self.found = true;
            return;
        }
        walk_expr(self, expr);
    }
}

/// Whether a closure body mentions any view local already tracked by this
/// checker. `false` establishes only absence of those paths, not that arbitrary
/// expressions in the closure cannot construct fresh views.
fn closure_captures_tensor_view(
    body: &HirExpression,
    views: &FxHashMap<DefId, FxHashSet<DefId>>,
) -> bool {
    let mut finder = TensorViewCaptureFinder {
        views,
        found: false,
    };
    finder.visit_expr(body);
    finder.found
}

#[cfg(test)]
pub(super) fn storage_places_for_test(
    bind_alias_roots: FxHashMap<DefId, FxHashSet<PlaceKey>>,
    field_storage: FxHashMap<DefId, Vec<(Vec<radix_lexer::Symbol>, Option<Vec<PlaceKey>>)>>,
    query: &PlaceKey,
) -> FxHashSet<PlaceKey> {
    let resolver = Resolver::new();
    let types = TypeTable::new();
    let interner = Interner::new();
    let mut checker = BorrowChecker::new(&resolver, &types, &interner, false, None);
    checker.bind_alias_roots = bind_alias_roots;
    checker.field_storage = field_storage
        .into_iter()
        .map(|(root, rows)| {
            let converted = rows
                .into_iter()
                .map(|(path, known)| {
                    let prov = match known {
                        Some(targets) => FieldProvenance::Known(targets),
                        None => FieldProvenance::Unknown,
                    };
                    (path, prov)
                })
                .collect();
            (root, converted)
        })
        .collect();
    checker.storage_places(query)
}
